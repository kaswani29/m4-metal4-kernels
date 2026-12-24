// clang++ -std=c++20 -O3 -Wall -Wextra -Werror -fobjc-arc -framework Metal -framework Foundation bench_gguf_quants_m4.mm -o bench_gguf_quants_m4
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

using std::string;
using std::vector;
using Half = _Float16;
using Pipeline = id<MTLComputePipelineState>;
constexpr int Slots = 3, B = 8, Warmup = 5, Trials = 15, Screen = 3;
constexpr int MaxM = 16, MaxK = 5120, Guard = 256;
constexpr double Limit = 5e-3, ReadGBs = 102.3;
constexpr uint32_t Seed = 0x4d345147;
constexpr uint64_t iq2xxs_grid[] = {
#include "gguf_iq2xxs_grid.inc"
};
static_assert(std::size(iq2xxs_grid) == 256 && std::endian::native == std::endian::little);
struct block_q4_K { Half d, dmin; uint8_t scales[12], qs[128]; };
struct block_iq2_xxs { Half d; uint16_t qs[32]; };
static_assert(sizeof(block_q4_K) == 144 && alignof(block_q4_K) == 2 &&
              offsetof(block_q4_K, qs) == 16);
static_assert(sizeof(block_iq2_xxs) == 66 && alignof(block_iq2_xxs) == 2 &&
              offsetof(block_iq2_xxs, qs) == 2);
struct Dims { uint32_t K, N, M; };
static_assert(sizeof(Dims) == 12);
enum class Quant { Q4, IQ };
static const char *label(Quant q) { return q == Quant::Q4 ? "Q4_K" : "IQ2_XXS"; }
static size_t weightBytes(Quant q, Dims p) {
    return size_t(p.N)*(p.K/256)*(q == Quant::Q4 ? sizeof(block_q4_K) : sizeof(block_iq2_xxs));
}

[[noreturn]] static void fail(const string &why, NSError *error = nil) {
    fprintf(stderr,"ERROR: %s%s%s\n",why.c_str(),error ? " — " : "",
            error ? error.localizedDescription.UTF8String : "");
    std::exit(EXIT_FAILURE);
}

static void dequantize_row_q4_K(const block_q4_K *row, double *dst, unsigned K) {
    for (unsigned b = 0; b < K/256; ++b) {
        const auto &a = row[b];
        const auto *s = a.scales;
        for (unsigned i = 0; i < 8; ++i) {
            unsigned sc = i < 4 ? s[i] & 63 : (s[i+4] & 15) | ((s[i-4] >> 6) << 4);
            unsigned mn = i < 4 ? s[i+4] & 63 : (s[i+4] >> 4) | ((s[i] >> 6) << 4);
            const double d = double(a.d)*sc, m = double(a.dmin)*mn;
            for (unsigned j = 0; j < 32; ++j) {
                unsigned q = (a.qs[(i/2)*32+j] >> (4*(i%2))) & 15;
                *dst++ = d*q-m;
            }
        }
    }
}

static void dequantize_row_iq2_xxs(const block_iq2_xxs *row, double *dst, unsigned K) {
    for (unsigned b = 0; b < K/256; ++b) {
        for (unsigned i = 0; i < 8; ++i) {
            const uint16_t *q = row[b].qs + 4*i;
            const uint32_t aux = q[2] | (uint32_t(q[3]) << 16);
            const double db = double(row[b].d)*(0.5 + (aux >> 28))*0.25;
            for (unsigned l = 0; l < 4; ++l) {
                unsigned g = (q[l/2] >> (8*(l%2))) & 255;
                unsigned s7 = (aux >> (7*l)) & 127;
                unsigned signs = s7 | ((std::popcount(s7) & 1u) << 7);
                for (unsigned j = 0; j < 8; ++j) {
                    double v = double((iq2xxs_grid[g] >> (8*j)) & 255);
                    *dst++ = (signs & (1u << j) ? -db : db)*v;
                }
            }
        }
    }
}

struct Slot {
    id<MTLBuffer> x, w, y;
    vector<double> ref;
};
using Data = std::array<Slot,Slots>;
static id<MTLBuffer> buffer(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) fail("could not allocate " + std::to_string(bytes) + " bytes");
    return buf;
}

// Uniform packed bits independently randomize all 6-bit scales/minima,
// nibbles, grid indices, 7-bit signs and 4-bit IQ sub-scales.
static void populate(Slot &slot, id<MTLDevice> dev, Quant quant, Dims p, std::mt19937 &rng) {
    slot.x = buffer(dev, MaxM*p.K*sizeof(Half));
    slot.w = buffer(dev, weightBytes(quant,p));
    slot.y = buffer(dev, MaxM*p.N*sizeof(Half) + Guard);
    auto *x = static_cast<Half *>(slot.x.contents);
    std::uniform_real_distribution<float> activation(-1,1), scale(0.001f,0.05f);
    for (unsigned i = 0; i < MaxM*p.K; ++i) x[i] = Half(activation(rng));
    const size_t blocks = size_t(p.N)*p.K/256;
    if (quant == Quant::Q4) {
        auto *w = static_cast<block_q4_K *>(slot.w.contents);
        for (size_t b = 0; b < blocks; ++b) {
            w[b].d = Half(scale(rng)); w[b].dmin = Half(scale(rng));
            for (auto &v : w[b].scales) v = uint8_t(rng());
            for (auto &v : w[b].qs) v = uint8_t(rng());
        }
    } else {
        auto *w = static_cast<block_iq2_xxs *>(slot.w.contents);
        for (size_t b = 0; b < blocks; ++b) {
            w[b].d = Half(scale(rng));
            for (auto &v : w[b].qs) v = uint16_t(rng());
        }
    }
}

// Transpose X on the CPU only, so the vectorized inner loop accumulates
// independent double-precision dot products in increasing K order.
static void reference(Slot &slot, Quant quant, Dims p) {
    vector<double> xt(size_t(MaxM)*p.K);
    auto *x = static_cast<const Half *>(slot.x.contents);
    for (unsigned k = 0; k < p.K; ++k)
        for (unsigned m = 0; m < MaxM; ++m) xt[k*MaxM+m] = double(x[m*p.K+k]);
    slot.ref.resize(size_t(MaxM)*p.N);
    double *out = slot.ref.data();
    const double *a = xt.data();
    const void *weights = slot.w.contents;
    dispatch_apply(p.N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^(size_t n) {
        alignas(64) double row[MaxK], acc[MaxM] = {};
        size_t offset = n*(p.K/256);
        if (quant == Quant::Q4)
            dequantize_row_q4_K(static_cast<const block_q4_K *>(weights)+offset,row,p.K);
        else
            dequantize_row_iq2_xxs(static_cast<const block_iq2_xxs *>(weights)+offset,row,p.K);
        for (unsigned k = 0; k < p.K; ++k)
            for (unsigned m = 0; m < MaxM; ++m) acc[m] += row[k]*a[k*MaxM+m];
        for (unsigned m = 0; m < MaxM; ++m) out[m*p.N+n] = acc[m];
    });
}

static NSString *shaderSource() {
    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *dir = NSBundle.mainBundle.executablePath.stringByDeletingLastPathComponent;
    for (NSString *base in @[dir ?: fm.currentDirectoryPath, fm.currentDirectoryPath]) {
        NSString *path = [base stringByAppendingPathComponent:@"gguf_quants_m4.metal"];
        if (![fm fileExistsAtPath:path]) continue;
        NSError *err = nil;
        NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
        if (!source) fail("cannot read Metal source",err);
        return source;
    }
    fail("gguf_quants_m4.metal missing beside executable and in working directory");
}

struct GPU {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLBuffer> grid;
    NSMutableDictionary<NSString *,id<MTLComputePipelineState>> *cache;

    GPU() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) fail("no Metal GPU available");
        printf("GPU %s | compiling Metal 4.0\n",dev.name.UTF8String);
        queue = [dev newCommandQueue];
        if (!queue) fail("cannot create command queue");
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (@available(macOS 26.0, *)) options.languageVersion = MTLLanguageVersion4_0;
        else fail("macOS 26 or newer required");
        NSError *err = nil;
        library = [dev newLibraryWithSource:shaderSource() options:options error:&err];
        if (!library) fail("Metal compilation failed",err);
        if (err) fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);
        grid = [dev newBufferWithBytes:iq2xxs_grid length:sizeof(iq2xxs_grid)
                              options:MTLResourceStorageModeShared];
        if (!grid) fail("cannot upload IQ2_XXS codebook");
        cache = [NSMutableDictionary dictionary];
    }

    Pipeline pipeline(const string &name, unsigned nt) {
        NSString *key = @(name.c_str());
        Pipeline ps = cache[key];
        if (!ps) {
            id<MTLFunction> fn = [library newFunctionWithName:key];
            if (!fn) fail("missing entry point " + name);
            NSError *err = nil;
            ps = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!ps) fail("cannot build pipeline " + name,err);
            cache[key] = ps;
        }
        if (ps.threadExecutionWidth != 32 || nt > ps.maxTotalThreadsPerThreadgroup ||
            ps.staticThreadgroupMemoryLength > dev.maxThreadgroupMemoryLength)
            fail("unsupported threadgroup configuration for " + name);
        return ps;
    }
};

struct Candidate {
    string name, family;
    Pipeline ps;
    unsigned threads, groups;
    double screenMs = 0;
};
static vector<Candidate> candidates(GPU &gpu, Quant q, Dims p) {
    const bool iq = q == Quant::IQ;
    const string prefix = iq ? "iq2xxs_" : "q4k_";
    vector<Candidate> list;
    auto add = [&](string suffix, string family, unsigned threads, unsigned rows) {
        string name = prefix+suffix;
        unsigned count = family == "naive" ? p.M*p.N : p.N;
        if (count%rows) fail("partial tile for " + name);
        list.push_back({name,family,gpu.pipeline(name,threads),threads,count/rows});
    };
    add("naive","naive",128,128);
    if (p.M <= 4) {
        auto decode = [&](unsigned lanes, unsigned nr, unsigned sg = 4) {
            const unsigned nt = 32*sg;
            string suffix = p.M == 4 ? "m4_l" : "l";
            suffix += std::to_string(lanes)+"_r"+std::to_string(nr);
            if (lanes == 32 && sg == 2) suffix += "_s2";
            add(suffix,"decode",nt,nt/lanes*nr);
        };
        if (iq) {
            decode(8,2); decode(8,4); decode(8,8,2);
            for (unsigned nr : {1,2,4,8})
                if (p.M == 1 ? nr >= 2 : nr <= 4) decode(32,nr);
        } else {
            if (p.M == 1) decode(8,1);
            for (unsigned lanes : {8,16})
                for (unsigned nr : {2,4}) decode(lanes,nr);
            for (unsigned nr : {1,2,4})
                for (unsigned sg : {2,4}) decode(32,nr,sg);
        }
    }
    auto tile = [&](string family, unsigned bn, unsigned sg, unsigned bk = 64) {
        string suffix = family+"_m"+std::to_string(p.M)+"_n"+std::to_string(bn)+"_s"+std::to_string(sg);
        if (bk == 32) suffix += "_k32";
        add(suffix,family,32*sg,bn);
    };
    if (p.M >= 4) {
        tile("mma",16,1); tile("mma",16,2); tile("mma",32,2); tile("mma",32,4);
    }
    if (p.M >= 8)
        for (unsigned bn : {16,32})
            for (unsigned sg : {1,4})
                for (unsigned bk : {64,32}) tile("mpp",bn,sg,bk);
    return list;
}

// One dispatch for an isolated parity check, or B serial dispatches per
// timing sample. The timestamps include the entire GPU command buffer.
static double submit(const GPU &gpu, const Candidate &c, Dims p, const Data &data, int slot = -1) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) fail("cannot create encoder for " + c.name);
        [enc setComputePipelineState:c.ps];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc setBuffer:gpu.grid offset:0 atIndex:4];
        int dispatches = slot < 0 ? B : 1;
        for (int r = 0; r < dispatches; ++r) {
            const Slot &s = data[slot < 0 ? r%Slots : slot];
            [enc setBuffer:s.x offset:0 atIndex:0];
            [enc setBuffer:s.w offset:0 atIndex:1];
            [enc setBuffer:s.y offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(c.groups,1,1)
                threadsPerThreadgroup:MTLSizeMake(c.threads,1,1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) fail("dispatch failed for " + c.name,cb.error);
        if (slot >= 0) return 0;
        double ms = (cb.GPUEndTime - cb.GPUStartTime)*1e3/dispatches;
        if (!(ms > 0) || !std::isfinite(ms)) fail("invalid GPU timing for " + c.name);
        return ms;
    }
}

static NSArray *parity(const GPU &gpu, const Candidate &c, Dims p, const Data &data) {
    NSMutableArray *checks = [NSMutableArray array];
    size_t count = size_t(p.M)*p.N;
    for (int slot = 0; slot < Slots; ++slot) {
        const auto &s = data[slot];
        string tag = c.name+" K="+std::to_string(p.K)+" N="+std::to_string(p.N)+
                     " M="+std::to_string(p.M)+" slot="+std::to_string(slot);
        // 0xffff is a half NaN. Missed stores also fail the finite check.
        memset(s.y.contents,0xff,s.y.length);
        submit(gpu,c,p,data,slot);
        auto *bytes = static_cast<const uint8_t *>(s.y.contents);
        for (size_t i = count*sizeof(Half); i < s.y.length; ++i)
            if (bytes[i] != 0xff) fail(tag+" guard modified at byte "+std::to_string(i));
        auto *out = static_cast<const Half *>(s.y.contents);
        double peak = 0, maxAbs = 0, ref2 = 0, err2 = 0;
        size_t worst = 0;
        for (size_t i = 0; i < count; ++i) {
            double ref = s.ref[i], v = double(out[i]);
            if (!std::isfinite(v) || !std::isfinite(ref))
                fail(tag+" nonfinite value at "+std::to_string(i));
            double err = std::abs(v-ref);
            if (err > maxAbs) { maxAbs = err; worst = i; }
            peak = std::max(peak,std::abs(ref));
            ref2 += ref*ref;
            err2 += err*err;
        }
        double rel = maxAbs/peak, l2 = std::sqrt(err2/ref2);
        if (!(rel < Limit && l2 < Limit)) {
            fprintf(stderr,"peak_rel=%.9g l2_rel=%.9g worst=%zu got=%.9g expected=%.9g\n",
                    rel,l2,worst,double(out[worst]),s.ref[worst]);
            fail(tag+" parity failure");
        }
        [checks addObject:@{@"slot":@(slot), @"max_abs":@(maxAbs), @"max_ref_abs":@(peak),
                            @"max_rel_err":@(rel), @"l2_rel_err":@(l2),
                            @"nonfinite":@0, @"guard_intact":@YES}];
    }
    return checks;
}

static double median(vector<double> v) {
    std::sort(v.begin(),v.end());
    return (v[(v.size()-1)/2]+v[v.size()/2])*0.5;
}

struct Result {
    Quant q;
    Dims p;
    string winner;
    double control, fastest, typical, speedup, gb, percent, tflops;
};

static Result benchmark(GPU &gpu, Quant q, Dims p, const Data &data, NSMutableArray *results) {
    auto list = candidates(gpu,q,p);
    NSMutableArray *records = [NSMutableArray array];
    for (const auto &c : list) {
        NSArray *checks = parity(gpu,c,p,data);
        [records addObject:[@{@"kernel":@(c.name.c_str()), @"family":@(c.family.c_str()),
                              @"threads":@(c.threads), @"groups":@(c.groups),
                              @"parity":checks} mutableCopy]];
    }
    const auto &ctl = list.front();
    printf("  M=%2u  parity %2zu kernels x %d slots OK",p.M,list.size(),Slots);
    for (size_t i = 1; i < list.size(); ++i) {
        auto &c = list[i];
        submit(gpu,c,p,data);
        vector<double> times;
        for (int j = 0; j < Screen; ++j) times.push_back(submit(gpu,c,p,data));
        c.screenMs = median(times);
        NSMutableDictionary *record = records[i];
        record[@"screen_median_ms"] = @(c.screenMs);
    }
    const Candidate *best = nullptr;
    NSMutableDictionary *byFamily = [NSMutableDictionary dictionary];
    for (const string family : {"decode","mma","mpp"}) {
        const Candidate *pick = nullptr;
        for (const auto &c : list)
            if (c.family == family && (!pick || c.screenMs < pick->screenMs)) pick = &c;
        if (!pick) continue;
        if (!best || pick->screenMs < best->screenMs) best = pick;
        printf("  |  %s %.4f ms",pick->name.c_str(),pick->screenMs);
        byFamily[@(family.c_str())] = @{@"kernel":@(pick->name.c_str()), @"median_ms":@(pick->screenMs)};
    }
    if (!best) fail("no optimized candidate");
    printf("\n");
    vector<double> control, opt;
    NSMutableArray *samples = [NSMutableArray array];
    for (int t = -Warmup; t < Trials; ++t) {
        double a = submit(gpu,ctl,p,data);
        double b = submit(gpu,*best,p,data);
        double c = submit(gpu,ctl,p,data);
        if (t < 0) continue;
        control.push_back((a+c)*0.5);
        opt.push_back(b);
        [samples addObject:@{@"ctl_a_ms":@(a), @"cand_ms":@(b), @"ctl_b_ms":@(c)}];
    }
    const size_t logical = weightBytes(q,p) + sizeof(Half)*size_t(p.M)*(p.K+p.N);
    const double ms = median(opt), baseline = median(control), gb = logical/(ms*1e6);
    Result r{q,p,best->name,baseline,*std::min_element(opt.begin(),opt.end()),ms,
             baseline/ms,gb,100*gb/ReadGBs,2.0*p.M*p.N*p.K/(ms*1e9)};
    [results addObject:@{@"quant":@(label(q)), @"K":@(p.K), @"N":@(p.N), @"M":@(p.M),
        @"weight_bytes_per_slot":@(weightBytes(q,p)), @"logical_bytes":@(logical),
        @"candidates":records, @"best_by_family":byFamily, @"triples":samples,
        @"best_kernel":@(r.winner.c_str()), @"naive_ms":@(r.control), @"opt_min_ms":@(r.fastest),
        @"opt_median_ms":@(ms), @"speedup":@(r.speedup), @"effective_GB_s":@(gb),
        @"percent_of_read_ceiling":@(r.percent), @"TFLOPS":@(r.tflops)}];
    return r;
}

static void summary(const vector<Result> &rows) {
    printf("\n%-7s  %-10s %2s  %9s  %-28s %9s %9s %8s %8s %8s %8s\n",
        "Quant","KxN","M","Naive ms","Best optimized","Min ms","Med ms","Speedup","GB/s","%102.3","TFLOPS");
    for (const auto &r : rows) {
        string shape = std::to_string(r.p.K)+"x"+std::to_string(r.p.N);
        printf("%-7s  %-10s %2u  %9.4f  %-28s %9.4f %9.4f %7.2fx %8.2f %7.1f%% %8.3f\n",
            label(r.q),shape.c_str(),r.p.M,r.control,r.winner.c_str(),r.fastest,r.typical,
            r.speedup,r.gb,r.percent,r.tflops);
    }
}

int main() {
    @autoreleasepool {
        setvbuf(stdout,nullptr,_IOLBF,0);
        GPU gpu;
        std::mt19937 rng(Seed);
        NSMutableArray *results = [NSMutableArray array];
        vector<Result> rows;
        printf("FP64 parity < %.4f | %d slots | %d dispatches/CB | %d warmup + %d measured triples\n",
               Limit,Slots,B,Warmup,Trials);
        for (Quant q : {Quant::Q4,Quant::IQ}) {
            for (Dims p : {Dims{4096,14336,MaxM}, Dims{5120,15360,MaxM}}) {
                @autoreleasepool {
                    Data data;
                    printf("\n%s %ux%u | %.2f MB weights across slots | preparing FP64 reference\n",
                           label(q),p.K,p.N,Slots*weightBytes(q,p)/1e6);
                    for (auto &s : data) {
                        populate(s,gpu.dev,q,p,rng);
                        reference(s,q,p);
                    }
                    for (unsigned m : {1,4,8,16}) {
                        p.M = m;
                        rows.push_back(benchmark(gpu,q,p,data,results));
                    }
                }
            }
        }
        summary(rows);
        NSDictionary *report = @{@"device":gpu.dev.name,
            @"os":NSProcessInfo.processInfo.operatingSystemVersionString, @"metal_language":@"4.0",
            @"seed":@(Seed), @"weight_slots":@(Slots), @"dispatches_per_cb":@(B),
            @"warmup_triples":@(Warmup), @"measured_triples":@(Trials),
            @"screen_warmup":@1, @"screen_samples":@(Screen), @"error_limit":@(Limit),
            @"read_ceiling_GB_s":@(ReadGBs), @"guard_bytes_min":@(Guard),
            @"naive_statistic":@"median of per-triple control means", @"results":results};
        NSError *err = nil;
        NSData *json = [NSJSONSerialization dataWithJSONObject:report
                       options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&err];
        NSString *path = @"gguf_quants_m4_results.json";
        if (!json || ![json writeToFile:path options:NSDataWritingAtomic error:&err])
            fail("cannot save results",err);
        printf("\nWrote %s\n",path.UTF8String);
        return 0;
    }
}
