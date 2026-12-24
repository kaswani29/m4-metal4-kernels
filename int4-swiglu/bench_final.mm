#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "pack_iter2.h"
#include "pack_iter3.h"
#include <array>
#include <chrono>
#include <map>
#include <string>

namespace {
constexpr int B = 8, screenWarmups = 1, screenRounds = 3, warmups = 5, rounds = 20;
constexpr double readGBs = 102.28, tolerance = 5e-3;
using Clock = std::chrono::steady_clock;
using Buffer = id<MTLBuffer>;
using PSO = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;
struct Shape { int K, N; };
constexpr Shape shapes[] = {{5120,15360}, {15360,5120}};
struct Params { uint32_t M, N, K; };
enum Layout { Raw, Packed2, L32, L16, L8, BK32, BK64, Count };
enum Family { Iter1, Iter2, Iter3, MPP3, Iter4, MPP4, Separate };
constexpr const char* labels[] = {"iter1","iter2","iter3","iter3_m4","iter4","iter4_m4","separate"};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
NSString* str(const std::string& s) { return [NSString stringWithUTF8String:s.c_str()]; }
std::string diagnostic(NSError* e) { return e ? e.description.UTF8String : "no diagnostic"; }

NSString* source(NSString* file) {
    NSString* dir = NSBundle.mainBundle.executablePath.stringByDeletingLastPathComponent;
    NSError* error = nil;
    NSString* s = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:file]
                                            encoding:NSUTF8StringEncoding error:&error];
    if (!s) throw std::runtime_error(diagnostic(error));
    return s;
}

struct GPU {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    std::map<std::string,id<MTLLibrary>> libraries;
    std::map<std::string,PSO> pipelines;
    PSO activation;

    GPU() {
        require(device != nil, "No Metal device visible to this process");
        require(queue != nil, "Cannot create Metal command queue");
        printf("%s | B=%d | %.2f GB/s measured read ceiling\n",device.name.UTF8String,B,readGBs);
        for (auto file : {"kernels_iter1.metal","kernels_iter2.metal","kernels_iter3.metal",
                          "kernels_iter4.metal"}) compile(str(file), MTLLanguageVersion3_2);
        if (@available(macOS 26.0, *)) {
            compile(@"kernels_iter3_m4.metal", MTLLanguageVersion4_0);
            compile(@"kernels_iter4_m4.metal", MTLLanguageVersion4_0);
        } else throw std::runtime_error("Full suite requires macOS 26 and Metal 4");
        activation = pipeline("elementwise_swiglu");
        require(activation.maxTotalThreadsPerThreadgroup >= 128,"SwiGLU needs 128 threads");
    }

    void compile(NSString* file, MTLLanguageVersion version) {
        NSString* src = source(file);
        NSString* include = @"#include \"iter3_tiles.metalh\"";
        if ([src containsString:include]) {
            auto replacement = [NSString stringWithFormat:
                @"#line 1 \"iter3_tiles.metalh\"\n%@\n#line %d \"%@\"",
                source(@"iter3_tiles.metalh"),version == MTLLanguageVersion3_2 ? 5 : 7,file];
            src = [src stringByReplacingOccurrencesOfString:include withString:replacement];
        }
        auto opts = [MTLCompileOptions new];
        opts.languageVersion = version;
        NSError* error = nil;
        auto lib = [device newLibraryWithSource:src options:opts error:&error];
        if (!lib) throw std::runtime_error(std::string(file.UTF8String) + ": " + diagnostic(error));
        if (error) fprintf(stderr,"%s: %s\n",file.UTF8String,diagnostic(error).c_str());
        for (NSString* name in lib.functionNames) libraries.emplace(name.UTF8String,lib);
        printf("Compiled %s (%lu functions)\n",file.UTF8String,(unsigned long)lib.functionNames.count);
    }

    PSO pipeline(const std::string& name) {
        auto it = pipelines.find(name);
        if (it != pipelines.end()) return it->second;
        require(libraries.count(name),"Missing kernel " + name);
        auto fn = [libraries.at(name) newFunctionWithName:str(name)];
        require(fn != nil,"Cannot load " + name);
        NSError* error = nil;
        auto pso = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pso) throw std::runtime_error(name + ": " + diagnostic(error));
        require(pso.threadExecutionWidth == 32,name + ": expected SIMD width 32");
        require(pso.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
                name + ": threadgroup memory limit");
        pipelines.emplace(name,pso);
        return pso;
    }

    template<class T> Buffer upload(const std::vector<T>& v) const {
        auto b = [device newBufferWithBytes:v.data() length:v.size()*sizeof(T)
                                    options:MTLResourceStorageModeShared];
        require(b != nil,"Weight or activation upload failed");
        return b;
    }
};

struct Weights {
    struct Pair { Buffer codes, affine, bias; };
    Pair layout[Count] = {};
    void load(const GPU& gpu, const QuantMatrixHost& w, bool projection) {
        auto put = [&](Layout type, const auto& packed) {
            layout[type] = {gpu.upload(packed.codes),gpu.upload(packed.affine),nil};
            require(layout[type].codes.length + layout[type].affine.length == w.weight_bytes(),
                    "Packed weight size mismatch");
        };
        if (projection) {
            layout[Raw] = {gpu.upload(w.wq),gpu.upload(w.s),gpu.upload(w.z)};
            put(Packed2,pack_iter2(w));
        }
        put(L32,pack_iter3(w,32));
        put(L16,pack_iter3(w,16));
        put(L8,pack_iter3(w,8));
        put(BK32,pack_iter3_mma(w,32));
        put(BK64,pack_iter3_mma(w,64));
    }
};

struct Slot {
    Weights gate, up;
    std::vector<double> projection, swiglu;
};
struct Data {
    Slot slots[2];
    Buffer x, out, gate, up;
    Data(const GPU& gpu, Shape sh) {
        auto input = make_random_x_f16(16,sh.K,sh.K == 5120 ? 200 : 201);
        x = gpu.upload(input);
        auto output = [&] {
            // Guard even the largest shape, and poison unused rows before each parity run.
            auto b = [gpu.device newBufferWithLength:(16*sh.N+128)*sizeof(uint16_t)
                                              options:MTLResourceStorageModeShared];
            require(b != nil,"Output allocation failed");
            return b;
        };
        out = output();
        gate = output();
        up = output();
        for (int r : {0,1}) @autoreleasepool {
            auto& slot = slots[r];
            int seed = 100 + 10*r + (sh.K == 5120 ? 0 : 2);
            auto w = QuantMatrixHost::make_random(sh.N,sh.K,seed);
            slot.gate.load(gpu,w,true);
            slot.projection = ref_gemm_fp64(input,w,16);
            if (sh.K == 5120) {
                auto u = QuantMatrixHost::make_random(sh.N,sh.K,seed+1);
                slot.up.load(gpu,u,false);
                slot.swiglu = ref_swiglu_fp64(input,w,u,16);
            }
        }
    }
};

struct Launch {
    Family family;
    Layout layout;
    std::string name;
    Params p;
    MTLSize groups, tg;
    PSO pso = nil;
    bool fused() const { return family == Iter4 || family == MPP4; }
    bool dual() const { return fused() || family == Separate; }
    std::string label() const {
        std::string s = name + " SG=" + std::to_string(tg.width/32);
        return family == Separate ? "2 x " + s + " + elementwise_swiglu" : s;
    }

    void project(Encoder enc, const Data& d, const Weights::Pair& w, Buffer dst) const {
        [enc setComputePipelineState:pso];
        [enc setBuffer:d.x offset:0 atIndex:0];
        [enc setBuffer:w.codes offset:0 atIndex:1];
        [enc setBuffer:w.affine offset:0 atIndex:2];
        if (layout == Raw) [enc setBuffer:w.bias offset:0 atIndex:3];
        [enc setBuffer:dst offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
    }

    void encode(Encoder enc, const GPU& gpu, const Data& d, int slot) const {
        const auto& g = d.slots[slot].gate.layout[layout];
        const auto& u = d.slots[slot].up.layout[layout];
        if (family == Separate) {
            project(enc,d,g,d.gate);
            project(enc,d,u,d.up);
            uint32_t count = p.M*p.N;
            [enc setComputePipelineState:gpu.activation];
            [enc setBuffer:d.gate offset:0 atIndex:0];
            [enc setBuffer:d.up offset:0 atIndex:1];
            [enc setBuffer:d.out offset:0 atIndex:2];
            [enc setBytes:&count length:sizeof(count) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(count/128,1,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if (fused()) {
            [enc setComputePipelineState:pso];
            [enc setBuffer:d.x offset:0 atIndex:0];
            [enc setBuffer:g.codes offset:0 atIndex:1];
            [enc setBuffer:g.affine offset:0 atIndex:2];
            [enc setBuffer:u.codes offset:0 atIndex:3];
            [enc setBuffer:u.affine offset:0 atIndex:4];
            [enc setBuffer:d.out offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        } else project(enc,d,g,d.out);
    }

    // Only parity uses a single dispatch sequence. Every timed command buffer
    // alternates 0,1,...,0,1, including across adjacent sample boundaries.
    double run(const GPU& gpu, const Data& d, int paritySlot = -1) const {
        @autoreleasepool {
            auto cb = [gpu.queue commandBuffer];
            auto enc = [cb computeCommandEncoder]; // serial, tracked buffer hazards
            require(enc != nil,"Cannot encode command buffer");
            if (paritySlot >= 0) encode(enc,gpu,d,paritySlot);
            else for (int r = 0; r < B; ++r) encode(enc,gpu,d,r & 1);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted)
                throw std::runtime_error(label() + ": " + diagnostic(cb.error));
            if (paritySlot >= 0) return 0;
            double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / B;
            require(std::isfinite(ms) && ms > 0,"Invalid GPU timestamps for " + label());
            return ms;
        }
    }
};

// Keep the full specialization space in the shaders. Screen a small subset
// across register pressure, lane count and occupancy, including both M=16 winners.
std::vector<Launch> candidates(Shape sh, int M, Family family) {
    std::vector<Launch> list;
    auto add = [&](Layout layout, std::string name, int sg, int width, int rows) {
        require(sh.N%width == 0 && M%rows == 0,"Partial tile for " + name);
        list.push_back({family,layout,name,{uint32_t(M),uint32_t(sh.N),uint32_t(sh.K)},
                        MTLSizeMake(sh.N/width,M/rows,1),MTLSizeMake(32*sg,1,1)});
    };
    char name[96];
    if (family == Iter1) {
        for (int sg : {2,4}) add(Raw,"iter1_int4_gemm_rowmajor",sg,32*sg,1);
    } else if (family == Iter2) {
        auto project = [&](int rows, int strips, int sg) {
            snprintf(name,sizeof(name),"iter2_r%d_s%d",rows,strips);
            add(Packed2,name,sg,sg*strips,rows);
        };
        project(M,1,4);
        project(M,2,2);
        project(M,2,4);
        if (M <= 4) project(M,4,4);
        if (M >= 8) {
            project(M/2,2,4);
            project(M/2,4,2);
        }
    } else if (family == MPP3 || family == MPP4) {
        require(M >= 8,"Invalid MPP batch");
        for (int n : {16,32}) for (int k : {32,64}) for (int sg : {1,4}) {
            if (sg == 4 && (family == MPP4 || n == 16)) continue;
            snprintf(name,sizeof(name),"%s_m%d_n%d_k%d_g%d",
                     family == MPP3 ? "iter3_m4" : "iter4_fused_m4",M,n,k,sg);
            add(k == 32 ? BK32 : BK64,name,sg,n,M);
        }
    } else if (M == 1) {
        struct Decode { int s, lanes, fold, unroll, sg; };
        const int small = family == Iter4 ? 1 : 2, large = 4*small;
        const Decode grid[] = {
            {small,32,0,1,4}, {small,32,1,2,8}, {2,32,1,1,4}, {4,32,0,1,2},
            {large,32,1,1,2}, {small,16,1,1,4}, {2,16,0,2,4}, {4,16,1,2,2},
            {small,8,0,1,8}, {2,8,1,2,4}, {4,8,0,1,2}
        };
        for (auto d : grid) {
            snprintf(name,sizeof(name),"%s_s%d_l%d_f%d_u%d",
                     family == Iter3 ? "iter3_decode" : "iter4_fused_decode",
                     d.s,d.lanes,d.fold,d.unroll);
            add(d.lanes == 32 ? L32 : d.lanes == 16 ? L16 : L8,name,d.sg,
                d.sg*d.s*(32/d.lanes),1);
        }
    } else {
        for (int n : {16,32}) for (int k : {32,64}) {
            auto mma = [&](int sg, int t) {
                if (family == Iter3)
                    snprintf(name,sizeof(name),"iter3_mma_m%d_n%d_k%d_g%d_t%d",M,n,k,sg,t);
                else
                    snprintf(name,sizeof(name),"iter4_fused_mma_m%d_n%d_k%d_g%d",M,n,k,sg);
                add(k == 32 ? BK32 : BK64,name,sg,n*sg,M);
            };
            mma(1,0);
            mma(n == 16 ? 4 : 2,0);
            if (family == Iter3 && k == 32) mma(1,1);
        }
    }
    return list;
}

struct Results {
    NSMutableArray* parity = [NSMutableArray array];
    NSMutableArray* screening = [NSMutableArray array];
    NSMutableArray* comparisons = [NSMutableArray array];
    double screenSeconds = 0;
    bool passed = true;

    void save(const GPU& gpu, bool complete) const {
        NSDictionary* report = @{
            @"device":gpu.device.name, @"batch_size":@(B), @"weight_slots":@2,
            @"read_ceiling_gb_s":@(readGBs), @"tolerance":@(tolerance),
            @"screen_warmups":@(screenWarmups), @"screen_trials":@(screenRounds),
            @"screen_seconds":@(screenSeconds), @"warmup_triples":@(warmups),
            @"measured_triples":@(rounds), @"complete":@(complete), @"parity_pass":@(passed),
            @"metric_basis":@"Logical bytes per operation, including separate intermediate traffic. FLOPs count GEMMs only.",
            @"parity":parity, @"screening":screening, @"comparisons":comparisons
        };
        NSError* err = nil;
        auto data = [NSJSONSerialization dataWithJSONObject:report
            options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&err];
        if (!data || ![data writeToFile:@"final_raw_results.json" options:NSDataWritingAtomic error:&err])
            throw std::runtime_error("Writing final_raw_results.json: " + diagnostic(err));
    }
};

void parityCheck(const GPU& gpu, const Data& d, const Launch& l, Results& results) {
    for (int slot : {0,1}) {
        auto& ref = l.dual() ? d.slots[slot].swiglu : d.slots[slot].projection;
        size_t count = size_t(l.p.M)*l.p.N;
        require(ref.size() >= count,"Incomplete fp64 reference");
        memset(d.out.contents,0xff,d.out.length);
        if (l.family == Separate) {
            memset(d.gate.contents,0xff,d.gate.length);
            memset(d.up.contents,0xff,d.up.length);
        }
        l.run(gpu,d,slot);
        auto y = static_cast<const uint16_t*>(d.out.contents);
        // Smaller batches are the exact leading rows of the M=16 reference.
        auto p = check_parity_f16(y,{ref.begin(),ref.begin()+count},tolerance);
        auto intact = [&](Buffer b) {
            auto start = static_cast<const uint16_t*>(b.contents);
            return std::all_of(start+count,start+b.length/2,[](uint16_t h){return h == 0xffff;});
        };
        bool guard = intact(d.out) && (l.family != Separate || (intact(d.gate) && intact(d.up)));
        p.pass &= guard;
        results.passed &= p.pass;
        [results.parity addObject:@{
            @"K":@(l.p.K), @"N":@(l.p.N), @"M":@(l.p.M), @"slot":@(slot),
            @"family":str(labels[l.family]), @"kernel_name":str(l.label()),
            @"max_abs":@(p.max_abs_err), @"max_ref":@(p.max_ref_abs),
            @"max_rel_to_peak":@(p.max_rel_to_peak), @"l2_rel":@(p.l2_rel_err),
            @"has_nan_inf":@(p.has_nan_inf), @"guard_intact":@(guard), @"pass":@(p.pass)
        }];
        if (!p.pass) {
            results.save(gpu,false);
            fprintf(stderr,"%ux%u M=%u slot=%d peak_rel=%g L2=%g nonfinite=%d guard=%d\n",
                    l.p.K,l.p.N,l.p.M,slot,p.max_rel_to_peak,p.l2_rel_err,p.has_nan_inf,guard);
            throw std::runtime_error("Parity failed for " + l.label());
        }
    }
}

NSDictionary* timing(const Launch& l, const std::vector<double>& samples) {
    auto st = compute_timing_stats(samples);
    double m = l.p.M, k = l.p.K, n = l.p.N;
    double weight = n*k*(0.5+4./64.);
    double bytes = weight + 2*m*(k+n);
    if (l.fused()) bytes += weight;
    // Two independent GEMMs, then read both half intermediates and write Out.
    if (l.family == Separate) bytes = 2*bytes + 6*m*n;
    double flops = (l.dual() ? 4. : 2.)*m*k*n;
    double best = bytes/(st.min_ms*1e6), med = bytes/(st.med_ms*1e6);
    auto raw = [NSMutableArray array];
    for (double ms : samples) [raw addObject:@(ms)];
    return @{
        @"kernel_name":str(l.label()), @"family":str(labels[l.family]),
        @"samples_ms":raw, @"min_ms":@(st.min_ms), @"med_ms":@(st.med_ms),
        @"gb_s_min":@(best), @"gb_s_med":@(med), @"logical_bytes":@(bytes),
        @"pct_real_bw_min":@(100*best/readGBs), @"pct_real_bw_med":@(100*med/readGBs),
        @"tflops_min":@(flops/(st.min_ms*1e9)), @"tflops_med":@(flops/(st.med_ms*1e9))
    };
}

struct Winner { Launch launch; double median; };
Winner screen(GPU& gpu, const Data& d, Shape sh, int M, Family family, Results& results) {
    auto list = candidates(sh,M,family);
    for (auto& l : list) {
        l.pso = gpu.pipeline(l.name);
        require(l.tg.width <= l.pso.maxTotalThreadsPerThreadgroup,"Thread limit for " + l.label());
        parityCheck(gpu,d,l,results);
    }
    std::vector<std::vector<double>> times(list.size());
    auto start = Clock::now();
    for (int r = 0; r < screenWarmups + screenRounds; ++r) {
        size_t first = r*list.size()/(screenWarmups + screenRounds);
        for (size_t j = 0; j < list.size(); ++j) {
            size_t i = (first+j)%list.size();
            double ms = list[i].run(gpu,d);
            if (r >= screenWarmups) times[i].push_back(ms);
        }
    }
    results.screenSeconds += std::chrono::duration<double>(Clock::now()-start).count();
    size_t best = 0;
    auto records = [NSMutableArray array];
    for (size_t i = 0; i < list.size(); ++i) {
        [records addObject:timing(list[i],times[i])];
        if (compute_timing_stats(times[i]).med_ms < compute_timing_stats(times[best]).med_ms) best = i;
    }
    double ms = compute_timing_stats(times[best]).med_ms;
    [results.screening addObject:@{
        @"K":@(sh.K), @"N":@(sh.N), @"M":@(M), @"family":str(labels[family]),
        @"selected":str(list[best].label()), @"candidates":records
    }];
    printf("%5dx%-5d M=%2d %-9s %2zu candidates PASS | %.4f ms %s\n",
           sh.K,sh.N,M,labels[family],list.size(),ms,list[best].label().c_str());
    return {list[best],ms};
}

struct Match { std::string transition; Launch ctl, cand; };

void compare(const GPU& gpu, const Data& d, const Match& match, Results& results) {
    const auto& a = match.ctl;
    const auto& c = match.cand;
    std::array<std::vector<double>,3> samples;
    for (int r = 0; r < warmups + rounds; ++r) {
        double first = a.run(gpu,d);
        double candidate = c.run(gpu,d);
        double last = a.run(gpu,d);
        if (r >= warmups) {
            samples[0].push_back(first);
            samples[1].push_back(candidate);
            samples[2].push_back(last);
        }
    }
    auto first = compute_timing_stats(samples[0]);
    auto cand = compute_timing_stats(samples[1]);
    auto last = compute_timing_stats(samples[2]);
    double minCtl = std::min(first.min_ms,last.min_ms);
    double medCtl = std::min(first.med_ms,last.med_ms);
    bool winMin = cand.min_ms < minCtl, winMed = cand.med_ms < medCtl;
    [results.comparisons addObject:@{
        @"transition":str(match.transition), @"K":@(c.p.K), @"N":@(c.p.N), @"M":@(c.p.M),
        @"ctl-a":timing(a,samples[0]), @"cand":timing(c,samples[1]), @"ctl-b":timing(a,samples[2]),
        @"beats_both_min":@(winMin), @"beats_both_med":@(winMed),
        @"speedup_min":@(minCtl/cand.min_ms), @"speedup_med":@(medCtl/cand.med_ms)
    }];
    printf("\n%ux%u M=%u %s\n  %s -> %s\n",c.p.K,c.p.N,c.p.M,match.transition.c_str(),
           a.label().c_str(),c.label().c_str());
    printf("             ctl-a     cand    ctl-b   beats both\n"
           "  min ms  %8.4f %8.4f %8.4f   %s (%.3fx)\n"
           "  med ms  %8.4f %8.4f %8.4f   %s (%.3fx)\n",
           first.min_ms,cand.min_ms,last.min_ms,winMin?"YES":"NO",minCtl/cand.min_ms,
           first.med_ms,cand.med_ms,last.med_ms,winMed?"YES":"NO",medCtl/cand.med_ms);
}

std::vector<Match> select(GPU& gpu, Shape sh, const Data& d, Results& results) {
    std::vector<Match> matches;
    for (int M : {1,4,8,16}) {
        auto tune = [&](Family f) { return screen(gpu,d,sh,M,f,results); };
        auto i1 = tune(Iter1), i2 = tune(Iter2), i3 = tune(Iter3);
        auto best3 = i3;
        if (M >= 8) {
            auto m4 = tune(MPP3);
            matches.push_back({"iter3_simd_vs_m4",i3.launch,m4.launch});
            if (m4.median < i3.median) best3 = m4;
        }
        if (M != 4) {
            matches.push_back({"iter1_to_iter2",i1.launch,i2.launch});
            matches.push_back({"iter2_to_best_iter3",i2.launch,best3.launch});
        }
        if (sh.K != 5120) continue;
        auto separate = best3.launch;
        separate.family = Separate;
        parityCheck(gpu,d,separate,results);
        auto i4 = tune(Iter4), best4 = i4;
        if (M >= 8) {
            auto m4 = tune(MPP4);
            matches.push_back({"iter4_simd_vs_m4",i4.launch,m4.launch});
            if (m4.median < i4.median) best4 = m4;
        }
        if (M != 4) matches.push_back({"separate_to_best_iter4",separate,best4.launch});
    }
    return matches;
}

// List the exact launch grid without needing a device or recording any timings.
void plan() {
    int count = 0;
    for (Shape sh : shapes) for (int M : {1,4,8,16}) {
        for (Family f : {Iter1,Iter2,Iter3,MPP3,Iter4,MPP4}) {
            if ((f == MPP3 || f == MPP4) && M < 8) continue;
            if ((f == Iter4 || f == MPP4) && sh.K != 5120) continue;
            for (const auto& l : candidates(sh,M,f)) {
                printf("%d %d %d %s %lu %lu %lu\n",sh.K,sh.N,M,l.name.c_str(),
                       (unsigned long)l.tg.width,(unsigned long)l.groups.width,
                       (unsigned long)l.groups.height);
                ++count;
            }
        }
    }
    fprintf(stderr,"%d screened launches, %d full-shape parity checks including separate\n",
            count,2*(count+4));
}

int benchmark() {
    GPU gpu;
    Results results;
    for (Shape sh : shapes) @autoreleasepool {
        printf("\nPreparing two slots and fp64 references for %dx%d\n",sh.K,sh.N);
        Data data(gpu,sh);
        auto matches = select(gpu,sh,data,results);
        printf("Comparing %zu pairs, %d warmup + %d measured triples\n",matches.size(),warmups,rounds);
        for (const auto& m : matches) compare(gpu,data,m,results);
    }
    require(results.comparisons.count == 21 && results.screening.count == 34,
            "Incomplete benchmark coverage");
    results.save(gpu,true);
    printf("\n%lu parity checks PASS | %.3f s screening | %lu comparisons | final_raw_results.json\n",
           (unsigned long)results.parity.count,results.screenSeconds,(unsigned long)results.comparisons.count);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            setvbuf(stdout,nullptr,_IOLBF,0);
            if (argc == 2 && !strcmp(argv[1],"--plan")) { plan(); return 0; }
            if (argc == 2 && !strcmp(argv[1],"--check-shaders")) {
                GPU gpu;
                // Force backend code generation even for unscreened specializations.
                for (const auto& entry : gpu.libraries) gpu.pipeline(entry.first);
                printf("Built %zu compute pipelines\n",gpu.pipelines.size());
                return 0;
            }
            require(argc == 1,"Usage: bench_final [--plan | --check-shaders]");
            return benchmark();
        } catch (const std::exception& e) {
            fprintf(stderr,"Benchmark error: %s\n",e.what());
            return 1;
        }
    }
}
