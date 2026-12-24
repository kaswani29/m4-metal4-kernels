// clang++ -O3 -std=c++17 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation bench_fa_m4.mm -o bench_fa_m4
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using half = _Float16;
struct block_q8_0 { half d; char qs[32]; };
static_assert(sizeof(block_q8_0)==34 && offsetof(block_q8_0,qs)==2 && char(-1)<0);
struct Params {
    int H_q, H_kv, gqa_ratio, M, L_kv, D, q_offset, num_splits, kv_split_len;
    float scale;
    int causal;
    int rows() const { return H_q*M; }
    size_t outputs() const { return size_t(rows())*D; }
    size_t elements() const { return size_t(H_kv)*L_kv*D; }
    size_t kvBytes(bool q8) const {
        return elements()/32 * (q8 ? sizeof(block_q8_0) : 32*sizeof(half));
    }
};
static_assert(sizeof(Params)==44 && offsetof(Params,scale)==36);

static int ceilDiv(int x,int y) { return (x+y-1)/y; }
static Params shape(int d,int len,int m,int group,bool causal,int heads,int offset) {
    const int kv = heads/group;
    // Aim for 64 KV head/split pairs. Keep full 128-token splits when possible.
    int splits = m<=16 ? std::min({32,std::max(1,len/128),ceilDiv(64,kv)}) : 1;
    int size = ceilDiv(len,splits);
    while (splits>1 && len-(splits-1)*size<128) size=ceilDiv(len,--splits);
    return {heads,kv,group,m,len,d,offset,splits,size,1.0f/std::sqrt(float(d)),int(causal)};
}
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void check(bool ok,const char *what,NSError *error=nil) {
    if (!ok) throw std::runtime_error(std::string(what)+(error ? "\n"+std::string(error.localizedDescription.UTF8String) : ""));
}

struct Random {
    uint32_t state;
    float uniform() {
        state ^= state<<13; state ^= state>>17; state ^= state<<5;
        return float(state>>8)*0x1p-24f;
    }
    half sample() {
        float x = (uniform()+uniform()+uniform()+uniform()-2.0f)*2.1f;
        return half(std::clamp(x,-1.0f,1.0f));
    }
};
static block_q8_0 quantize(const half *x) {
    float peak=0;
    for (int i=0;i<32;i++) peak=std::max(peak,std::abs(float(x[i])));
    float step=peak/127.0f, inv=step>0 ? 1.0f/step : 0.0f;
    block_q8_0 b{half(step),{}};
    for (int i=0;i<32;i++) b.qs[i]=char(std::round(float(x[i])*inv));
    return b;
}

// Resolve the system BLAS at runtime to keep the two-framework build command.
// dgemm accumulates in binary64. No GPU output or quantized score is reused.
static auto loadGemm() {
    void *lib=dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",RTLD_LOCAL|RTLD_LAZY);
    check(lib!=nullptr,"Cannot load Accelerate");
    auto fn=reinterpret_cast<decltype(&cblas_dgemm)>(dlsym(lib,"cblas_dgemm"));
    check(fn!=nullptr,"Cannot load cblas_dgemm");
    return fn;
}
using Doubles=std::vector<double>;
static Doubles reference(const Params &p,const half *query,const Doubles &k,const Doubles &v) {
    static const auto gemm=loadGemm();
    const int d=p.D, len=p.L_kv, perHead=p.M*p.gqa_ratio;
    Doubles result(p.outputs());
    double *dst=result.data();
    const double *kp=k.data(), *vp=v.data();
    const int group=p.gqa_ratio, offset=p.q_offset, causal=p.causal;
    const double scale=1.0/std::sqrt(double(d));
    // Small independent batches keep the FP64 score workspace cache-local.
    constexpr int chunk=32;
    int chunks=ceilDiv(perHead,chunk);
    dispatch_apply(p.H_kv*chunks,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t job) {
        int h=int(job)/chunks, start=int(job)%chunks*chunk;
        int r=std::min(chunk,perHead-start), row=h*perHead+start;
        Doubles q(query+row*d,query+(row+r)*d), scores(r*len);
        gemm(CblasRowMajor,CblasNoTrans,CblasTrans,r,len,d,scale,q.data(),d,
             kp+h*len*d,d,0.0,scores.data(),len);
        for (int i=0;i<r;i++) {
            double *s=scores.data()+i*len;
            int end=causal ? std::clamp(offset+(start+i)/group+1,0,len) : len;
            if (end) {
                double peak=*std::max_element(s,s+end), sum=0;
                for (int j=0;j<end;j++) sum+=(s[j]=std::exp(s[j]-peak));
                double inv=1/sum;
                for (int j=0;j<end;j++) s[j]*=inv;
            }
            std::fill(s+end,s+len,0.0);
        }
        gemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,r,d,len,1.0,scores.data(),len,
             vp+h*len*d,d,0.0,dst+row*d,d);
    });
    return result;
}

struct Inputs {
    std::vector<half> q,k,v;
    std::vector<block_q8_0> k8,v8;
    Doubles kd,vd,k8d,v8d;
    Inputs(size_t nq,size_t nk,uint32_t seed): q(nq),k(nk),v(nk),k8(nk/32),v8(nk/32),
                                               kd(nk),vd(nk),k8d(nk),v8d(nk) {
        Random gen{seed};
        for (auto &x:q) x=gen.sample();
        auto fill=[&](auto &x,auto &blocks,Doubles &fp,Doubles &deq) {
            for (auto &a:x) a=gen.sample();
            for (size_t b=0;b<blocks.size();b++) {
                auto &z=blocks[b];
                z=quantize(x.data()+32*b);
                for (int j=0;j<32;j++) {
                    fp[32*b+j]=double(x[32*b+j]);
                    deq[32*b+j]=double(z.d)*int(z.qs[j]); // no intermediate FP16 rounding
                }
            }
        };
        fill(k,k8,kd,k8d);
        fill(v,v8,vd,v8d);
    }
};

using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;
struct Metal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Pipeline naive[2],decode[2],split[2],prefill[2],reduce;
    Metal() {
        device=MTLCreateSystemDefaultDevice();
        check(device!=nil,"No Metal device available. GPU parity and timing require a Metal 4 device.");
        queue=[device newCommandQueue];
        check(queue!=nil,"Cannot create Metal command queue");
        NSError *err=nil;
        NSString *file=@"flash_attn_m4.metal";
        if (![NSFileManager.defaultManager fileExistsAtPath:file])
            file=[NSBundle.mainBundle.executablePath.stringByDeletingLastPathComponent stringByAppendingPathComponent:file];
        NSString *source=[NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:&err];
        check(source!=nil,"Cannot read flash_attn_m4.metal",err);
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.languageVersion=MTLLanguageVersion4_0;
        options.mathMode=MTLMathModeFast;
        options.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsFast;
        id<MTLLibrary> lib=[device newLibraryWithSource:source options:options error:&err];
        check(lib!=nil,"Metal 4 compilation failed",err);
        auto pipeline=[&](NSString *name) {
            id<MTLFunction> f=[lib newFunctionWithName:name];
            check(f!=nil,name.UTF8String);
            NSError *error=nil;
            Pipeline ps=[device newComputePipelineStateWithFunction:f error:&error];
            check(ps!=nil,name.UTF8String,error);
            check(ps.threadExecutionWidth==32,"A 32-lane SIMD group is required");
            return ps;
        };
        naive[0]=pipeline(@"fa_naive_fp16"); naive[1]=pipeline(@"fa_naive_q8_0");
        decode[0]=pipeline(@"fa_decode_m1_fp16"); decode[1]=pipeline(@"fa_decode_m1_q8_0");
        split[0]=pipeline(@"fa_decode_splitkv_fp16"); split[1]=pipeline(@"fa_decode_splitkv_q8_0");
        prefill[0]=pipeline(@"fa_prefill_m4_fp16"); prefill[1]=pipeline(@"fa_prefill_m4_q8_0");
        reduce=pipeline(@"fa_splitkv_reduce");
        printf("GPU: %s, Metal 4.0\n",device.name.UTF8String);
    }
    Buffer buffer(size_t n,const void *data=nullptr) const {
        Buffer b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b!=nil,"MTLBuffer allocation failed");
        if (data) std::memcpy(b.contents,data,n);
        return b;
    }
    // Separate command buffers give independent GPU timestamps. Both stages
    // of split-KV are inside the optimized measurement, including the barrier.
    double run(const Params &p,bool q8,bool opt,Buffer q,Buffer k,Buffer v,
               Buffer out,Buffer partial,size_t offset=0) const {
        @autoreleasepool {
            bool small=opt && p.M<=16;
            Pipeline ps=!opt ? naive[q8] : p.M==1 ? decode[q8] : small ? split[q8] : prefill[q8];
            id<MTLCommandBuffer> cb=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:ps];
            [enc setBuffer:q offset:0 atIndex:0];
            [enc setBuffer:k offset:offset atIndex:1];
            [enc setBuffer:v offset:offset atIndex:2];
            [enc setBuffer:small ? partial : out offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            auto dispatch=[&](int x,int y,int z,int nt) {
                [enc dispatchThreadgroups:MTLSizeMake(x,y,z) threadsPerThreadgroup:MTLSizeMake(nt,1,1)];
            };
            if (!opt) dispatch(p.rows(),1,1,32);
            else if (p.M==1) {
                const int g=p.D==128 && p.gqa_ratio>4 ? 8 : 4;
                size_t scratch=4*g*(p.D+2)*sizeof(float);
                check(ps.maxTotalThreadsPerThreadgroup>=128 &&
                      scratch+ps.staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength,
                      "Insufficient resources for M=1 decode");
                [enc setThreadgroupMemoryLength:scratch atIndex:0];
                dispatch(ceilDiv(p.gqa_ratio,g),p.H_kv,p.num_splits,128);
            } else {
                // Match TILED_KERNEL. Only Q8_0 needs the shared K/V tile.
                int bm = p.D==128 ? ((small && q8) ? 8 : 16) : 8;
                int bk = p.D==128 ? (q8 ? 32 : 64) : ((small && q8) ? 16 : 32);
                int n=p.M*p.gqa_ratio;
                int cap=std::min(bm==16 ? 4 : 8,int(ps.maxTotalThreadsPerThreadgroup)/32);
                int sg=small ? std::min(cap,ceilDiv(n,bm)) : 4;
                check(sg>0 && sg<=cap,"Insufficient SIMD groups per threadgroup");
                size_t tiles=((q8 ? p.D+8 : 0)+sg*bm)*bk*sizeof(half);
                size_t rows=2*sg*bm*sizeof(float);
                check(tiles+rows+ps.staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength,
                      "Threadgroup scratch exceeds device limit");
                [enc setThreadgroupMemoryLength:tiles atIndex:0];
                [enc setThreadgroupMemoryLength:rows atIndex:1];
                dispatch(ceilDiv(n,sg*bm),p.H_kv,p.num_splits,sg*32);
            }
            if (small) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:reduce];
                [enc setBuffer:partial offset:0 atIndex:0];
                [enc setBuffer:out offset:0 atIndex:3];
                dispatch(p.rows(),1,1,32);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            check(cb.status==MTLCommandBufferStatusCompleted,"GPU dispatch failed",cb.error);
            return (cb.GPUEndTime-cb.GPUStartTime)*1e3;
        }
    }
};

static size_t partialBytes(const Params &p) {
    return size_t(p.rows())*(p.D+2)*p.num_splits*sizeof(float);
}

// A reducer skips zero-mass splits, so final-output parity alone cannot catch
// unwritten or nonzero numerators in masked rows.
static bool validPartials(const Params &p,const float *data) {
    const int n=p.rows();
    for (int s=0;s<p.num_splits;s++,data+=n*(p.D+2)) {
        for (int row=0;row<n;row++) {
            int pos=row/p.gqa_ratio%p.M;
            float peak=data[n*p.D+row], den=data[n*(p.D+1)+row];
            if (p.causal && s*p.kv_split_len>p.q_offset+pos) {
                if (peak!=-INFINITY || den!=0.0f) return false;
                for (int j=0;j<p.D;j++) if (data[row*p.D+j]!=0.0f) return false;
            } else if (!std::isfinite(peak) || !std::isfinite(den) || den<=0.0f) return false;
        }
    }
    return true;
}

struct Error {
    double abs=0,rel=0;
    size_t bad=0;
    template<class T> Error(const T *x,const Doubles &ref) {
        double peak=1e-6;
        for (size_t i=0;i<ref.size();i++) {
            if (!std::isfinite(double(x[i])) || !std::isfinite(ref[i])) { ++bad; continue; }
            peak=std::max(peak,std::abs(ref[i]));
            abs=std::max(abs,std::abs(double(x[i])-ref[i]));
        }
        rel=abs/peak;
    }
    bool pass(double limit) const { return !bad && rel<limit; }
};

// --cpu-check is a diagnostic for hosts without a Metal device. Independently
// check one complete row against scalar FP64 and measure quantization error.
// It never reports GPU parity.
static void scalarCheck(const Params &p,const half *q,const Doubles &k,
                        const Doubles &v,const Doubles &ref) {
    int row=p.rows()/2, h=row/(p.M*p.gqa_ratio), pos=row/p.gqa_ratio%p.M;
    int end=p.causal ? std::clamp(p.q_offset+pos+1,0,p.L_kv) : p.L_kv;
    Doubles acc(p.D,0.0);
    double den=0;
    for (int t=0;t<end;t++) {
        int at=(h*p.L_kv+t)*p.D;
        double dot=0;
        for (int j=0;j<p.D;j++) dot+=double(q[row*p.D+j])*k[at+j];
        double w=std::exp(dot/std::sqrt(double(p.D)));
        for (int j=0;j<p.D;j++) acc[j]+=w*v[at+j];
        den+=w;
    }
    for (int j=0;j<p.D;j++)
        check(std::abs((den ? acc[j]/den : 0)-ref[row*p.D+j])<1e-11,"Scalar FP64 mismatch");
}

struct Parity {
    Metal *gpu;
    int cases=0, failures=0;
    double seconds=0, worst=0;
    void test(const Params &p,const Inputs &x) {
        @autoreleasepool {
            double t=now();
            Doubles original=reference(p,x.q.data(),x.kd,x.vd);
            Doubles dequant=reference(p,x.q.data(),x.k8d,x.v8d);
            seconds+=now()-t;
            if (!gpu) {
                scalarCheck(p,x.q.data(),x.kd,x.vd,original);
                scalarCheck(p,x.q.data(),x.k8d,x.v8d,dequant);
                Error e(dequant.data(),original);
                worst=std::max(worst,e.rel);
                if (!e.pass(2e-2)) ++failures;
                ++cases;
                return;
            }
            Buffer q=gpu->buffer(p.outputs()*sizeof(half),x.q.data());
            Buffer out=gpu->buffer(p.outputs()*sizeof(float));
            Buffer scratch=p.M<=16 ? gpu->buffer(partialBytes(p)) : nil;
            for (bool q8:{false,true}) {
                Buffer k=gpu->buffer(p.kvBytes(q8),q8 ? (const void*)x.k8.data() : x.k.data());
                Buffer v=gpu->buffer(p.kvBytes(q8),q8 ? (const void*)x.v8.data() : x.v.data());
                for (bool opt:{false,true}) {
                    // A missing output write must fail even if the previous run passed.
                    std::memset(out.contents,0xff,out.length);
                    if (scratch && opt) std::memset(scratch.contents,0xff,scratch.length);
                    gpu->run(p,q8,opt,q,k,v,out,scratch);
                    auto y=static_cast<const float *>(out.contents);
                    Error fp(y,original), dq(y,dequant);
                    bool partialOK=!opt || !scratch || validPartials(p,static_cast<const float *>(scratch.contents));
                    bool ok=partialOK && fp.pass(q8 ? 2e-2 : 5e-3) && (!q8 || dq.pass(5e-3));
                    ++cases;
                    failures+=!ok;
                    printf("%-5s %-4s D=%3d L=%4d M=%3d g=%2d Hkv=%d causal=%d offset=%5d  "
                           "fp16 abs=%.3e rel=%.3e  ",opt?"opt":"naive",q8?"Q8_0":"FP16",
                           p.D,p.L_kv,p.M,p.gqa_ratio,p.H_kv,p.causal,p.q_offset,fp.abs,fp.rel);
                    if (q8) printf("dequant abs=%.3e rel=%.3e  ",dq.abs,dq.rel);
                    printf("nonfinite=%zu %s\n",fp.bad,!partialOK?"FAIL (split state)":ok?"PASS":"FAIL");
                }
            }
        }
    }
    bool run() {
        double start=now();
        for (int d:{128,256}) for (int len:{512,2048,8192}) {
            Inputs x(64*8*d,len*d,0x3a91beefU+d+len);
            for (int m:{1,8,64}) for (int g:{4,8}) for (bool causal:{false,true})
                test(shape(d,len,m,g,causal,g,len-m),x);
        }
        // Also exercise exact split boundaries, inactive lanes, non-multiple
        // lengths, negative offsets, and indexing across KV heads.
        for (auto p:{
            shape(128,512,128,4,true,4,384), shape(256,512,128,8,false,8,384),
            shape(128,2048,1,16,false,16,2047), shape(256,512,8,16,true,16,504),
            shape(128,529,13,8,true,8,124), shape(256,259,16,16,true,16,-5),
            shape(128,37,3,4,true,8,-4), shape(256,67,19,4,true,8,-3),
            shape(128,517,71,8,false,8,0), shape(256,1031,1,4,true,8,513),
            shape(128,512,512,4,true,4,0), shape(256,129,17,16,true,16,112),
            shape(128,513,8,8,true,32,254), shape(256,4224,1,4,true,4,4223),
            shape(256,259,1,16,true,32,128), shape(128,513,1,8,true,16,-1),
            shape(256,513,1,8,true,16,1), shape(256,512,512,8,true,8,0)
        }) {
            Inputs x(p.outputs(),p.elements(),0xc0ffeeU+p.M+p.L_kv);
            test(p,x);
        }
        if (gpu) printf("\nGPU parity: %d checks, %d failed. ",cases,failures);
        else printf("CPU only: %d shapes, %d failed. Worst Q8_0 vs FP16 rel=%.6g. ",cases,failures,worst);
        printf("FP64 attention %.3f s, suite wall %.3f s.\n",seconds,now()-start);
        return failures==0;
    }
};

static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return 0.5*(v[(v.size()-1)/2]+v[v.size()/2]);
}
struct Trial {
    Params p;
    bool q8;
    std::vector<double> naive,opt;
    double flops() const {
        // Right-aligned causal queries attend L-M+1 through L keys.
        return 4.0*p.D*p.rows()*(p.L_kv-(p.causal ? (p.M-1)*0.5 : 0.0));
    }
    void print() const {
        printf("| %d | %d | %d | %d | %s | %zu |",p.M,p.D,p.L_kv,p.gqa_ratio,
               q8?"Q8_0":"FP16",opt.size());
        double base=median(naive), fast=median(opt);
        bool small=p.M<=16;
        double rate=small ? 2.0*p.kvBytes(q8)/(fast*1e6) : flops()/(fast*1e9);
        printf(" %.4f | %.4f | %.2fx | %.3f | %.1f%% |\n",
               base,fast,base/fast,rate,100*rate/(small ? 102.3 : 3.71));
    }
};

// Each API call advances the ring, including the naive-to-optimized transition.
// The two formats use separate storage. All slots contain real nonzero input.
// Rotation increases reuse distance. GPU timestamps do not measure SLC misses.
struct Pool {
    static constexpr size_t MiB=1024*1024;
    static constexpr size_t capacity=64*MiB; // each of K and V, at least two slots
    Buffer k[2],v[2],q,out,scratch;
    size_t cursor[2]={};
    explicit Pool(const Metal &gpu) {
        const size_t nq=32*512*256;
        q=gpu.buffer(nq*sizeof(half));
        out=gpu.buffer(nq*sizeof(float));
        scratch=gpu.buffer(32*8*32*(256+2)*sizeof(float));
        auto fill=[](Buffer b,bool q8,uint32_t seed) {
            void *addr=b.contents;
            size_t unit=q8 ? sizeof(block_q8_0) : 32*sizeof(half);
            size_t blocks=b.length/unit;
            dispatch_apply(32,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i) {
                Random gen{seed+uint32_t(i)*0x9e3779b9u};
                for (size_t j=blocks*i/32;j<blocks*(i+1)/32;j++) {
                    half x[32];
                    for (half &a:x) a=gen.sample();
                    if (q8) static_cast<block_q8_0 *>(addr)[j]=quantize(x);
                    else std::memcpy(static_cast<half *>(addr)+32*j,x,sizeof x);
                }
            });
        };
        fill(q,false,817);
        for (int fmt=0;fmt<2;fmt++) {
            k[fmt]=gpu.buffer(capacity); v[fmt]=gpu.buffer(capacity);
            fill(k[fmt],fmt,0x98a1u);
            fill(v[fmt],fmt,0xefa2u);
        }
    }
    double time(const Metal &gpu,const Trial &trial,bool optimized) {
        const Params &p=trial.p;
        bool fmt=trial.q8;
        size_t bytes=p.kvBytes(fmt);
        check(bytes%256==0 && 2*bytes<=capacity && (!fmt || bytes%34==0),
              "Invalid cold-pool stride");
        check(p.M>16 || partialBytes(p)<=scratch.length,"Split scratch too small");
        size_t &at=cursor[fmt];
        // Keep both buffer alignment and quantization-block alignment when
        // moving between shapes. Every offset is a multiple of 256 (FP16)
        // or lcm(34,256) (Q8_0).
        if (at+bytes>capacity) at=0;
        size_t offset=at;
        at+=bytes;
        double ms=gpu.run(p,fmt,optimized,q,k[fmt],v[fmt],out,scratch,offset);
        check(ms>0 && std::isfinite(ms),"Invalid Metal GPU timestamps");
        return ms;
    }
};

static std::vector<Trial> benchmarkTrials(bool full) {
    std::vector<Trial> trials;
    for (int m:{1,8,64,128,512}) for (int len:{512,2048,8192}) {
        if (m<=16 && len==512) continue;
        if (!full && m>16 && len==8192) continue;
        for (int d:{128,256}) for (int g:{4,8}) {
            if (!full && m>=128 && g!=8) continue;
            if (!full && m==512 && len==2048 && d==256) continue;
            for (bool q8:{false,true})
                trials.push_back({shape(d,len,m,g,true,32,len-m),q8,{},{}});
        }
    }
    return trials;
}

static void benchmark(const Metal &gpu,bool full) {
    Pool pool(gpu);
    auto trials=benchmarkTrials(full);
    double spent=0;
    int expensive=0;
    // Warm each pipeline/width once on its shortest case. Count warmups
    // against the budget, but keep them out of the per-row medians.
    bool warmed[3][2][2]={};
    for (auto &t:trials) {
        bool &ready=warmed[t.p.M==1 ? 0 : t.p.M==8 ? 1 : 2][t.p.D==256][t.q8];
        if (!ready) {
            spent+=pool.time(gpu,t,false);
            spent+=pool.time(gpu,t,true);
            ready=true;
        }
        auto pair=[&]() {
            t.naive.push_back(pool.time(gpu,t,false));
            t.opt.push_back(pool.time(gpu,t,true));
            spent+=t.naive.back()+t.opt.back();
        };
        for (int i=0;i<3;i++) pair();
        if (!full && t.p.M>16 && median(t.naive)+median(t.opt)>4.0) ++expensive;
        else { pair(); pair(); }
    }
    for (bool small:{true,false}) {
        puts(small ? "\n### Decode and verify, causal, Hq = 32\n" : "\n### Prefill, causal, Hq = 32\n");
        printf("| M | D | L_kv | GQA | KV | Pairs | Naive ms | Opt ms | Speedup | %s | %s |\n",
               small?"Opt KV GB/s":"Opt TFLOPS",small?"% of 102.3 GB/s":"% of 3.71 TFLOPS");
        puts("|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|");
        for (auto &t:trials) if ((t.p.M<=16)==small) t.print();
    }
    printf("\nTotal GPU time including warmups %.3f s. %zu/%zu measured, %d with three pairs.\n",
           spent*1e-3,trials.size(),trials.size(),expensive);
    puts("KV GB/s counts one logical read of K and V. TFLOPS counts unmasked QK and PV operations.");
    check(full || spent<2000.0,"Default benchmark exceeded the 2 s GPU budget");
}

int main(int argc,char **argv) {
    @autoreleasepool {
        bool parity=true,bench=true,full=false,cpu=false;
        for (int i=1;i<argc;i++) {
            std::string arg=argv[i];
            if (arg=="--bench-only") parity=false;
            else if (arg=="--parity-only") bench=false;
            else if (arg=="--full-bench") full=true;
            else if (arg=="--cpu-check") cpu=true;
            else {
                fprintf(stderr,"Usage: %s [--parity-only | --bench-only] [--full-bench] | --cpu-check\n",argv[0]);
                return arg=="--help" ? 0 : 2;
            }
        }
        if ((!parity && !bench) || (!bench && full) || (cpu && argc!=2)) {
            fprintf(stderr,"Conflicting options. See --help.\n");
            return 2;
        }
        try {
            if (cpu) return Parity{nullptr}.run() ? 0 : 1;
            Metal gpu;
            if (parity && !Parity{&gpu}.run()) return 1;
            if (bench) benchmark(gpu,full);
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr,"Error: %s\n",e.what());
            return 2;
        }
    }
}
