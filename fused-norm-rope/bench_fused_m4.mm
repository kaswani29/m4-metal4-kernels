// clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation bench_fused_m4.mm -o bench_fused_m4
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Half = _Float16;
using Buffer = id<MTLBuffer>;
using Pipe = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;
using std::string;
using std::vector;
struct Block { Half d, s; int8_t qs[32]; };
struct HeadParams { uint32_t rows, nq, nk; float base; };
static_assert(sizeof(Block)==36 && offsetof(Block,qs)==4 && sizeof(HeadParams)==16);
constexpr double eps = 1.e-5, peakGB = 102.3;
constexpr size_t MiB = 1u<<20, bank = 36*MiB;
enum Op { Q8, Heads, Add, NoStore };
struct Case {
    Op op;
    unsigned d, m, bytes, hd=0;
    bool split=false;
    unsigned count() const { return m*d; }
    unsigned stride() const { return count()*bytes; }
    HeadParams params() const { return {m,d/hd,std::max(4u,d/hd/4),10000.f}; }
    string name() const {
        if (op==Heads) return string(split ? "NeoX-" : "Std-")+std::to_string(hd);
        return string(op==Q8 ? "Q8-" : op==Add ? "Add-" : "NoStore-")+(bytes==2?"f16":"f32");
    }
    // Compulsory tensor traffic, counting each weight vector and positions
    // once per invocation. Extra traffic is the intermediate write and read.
    std::pair<double,double> traffic() const {
        double n=stride(), weight=d*bytes;
        if (op==Heads) {
            double both=n+2.*m*params().nk*hd;
            double b=2*both+4*hd+4*m;
            return {b+2*both,b};
        }
        if (op==Q8) {
            double b=n+weight+sizeof(Block)*(count()/32);
            return {b+2*n,b};
        }
        return {5*n+weight,(op==Add?4:3)*n+weight};
    }
};

static void require(bool ok, const string &message) {
    if (!ok) throw std::runtime_error(message);
}
static string description(NSError *e) {
    return e ? string(e.localizedDescription.UTF8String) : "unknown Metal error";
}

struct Metal {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<string, Pipe> cache;

    Metal() {
        require(dev!=nil,"No Metal device visible. Run locally in a GPU-enabled macOS session.");
        queue=[dev newCommandQueue];
        require(queue!=nil,"Command queue creation failed");
        NSError *err=nil;
        NSString *src=[NSString stringWithContentsOfFile:@"fused_norm_rope_m4.metal"
            encoding:NSUTF8StringEncoding error:&err];
        require(src!=nil,description(err));
        for (auto v : {MTLLanguageVersion4_0,MTLLanguageVersion3_2}) {
            MTLCompileOptions *opt=[MTLCompileOptions new];
            opt.languageVersion=v;
            err=nil;
            lib=[dev newLibraryWithSource:src options:opt error:&err];
            if (lib) {
                if (err) fprintf(stderr,"%s\n",description(err).c_str());
                printf("Device %s | MSL %s | SIMD width 32\n",dev.name.UTF8String,
                       v==MTLLanguageVersion4_0?"4.0":"3.2");
                return;
            }
            fprintf(stderr,"%s\n",description(err).c_str());
        }
        throw std::runtime_error("Runtime Metal compilation failed");
    }
    Pipe pipeline(const string &name, unsigned width=0, int mode=-1) {
        string key=name+"."+std::to_string(width)+"."+std::to_string(mode);
        auto &pipe=cache[key];
        if (pipe) return pipe;
        NSError *err=nil;
        NSString *ns=[NSString stringWithUTF8String:name.c_str()];
        id<MTLFunction> f;
        if (width) {
            auto *values=[MTLFunctionConstantValues new];
            [values setConstantValue:&width type:MTLDataTypeUInt atIndex:0];
            bool split=mode==1;
            if (mode>=0) [values setConstantValue:&split type:MTLDataTypeBool atIndex:1];
            f=[lib newFunctionWithName:ns constantValues:values error:&err];
        } else f=[lib newFunctionWithName:ns];
        require(f!=nil,key+" function: "+description(err));
        pipe=[dev newComputePipelineStateWithFunction:f error:&err];
        require(pipe!=nil,key+" pipeline: "+description(err));
        require(pipe.threadExecutionWidth==32 && pipe.maxTotalThreadsPerThreadgroup>=
                (width>=2048?256u:width?128u:256u),key+" unsupported SIMD or group size");
        return pipe;
    }
    Buffer buffer(size_t n) {
        Buffer b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        require(b!=nil,"Metal buffer allocation failed");
        return b;
    }
};

struct Storage {
    Buffer x,r,w,pos,a,b,tmpQ,tmpK;
    Storage(Metal &g,size_t n) : x(g.buffer(n)), r(g.buffer(n)), w(g.buffer(n)),
        pos(g.buffer(n/8)), a(g.buffer(n)), b(g.buffer(n)), tmpQ(g.buffer(n)), tmpK(g.buffer(n)) {}
};
struct Plan {
    Case c;
    Pipe fused,first,second;
    Plan(Metal &g,Case t) : c(t) {
        string s=c.bytes==2?"f16":"f32";
        if (c.op==Heads) {
            fused=g.pipeline("fused_qk_rmsnorm_rope_f16",c.hd,c.split);
            first=g.pipeline("head_rmsnorm_f16",c.hd);
            second=g.pipeline("rope_f16",c.hd,c.split);
        } else if (c.op==Q8) {
            fused=g.pipeline("fused_rmsnorm_q8_1_"+s,c.d);
            first=g.pipeline("rmsnorm_"+s,c.d);
            second=g.pipeline("quantize_q8_1_"+s);
        } else {
            fused=g.pipeline(string("fused_residual_add_rmsnorm_")+(c.op==Add?"":"nostore_")+s,c.d);
            first=g.pipeline("residual_add_"+s);
            second=g.pipeline("rmsnorm_"+s,c.d);
        }
    }
    void encode(Encoder e,const Storage &s,bool fuse,size_t offset) const {
        auto bind=[&](unsigned i,Buffer b,size_t at) { [e setBuffer:b offset:at atIndex:i]; };
        auto launch=[&](Pipe pipe,unsigned threads,unsigned group) {
            [e setComputePipelineState:pipe];
            [e dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
        };
        if (c.op==Heads) {
            auto p=c.params();
            size_t wk=offset+2*c.hd, pos=offset/8;
            if (fuse) {
                bind(0,s.x,offset); bind(1,s.r,offset); bind(2,s.w,offset); bind(3,s.w,wk);
                bind(4,s.pos,pos); bind(5,s.a,offset); bind(6,s.b,offset);
                [e setBytes:&p length:sizeof p atIndex:7];
                launch(fused,c.m*(p.nq+p.nk)*32,128);
            } else {
                bind(0,s.x,offset); bind(1,s.w,offset); bind(2,s.tmpQ,offset);
                launch(first,c.m*p.nq*32,128);
                bind(0,s.r,offset); bind(1,s.w,wk); bind(2,s.tmpK,offset);
                launch(first,c.m*p.nk*32,128);
                bind(0,s.tmpQ,offset); bind(1,s.pos,pos); bind(2,s.a,offset);
                [e setBytes:&p length:sizeof p atIndex:3];
                launch(second,c.m*p.nq*32,128);
                p.nq=p.nk;
                bind(0,s.tmpK,offset); bind(2,s.b,offset);
                [e setBytes:&p length:sizeof p atIndex:3];
                launch(second,c.m*p.nq*32,128);
            }
            return;
        }
        unsigned nt=256, vectors=c.count()/4;
        bind(0,s.x,offset);
        if (c.op==Q8) {
            bind(1,s.w,offset); bind(2,fuse?s.a:s.tmpQ,offset);
            launch(fuse?fused:first,c.m*nt,nt);
            if (!fuse) {
                bind(0,s.tmpQ,offset); bind(1,s.a,offset);
                launch(second,vectors,256);
            }
        } else if (fuse) {
            bind(1,s.w,offset); bind(2,s.r,offset); bind(3,s.a,offset);
            if (c.op==Add) bind(4,s.b,offset);
            launch(fused,c.m*nt,nt);
        } else {
            bind(1,s.r,offset); bind(2,s.b,offset);
            launch(first,vectors,256);
            bind(0,s.b,offset); bind(1,s.w,offset); bind(2,s.a,offset);
            launch(second,c.m*nt,nt);
        }
    }
};

using Command = id<MTLCommandBuffer>;
static Command encodeBatch(Metal &g,const Plan &p,const Storage &s,bool fused,
                           size_t start,unsigned reps) {
    auto cb=[g.queue commandBuffer];
    auto e=[cb computeCommandEncoder];
    require(e!=nil,"Could not create Metal command encoder");
    for (unsigned i=0;i<reps;++i) p.encode(e,s,fused,start+size_t(i)*p.c.stride());
    [e endEncoding];
    return cb;
}

static void complete(Command cb) {
    [cb waitUntilCompleted];
    require(cb.status==MTLCommandBufferStatusCompleted,description(cb.error));
}

struct Error {
    double diff=0, gold=0;
    void add(double got,double ref) {
        if (!std::isfinite(got) || !std::isfinite(ref))
            throw std::runtime_error("NaN/Inf detected");
        diff+=(got-ref)*(got-ref);
        gold+=ref*ref;
    }
    double rel() const { return std::sqrt(diff/std::max(gold,1.e-100)); }
};
struct Checks {
    std::map<string,double> worst;
    unsigned count=0;
    void check(const string &name,Error e,double limit=2.e-3) {
        worst[name]=std::max(worst[name],e.rel());
        ++count;
        if (!(e.rel()<limit)) {
            fprintf(stderr,"%s relative L2 %.9g exceeds %.9g\n",name.c_str(),e.rel(),limit);
            throw std::runtime_error("Parity failure");
        }
    }
};
template<class T> static T *ptr(Buffer b) { return static_cast<T *>(b.contents); }

template<class T>
static void validate(Metal &g,const Plan &p,const Storage &s,Checks &tests,std::mt19937 &rng) {
    Case c=p.c;
    unsigned n=c.count(), d=c.d;
    T *x=ptr<T>(s.x), *r=ptr<T>(s.r), *w=ptr<T>(s.w);
    auto *pos=ptr<int32_t>(s.pos);
    auto random=[&](float lo,float hi) { return std::uniform_real_distribution<float>(lo,hi)(rng); };
    for (unsigned i=0;i<d;++i) w[i]=T(random(.65f,1.35f));
    for (unsigned i=0;i<c.m;++i) pos[i]=int32_t((i*149+37)%4096);
    if (c.m>1) pos[0]=0;
    for (unsigned i=0;i<n;++i) {
        x[i]=T(random(-2,2));
        r[i]=T(random(-1,1));
    }
    vector<Block> reference, baseline;
    vector<double> a(n), b(n);
    unsigned nb=n;
    if (c.op==Q8) {
        // The normalization factor cancels in x*w/amax. Jitter within
        // randomly selected bins so rounding the unfused FP16 intermediate
        // cannot turn this test into a comparison of near-tie decisions.
        for (unsigned i=0;i<n;i+=32) {
            unsigned peak=rng()%32;
            double amp=(i==0 ? 0. : random(.75f,2.5f));
            for (unsigned j=0;j<32;++j) {
                double v=j==peak ? (rng()%2?127.:-127.) :
                    double(int(rng()%253)-126)+random(-.20f,.20f);
                x[i+j]=T(amp*v/(127.*double(w[(i+j)%d])));
            }
        }
        reference.resize(n/32);
        baseline.resize(n/32);
        for (unsigned row=0;row<n;row+=d) {
            double ss=0;
            for (unsigned i=row;i<row+d;++i) ss+=double(x[i])*double(x[i]);
            double inv=1./std::sqrt(ss/d+eps);
            for (unsigned i=row;i<row+d;i+=32) {
                Block &block=reference[i/32];
                double v[32], peak=0.;
                for (unsigned j=0;j<32;++j) {
                    v[j]=double(x[i+j])*inv*double(w[i+j-row]);
                    peak=std::max(peak,std::abs(v[j]));
                }
                double scale=peak/127., id=peak>0.?127./peak:0.;
                int sum=0;
                for (unsigned j=0;j<32;++j) {
                    int q=std::clamp(int(std::rint(v[j]*id)),-127,127);
                    sum+=q;
                    block.qs[j]=int8_t(q);
                }
                block.d=Half(scale);
                block.s=Half(scale*sum);
            }
        }
    } else if (c.op==Heads) {
        auto h=c.params();
        nb=h.nk*c.hd*c.m;
        auto cpu=[&](const T *src,const T *weight,unsigned heads,vector<double> &dst) {
            for (unsigned j=0;j<c.m*heads;++j) {
                unsigned off=j*c.hd;
                double ss=0;
                for (unsigned i=0;i<c.hd;++i) ss+=double(src[off+i])*double(src[off+i]);
                double scale=1./std::sqrt(ss/c.hd+eps);
                for (unsigned i=0;i<c.hd/2;++i) {
                    unsigned u=c.split?i:2*i, v=c.split?i+c.hd/2:2*i+1;
                    double t=pos[j/heads]*std::pow(double(h.base),-2.*i/c.hd);
                    double left=double(src[off+u])*scale*double(weight[u]);
                    double right=double(src[off+v])*scale*double(weight[v]);
                    dst[off+u]=left*std::cos(t)-right*std::sin(t);
                    dst[off+v]=right*std::cos(t)+left*std::sin(t);
                }
            }
        };
        cpu(x,w,h.nq,a);
        cpu(r,w+c.hd,h.nk,b);
    } else {
        for (unsigned row=0;row<n;row+=d) {
            double ss=0;
            for (unsigned i=row;i<row+d;++i) {
                b[i]=double(x[i])+double(r[i]);
                ss+=b[i]*b[i];
            }
            double inv=1./std::sqrt(ss/d+eps);
            for (unsigned i=row;i<row+d;++i) a[i]=b[i]*inv*double(w[i-row]);
        }
    }

    for (bool fuse : {false,true}) {
        // Poison outputs so a dropped tail, skipped store or stale result fails.
        for (Buffer buf : {s.a,s.b,s.tmpQ,s.tmpK}) std::memset(buf.contents,0xff,c.stride());
        auto cb=encodeBatch(g,p,s,fuse,0,1);
        [cb commit];
        complete(cb);
        if (!fuse && (c.op==Heads || c.op==Q8)) {
            for (unsigned i=0;i<n;++i)
                require(std::isfinite(double(ptr<T>(s.tmpQ)[i])),"nonfinite RMS intermediate");
            if (c.op==Heads) for (unsigned i=0;i<nb;++i)
                require(std::isfinite(double(ptr<T>(s.tmpK)[i])),"nonfinite K intermediate");
        }
        if (c.op==Q8) {
            auto *got=ptr<Block>(s.a);
            if (!fuse) std::copy_n(got,n/32,baseline.data());
            for (bool gpuRef : {false,true}) {
                if (gpuRef && !fuse) continue;
                Error values,scales,sums;
                const auto &ref=gpuRef?baseline:reference;
                for (unsigned i=0;i<n/32;++i) {
                    scales.add(double(got[i].d),double(ref[i].d));
                    sums.add(double(got[i].s),double(ref[i].s));
                    for (unsigned j=0;j<32;++j) {
                        if (got[i].qs[j]!=ref[i].qs[j])
                            throw std::runtime_error("Q8 code mismatch at "+std::to_string(32*i+j));
                        values.add(double(got[i].d)*got[i].qs[j],double(ref[i].d)*ref[i].qs[j]);
                    }
                }
                string label=gpuRef?"Q8 GPU/GPU ":"Q8 CPU ";
                double limit=gpuRef?1.e-3:2.e-3;
                tests.check(label+"dequant",values,limit);
                tests.check(label+"d",scales,limit);
                tests.check(label+"s",sums,limit);
            }
        } else {
            Error ea,eb;
            for (unsigned i=0;i<n;++i) ea.add(double(ptr<T>(s.a)[i]),a[i]);
            tests.check(c.op==Heads?"Q":"norm",ea);
            if (!fuse || c.op!=NoStore) {
                for (unsigned i=0;i<nb;++i) eb.add(double(ptr<T>(s.b)[i]),b[i]);
                tests.check(c.op==Heads?"K":"residual",eb);
            }
        }
    }
}

// A1, B, A2 use identical input bytes in disjoint banks. Each bank advances
// across shapes. Never reuse an input slot within a phase or between phases.
static void initializeRing(const Storage &s,unsigned bytes,std::mt19937 &rng) {
    for (Buffer buf : {s.x,s.r,s.w,s.pos}) {
        size_t len=buf.length/3;
        if (buf==s.pos) {
            for (size_t i=0;i<len/4;++i) ptr<int32_t>(buf)[i]=rng()%4096;
        } else {
            for (size_t i=0;i<len/bytes;++i) {
                float f=float(rng()>>8)*(1.f/16777216.f);
                f=buf==s.w ? .65f+.7f*f : 4.f*f-2.f;
                if (bytes==2) ptr<Half>(buf)[i]=Half(f);
                else ptr<float>(buf)[i]=f;
            }
        }
        auto *p=ptr<unsigned char>(buf);
        std::memcpy(p+len,p,len);
        std::memcpy(p+2*len,p,len);
    }
    for (Buffer buf : {s.a,s.b,s.tmpQ,s.tmpK}) std::memset(buf.contents,0,buf.length);
}

static int run() {
    Metal g;
    vector<Plan> plans;
    for (unsigned bytes : {2u,4u}) for (unsigned d : {2048u,4096u,5120u,8192u})
        for (unsigned m : {1u,8u,16u,64u}) {
            for (Op op : {Q8,Add,NoStore}) plans.emplace_back(g,Case{op,d,m,bytes});
            if (bytes==2) for (unsigned hd : {128u,256u}) for (bool split : {false,true})
                plans.emplace_back(g,Case{Heads,d,m,bytes,hd,split});
        }
    Checks tests;
    std::mt19937 rng(0x4d34);
    {
        Storage s(g,2*MiB);
        for (auto &p:plans) @autoreleasepool {
            try {
                if (p.c.bytes==2) validate<Half>(g,p,s,tests,rng);
                else validate<float>(g,p,s,tests,rng);
            } catch (...) {
                fprintf(stderr,"FAIL %s D=%u M=%u\n",p.c.name().c_str(),p.c.d,p.c.m);
                throw;
            }
        }
    }
    printf("FP64 parity PASS | 16 shapes | %zu cases | %u checks | all outputs finite\n",
           plans.size(),tests.count);
    for (auto &v:tests.worst) printf("  worst relative L2 %-18s %.7g\n",v.first.c_str(),v.second);

    Storage ring(g,3*bank);
    double total=0;
    unsigned type=0, wins=0;
    size_t cursor=0;
    std::map<string,vector<double>> speeds;
    printf("Rotated 108 MiB input ring | A1 -> B -> A2 | 102.3 GB/s | times in ms per invocation\n"
           "Physical GB/s estimates compulsory fused bytes, not DRAM counter readings. "
           "Effective uses unfused bytes. Drift = (A2-A1)/mean(A).\n");
    printf("%-12s %4s %2s %4s %10s %10s %10s %10s %8s %7s %8s %7s %8s %7s\n",
           "kernel","D","M","reps","A1_ms","A2_ms","unfused_ms","fused_ms","drift%","speedup","physGB/s","phys%","effGB/s","eff%");
    for (auto &p:plans) @autoreleasepool {
        Case c=p.c;
        if (type!=c.bytes) {
            type=c.bytes;
            initializeRing(ring,type,rng);
            cursor=0;
        }
        unsigned reps=std::min<size_t>(256,12*MiB/c.stride());
        size_t span=size_t(reps)*c.stride();
        if (cursor+span>bank) cursor=0;
        // Encode before submitting so CPU encoding and waits do not create
        // unequal idle intervals between the three samples on this queue.
        Command buffers[3];
        for (unsigned j=0;j<3;++j)
            buffers[j]=encodeBatch(g,p,ring,j==1,j*bank+cursor,reps);
        for (auto cb:buffers) [cb commit];
        double t[3];
        for (unsigned j=0;j<3;++j) {
            auto cb=buffers[j];
            complete(cb);
            t[j]=cb.GPUEndTime-cb.GPUStartTime;
            require(t[j]>0 && std::isfinite(t[j]),"Invalid GPU timestamps");
            total+=t[j];
        }
        if (total>=2.) {
            fprintf(stderr,"FAIL GPU benchmark elapsed %.6f s (budget 2 s)\n",total);
            return 2;
        }
        cursor+=span;
        double a1=t[0]/reps,f=t[1]/reps,a2=t[2]/reps, a=(a1+a2)*.5;
        auto [unfusedBytes,fusedBytes]=c.traffic();
        double phys=fusedBytes/f*1.e-9, eff=unfusedBytes/f*1.e-9;
        printf("%-12s %4u %2u %4u %10.6f %10.6f %10.6f %10.6f %+8.2f %6.3fx %8.2f %7.2f %8.2f %7.2f\n",
               c.name().c_str(),c.d,c.m,reps,a1*1.e3,a2*1.e3,a*1.e3,f*1.e3,100*(a2-a1)/a,
               a/f,phys,100*phys/peakGB,eff,100*eff/peakGB);
        wins+=a>f;
        speeds[c.name()].push_back(a/f);
    }
    for (auto &[name,v]:speeds) {
        std::sort(v.begin(),v.end());
        size_t mid=v.size()/2;
        printf("%-12s speedup min %.3fx median %.3fx max %.3fx\n",
               name.c_str(),v.front(),(v[mid-1]+v[mid])*.5,v.back());
    }
    printf("Faster in %u/%zu cases\nTotal measured GPU benchmark elapsed %.6f s (< 2 s) PASS\n",
           wins,plans.size(),total);
    return 0;
}
int main() {
    @autoreleasepool {
        setvbuf(stdout,nullptr,_IOLBF,0);
        try { return run(); }
        catch (const std::exception &ex) {
            fprintf(stderr,"ERROR %s\n",ex.what());
            return 1;
        }
    }
}
