// Row-major Y = X W^T. Dispatch full tiles only: K % 256 == 0,
// N % rows_per_threadgroup == 0. Buffer bases are 16-byte aligned.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct block_q4_K { half d, dmin; uchar scales[12]; uchar qs[128]; };
struct block_iq2_xxs { half d; ushort qs[32]; };
static_assert(sizeof(block_q4_K) == 144 && alignof(block_q4_K) == 2, "Q4_K layout");
static_assert(sizeof(block_iq2_xxs) == 66 && alignof(block_iq2_xxs) == 2, "IQ2_XXS layout");
struct Dims { uint K, N, M; };

inline uint2 get_scale_min_k4(uint i, device const uchar *s) {
    if (i < 4) return uint2(s[i] & 63, s[i+4] & 63);
    return uint2((s[i+4] & 15) | ((s[i-4] >> 6) << 4),
                 (s[i+4] >> 4) | ((s[i] >> 6) << 4));
}

#define BUFFERS(BLOCK) device half *x [[buffer(0)]],                         \
    device const BLOCK *w [[buffer(1)]], device half *y [[buffer(2)]],      \
    constant Dims &p [[buffer(3)]], device const uint2 *iq2xxs_grid [[buffer(4)]]
#define GROUP_IDS uint group [[threadgroup_position_in_grid]],              \
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]

kernel void q4k_naive(BUFFERS(block_q4_K), uint id [[thread_position_in_grid]]) {
    if (id >= p.M * p.N) return;
    const uint nb = p.K / 256;
    x += (id / p.N) * p.K;
    w += (id % p.N) * nb;
    float sum = 0;
    for (uint b = 0; b < nb; ++b) {
        for (uint c = 0; c < 4; ++c) {
            uint2 a = get_scale_min_k4(2*c, w[b].scales);
            uint2 h = get_scale_min_k4(2*c+1, w[b].scales);
            float d = float(w[b].d), dm = float(w[b].dmin);
            for (uint i = 0; i < 32; ++i) {
                uint q = w[b].qs[c*32+i], k = b*256+c*64+i;
                sum += float(x[k]) * (d*a.x*(q & 15) - dm*a.y);
                sum += float(x[k+32]) * (d*h.x*(q >> 4) - dm*h.y);
            }
        }
    }
    y[id] = half(sum);
}

kernel void iq2xxs_naive(BUFFERS(block_iq2_xxs), uint id [[thread_position_in_grid]]) {
    if (id >= p.M * p.N) return;
    const uint nb = p.K / 256;
    x += (id / p.N) * p.K;
    w += (id % p.N) * nb;
    float sum = 0;
    for (uint b = 0; b < nb; ++b) {
        for (uint i = 0; i < 8; ++i) {
            device const ushort *q = w[b].qs + 4*i;
            uint aux = uint(q[2]) | (uint(q[3]) << 16);
            float db = float(w[b].d) * (0.5f + float(aux >> 28)) * 0.25f;
            for (uint l = 0; l < 4; ++l) {
                uint g = (q[l/2] >> (8*(l%2))) & 255u;
                uint s7 = (aux >> (7*l)) & 127u;
                uint signs = s7 | ((popcount(s7) & 1u) << 7);
                uint2 grid = iq2xxs_grid[g];
                for (uint j = 0; j < 8; ++j) {
                    float v = float((grid[j/4] >> (8*(j%4))) & 255u);
                    sum += float(x[256*b+32*i+8*l+j]) * db * v *
                           ((signs & (1u << j)) ? -1.0f : 1.0f);
                }
            }
        }
    }
    y[id] = half(sum);
}

// hdr.y and hdr.z hold the low four scales/minima and the upper two
// bits of the high four. Extract both bytes of a chunk in parallel.
struct Q4Params { half2 d, minval; };
inline Q4Params q4_params(uint4 hdr, uint c) {
    const half2 dm = as_type<half2>(hdr.x);
    const uint shift = (c & 1u)*16;
    const uint s = hdr.y >> shift, m = hdr.z >> shift, sm = hdr.w >> shift;
    const uint sc = c < 2 ? s & 0x3f3fu : (sm & 0x0f0fu) | ((s >> 2) & 0x3030u);
    const uint mn = c < 2 ? m & 0x3f3fu : ((sm >> 4) & 0x0f0fu) | ((m >> 2) & 0x3030u);
    return {dm.x * half2(sc & 255u, sc >> 8), dm.y * half2(mn & 255u, mn >> 8)};
}

template<uint L>
inline float reduce_rows(float v) {
    if (L == 32) return simd_sum(v);
    #pragma unroll
    for (uint i = L/2; i; i >>= 1) v += simd_shuffle_xor(v,i);
    return v;
}

// Eight lanes cover a block. The lane-specific loop bound leaves any
// missing blocks in a partial last step at zero for the final reduction.
template<uint M, uint L, uint NR, uint SG>
inline void decode_q4(device half *x, device const block_q4_K *w, device half *y,
                      constant Dims &p, uint group, uint lane, uint sg) {
    const uint n = ((group*SG+sg)*(32/L) + lane/L)*NR;
    const uint nb = p.K/256, u = lane%8, c = u/2;
    float acc[M][NR] = {};
    for (uint b = (lane%L)/8; b < nb; b += L/8) {
        uint4 hdr[NR], bits[NR];
        #pragma unroll
        for (uint r = 0; r < NR; ++r) {
            device const block_q4_K &a = w[(n+r)*nb+b];
            hdr[r] = ((device const uint4 *)&a)[0];
            bits[r] = ((device const uint4 *)a.qs)[u];
        }
        device const half4 *v = (device const half4 *)(x + 256*b + c*64 + (u%2)*16);
        #pragma unroll
        for (uint r = 0; r < NR; ++r) {
            Q4Params a = q4_params(hdr[r],c);
            half4 sub[M] = {};
            half4 upper = 0;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uchar4 q = as_type<uchar4>(bits[r][j]);
                half4 l = fma(half4(q & uchar4(15)), half4(a.d.x), half4(-a.minval.x));
                half4 h = fma(half4(q >> 4), half4(a.d.y), half4(-a.minval.y));
                // Stream one activation vector per token, sharing each
                // dequantized vector across all four tokens for M=4.
                #pragma unroll
                for (uint m = 0; m < M; ++m)
                    sub[m] = fma(v[m*(p.K/4)+j], l, sub[m]);
                if (M == 1) upper = fma(v[j+8], h, upper);
                else {
                    #pragma unroll
                    for (uint m = 0; m < M; ++m)
                        sub[m] = fma(v[m*(p.K/4)+j+8], h, sub[m]);
                }
            }
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                float4 dp = float4(sub[m]);
                if (M == 1) dp += float4(upper);
                acc[m][r] += (dp.x+dp.y) + (dp.z+dp.w);
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < M; ++m) {
        #pragma unroll
        for (uint r = 0; r < NR; ++r) {
            float v = reduce_rows<L>(acc[m][r]);
            if (lane%L == 0) y[m*p.N+n+r] = half(v);
        }
    }
}

#define Q_DECODE(NAME, M, L, R, SG) kernel void NAME(BUFFERS(block_q4_K), GROUP_IDS) { \
    decode_q4<M,L,R,SG>(x,w,y,p,group,lane,sg); }
Q_DECODE(q4k_l8_r1, 1, 8, 1, 4)
Q_DECODE(q4k_l8_r2, 1, 8, 2, 4)
Q_DECODE(q4k_l8_r4, 1, 8, 4, 4)
Q_DECODE(q4k_l16_r2, 1, 16, 2, 4)
Q_DECODE(q4k_l16_r4, 1, 16, 4, 4)
Q_DECODE(q4k_m4_l8_r2, 4, 8, 2, 4)
Q_DECODE(q4k_m4_l8_r4, 4, 8, 4, 4)
Q_DECODE(q4k_m4_l16_r2, 4, 16, 2, 4)
Q_DECODE(q4k_m4_l16_r4, 4, 16, 4, 4)
#define Q_FULL(P, M, R) \
    Q_DECODE(P##_l32_r##R, M, 32, R, 4) \
    Q_DECODE(P##_l32_r##R##_s2, M, 32, R, 2)
Q_FULL(q4k, 1, 1)
Q_FULL(q4k, 1, 2)
Q_FULL(q4k, 1, 4)
Q_FULL(q4k_m4, 4, 1)
Q_FULL(q4k_m4, 4, 2)
Q_FULL(q4k_m4, 4, 4)

inline void stage_grid(device const uint2 *grid, threadgroup ushort4 *lo,
                       threadgroup ushort4 *hi, uint tid, uint nt) {
    for (uint g = tid; g < 256; g += nt) {
        uint2 v = grid[g];
        lo[g] = as_type<ushort4>(half4(as_type<uchar4>(v.x))*0.25h);
        hi[g] = as_type<ushort4>(half4(as_type<uchar4>(v.y))*0.25h);
    }
    if (nt == 32) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct SignedGrid { half4 lo, hi; };
inline SignedGrid signed_grid(threadgroup const ushort4 *lo, threadgroup const ushort4 *hi,
                              uint g, uint s7) {
    uint signs = s7 | ((popcount(s7) & 1u) << 7);
    ushort4 s_lo = (ushort4(signs) << ushort4(15,14,13,12)) & ushort4(0x8000u);
    ushort4 s_hi = (ushort4(signs) << ushort4(11,10,9,8)) & ushort4(0x8000u);
    return {as_type<half4>(lo[g] ^ s_lo), as_type<half4>(hi[g] ^ s_hi)};
}

// Odd blocks begin at 2 mod 4. Keep every payload access two-byte aligned.
inline uint2 iq_words(device const ushort *q) {
    return uint2(uint(q[0]) | (uint(q[1]) << 16), uint(q[2]) | (uint(q[3]) << 16));
}

template<uint M, uint L, uint NR, uint SG>
inline void decode_iq(device half *x, device const block_iq2_xxs *w, device half *y,
                      constant Dims &p, uint group, uint lane, uint sg,
                      threadgroup ushort4 *lo, threadgroup ushort4 *hi) {
    const uint n = ((group*SG+sg)*(32/L) + lane/L)*NR;
    const uint nb = p.K/256, i = lane%8;
    float acc[M][NR] = {};
    for (uint b = (lane%L)/8; b < nb; b += L/8) {
        uint2 q[NR];
        half d[NR];
        #pragma unroll
        for (uint r = 0; r < NR; ++r) {
            device const block_iq2_xxs &a = w[(n+r)*nb+b];
            q[r] = iq_words(a.qs + 4*i);
            d[r] = a.d;
        }
        device const half4 *v = (device const half4 *)(x + b*256 + i*32);
        #pragma unroll
        for (uint r = 0; r < NR; ++r) {
            float scale = float(d[r])*(0.5f + float(q[r].y >> 28));
            half4 sub[M] = {};
            #pragma unroll
            for (uint l = 0; l < 4; ++l) {
                SignedGrid z = signed_grid(lo,hi,(q[r].x >> (8*l)) & 255u,(q[r].y >> (7*l)) & 127u);
                #pragma unroll
                for (uint m = 0; m < M; ++m)
                    sub[m] = fma(v[m*(p.K/4)+2*l], z.lo, sub[m]);
                #pragma unroll
                for (uint m = 0; m < M; ++m)
                    sub[m] = fma(v[m*(p.K/4)+2*l+1], z.hi, sub[m]);
            }
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                float dp = float(sub[m].x+sub[m].y) + float(sub[m].z+sub[m].w);
                acc[m][r] = fma(scale,dp,acc[m][r]);
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < M; ++m) {
        #pragma unroll
        for (uint r = 0; r < NR; ++r) {
            float v = reduce_rows<L>(acc[m][r]);
            if (lane%L == 0) y[m*p.N+n+r] = half(v);
        }
    }
}

#define STAGE(NT) threadgroup ushort4 tg_grid_lo[256], tg_grid_hi[256]; \
    stage_grid(iq2xxs_grid,tg_grid_lo,tg_grid_hi,tid,NT)
#define IQ_DECODE(NAME, M, L, R, SG) kernel void NAME(BUFFERS(block_iq2_xxs), GROUP_IDS) { \
    STAGE(SG*32); decode_iq<M,L,R,SG>(x,w,y,p,group,lane,sg,tg_grid_lo,tg_grid_hi); }
IQ_DECODE(iq2xxs_l8_r2, 1, 8, 2, 4)
IQ_DECODE(iq2xxs_l8_r4, 1, 8, 4, 4)
IQ_DECODE(iq2xxs_l8_r8, 1, 8, 8, 2)
IQ_DECODE(iq2xxs_l32_r2, 1, 32, 2, 4)
IQ_DECODE(iq2xxs_l32_r4, 1, 32, 4, 4)
IQ_DECODE(iq2xxs_l32_r8, 1, 32, 8, 4)
IQ_DECODE(iq2xxs_m4_l8_r2, 4, 8, 2, 4)
IQ_DECODE(iq2xxs_m4_l8_r4, 4, 8, 4, 4)
IQ_DECODE(iq2xxs_m4_l8_r8, 4, 8, 8, 2)
IQ_DECODE(iq2xxs_m4_l32_r1, 4, 32, 1, 4)
IQ_DECODE(iq2xxs_m4_l32_r2, 4, 32, 2, 4)
IQ_DECODE(iq2xxs_m4_l32_r4, 4, 32, 4, 4)

// Each Q4 worker handles 16 packed bytes. A 32-wide tile selects
// just one nibble plane of the same 64-weight chunk.
template<uint BK, uint Stride>
inline void unpack_tile(device const block_q4_K *w, uint nb, uint k, uint bn,
                        threadgroup half *tile, uint tid, uint nt,
                        threadgroup ushort4 *, threadgroup ushort4 *) {
    const uint c = (k/64)%4;
    for (uint i = tid; i < bn*2; i += nt) {
        device const block_q4_K &a = w[(i/2)*nb + k/256];
        uint4 hdr = ((device const uint4 *)&a)[0];
        uint4 bits = ((device const uint4 *)a.qs)[2*c+i%2];
        Q4Params params = q4_params(hdr,c);
        threadgroup half4 *out = (threadgroup half4 *)(tile + (i/2)*Stride + (i%2)*16);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uchar4 q = as_type<uchar4>(bits[j]);
            if (BK == 64 || (k & 32u) == 0)
                out[j] = fma(half4(q & uchar4(15)), half4(params.d.x), half4(-params.minval.x));
            if (BK == 64 || (k & 32u) != 0)
                out[j+(BK-32)/4] = fma(half4(q >> 4), half4(params.d.y), half4(-params.minval.y));
        }
    }
}

template<uint BK, uint Stride>
inline void unpack_tile(device const block_iq2_xxs *w, uint nb, uint k, uint bn,
                        threadgroup half *tile, uint tid, uint nt,
                        threadgroup ushort4 *lo, threadgroup ushort4 *hi) {
    constexpr uint Subs = BK/32;
    for (uint i = tid; i < bn*Subs; i += nt) {
        device const block_iq2_xxs &a = w[(i/Subs)*nb + k/256];
        uint ib = (k%256)/32 + i%Subs;
        uint2 q = iq_words(a.qs + 4*ib);
        half db = half(float(a.d)*(0.5f + float(q.y >> 28)));
        threadgroup half4 *out = (threadgroup half4 *)(tile + (i/Subs)*Stride + (i%Subs)*32);
        #pragma unroll
        for (uint l = 0; l < 4; ++l) {
            SignedGrid z = signed_grid(lo,hi,(q.x >> (8*l)) & 255u,(q.y >> (7*l)) & 127u);
            out[2*l]   = z.lo * db;
            out[2*l+1] = z.hi * db;
        }
    }
}

template<uint M, uint BN, uint SG, typename Block>
inline void verify_mma(device half *x, device const Block *w, device half *y,
                       constant Dims &p, uint group, uint tid, uint sg,
                       threadgroup half *wt, threadgroup half *pad, threadgroup float *out,
                       threadgroup ushort4 *lo, threadgroup ushort4 *hi) {
    constexpr uint BK = 64, Stride = BK+8;
    constexpr uint BM = M == 4 ? 8 : M, TM = BM/8, TN = BN/(8*SG), NT = SG*32;
    const uint n = group*BN, col = sg*TN*8;
    w += n*(p.K/256);
    simdgroup_float8x8 acc[TM][TN];
    #pragma unroll
    for (uint i = 0; i < TM; ++i)
        for (uint j = 0; j < TN; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    for (uint k = 0; k < p.K; k += BK) {
        unpack_tile<BK,Stride>(w,p.K/256,k,BN,wt,tid,NT,lo,hi);
        if (M == 4) {
            for (uint t = tid; t < 8*BK/4; t += NT) {
                uint row = t/(BK/4);
                ((threadgroup half4 *)pad)[t] = row < M ?
                    *(device half4 *)(x + row*p.K + k + (t*4)%BK) : half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint z = 0; z < BK; z += 8) {
            simdgroup_half8x8 a[TM], b[TN];
            #pragma unroll
            for (uint i = 0; i < TM; ++i) {
                if (M == 4) simdgroup_load(a[i],pad+z,BK);
                else simdgroup_load(a[i],x+i*8*p.K+k+z,p.K);
            }
            #pragma unroll
            for (uint j = 0; j < TN; ++j)
                simdgroup_load(b[j],wt+(col+j*8)*Stride+z,Stride,ulong2(0),true);
            #pragma unroll
            for (uint i = 0; i < TM; ++i)
                for (uint j = 0; j < TN; ++j)
                    simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < TM; ++i)
        for (uint j = 0; j < TN; ++j)
            simdgroup_store(acc[i][j],out+i*8*BN+col+j*8,BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < M*BN; t += NT)
        y[(t/BN)*p.N+n+t%BN] = half(out[t]);
}

template<uint M, uint BN, uint SG, uint BK, typename Block, typename Op>
inline void verify_mpp(device half *x, device const Block *w, device half *y,
                       constant Dims &p, uint group, uint tid, thread Op &op,
                       threadgroup half *wt, threadgroup ushort4 *lo, threadgroup ushort4 *hi) {
    const uint n = group*BN;
    w += n*(p.K/256);
    using Shape = dextents<int32_t, 2>;
    using Left = tensor<device half, Shape, tensor_inline>;
    using Right = tensor<threadgroup half, Shape, tensor_inline>;
    Left a(x,Shape(int(p.K),int(M)));
    Right tB(wt,Shape(int(BK),int(BN)));
    Left cMat(y,Shape(int(p.N),int(M)));
    auto tC = cMat.slice(int(n),0);
    using LeftSlice = decltype(a.slice(0,0));
    auto cT = op.template get_destination_cooperative_tensor<LeftSlice,Right,float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    for (uint k = 0; k < p.K; k += BK) {
        unpack_tile<BK,BK>(w,p.K/256,k,BN,wt,tid,SG*32,lo,hi);
        if (SG == 1) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = a.slice(int(k),0);
        op.run(tA,tB,cT);
        if (SG == 1) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto cOut = op.template get_destination_cooperative_tensor<LeftSlice,Right,half>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cOut[i] = half(cT[i]);
    }
    cOut.store(tC);
}

// Entry points own the statically sized threadgroup storage. Q4_K
// doesn't use a codebook, so the compiler can discard its dummy pointers.
#define Q_SETUP(NT) threadgroup ushort4 tg_grid_lo[1], tg_grid_hi[1]
#define IQ_SETUP(NT) STAGE(NT)
#define MMA(NAME, BLOCK, SETUP, M, BN, SG)                                  \
kernel void NAME(BUFFERS(BLOCK), GROUP_IDS) {                               \
    SETUP(SG*32);                                                            \
    constexpr uint BK = 64;                                                 \
    threadgroup half wt[BN*(BK+8)] __attribute__((aligned(16)));             \
    threadgroup half pad[M == 4 ? 8*BK : 4] __attribute__((aligned(16)));    \
    threadgroup float out[(M == 4 ? 8 : M)*BN];                              \
    verify_mma<M,BN,SG>(x,w,y,p,group,tid,sg,wt,pad,out,tg_grid_lo,tg_grid_hi); \
}
#define MPP(NAME, BLOCK, SETUP, M, BN, SG, BK, EXEC)                             \
kernel void NAME(BUFFERS(BLOCK), GROUP_IDS) {                                \
    SETUP(SG*32);                                                             \
    threadgroup half wt[BN*BK] __attribute__((aligned(16)));                  \
    constexpr auto desc = matmul2d_descriptor(M,BN,BK,false,true,false,        \
                             matmul2d_descriptor::mode::multiply_accumulate); \
    mpp::tensor_ops::matmul2d<desc,EXEC> op;                                  \
    verify_mpp<M,BN,SG,BK>(x,w,y,p,group,tid,op,wt,tg_grid_lo,tg_grid_hi);        \
}

#define MMA_SET(P, B, S, M) \
    MMA(P##_mma_m##M##_n16_s1,B,S,M,16,1) \
    MMA(P##_mma_m##M##_n16_s2,B,S,M,16,2) \
    MMA(P##_mma_m##M##_n32_s2,B,S,M,32,2) \
    MMA(P##_mma_m##M##_n32_s4,B,S,M,32,4)
#define MPP_DEPTH(P, B, S, M, K, SUFFIX) \
    MPP(P##_mpp_m##M##_n16_s1##SUFFIX,B,S,M,16,1,K,execution_simdgroup) \
    MPP(P##_mpp_m##M##_n32_s1##SUFFIX,B,S,M,32,1,K,execution_simdgroup) \
    MPP(P##_mpp_m##M##_n16_s4##SUFFIX,B,S,M,16,4,K,execution_simdgroups<4>) \
    MPP(P##_mpp_m##M##_n32_s4##SUFFIX,B,S,M,32,4,K,execution_simdgroups<4>)
#define MPP_SET(P, B, S, M) \
    MPP_DEPTH(P,B,S,M,64,) \
    MPP_DEPTH(P,B,S,M,32,_k32)
#define VERIFY_SET(P, B, S) \
    MMA_SET(P,B,S,4) MMA_SET(P,B,S,8) MMA_SET(P,B,S,16) \
    MPP_SET(P,B,S,8) MPP_SET(P,B,S,16)
VERIFY_SET(q4k,block_q4_K,Q_SETUP)
VERIFY_SET(iq2xxs,block_iq2_xxs,IQ_SETUP)
