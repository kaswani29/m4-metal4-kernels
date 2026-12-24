#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "iter3_tiles.metalh"

inline half swiglu(float g, float u) {
    return half((g / (1.0f + exp(-g))) * u);
}

template<bool FOLD>
inline float4 accumulate8(float4 a, float4 b, uint w, float4 v) {
    v = fma(a, float4(lift4<FOLD>(w)), v);
    return fma(b, float4(lift4<FOLD>(w >> 8)), v);
}

inline float affine_dot(float4 v, half2 sz, float correction, float xsum) {
    float qsum = ((v.x + v.y) + (v.z + v.w)) - correction;
    return fma(float(sz.x), qsum, float(sz.y) * xsum);
}

// One strip covers 32/L columns. Both projections share the activation
// vectors, their sum and (for folded lifts) the FP32 offset correction.
template<uint S, uint L, bool FOLD, uint UNROLL>
inline void fused_decode(device const Eight* X,
                         device const uint4* Wg_codes, device const half2* Wg_affine,
                         device const uint4* Wu_codes, device const half2* Wu_affine,
                         device half* Out, constant GemmParams& p, uint simd, uint lane) {
    constexpr uint rows = 32 / L;
    uint n0 = simd * S * rows;
    uint base = (n0 / 32) * p.K + (n0 % 32) * L + lane;
    float gate_sums[S] = {}, up_sums[S] = {};
    #pragma clang loop unroll_count(UNROLL)
    for (uint t = 0; t < p.K / (32 * L); ++t) {
        uint idx = base + t * (32 * L);
        uint4 qg[S], qu[S];
        half2 sg[S], su[S];
        #pragma unroll
        for (uint s = 0; s < S; ++s) {
            qg[s] = Wg_codes[idx + 32*s];
            qu[s] = Wu_codes[idx + 32*s];
            sg[s] = Wg_affine[idx/2 + 16*s];
            su[s] = Wu_affine[idx/2 + 16*s];
        }
        float4 xs = 0.0f;
        float4 gq[S] = {}, uq[S] = {};
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            Eight x = X[(t * L + lane % L) * 4 + j];
            float4 a = float4(x.lo), b = float4(x.hi);
            xs += a + b;
            #pragma unroll
            for (uint s = 0; s < S; ++s) {
                gq[s] = accumulate8<FOLD>(a, b, qg[s][j], gq[s]);
                uq[s] = accumulate8<FOLD>(a, b, qu[s][j], uq[s]);
            }
        }
        float lo = xs.x + xs.y, hi = xs.z + xs.w;
        float correction = FOLD ? fma(1024.0f, lo, 64.0f * hi) : 0.0f;
        #pragma unroll
        for (uint s = 0; s < S; ++s) {
            gate_sums[s] += affine_dot(gq[s], sg[s], correction, lo + hi);
            up_sums[s] += affine_dot(uq[s], su[s], correction, lo + hi);
        }
    }
    #pragma unroll
    for (uint s = 0; s < S; ++s) {
        float g = gate_sums[s], u = up_sums[s];
        if (L == 32) {
            g = simd_sum(g);
            u = simd_sum(u);
        } else {
            #pragma unroll
            for (ushort delta = L/2; delta > 0; delta >>= 1) {
                g += simd_shuffle_xor(g, delta);
                u += simd_shuffle_xor(u, delta);
            }
        }
        if (lane % L == 0) Out[n0 + s * rows + lane / L] = swiglu(g, u);
    }
}

#define FUSED_ARGS(T) \
    device const T* X [[buffer(0)]], \
    device const uint4* Wg_codes [[buffer(1)]], device const half2* Wg_affine [[buffer(2)]], \
    device const uint4* Wu_codes [[buffer(3)]], device const half2* Wu_affine [[buffer(4)]], \
    device half* Out [[buffer(5)]], constant GemmParams& p [[buffer(6)]]
#define DECODE(S,L,F,U) \
kernel void iter4_fused_decode_s##S##_l##L##_f##F##_u##U( \
    FUSED_ARGS(Eight), uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    fused_decode<S,L,F,U>(X,Wg_codes,Wg_affine,Wu_codes,Wu_affine,Out,p,gid/32,lane); \
}
#define PAIR(S,L,U) DECODE(S,L,0,U) DECODE(S,L,1,U)
#define SET(L,U) PAIR(1,L,U) PAIR(2,L,U) PAIR(4,L,U)
SET(32,1)
SET(32,2)
SET(16,1)
SET(16,2)
SET(8,1)
SET(8,2)

// A and W are private to this SIMD group. After the final reduction step
// the same storage holds two FP32 tiles, including discarded M=4 padding.
template<uint M, uint BN, uint BK>
struct Scratch {
    static constexpr constant uint bm = M == 4 ? 8 : M;
    static constexpr constant uint pitch = BK + 8;
    static constexpr constant uint inputs = (bm + BN) * pitch;
    static constexpr constant uint outputs = 4 * bm * BN;
    static constexpr constant uint size = inputs > outputs ? inputs : outputs;
};

template<uint M, uint BN, uint BK>
inline void fused_mma(device const half* X,
                      device const uint4* Wg_codes, device const half2* Wg_affine,
                      device const uint4* Wu_codes, device const half2* Wu_affine,
                      device half* Out, constant GemmParams& p,
                      threadgroup half* A, uint n0, uint lane) {
    using Layout = Scratch<M,BN,BK>;
    constexpr uint BM = Layout::bm, pitch = Layout::pitch;
    constexpr uint MR = BM / 8, NR = BN / 8;
    threadgroup half* W = A + BM * pitch;
    simdgroup_float8x8 acc_gate[MR][NR], acc_up[MR][NR];
    #pragma unroll
    for (uint r = 0; r < MR; ++r) {
        #pragma unroll
        for (uint c = 0; c < NR; ++c) {
            acc_gate[r][c] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            acc_up[r][c] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = lane; i < BM * BK / 4; i += 32) {
            uint m = i / (BK / 4), k = (4*i) % BK;
            half4 x = half4(0.0h);
            if (m < M) x = *(device const half4*)(X + m*p.K + k0 + k);
            *(threadgroup half4*)(A + m*pitch + k) = x;
        }
        #pragma unroll
        for (uint pass = 0; pass < 2; ++pass) {
            if (pass == 0) {
                stage_weights<BN,BK,32,pitch,false>(Wg_codes,Wg_affine,W,n0,k0,p.K,lane);
            } else {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                stage_weights<BN,BK,32,pitch,false>(Wu_codes,Wu_affine,W,n0,k0,p.K,lane);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k = 0; k < BK; k += 8) {
                simdgroup_half8x8 a[MR];
                #pragma unroll
                for (uint r = 0; r < MR; ++r)
                    simdgroup_load(a[r], A + 8*r*pitch + k, pitch);
                #pragma unroll
                for (uint c = 0; c < NR; ++c) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, W + 8*c*pitch + k, pitch, ulong2(0), true);
                    #pragma unroll
                    for (uint r = 0; r < MR; ++r) {
                        if (pass == 0)
                            simdgroup_multiply_accumulate(acc_gate[r][c], a[r], b, acc_gate[r][c]);
                        else
                            simdgroup_multiply_accumulate(acc_up[r][c], a[r], b, acc_up[r][c]);
                    }
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* C_g = (threadgroup float*)A;
    threadgroup float* C_u = C_g + BM*BN;
    #pragma unroll
    for (uint r = 0; r < MR; ++r) {
        #pragma unroll
        for (uint c = 0; c < NR; ++c) {
            uint offset = 8*r*BN + 8*c;
            simdgroup_store(acc_gate[r][c], C_g + offset, BN);
            simdgroup_store(acc_up[r][c], C_u + offset, BN);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < M*BN; i += 32)
        Out[(i / BN) * p.N + n0 + i % BN] = swiglu(C_g[i], C_u[i]);
}

#define MMA(M,N,K,S) \
kernel void iter4_fused_mma_m##M##_n##N##_k##K##_g##S( \
    FUSED_ARGS(half), uint group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    using Layout = Scratch<M,N,K>; \
    threadgroup half4 scratch[S * Layout::size / 4]; \
    fused_mma<M,N,K>(X,Wg_codes,Wg_affine,Wu_codes,Wu_affine,Out,p, \
        (threadgroup half*)scratch + sg * Layout::size,(group * S + sg)*N,lane); \
}
#define MMA_SG(M,N,K) MMA(M,N,K,1) MMA(M,N,K,2) MMA(M,N,K,4)
#define MMA_SET(M) MMA_SG(M,16,32) MMA_SG(M,16,64) MMA_SG(M,32,32) MMA_SG(M,32,64)
MMA_SET(4)
MMA_SET(8)
MMA_SET(16)
