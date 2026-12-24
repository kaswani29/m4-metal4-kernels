#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "iter3_tiles.metalh"

// L lanes per output, 32/L adjacent outputs per strip. All 32 lanes
// issue adjacent uint4 loads even when L < 32. Each half group gets
// one affine correction. No FP16 products of the large lifted values.
template <uint S, uint L, bool FOLD, uint UNROLL>
inline void decode(device const Eight* X, device const uint4* codes,
                   device const half2* affine, device half* Y,
                   constant GemmParams& p, uint simd, uint lane) {
    constexpr uint rows = 32 / L;
    uint n0 = simd * (S * rows);
    uint tiles = p.K / (32 * L);
    uint base = (n0 / 32) * p.K + (n0 % 32) * L + lane;
    float sums[S] = {};
    // Clang's partial unroll emits the epilogue for 5/15 full-width tiles.
    #pragma clang loop unroll_count(UNROLL)
    for (uint t = 0; t < tiles; ++t) {
        uint index = base + t * (32 * L);
        uint4 q[S];
        half2 sz[S];
        #pragma unroll
        for (uint s = 0; s < S; ++s) {
            q[s] = codes[index + 32 * s];
            sz[s] = affine[index / 2 + 16 * s];
        }

        float4 xs = 0.0f;
        float4 qx[S] = {};
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            Eight x = X[(t * L + lane % L) * 4 + j];
            float4 a = float4(x.lo), b = float4(x.hi);
            xs += a + b;
            #pragma unroll
            for (uint s = 0; s < S; ++s) {
                uint w = q[s][j];
                qx[s] = fma(a, float4(lift4<FOLD>(w)), qx[s]);
                qx[s] = fma(b, float4(lift4<FOLD>(w >> 8)), qx[s]);
            }
        }
        float xlo = xs.x + xs.y, xhi = xs.z + xs.w;
        float xsum = xlo + xhi;
        float correction = FOLD ? fma(1024.0f, xlo, 64.0f * xhi) : 0.0f;
        #pragma unroll
        for (uint s = 0; s < S; ++s) {
            float4 v = qx[s];
            float qsum = ((v.x + v.y) + (v.z + v.w)) - correction;
            sums[s] += fma(float(sz[s].x), qsum, float(sz[s].y) * xsum);
        }
    }
    #pragma unroll
    for (uint s = 0; s < S; ++s) {
        float value = sums[s];
        if (L == 32) {
            value = simd_sum(value);
        } else {
            #pragma unroll
            for (ushort delta = L / 2; delta > 0; delta >>= 1)
                value += simd_shuffle_xor(value, delta);
        }
        if (lane % L == 0) Y[n0 + s * rows + lane / L] = half(value);
    }
}

#define DECODE(S,L,F,U) \
kernel void iter3_decode_s##S##_l##L##_f##F##_u##U( \
    device const Eight* X [[buffer(0)]], device const uint4* codes [[buffer(1)]], \
    device const half2* affine [[buffer(2)]], device half* Y [[buffer(4)]], \
    constant GemmParams& p [[buffer(5)]], uint gid [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    decode<S,L,F,U>(X, codes, affine, Y, p, gid / 32, lane); \
}
#define DECODE_PAIR(S,L,U) DECODE(S,L,0,U) DECODE(S,L,1,U)
#define DECODE_SET(L,U) DECODE_PAIR(2,L,U) DECODE_PAIR(4,L,U) DECODE_PAIR(8,L,U)
DECODE_SET(32,1)
DECODE_SET(32,2)
DECODE_SET(16,1)
DECODE_SET(16,2)
DECODE_SET(8,1)
DECODE_SET(8,2)

// Each SIMD group owns one BN-wide output and one private scratch slice.
// The largest 8 x 32 x 64 configuration fits exactly 32 KiB without padding.
template <uint BN, uint BK, uint SG, bool TRANSPOSE>
struct Tile {
    static constexpr constant uint pad = SG * BN * BK == 16384 ? 0 : 8;
    static constexpr constant uint stride = (TRANSPOSE ? BN : BK) + pad;
    static constexpr constant uint size = (TRANSPOSE ? BK : BN) * stride;
};

template <uint M, uint BN, uint BK, uint STRIDE, bool TRANSPOSE>
inline void mma(device const half* X, device const uint4* codes,
                device const half2* affine, device half* Y,
                constant GemmParams& p, threadgroup half* W,
                uint n0, uint lane) {
    constexpr uint MR = M == 16 ? 2 : 1, NR = BN / 8;
    simdgroup_float8x8 acc[MR][NR];
    #pragma unroll
    for (uint r = 0; r < MR; ++r) {
        #pragma unroll
        for (uint c = 0; c < NR; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // Finish all reads before any lane overwrites the previous tile.
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 paddedA[M == 4 ? BK/8 : 1];
        if (M == 4) {
            // Stage 4 real rows and 4 zero rows, then retain A in registers
            // so that even the 32 KiB case can reuse this storage for W.
            constexpr uint pitch = BK + 8;
            #pragma unroll
            for (uint i = lane; i < 8 * BK / 4; i += 32) {
                uint m = i / (BK / 4), k = (i * 4) % BK;
                half4 x = half4(0.0h);
                if (m < 4) x = *(device const half4*)(X + m * p.K + k0 + k);
                *(threadgroup half4*)(W + m * pitch + k) = x;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0; j < BK/8; ++j)
                simdgroup_load(paddedA[j], W + 8*j, pitch);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        stage_weights<BN,BK,32,STRIDE,TRANSPOSE>(codes, affine, W, n0, k0, p.K, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0; k < BK; k += 8) {
            simdgroup_half8x8 a[MR];
            #pragma unroll
            for (uint r = 0; r < MR; ++r) {
                if (M == 4) a[r] = paddedA[k/8];
                else simdgroup_load(a[r], X + 8*r * p.K + k0 + k, p.K);
            }
            #pragma unroll
            for (uint c = 0; c < NR; ++c) {
                simdgroup_half8x8 b;
                uint offset = TRANSPOSE ? k * STRIDE + 8*c : 8*c * STRIDE + k;
                simdgroup_load(b, W + offset, STRIDE, ulong2(0), !TRANSPOSE);
                #pragma unroll
                for (uint r = 0; r < MR; ++r)
                    simdgroup_multiply_accumulate(acc[r][c], a[r], b, acc[r][c]);
            }
        }
    }
    // BK >= 32 leaves room for all 16 rows of FP32 output per group.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* C = (threadgroup float*)W;
    #pragma unroll
    for (uint r = 0; r < MR; ++r) {
        #pragma unroll
        for (uint c = 0; c < NR; ++c)
            simdgroup_store(acc[r][c], C + 8*r * BN + 8*c, BN);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < M * BN; i += 32)
        Y[(i / BN) * p.N + n0 + i % BN] = half(C[i]);
}

#define MMA(M,N,K,S,T) \
kernel void iter3_mma_m##M##_n##N##_k##K##_g##S##_t##T( \
    device const half* X [[buffer(0)]], device const uint4* codes [[buffer(1)]], \
    device const half2* affine [[buffer(2)]], device half* Y [[buffer(4)]], \
    constant GemmParams& p [[buffer(5)]], uint group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    using Layout = Tile<N,K,S,T>; \
    threadgroup half4 scratch[S * Layout::size / 4]; \
    mma<M,N,K,Layout::stride,T>(X, codes, affine, Y, p, \
        (threadgroup half*)scratch + sg * Layout::size, (group * S + sg) * N, lane); \
}
#define MMA_PAIR(M,N,K,S) MMA(M,N,K,S,0) MMA(M,N,K,S,1)
#define MMA_SG(M,N,K) MMA_PAIR(M,N,K,1) MMA_PAIR(M,N,K,2) MMA_PAIR(M,N,K,4) MMA_PAIR(M,N,K,8)
#define MMA_SET(M) MMA_SG(M,16,32) MMA_SG(M,16,64) MMA_SG(M,32,32) MMA_SG(M,32,64)
MMA_SET(4)
MMA_SET(8)
MMA_SET(16)
