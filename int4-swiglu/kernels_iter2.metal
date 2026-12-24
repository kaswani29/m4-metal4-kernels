#include <metal_stdlib>
using namespace metal;

struct GemmParams { uint M, N, K; };
struct Eight { half4 lo, hi; };

inline Eight dequant8(uint word, half2 sz) {
    const uchar4 bytes = as_type<uchar4>(word);
    const half4 scale = half4(sz.x), bias = half4(sz.y);
    return {fma(half4(bytes & 15), scale, bias),
            fma(half4(bytes >> 4), scale, bias)};
}

// STRIPS adjacent output columns per SIMD group. Each lane owns 32 K
// elements of each strip. ROWS is the number of X rows kept in registers.
// The grid splits M only when a smaller register tile is faster.
template <uint ROWS, uint STRIPS>
inline void project(device const Eight* X, device const uint4* codes,
                    device const half2* affine, device half* Y,
                    constant GemmParams& p, uint2 group, uint lane)
{
    const uint n = group.x * STRIPS;
    const uint m = group.y * ROWS;
    const uint tiles = p.K / 1024;
    const uint base = (n / 32) * tiles * 1024 + (n % 32) * 32 + lane;
    float sums[ROWS][STRIPS] = {};

    for (uint t = 0; t < tiles; ++t) {
        const uint idx = base + 1024 * t;
        uint4 q[STRIPS];
        half2 sz[STRIPS];
        #pragma unroll
        for (uint s = 0; s < STRIPS; ++s) {
            q[s] = codes[idx + 32 * s];
            sz[s] = affine[idx / 2 + 16 * s];
        }

        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            Eight w[STRIPS];
            #pragma unroll
            for (uint s = 0; s < STRIPS; ++s) {
                w[s] = dequant8(q[s][j], sz[s]);
            }
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                const Eight x = X[(m + r) * (p.K / 8) + t * 128 + lane * 4 + j];
                #pragma unroll
                for (uint s = 0; s < STRIPS; ++s) {
                    sums[r][s] += dot(float4(x.lo), float4(w[s].lo))
                                + dot(float4(x.hi), float4(w[s].hi));
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (uint s = 0; s < STRIPS; ++s) {
            float value = simd_sum(sums[r][s]);
            if (lane == 0) Y[(m + r) * p.N + n + s] = half(value);
        }
    }
}

// Full threadgroups only. Host checks exact divisibility and SIMD width.
#define PROJECT(R,S) \
kernel void iter2_r##R##_s##S( \
    device const Eight* X [[buffer(0)]], device const uint4* codes [[buffer(1)]], \
    device const half2* affine [[buffer(2)]], device half* Y [[buffer(4)]], \
    constant GemmParams& p [[buffer(5)]], uint2 gid [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    project<R,S>(X, codes, affine, Y, p, uint2(gid.x / 32, gid.y), lane); \
}

PROJECT(1,1)
PROJECT(1,2)
PROJECT(1,4)
PROJECT(4,1)
PROJECT(4,2)
PROJECT(4,4)
PROJECT(8,1)
PROJECT(8,2)
PROJECT(8,4)
PROJECT(16,1)
PROJECT(16,2)
