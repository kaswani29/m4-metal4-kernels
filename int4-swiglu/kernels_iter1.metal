#include <metal_stdlib>
using namespace metal;

struct GemmParams {
    uint M;
    uint N;
    uint K;
};

// Iter 1: Clean-room baseline row-major INT4 affine dequantization (G=64)
// Naive scalar/vector row-major kernel: 1 thread per (m, n) output element.
kernel void iter1_int4_gemm_rowmajor(
    device const half* X [[buffer(0)]],
    device const uint* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device const half* Z [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    if (n >= p.N || m >= p.M) return;

    uint K = p.K;
    uint K8 = K >> 3;
    uint KG = K >> 6;
    device const half* xrow = X + m * K;
    device const uint* wrow = Wq + n * K8;
    device const half* srow = S + n * KG;
    device const half* zrow = Z + n * KG;

    float acc = 0.0f;
    for (uint g = 0; g < KG; ++g) {
        float sc = float(srow[g]);
        float zb = float(zrow[g]);
        uint k_base = g << 6;
        uint w_base = g << 3;
        for (uint w = 0; w < 8; ++w) {
            uint packed = wrow[w_base + w];
            uint kb = k_base + (w << 3);
            for (uint b = 0; b < 8; ++b) {
                float q = float((packed >> (b * 4)) & 0xFu);
                acc = fma(float(xrow[kb + b]), fma(q, sc, zb), acc);
            }
        }
    }
    Y[m * p.N + n] = half(acc);
}

// Clean-room elementwise SwiGLU kernel for separate Gate + Up + SwiGLU baseline
kernel void elementwise_swiglu(
    device const half* G [[buffer(0)]],
    device const half* U [[buffer(1)]],
    device half* Out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count) return;
    float g = float(G[gid]);
    float u = float(U[gid]);
    float silu = g / (1.0f + exp(-g));
    Out[gid] = half(silu * u);
}
