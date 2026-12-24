#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#include "iter3_tiles.metalh"

// The one-SIMD-group kernels own a whole tile. Only the four-group
// kernels need to synchronize across SIMD groups.
template <int SG>
inline void tile_barrier() {
    if (SG == 1) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <int M, int BN, int BK, int SG, typename Scope>
inline void tensor_gemm(device half* X, device const uint4* codes,
                        device const half2* affine, device half* Y,
                        constant GemmParams& p, threadgroup half* W,
                        threadgroup float* C, uint group, uint sg, uint lane) {
    uint tid = sg * 32 + lane;
    uint n0 = group * BN;
    using Dims = dextents<int32_t, 2>;
    auto A = tensor<device half, Dims, tensor_inline>(X, Dims(int(p.K), M));
    auto B = tensor<threadgroup half, Dims, tensor_inline>(W, Dims(BK, BN));
    auto tB = B.slice(0, 0);
    auto tC = tensor<threadgroup float, Dims, tensor_inline>(C, Dims(BN, M));

    // The fastest dimension of both inputs is K, so transpose the right operand.
    constexpr auto desc = matmul2d_descriptor(
        M, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, Scope> op;
    using Left = decltype(A.slice(0, 0));
    auto cT = op.template get_destination_cooperative_tensor<Left, decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        tile_barrier<SG>();
        stage_weights<BN,BK,SG*32,BK,false>(codes, affine, W, n0, k0, p.K, tid);
        tile_barrier<SG>();
        auto tA = A.slice(int(k0), 0);
        op.run(tA, tB, cT);
    }
    cT.store(tC);
    tile_barrier<SG>();
    for (uint i = tid; i < M * BN; i += SG * 32)
        Y[(i / BN) * p.N + n0 + i % BN] = half(C[i]);
}

#define MPP_GEMM(M,N,K,S,SCOPE) \
kernel void iter3_m4_m##M##_n##N##_k##K##_g##S( \
    device half* X [[buffer(0)]], device const uint4* codes [[buffer(1)]], \
    device const half2* affine [[buffer(2)]], device half* Y [[buffer(4)]], \
    constant GemmParams& p [[buffer(5)]], uint group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half4 W[N*K/4]; \
    threadgroup float C[M*N]; \
    tensor_gemm<M,N,K,S,SCOPE>(X, codes, affine, Y, p, (threadgroup half*)W, C, group, sg, lane); \
}
#define MPP_SET(N,S,SCOPE) \
    MPP_GEMM(8,N,32,S,SCOPE) MPP_GEMM(8,N,64,S,SCOPE) \
    MPP_GEMM(16,N,32,S,SCOPE) MPP_GEMM(16,N,64,S,SCOPE)
// Allow the host to compile each optional tile family independently.
#if !defined(MPP_FAMILY) || MPP_FAMILY == 1
MPP_SET(16,1,execution_simdgroup)
#endif
#if !defined(MPP_FAMILY) || MPP_FAMILY == 2
MPP_SET(32,1,execution_simdgroup)
#endif
#if !defined(MPP_FAMILY) || MPP_FAMILY == 3
MPP_SET(32,4,execution_simdgroups<4>)
#endif
