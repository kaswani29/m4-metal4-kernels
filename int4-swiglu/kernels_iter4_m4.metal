#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#include "iter3_tiles.metalh"

template<int M, int BN, int BK>
inline void fused_tensor(device half* X,
                         device const uint4* Wg_codes, device const half2* Wg_affine,
                         device const uint4* Wu_codes, device const half2* Wu_affine,
                         device half* Out, constant GemmParams& p,
                         threadgroup half* W, uint n0, uint lane) {
    using Dims = dextents<int32_t, 2>;
    auto A = tensor<device half, Dims, tensor_inline>(X, Dims(int(p.K), M));
    auto B = tensor<threadgroup half, Dims, tensor_inline>(W, Dims(BK, BN));
    auto C = tensor<device half, Dims, tensor_inline>(Out, Dims(int(p.N), M));
    auto tB = B.slice(0, 0);
    auto tC = C.slice(int(n0), 0);

    constexpr auto desc = matmul2d_descriptor(
        M, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using Left = decltype(A.slice(0, 0));
    using Right = decltype(tB);
    auto cGate = op.template get_destination_cooperative_tensor<Left, Right, float>();
    auto cUp = op.template get_destination_cooperative_tensor<Left, Right, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            cGate[i] = 0.0f;
            cUp[i] = 0.0f;
        }
    }
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        auto tA = A.slice(int(k0), 0);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        stage_weights<BN,BK,32,BK,false>(Wg_codes,Wg_affine,W,n0,k0,p.K,lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cGate);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        stage_weights<BN,BK,32,BK,false>(Wu_codes,Wu_affine,W,n0,k0,p.K,lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cUp);
    }
    // Match the cooperative store's element type to the half output slice.
    // Only the final SwiGLU result is rounded. No intermediate memory tile.
    auto cOut = op.template get_destination_cooperative_tensor<Left, Right, half>();
    #pragma unroll
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            float g = cGate[i];
            cOut[i] = half((g / (1.0f + exp(-g))) * cUp[i]);
        }
    }
    cOut.store(tC);
}

#define FUSED_MPP(M,N,K) \
kernel void iter4_fused_m4_m##M##_n##N##_k##K##_g1( \
    device half* X [[buffer(0)]], \
    device const uint4* Wg_codes [[buffer(1)]], device const half2* Wg_affine [[buffer(2)]], \
    device const uint4* Wu_codes [[buffer(3)]], device const half2* Wu_affine [[buffer(4)]], \
    device half* Out [[buffer(5)]], constant GemmParams& p [[buffer(6)]], \
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half4 W[N*K/4]; \
    fused_tensor<M,N,K>(X,Wg_codes,Wg_affine,Wu_codes,Wu_affine,Out,p, \
        (threadgroup half*)W,group*N,lane); \
}
#define FUSED_SET(M,N) FUSED_MPP(M,N,32) FUSED_MPP(M,N,64)
FUSED_SET(8,16)
FUSED_SET(8,32)
FUSED_SET(16,16)
FUSED_SET(16,32)
