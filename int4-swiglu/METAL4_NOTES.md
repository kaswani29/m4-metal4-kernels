# Apple M4 Metal 4 (`MTLLanguageVersion4_0` + `MetalPerformancePrimitives`) Verified API Notes

Verified empirically on this Mac mini (Apple M4, macOS 26.5.2, `MTLGPUFamilyMetal4 = 1`):

## 1. Compiling Metal 4 Shaders at Runtime
```objc
MTLCompileOptions* opts = [MTLCompileOptions new];
if (@available(macOS 26.0, *)) {
    opts.languageVersion = MTLLanguageVersion4_0;
}
id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
```

## 2. Headers & `tensor_inline` + `mpp::tensor_ops::matmul2d`
```metal
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
```
**Important verified quirks:**
- Do NOT put `const` inside `tensor<device half, ...>` (Apple's template rejects `tensor<device const half, ...>`). Pass `device half*` (or `threadgroup half*`) to `tensor<..., tensor_inline>`!
- Use `.slice(x, y)` on `tensor_inline` (NOT `.static_slice<...>`).
- Tensor extents are column-major / fastest-dim first: `dextents<int32_t, 2>(cols, rows)` so `A` (`M x K` row-major) is `dextents<int32_t, 2>(K, M)`, `B` (`K x N` row-major) is `dextents<int32_t, 2>(N, K)`, `C` (`M x N` row-major) is `dextents<int32_t, 2>(N, M)`.
- If `B` is transposed (`N x K` row-major, i.e., `dextents<int32_t, 2>(K, N)`), set `transpose_right = true` in `matmul2d_descriptor(tileM, tileN, tileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate)`!
- `matmul2d` can operate on `threadgroup half*` tiles (`tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>`) with `cooperative_tensor` accumulator in registers:
  ```metal
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  #pragma unroll full
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }
  // Inside K loop after dequantizing W tile into threadgroup half[32*32]:
  op.run(tA, tB, cT);
  // After K loop:
  cT.store(tC);
  ```
- Also supports `execution_simdgroup` (single simdgroup per matmul op) AND `simdgroup_half8x8` (`simdgroup_multiply_accumulate` in standard Metal 3.2/4.0).
- Measured `4096^3` FP16 peak with `matmul2d(64, 32, dynamic_extent), execution_simdgroups<4>`: **3.64 TFLOPS** (matching MPS `3.71 TFLOPS`).

## 3. Fast FP16 Bit-Lift (`lift64` / `0x5400` or `0x6400` trick)
For unsigned 4-bit nibble `q in {0..15}`:
- `half` representation of `1024.0` is `0x6400` (exponent `15+10=25`, mantissa LSB = `1.0`).
- Wait: `0x6400 | q` represents `1024.0 + q` EXACTLY as IEEE-754 FP16 (because `1024.0` has ULP = `1.0`!).
  - Wait: `(as_type<half>(ushort(0x6400u | q)) - half(1024.0h))` = exact `half(q)` for `q in 0..15`!
  - Even better: fold `-1024.0h * s` into bias! `z' = z - 1024.0 * s` -> wait: `1024 * s` is precision-safe ONLY if `z'` doesn't lose FP16 mantissa bits! With `s ~ 1e-3`, `1024 * s ~ 1.0` whereas `z ~ -7e-3`, so subtracting `1024 * s` in FP16 would lose ~7 bits of `z` precision!
  - Better: use `0x5400` (`64.0h`? No, `0x5400` has exponent `21 = 15+6` -> `64.0`, ULP = `64/1024 = 1/16`! For `q` shifted left by 4 bits: `ushort(0x5400u | (q << 4))` = `64.0 + q`? Wait: `64.0` has 10 mantissa bits, LSB = `2^(6-10) = 2^-4 = 1/16`, so `q << 4` adds `q * 16 * (1/16) = q`! And `0x5400 | (q << 4)` = `64.0 + q` EXACTLY, OR even better `0x4C00` = `16.0` where LSB = `2^(4-10) = 2^-6`, so `q << 6` gives `16.0 + q` EXACTLY, and `fma(as_type<half>(0x6400u | q), s, z_adj)` vs `(as_type<half>(0x6400u | q) - 1024.0h) * s + z` or `(as_type<half>(0x5400u | (q << 4)) - 64.0h)`! Even simpler: in `half4` / `ushort4` vector ALU, `as_type<half4>(ushort4(0x6400u) | q4) - half4(1024.0h)` executes in 2 single-cycle FP16 vector instructions with ZERO integer-to-float conversion instructions AND exact bit-for-bit equality to `half(q)` for all `q in 0..15`!
  - And for `q` at bits `4..7` of a byte (`(byte & 0xF0)`), `ushort(0x5400u | (byte & 0xF0u))` = `64.0 + q_hi` directly with ZERO right-shift!! Look how clean that is:
    - Low nibble: `q_lo = byte & 0x0Fu` -> `as_type<half>(ushort(0x6400u | q_lo)) - 1024.0h` (or `(byte & 0x0F)` + `0x6400` -> `1024 + q_lo`, then `- 1024.0h`).
    - High nibble: `q_hi_shifted = byte & 0xF0u` -> `as_type<half>(ushort(0x5400u | q_hi_shifted)) - 64.0h` (ZERO shift!).
    - Even better with `uint` (8 nibbles = 32 bits):
      - `u0 = (w & 0x000F000Fu) | 0x64006400u` -> `as_type<half2>(u0) - half2(1024.0h)` gives `(q0, q4)` in 1 mask + 1 OR + 1 half2 sub!
      - `u1 = (w & 0x00F000F0u) | 0x54005400u` -> `as_type<half2>(u1) - half2(64.0h)` gives `(q1, q5)` in 1 mask + 1 OR + 1 half2 sub!
      - `u2 = ((w >> 8) & 0x000F000Fu) | 0x64006400u` -> `as_type<half2>(u2) - half2(1024.0h)` gives `(q2, q6)`!
      - `u3 = ((w >> 8) & 0x00F000F0u) | 0x54005400u` -> `as_type<half2>(u3) - half2(64.0h)` gives `(q3, q7)`!
    - That unpacks 8 nibbles into 4 `half2`s with **1 shift, 4 ANDs, 4 ORs, 4 half2 subs** (ZERO int-to-float conversions!) AND is bit-exact for all `q in 0..15`!
    - Even better: if offline packing interleaves nibbles as `(q0, q2, q4, q6)` / `(q0, q4, q1, q5...)` so `u0` gives `(q0, q1)`, `u1` gives `(q2, q3)`, `u2` gives `(q4, q5)`, `u3` gives `(q6, q7)`, then you get contiguous `half2` pairs directly with ZERO lane shuffling!
