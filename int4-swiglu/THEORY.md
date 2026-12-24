# Apple M4 Metal 4 INT4 Quantized GEMV / Batched Verify — Hardware Ceilings & Roofline (`THEORY.md`)

## 1. Measured Apple M4 Hardware Ceilings (macOS 26.5.2, AC Power, 24 GB Unified Memory)
Measured with `m4_ceilings.mm` (incompressible PRNG `MTLResourceStorageModeShared` 512 MiB buffers, 20 interleaved runs after 6 warmups; GPU timestamps `GPUEndTime - GPUStartTime`):

| Metric | Min | Median | Notes |
|---|---:|---:|---|
| Theoretical LPDDR5X-7500 Spec | 120.00 GB/s | 120.00 GB/s | SoC-wide 128-bit bus |
| **Real GPU Read-Only Stream (`uint4x4`, 512 MiB, batched P0)** | **102.28 GB/s** | **88.05 GB/s** | Single-dispatch min: `100.52–105.28 GB/s`, med: `88.90 GB/s` |
| Real GPU Copy (`uint4`, 1024 MiB RW) | 87.36 GB/s | 79.00 GB/s | Blit copy: `88.53 GB/s` min, `80.87 GB/s` med |
| **Real FP16 GEMM Peak (`4096^3`, MPS)** | **3.71 TFLOPS** | **3.62 TFLOPS** | `37.087 ms` min / `37.981 ms` med |
| **Real FP16 GEMM Peak (`4096^3`, Metal 4 `matmul2d`)** | **3.64 TFLOPS** | **3.62 TFLOPS** | `MTLLanguageVersion4_0` + `MetalPerformancePrimitives` natively supported (`MTLGPUFamilyMetal4 = 1`) |

- **Ridge Point (Real M4 Read BW vs FP16 Peak):** `3710 GFLOP/s / 102.28 GB/s = 36.27 FLOP/byte` (vs 120 GB/s spec: `30.92 FLOP/byte`).

## 2. Quantization Format (Standard Affine INT4, Group Size G = 64)
Matches MLX 4-bit / standard affine INT4 LLM quantization:
- Packed weights `W_q`: `uint32_t` holding 8 x 4-bit unsigned nibbles (`0..15`), row-major `[N, K/8]` (or tile-packed in later iterations).
- Per-group scale `S`: `half` `[N, K/64]`.
- Per-group zero-point / bias `Z`: `half` `[N, K/64]`.
- Dequantization equation: `w = fma(half(q), s, z)` where `q in {0..15}`.
- **Bytes per weight:** `0.5 + 4/64 = 0.5625 B/weight` (`4.50 bits/weight`).

## 3. Target Layer Shapes & Theoretical 100% Ceilings
Target MLP shapes (Muse-Glimmer-1.5-30B / dense 5120-hidden FFN):
- **Gate / Up projection:** `K = 5120, N = 15360` -> `78,643,200` weights -> `44,236,800 B` (`44.237 MB`).
- **Down projection:** `K = 15360, N = 5120` -> `78,643,200` weights -> `44,236,800 B` (`44.237 MB`).
- **Fused Gate+Up+SwiGLU:** `2 x 44.237 MB = 88.474 MB` weights + `X` (read once) + `Out` (written once), eliminating `2 x M x 15360 x 2B` intermediate write + read + 2 kernel launches.

| Shape | M | Total Bytes (MB) | FLOPs (GFLOP) | Arith. Intensity (FLOP/B) | Regime on M4 | 100% Real BW Ceiling (`102.28 GB/s`) | 100% Spec BW Ceiling (`120 GB/s`) | FP16 Compute Ceiling (`3.71 TFLOPS`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `5120x15360` or `15360x5120` | 1 | 44.278 | 0.157 | 3.55 | Memory-bound | **0.433 ms** | 0.369 ms | 0.042 ms |
| `5120x15360` or `15360x5120` | 8 | 44.564 | 1.258 | 28.24 | Memory-bound (near ridge!) | **0.436 ms** | 0.371 ms | 0.339 ms |
| `5120x15360` or `15360x5120` | 16 | 44.892 | 2.517 | 56.06 | **Compute-bound** | 0.439 ms | 0.374 ms | **0.678 ms** |
| Fused Gate+Up+SwiGLU (`5120x15360`) | 1 | 88.515 | 0.315 | 3.55 | Memory-bound | **0.865 ms** | 0.738 ms | 0.085 ms |
| Fused Gate+Up+SwiGLU (`5120x15360`) | 8 | 88.801 | 2.517 | 28.34 | Memory-bound (near ridge!) | **0.868 ms** | 0.740 ms | 0.678 ms |
| Fused Gate+Up+SwiGLU (`5120x15360`) | 16 | 89.129 | 5.033 | 56.47 | **Compute-bound** | 0.871 ms | 0.743 ms | **1.357 ms** |

## 4. Key Architectural Hypothesis for Hill-Climb
1. **At `M=1` (Decode):** Throughput is limited by DRAM read coalescing, memory-level parallelism (outstanding cache lines per SIMD group), and avoiding scalar register pressure / bank conflicts. Pre-packed SIMD-aligned tiles + `uint4` (128-bit) coalesced loads + multi-row warp-reduced decode should push close to the `~102 GB/s` real M4 read ceiling.
2. **At `M=8` (Width-8 Verify):** Arithmetic intensity (`28.2 FLOP/B`) approaches M4's ridge point (`36.3 FLOP/B`). Scalar FMA loops cannot keep up with 100 GB/s dequant + MAC throughput (scalar FP32/FP16 ALU stalls behind ~100 GB/s weight stream!). Switching to `simdgroup_half8x8` (`simdgroup_multiply_accumulate`) or Metal 4 `mpp::tensor_ops::matmul2d` + branchless FP16 bit-lift (`0x5400` / `0x6400` trick) should dramatically unlock `M=8` and `M=16` throughput!
3. **Fused Gate+Up+SwiGLU:** Eliminates intermediate DRAM round-trips (`1.23 MB` at `M=8`, `2.46 MB` at `M=16`), shares `X` loads across Gate and Up in registers/threadgroup memory, and eliminates 2 kernel dispatch barriers per transformer layer.
