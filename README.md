# m4-metal4-kernels

Clean-room Apple M4 Metal 4 (`MTLLanguageVersion4_0` + `MetalPerformancePrimitives`) microkernels for quantized projections, grouped-query FlashAttention, and fused normalization/RoPE/Q8_1 paths.

All 4 suites pass strict independent CPU `fp64` parity checks (**2,120 / 2,120 PASS**, `0` NaN/Inf, zero offline weight repacking on GGUF paths).

## Measured Apple M4 Hardware Ceilings

Measured on Apple M4 (10-core GPU, 24 GB Unified Memory, macOS 26.5.2, AC Power) with incompressible 512 MiB `MTLResourceStorageModeShared` buffers and GPU timestamps (`GPUEndTime - GPUStartTime`):

| Ceiling | Value | Notes |
| --- | ---: | --- |
| LPDDR5X-7500 theoretical spec | 120.00 GB/s | SoC-wide 128-bit bus |
| **Read-only GPU stream (`uint4x4`, batched P0)** | **102.28 GB/s** | Min across 512 MiB sweeps (`88.05 GB/s` median) |
| Read/write blit copy (`1024 MiB`) | 88.53 GB/s | Min (`80.87 GB/s` median); compute `uint4` copy `87.36 GB/s` min |
| **FP16 GEMM peak (`4096³`, MPS)** | **3.71 TFLOPS** | `3.62 TFLOPS` median |
| **FP16 GEMM peak (`4096³`, Metal 4 `matmul2d`)** | **3.64 TFLOPS** | `3.62 TFLOPS` median (`MTLGPUFamilyMetal4 = 1`) |
| Ridge point (real RO BW vs FP16 peak) | 36.27 FLOP/B | vs `30.92 FLOP/B` at 120 GB/s spec |

## Suite Overview

| Directory | Computation | `fp64` Parity | Key M4 Results |
| --- | --- | ---: | --- |
| [`int4-swiglu/`](int4-swiglu/) | Affine INT4 (`G=64`) GEMV/Verify & fused Gate+Up+SwiGLU with FP16 bit-lift (`0x6400`/`0x5400`) and Metal 4 `matmul2d` | **410 / 410 PASS** | **92.2 GB/s** med (`104.3 GB/s` min) decode · **94.6 GB/s** min (`M=8` fused) · **3.18 TFLOPS** min (`3.14` med) fused `M=16` |
| [`gguf-quants/`](gguf-quants/) | Unmodified GGUF `Q4_K` (`144 B/256w`) & `IQ2_XXS` (`66 B/256w`) decode, register-batched verify, `simdgroup_half8x8`, and Metal 4 `matmul2d` | **582 / 582 PASS** | **90.33 GB/s** (`Q4_K M=1`, `88.3%` RO) · **72.99 GB/s** (`IQ2_XXS M=1`) · **3.063 TFLOPS** (`IQ2_XXS M=16`, `82.6%` FP16 peak) |
| [`fa-gqa/`](fa-gqa/) | GQA FlashAttention (`FP16` & `Q8_0` KV): 4-SG Split-KV decode + Metal 4 `matmul2d` / `cooperative_tensor` verify & prefill | **360 / 360 PASS** | **94.8–104.2%** RO BW decode (`106.59 GB/s` at `D=256, L=8192`) · **13.52×** decode speedup · **2.370 TFLOPS** prefill (`63.9%` peak) |
| [`fused-norm-rope/`](fused-norm-rope/) | Fused RMSNorm + RoPE (Std/NeoX `128`/`256`), RMSNorm + Q8_1 quantization, and Residual Add + RMSNorm (`f16`/`f32`) | **768 / 768 PASS** | **2.24×** median / **3.15×** max speedup (`156/160` faster) · **88.84 GB/s** phys (`86.8%` RO / `100.3%` RW blit) · **177.65 GB/s** effective |
| **Total** | | **2,120 / 2,120 PASS** | |

Raw machine-readable logs and ceiling metadata live in [`benchmarks/`](benchmarks/) and [`gguf-quants/gguf_quants_m4_results.json`](gguf-quants/gguf_quants_m4_results.json).

## Build and Run

Requires an Apple M4 Mac running **macOS 26+** with Apple Clang and the macOS 26 SDK. Shaders compile at runtime via `MTLLanguageVersion4_0` (keep each `.metal` file next to its binary or run via `make`).

```sh
make all              # build all 4 ARM64 benchmark harnesses
make int4-swiglu      # build int4-swiglu/bench_final
make gguf-quants      # build gguf-quants/bench_gguf_quants_m4
make fa-gqa           # build fa-gqa/bench_fa_m4
make fused-norm-rope  # build fused-norm-rope/bench_fused_m4

make bench-int4       # run int4-swiglu parity + hill-climb
make bench-gguf       # run gguf-quants parity + screening + 15-triple timing
make bench-fa         # run fa-gqa parity + interleaved cold-DRAM benchmark
make bench-fused      # run fused-norm-rope parity + 160-case benchmark

make clean            # remove compiled binaries and .dSYM bundles
```

---

## 1. `int4-swiglu/` — Affine INT4 (`G=64`) & Fused Gate+Up+SwiGLU

Explores four hill-climb iterations across MLP shapes `5120×15360` and `15360×5120` (`M = 1, 4, 8, 16`), comparing scalar row-major baseline (`iter1`), packed 4-bit streaming (`iter2`), interleaved SIMD/MMA (`iter3` & Metal 4 `iter3_m4`), and fused Gate+Up+SwiGLU (`iter4` & Metal 4 `iter4_m4`). See [`int4-swiglu/THEORY.md`](int4-swiglu/THEORY.md) and [`int4-swiglu/METAL4_NOTES.md`](int4-swiglu/METAL4_NOTES.md) for roofline analysis and Metal 4 `tensor_inline` / FP16 bit-lift notes.

All **410 / 410** full-shape `fp64` parity checks passed (`worst max_rel_err = 0.000723`, `worst l2_rel_err = 0.000469`, `0` NaN/Inf, all buffer guards intact).

| Shape | M | Transition | Winner Kernel | Min ms | Med ms | Eff. GB/s (min / med) | TFLOPS (min / med) | Speedup vs best ctl |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `5120×15360` | 1 | `iter2 → iter3` | `iter3_decode_s4_l16_f1_u2 SG=2` | 0.5498 | 0.6354 | 80.53 / 69.68 | 0.286 / 0.248 | 1.146× |
| `5120×15360` | 1 | `separate → iter4` | `iter4_fused_decode_s1_l8_f0_u1 SG=8` | 1.0156 | 1.1864 | 87.15 / 74.61 | 0.310 / 0.265 | 1.050× |
| `5120×15360` | 8 | `iter2 → iter3` | `iter3_mma_m8_n16_k64_g4_t0 SG=4` | 0.5158 | 0.5453 | 86.41 / 81.73 | 2.440 / 2.308 | 1.321× |
| `5120×15360` | 8 | `iter4 simd → m4` | `iter4_fused_m4_m8_n32_k32_g1 SG=1` | 0.9389 | 1.0518 | **94.58** / 84.43 | 2.680 / 2.393 | 1.315× |
| `5120×15360` | 16 | `iter2 → iter3_m4` | `iter3_m4_m16_n32_k32_g1 SG=1` | 0.8143 | 0.8225 | 55.13 / 54.58 | 3.090 / 3.060 | 2.392× |
| `5120×15360` | 16 | `separate → iter4_m4` | `iter4_fused_m4_m16_n32_k32_g1 SG=1` | 1.5847 | 1.6082 | 56.24 / 55.42 | **3.176 / 3.130** | 1.030× |
| `15360×5120` | 1 | `iter1 → iter2` | `iter2_r1_s4 SG=4` | 0.4247 | 0.4931 | **104.26** / 89.80 | 0.370 / 0.319 | 1.208× |
| `15360×5120` | 1 | `iter2 → iter3` | `iter3_decode_s2_l32_f0_u1 SG=4` | 0.4443 | 0.4805 | 99.66 / **92.15** | 0.354 / 0.327 | 1.008× |
| `15360×5120` | 8 | `iter2 → iter3` | `iter3_mma_m8_n16_k64_g1_t0 SG=1` | 0.5727 | 0.6102 | 77.81 / 73.03 | 2.197 / 2.062 | 1.367× |
| `15360×5120` | 16 | `iter2 → iter3_m4` | `iter3_m4_m16_n32_k32_g1 SG=1` | 0.8694 | 0.9128 | 51.64 / 49.18 | 2.895 / 2.757 | **3.834×** |

**Negative finding documented honestly:** For single-projection `M=8`, Metal 4 `matmul2d` (`iter3_m4_m8_n32_k32_g1`) was **slower** than `simdgroup_half8x8` (`0.810×` on `5120×15360`, `0.876×` on `15360×5120`), whereas at `M=16` and fused `M=8/16`, Metal 4 `matmul2d` consistently won (`1.06×–1.32×` faster than `simdgroup_half8x8`).

---

## 2. `gguf-quants/` — Direct Unmodified GGUF `Q4_K` & `IQ2_XXS`

Clean-room Metal 4.0 shaders consuming little-endian GGUF tensor payloads **directly with zero offline repacking or predecoded buffers**:

| Format | Bytes / 256 weights | Decode strategy |
| --- | ---: | --- |
| `Q4_K` | 144 | Aligned 128-bit loads feeding FP16 `0x6400`/`0x5400` bit-lifts with FP32 offset correction |
| `IQ2_XXS` | 66 | Two-byte-safe reads, 4 KiB threadgroup-staged FP16 codebook (`0.25h * grid`), branchless even-parity XOR sign flip (`signs = s7 \| ((popcount(s7) & 1u) << 7)`) |

All **582 / 582** FP64 parity checks passed (`worst max_rel_err = 0.000769`, `worst l2_rel_err = 0.000654`, `0` NaN/Inf, `0` guard violations). Medians below are from 15 interleaved `naive → winner → naive` cold-DRAM triples (3 weight slots × 8 dispatches/CB, 45.4–132.7 MB footprint). Metal 4 `matmul2d` won every `M = 8` and `M = 16` case for both formats.

| Format | K × N | M | Naive ms | Best Optimized Kernel | Min ms | Med ms | Speedup | Eff. GB/s | % of 102.3 | TFLOPS |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K` | 4096 × 14336 | 1 | 0.3943 | `q4k_l32_r4_s2` | 0.3217 | 0.3661 | 1.08× | **90.33** | **88.3%** | 0.321 |
| `Q4_K` | 4096 × 14336 | 4 | 1.4963 | `q4k_m4_l16_r4` | 0.6068 | 0.6224 | 2.40× | 53.31 | 52.1% | 0.755 |
| `Q4_K` | 4096 × 14336 | 8 | 3.0116 | `q4k_mpp_m8_n32_s1` | 0.6654 | 0.6959 | 4.33× | 47.89 | 46.8% | 1.350 |
| `Q4_K` | 4096 × 14336 | 16 | 6.8012 | `q4k_mpp_m16_n16_s1` | 0.8536 | 0.8881 | **7.66×** | 37.86 | 37.0% | **2.116** |
| `Q4_K` | 5120 × 15360 | 1 | 0.5767 | `q4k_l32_r4` | 0.4405 | 0.5057 | 1.14× | **87.56** | **85.6%** | 0.311 |
| `Q4_K` | 5120 × 15360 | 4 | 2.2988 | `q4k_m4_l8_r2` | 0.8520 | 0.8829 | 2.60× | 50.29 | 49.2% | 0.713 |
| `Q4_K` | 5120 × 15360 | 8 | 4.6222 | `q4k_mpp_m8_n32_s1` | 0.9810 | 1.0448 | 4.42× | 42.65 | 41.7% | 1.204 |
| `Q4_K` | 5120 × 15360 | 16 | 8.9688 | `q4k_mpp_m16_n32_s1` | 1.2017 | 1.2530 | **7.16×** | 35.83 | 35.0% | **2.008** |
| `IQ2_XXS` | 4096 × 14336 | 1 | 0.3299 | `iq2xxs_l32_r2` | 0.2058 | 0.2079 | 1.59× | **72.99** | **71.3%** | 0.565 |
| `IQ2_XXS` | 4096 × 14336 | 4 | 1.1306 | `iq2xxs_m4_l32_r2` | 0.4612 | 0.4621 | 2.45× | 33.08 | 32.3% | 1.017 |
| `IQ2_XXS` | 4096 × 14336 | 8 | 2.2229 | `iq2xxs_mpp_m8_n32_s1_k32` | 0.4356 | 0.4461 | 4.98× | 34.60 | 33.8% | **2.106** |
| `IQ2_XXS` | 4096 × 14336 | 16 | 4.4011 | `iq2xxs_mpp_m16_n32_s1_k32` | 0.6057 | 0.6135 | **7.17×** | 25.64 | 25.1% | **3.063** |
| `IQ2_XXS` | 5120 × 15360 | 1 | 0.4193 | `iq2xxs_l32_r4` | 0.2781 | 0.2799 | 1.50× | **72.58** | **70.9%** | 0.562 |
| `IQ2_XXS` | 5120 × 15360 | 4 | 1.5142 | `iq2xxs_m4_l32_r2` | 0.6141 | 0.6148 | 2.46× | 33.25 | 32.5% | 1.023 |
| `IQ2_XXS` | 5120 × 15360 | 8 | 2.9790 | `iq2xxs_mpp_m8_n32_s1_k32` | 0.6117 | 0.6287 | 4.74× | 32.77 | 32.0% | **2.001** |
| `IQ2_XXS` | 5120 × 15360 | 16 | 5.9422 | `iq2xxs_mpp_m16_n32_s1_k32` | 0.8489 | 0.8738 | **6.80×** | 23.95 | 23.4% | **2.880** |

---

## 3. `fa-gqa/` — GQA FlashAttention (`FP16` & `Q8_0` KV)

- **Decode (`M=1`):** 4-SIMD-group register-streaming Split-KV (`fa_decode_m1_fp16`, `fa_decode_m1_q8_0` + `fa_splitkv_reduce`) with `half4` query caching, disjoint key/value register lifetimes (eliminating `D=256` spills), coalesced `packed_char4` 32-bit `block_q8_0` reads (34-byte ggml ABI), `fast::exp2` online softmax, zero barriers in the KV loop, and 1 final merge barrier.
- **Verify (`M=8`) & Prefill (`M=64/128/512`):** Metal 4 `mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup>` with `cooperative_tensor` accumulators, `reduce_rows`, and in-register online softmax rescaling. Direct `device half` `tensor_inline` views skip K/V threadgroup staging on FP16; `Q8_0` reuses a single padded `(D+8)` threadgroup tile (`BK=32` for `D=128`).

> **Metal 4 Hardware Finding — `N=256` / `K=256` `matmul2d` Sub-Tile Truncation**
> Single-SIMD-group (`execution_simdgroup`) `matmul2d` on Apple M4 silently truncates `N=256` / `K=256` descriptors. Splitting `D=256` into two 128-channel sub-tiles (`qk0`/`qk1` + `O0`/`O1`) preserving original row strides resolved all `D=256` parity errors completely.

All **360 / 360** CPU `fp64` parity checks passed (`0` failed, `0` NaN/Inf) across `D={128,256}`, `L_kv={512,2048,8192}`, `M={1,8,64,128,512}` (including non-multiples and negative offsets), `gqa={4,8,16}`, and `causal={0,1}`:
- `FP16` vs CPU `fp64`: worst rel err **`2.624e-04`** (limit `< 5e-3`)
- `Q8_0` vs dequantized CPU `fp64`: worst rel err **`3.514e-04`** (limit `< 5e-3`)
- `Q8_0` vs unquantized FP16 CPU `fp64`: worst rel err **`4.461e-03`** (limit `< 2e-2`)

### Decode & Verify (causal, `H_q = 32`, RO ceiling = `102.3 GB/s`, cold-DRAM rotated 64 MiB K/V pool)

| M | D | L_kv | GQA | KV | Naive ms | Opt ms | Speedup | Opt KV GB/s | % of 102.3 |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 2048 | 4 | FP16 | 0.7420 | 0.1157 | 6.41× | 72.498 | 70.9% |
| 1 | 128 | 2048 | 4 | Q8_0 | 0.7399 | 0.0687 | 10.76× | 64.821 | 63.4% |
| 1 | 128 | 2048 | 8 | FP16 | 0.7010 | 0.0686 | 10.21× | 61.119 | 59.7% |
| 1 | 128 | 2048 | 8 | Q8_0 | 0.6405 | 0.0553 | 11.59× | 40.330 | 39.4% |
| 1 | 256 | 2048 | 4 | FP16 | 0.7264 | 0.1863 | 3.90× | 90.059 | 88.0% |
| 1 | 256 | 2048 | 4 | Q8_0 | 0.7275 | 0.1135 | 6.41× | 78.528 | 76.8% |
| 1 | 256 | 2048 | 8 | FP16 | 0.6738 | 0.1094 | 6.16× | 76.667 | 74.9% |
| 1 | 256 | 2048 | 8 | Q8_0 | 0.7233 | 0.0914 | 7.92× | 48.771 | 47.7% |
| 1 | 128 | 8192 | 4 | FP16 | 2.4326 | 0.3460 | 7.03× | **96.990** | **94.8%** |
| 1 | 128 | 8192 | 4 | Q8_0 | 2.4534 | 0.2329 | 10.53× | 76.533 | 74.8% |
| 1 | 128 | 8192 | 8 | FP16 | 2.4365 | 0.2057 | 11.84× | 81.542 | 79.7% |
| 1 | 128 | 8192 | 8 | Q8_0 | 2.4114 | 0.1783 | **13.52×** | 49.979 | 48.9% |
| 1 | 256 | 8192 | 4 | FP16 | 2.6589 | 0.6296 | 4.22× | **106.592** | **104.2%** |
| 1 | 256 | 8192 | 4 | Q8_0 | 2.9425 | 0.3925 | 7.50× | **90.842** | **88.8%** |
| 1 | 256 | 8192 | 8 | FP16 | 2.5946 | 0.3587 | 7.23× | **93.542** | **91.4%** |
| 1 | 256 | 8192 | 8 | Q8_0 | 2.7879 | 0.2833 | 9.84× | 62.924 | 61.5% |
| 8 | 128 | 2048 | 4 | FP16 | 0.6344 | 0.1945 | 3.26× | 43.129 | 42.2% |
| 8 | 128 | 2048 | 4 | Q8_0 | 0.6658 | 0.2265 | 2.94× | 19.675 | 19.2% |
| 8 | 128 | 8192 | 4 | FP16 | 2.5696 | 0.6497 | 3.96× | 51.649 | 50.5% |
| 8 | 128 | 8192 | 4 | Q8_0 | 2.6640 | 0.8685 | 3.07× | 20.525 | 20.1% |
| 8 | 128 | 8192 | 8 | FP16 | 2.5565 | 0.6130 | 4.17× | 27.369 | 26.8% |
| 8 | 128 | 8192 | 8 | Q8_0 | 2.7581 | 0.6724 | 4.10× | 13.256 | 13.0% |
| 8 | 256 | 8192 | 4 | FP16 | 2.9392 | 1.1543 | 2.55× | 58.139 | 56.8% |
| 8 | 256 | 8192 | 4 | Q8_0 | 4.8466 | 1.8337 | 2.64× | 19.442 | 19.0% |
| 8 | 256 | 8192 | 8 | FP16 | 2.7986 | 1.1974 | 2.34× | 28.023 | 27.4% |
| 8 | 256 | 8192 | 8 | Q8_0 | 4.6178 | 1.5991 | 2.89× | 11.148 | 10.9% |

### Prefill (causal, `H_q = 32`, FP16 peak = `3.71 TFLOPS`)

| M | D | L_kv | GQA | KV | Naive ms | Opt ms | Speedup | Opt TFLOPS | % of 3.71 |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 512 | 4 | FP16 | 0.6342 | 0.3094 | 2.05× | 1.629 | 43.9% |
| 64 | 128 | 512 | 4 | Q8_0 | 1.0621 | 0.4010 | 2.65× | 1.256 | 33.9% |
| 64 | 256 | 512 | 8 | FP16 | 0.9762 | 0.4695 | 2.08× | 2.146 | 57.8% |
| 64 | 256 | 512 | 8 | Q8_0 | 1.8597 | 0.6850 | 2.71× | 1.471 | 39.6% |
| 64 | 128 | 2048 | 8 | FP16 | 2.6666 | 1.1790 | 2.26× | 1.793 | 48.3% |
| 64 | 128 | 2048 | 8 | Q8_0 | 4.4315 | 1.5566 | 2.85× | 1.358 | 36.6% |
| 64 | 256 | 2048 | 8 | FP16 | 4.3697 | 2.1002 | 2.08× | 2.014 | 54.3% |
| 64 | 256 | 2048 | 8 | Q8_0 | 7.7305 | 2.7442 | 2.82× | 1.541 | 41.5% |
| 128 | 128 | 512 | 8 | FP16 | 1.1103 | 0.5349 | 2.08× | 1.758 | 47.4% |
| 128 | 128 | 512 | 8 | Q8_0 | 1.9448 | 0.7213 | 2.70× | 1.304 | 35.1% |
| 128 | 256 | 512 | 8 | FP16 | 1.7525 | 0.8012 | 2.19× | **2.348** | **63.3%** |
| 128 | 256 | 512 | 8 | Q8_0 | 3.4238 | 1.1873 | 2.88× | 1.584 | 42.7% |
| 128 | 128 | 2048 | 8 | FP16 | 5.0889 | 2.1375 | 2.38× | 1.947 | 52.5% |
| 128 | 128 | 2048 | 8 | Q8_0 | 8.6060 | 2.9359 | 2.93× | 1.418 | 38.2% |
| 128 | 256 | 2048 | 8 | FP16 | 8.4863 | 4.7096 | 1.80× | 1.767 | 47.6% |
| 128 | 256 | 2048 | 8 | Q8_0 | 15.0283 | 5.6573 | 2.66× | 1.471 | 39.7% |
| 512 | 128 | 512 | 8 | FP16 | 2.4595 | 1.1822 | 2.08× | 1.820 | 49.1% |
| 512 | 128 | 512 | 8 | Q8_0 | 4.3959 | 1.5902 | 2.76× | 1.353 | 36.5% |
| 512 | 256 | 512 | 8 | FP16 | 3.7937 | 1.8160 | 2.09× | **2.370** | **63.9%** |
| 512 | 256 | 512 | 8 | Q8_0 | 7.7351 | 2.5113 | 3.08× | 1.714 | 46.2% |
| 512 | 128 | 2048 | 8 | FP16 | 17.8873 | 6.9519 | 2.57× | **2.163** | **58.3%** |
| 512 | 128 | 2048 | 8 | Q8_0 | 30.4400 | 9.5608 | **3.18×** | 1.573 | 42.4% |

**`Q8_0` vs `FP16` tradeoff:** On memory-bound `M=1` decode (`L_kv=8192`), `Q8_0` KV delivers **1.48×–1.60× lower latency than FP16** (`0.233 ms` vs `0.346 ms` at `D=128`, `0.393 ms` vs `0.630 ms` at `D=256`). On compute-bound prefill (`M=64..512`), `Q8_0` trades ~25–30% dequant/staging overhead vs direct-device FP16 `matmul2d`, while still beating naive `Q8_0` by **2.65×–3.18×**.

---

## 4. `fused-norm-rope/` — Fused RMSNorm + RoPE / Q8_1 / Residual Add

Eliminates intermediate DRAM round-trips and dispatch barriers across `D = {2048, 4096, 5120, 8192}` and `M = {1, 8, 16, 64}` using a rotated **108 MiB** input ring (`A1 → B → A2` interleaved triples). Full per-case output is saved in [`benchmarks/fused_norm_rope_m4_results.txt`](benchmarks/fused_norm_rope_m4_results.txt).

All **768 / 768** CPU `fp64` parity checks passed (16 shapes × 160 cases, all finite; worst relative L2 error **`4.62e-04`** on Q8_1 `s`, **`3.11e-04`** on norm, **`3.09e-04`** on K, **`2.99e-04`** on Q, **`2.27e-04`** on residual).

| Kernel Family | Speedup Min | Speedup Median | Speedup Max | Notes |
| --- | ---: | ---: | ---: | --- |
| `NeoX-128` (RMSNorm + NeoX RoPE, `hd=128`) | 1.509× | **2.242×** | **3.145×** | Peaks at **88.84 GB/s** phys (`86.8%` RO / `100.3%` RW blit) & **177.65 GB/s** eff (`D=8192, M=64`) |
| `Std-128` (RMSNorm + Std RoPE, `hd=128`) | 1.747× | **2.241×** | **2.992×** | Peaks at **87.87 GB/s** phys & **175.72 GB/s** eff (`D=8192, M=64`) |
| `NeoX-256` (RMSNorm + NeoX RoPE, `hd=256`) | 1.627× | 2.134× | 2.616× | Peaks at **88.00 GB/s** phys & **175.97 GB/s** eff (`D=8192, M=64`) |
| `Std-256` (RMSNorm + Std RoPE, `hd=256`) | 1.615× | 2.076× | 2.628× | Peaks at **82.20 GB/s** phys & **164.36 GB/s** eff (`D=8192, M=64`) |
| `Q8-f32` (RMSNorm + Q8_1 quant, FP32) | 1.021× | 1.474× | 1.529× | Up to 159.25 GB/s effective (`D=4096, M=64`) |
| `Q8-f16` (RMSNorm + Q8_1 quant, FP16) | 1.034× | 1.376× | 1.622× | Up to 141.03 GB/s effective (`D=8192, M=64`) |
| `NoStore-f16` (Add + RMSNorm, no residual write) | 1.144× | 1.350× | 1.510× | Faster in all 16 cases |
| `NoStore-f32` (Add + RMSNorm, no residual write) | 1.111× | 1.292× | 1.509× | Faster in all 16 cases |
| `Add-f16` (Add + RMSNorm, store residual) | 1.055× | 1.171× | 1.351× | Faster in all 16 cases |
| `Add-f32` (Add + RMSNorm, store residual) | 0.939× | 1.096× | 1.284× | 4 regressions (`0.939×–0.999×` at `D=5120/8192, M=1/64`; `156/160` faster overall) |

## License

[MIT](LICENSE) © 2026 Krishna Aswani
