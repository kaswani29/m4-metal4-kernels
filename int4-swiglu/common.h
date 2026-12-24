#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>

static inline uint16_t float_to_half(float f) {
    __fp16 h = (__fp16)f;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline float half_to_float(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, sizeof(bits));
    return (float)h;
}

// Fast deterministic xorshift64*
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    uint32_t next_u32() { return (uint32_t)(next_u64() >> 32); }
    float next_uniform(float lo, float hi) {
        double u = (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return (float)(lo + (hi - lo) * u);
    }
};

struct QuantMatrixHost {
    int N = 0;
    int K = 0;
    static constexpr int G = 64;
    std::vector<uint32_t> wq; // [N, K/8]
    std::vector<uint16_t> s;  // [N, K/64] fp16
    std::vector<uint16_t> z;  // [N, K/64] fp16

    size_t weight_bytes() const {
        return wq.size() * sizeof(uint32_t) + s.size() * sizeof(uint16_t) + z.size() * sizeof(uint16_t);
    }

    static QuantMatrixHost make_random(int N, int K, uint64_t seed) {
        QuantMatrixHost m;
        m.N = N;
        m.K = K;
        m.wq.resize((size_t)N * (K / 8));
        m.s.resize((size_t)N * (K / G));
        m.z.resize((size_t)N * (K / G));
        Rng rng(seed);
        for (size_t i = 0; i < m.wq.size(); ++i) {
            m.wq[i] = rng.next_u32();
        }
        float inv_sqrt_k = 1.0f / std::sqrt((float)K);
        for (size_t i = 0; i < m.s.size(); ++i) {
            // Realistic weight scales so dot products have O(1) variance
            float sc = rng.next_uniform(0.05f, 0.20f) * inv_sqrt_k;
            float zb = -sc * rng.next_uniform(6.5f, 8.5f);
            m.s[i] = float_to_half(sc);
            m.z[i] = float_to_half(zb);
        }
        return m;
    }
};

static inline std::vector<uint16_t> make_random_x_f16(int M, int K, uint64_t seed) {
    std::vector<uint16_t> x((size_t)M * K);
    Rng rng(seed);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = float_to_half(rng.next_uniform(-1.5f, 1.5f));
    }
    return x;
}

// Strict CPU fp64 reference: Y[m, n] = sum_k X[m, k] * (q[n, k] * S[n, k/64] + Z[n, k/64])
static inline std::vector<double> ref_gemm_fp64(
    const std::vector<uint16_t>& X,
    const QuantMatrixHost& W,
    int M)
{
    const int N = W.N;
    const int K = W.K;
    const int K8 = K / 8;
    const int KG = K / 64;
    std::vector<double> Y((size_t)M * N, 0.0);

    // Pre-convert X to double for fast exact accumulation
    std::vector<double> Xd((size_t)M * K);
    for (size_t i = 0; i < Xd.size(); ++i) Xd[i] = (double)half_to_float(X[i]);

    for (int n = 0; n < N; ++n) {
        const uint32_t* wrow = W.wq.data() + (size_t)n * K8;
        const uint16_t* srow = W.s.data() + (size_t)n * KG;
        const uint16_t* zrow = W.z.data() + (size_t)n * KG;
        double acc[32] = {0.0};
        for (int g = 0; g < KG; ++g) {
            double sc = (double)half_to_float(srow[g]);
            double zb = (double)half_to_float(zrow[g]);
            int k_base = g * 64;
            for (int w = 0; w < 8; ++w) {
                uint32_t packed = wrow[g * 8 + w];
                for (int b = 0; b < 8; ++b) {
                    int q = (int)((packed >> (b * 4)) & 0xFu);
                    double wf = (double)q * sc + zb;
                    int k = k_base + w * 8 + b;
                    for (int m = 0; m < M; ++m) {
                        acc[m] += Xd[(size_t)m * K + k] * wf;
                    }
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            Y[(size_t)m * N + n] = acc[m];
        }
    }
    return Y;
}

static inline std::vector<double> ref_swiglu_fp64(
    const std::vector<uint16_t>& X,
    const QuantMatrixHost& Wg,
    const QuantMatrixHost& Wu,
    int M)
{
    auto G = ref_gemm_fp64(X, Wg, M);
    auto U = ref_gemm_fp64(X, Wu, M);
    std::vector<double> Out(G.size());
    for (size_t i = 0; i < G.size(); ++i) {
        double g = G[i];
        double silu_g = g / (1.0 + std::exp(-g));
        Out[i] = silu_g * U[i];
    }
    return Out;
}

struct ParityReport {
    double max_abs_err = 0.0;
    double l2_rel_err = 0.0;
    double max_rel_to_peak = 0.0;
    double max_ref_abs = 0.0;
    bool has_nan_inf = false;
    bool pass = false;
};

static inline ParityReport check_parity_f16(
    const uint16_t* got_f16,
    const std::vector<double>& ref_f64,
    double tol = 5e-3)
{
    ParityReport r;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (size_t i = 0; i < ref_f64.size(); ++i) {
        float gf = half_to_float(got_f16[i]);
        if (std::isnan(gf) || std::isinf(gf)) {
            r.has_nan_inf = true;
            continue;
        }
        double rf = ref_f64[i];
        double diff = std::abs((double)gf - rf);
        if (diff > r.max_abs_err) r.max_abs_err = diff;
        if (std::abs(rf) > r.max_ref_abs) r.max_ref_abs = std::abs(rf);
        sum_sq_err += diff * diff;
        sum_sq_ref += rf * rf;
    }
    r.l2_rel_err = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : r.max_abs_err;
    r.max_rel_to_peak = (r.max_ref_abs > 1e-6) ? (r.max_abs_err / r.max_ref_abs) : r.max_abs_err;
    r.pass = (!r.has_nan_inf) && (r.l2_rel_err < tol) && (r.max_rel_to_peak < tol);
    return r;
}

struct TimingStats {
    double min_ms = 0.0;
    double med_ms = 0.0;
    double p90_ms = 0.0;
};

static inline TimingStats compute_timing_stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    double med = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    size_t p90 = std::min(n - 1, (size_t)(n * 0.9));
    return {v.front(), med, v[p90]};
}
