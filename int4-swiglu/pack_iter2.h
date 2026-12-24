#pragma once

#include "common.h"
#include <stdexcept>

// A 32-output panel contains 32 x 32 tiles of uint4. Each row of a tile
// is one SIMD load (512 bytes), spanning 1024 consecutive K values.
// Two adjacent lanes share the same half2 scale/bias. No padding or
// duplication: one tile costs 16 KiB of codes plus 2 KiB of metadata.
struct PackedIter2 {
    struct alignas(16) Block { uint32_t word[4]; };
    struct Affine { uint16_t scale, bias; };
    static_assert(sizeof(Block) == 16 && sizeof(Affine) == 4);
    int N, K;
    std::vector<Block> codes;   // [N/32, K/1024, 32, 32]
    std::vector<Affine> affine; // [N/32, K/1024, 32, 16]
};

inline PackedIter2 pack_iter2(const QuantMatrixHost& src) {
    static_assert(QuantMatrixHost::G == 64);
    const int N = src.N, K = src.K;
    const size_t count = size_t(N) * K;
    if (N <= 0 || N % 32 || K <= 0 || K % 1024 ||
        src.wq.size() != count / 8 || src.s.size() != count / 64 ||
        src.z.size() != count / 64)
        throw std::invalid_argument("iter2 requires complete N=32, K=1024 tiles");

    PackedIter2 dst{N, K, {}, {}};
    dst.codes.resize(count / 32);
    dst.affine.resize(count / 64);
    size_t out = 0;
    for (int panel = 0; panel < N; panel += 32) {
        for (int k = 0; k < K; k += 1024) {
            for (int n = panel; n < panel + 32; ++n) {
                const size_t base = (size_t(n) * K + k) / 64;
                for (int g = 0; g < 16; ++g) {
                    const size_t i = base + g;
                    dst.affine[out / 2] = {src.s[i], src.z[i]};
                    for (int lane = 0; lane < 2; ++lane) {
                        auto& block = dst.codes[out++];
                        for (int j = 0; j < 4; ++j) {
                            // Byte b holds q[b] and q[b+4]. Two uchar4
                            // masks now feed consecutive half4 dot products.
                            uint32_t v = src.wq[8 * i + 4 * lane + j];
                            uint32_t packed = 0;
                            for (int b = 0; b < 4; ++b) {
                                const uint32_t pair = ((v >> (4*b)) & 15u)
                                    | (((v >> (16 + 4*b)) & 15u) << 4);
                                packed |= pair << (8*b);
                            }
                            block.word[j] = packed;
                        }
                    }
                }
            }
        }
    }
    return dst;
}
