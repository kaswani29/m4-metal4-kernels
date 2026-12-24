#pragma once

#include "common.h"
#include <stdexcept>

// One 32-output panel at a time. L = 32 packs a whole SIMD read per
// output, L = 16/8 pack two/four outputs per SIMD read, L = 2 keeps a whole
// 32 x G matrix tile contiguous. No duplication within any layout.
struct PackedIter3 {
    struct alignas(16) Block { uint32_t word[4]; };
    struct Affine { uint16_t scale, bias; };
    static_assert(sizeof(Block) == 16 && sizeof(Affine) == 4);
    int N, K, lanes;
    std::vector<Block> codes;   // [N/32, K/(32*L), 32, L]
    std::vector<Affine> affine; // [N/32, K/(32*L), 32, L/2]
};

// Nibbles low to high: 0 2 4 6 | 1 3 5 7. A mask on both 16-bit
// halves now yields a consecutive pair. The top byte needs one shift.
inline uint32_t interleave_iter3(uint32_t v) {
    return (v & 0xf000000fu) | ((v & 0x000000f0u) << 12)
         | ((v & 0x00000f00u) >> 4) | ((v & 0x0000f000u) << 8)
         | ((v & 0x000f0000u) >> 8) | ((v & 0x00f00000u) << 4)
         | ((v & 0x0f000000u) >> 12);
}

inline PackedIter3 pack_iter3(const QuantMatrixHost& src, int lanes = 32) {
    static_assert(QuantMatrixHost::G == 64);
    const int N = src.N, K = src.K;
    const size_t count = size_t(N) * K;
    if ((lanes != 32 && lanes != 16 && lanes != 8 && lanes != 2) ||
        N <= 0 || N % 32 || K <= 0 || K % (32 * lanes) ||
        src.wq.size() != count / 8 || src.s.size() != count / 64 ||
        src.z.size() != count / 64)
        throw std::invalid_argument("iter3 requires complete 32 x (32*lanes) tiles");

    PackedIter3 dst{N, K, lanes, {}, {}};
    dst.codes.resize(count / 32);
    dst.affine.resize(count / 64);
    size_t out = 0;
    for (int panel = 0; panel < N; panel += 32) {
        for (int k = 0; k < K; k += 32 * lanes) {
            for (int n = panel; n < panel + 32; ++n) {
                const size_t base = (size_t(n) * K + k) / 64;
                for (int g = 0; g < lanes / 2; ++g) {
                    const size_t i = base + g;
                    dst.affine[out / 2] = {src.s[i], src.z[i]};
                    for (int b = 0; b < 2; ++b) {
                        auto& block = dst.codes[out++];
                        for (int j = 0; j < 4; ++j)
                            block.word[j] = interleave_iter3(src.wq[8*i + 4*b + j]);
                    }
                }
            }
        }
    }
    return dst;
}

// Both MMA backends use 32-row panels. BK=64 reads [row][half-group],
// BK=32 reads [half-group][row] so adjacent lanes never skip a uint4.
// Affines stay [panel][K/64][row] in both cases, one per 64 weights.
inline PackedIter3 pack_iter3_mma(const QuantMatrixHost& src, int bk) {
    if (bk != 32 && bk != 64)
        throw std::invalid_argument("iter3 MMA requires BK=32 or 64");
    auto dst = pack_iter3(src, 2);
    if (bk == 32) {
        PackedIter3::Block tile[64];
        for (size_t i = 0; i < dst.codes.size(); i += 64) {
            for (int r = 0; r < 32; ++r) {
                tile[r] = dst.codes[i + 2*r];
                tile[32+r] = dst.codes[i + 2*r + 1];
            }
            std::copy_n(tile, 64, dst.codes.begin() + i);
        }
    }
    return dst;
}
