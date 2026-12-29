// Copyright (c) PyPTO Contributors.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dsv41_k7/draft_if.hpp>

namespace dsv41_k7::runtime {

// Wave 9C LM Head layout (N=128/64/32, K=256 = 2x K=128):
//   - 118 tiles of N=128 (cols 0..15103)
//   - 10 tiles of N=64   (cols 15104..15743)
//   - 13 tiles of N=32   (cols 15744..16159)
// Each tile is packed into 20 contiguous K=256 slabs composed of two
// back-to-back K=128 NZ sub-panels [N/16, 8, 16, 16] (64 KiB for N=128,
// 32 KiB for N=64, 16 KiB for N=32). Total byte size matches 1017 bank exact.
inline constexpr int kHeadV2N128Tiles = 118;
inline constexpr int kHeadV2N64Tiles = 10;
inline constexpr int kHeadV2N32Tiles = 13;
inline constexpr int kHeadV2N128Cols = kHeadV2N128Tiles * 128;              // 15104
inline constexpr int kHeadV2N64Cols = kHeadV2N128Cols + kHeadV2N64Tiles * 64; // 15744
inline constexpr int kHeadV2PanelK = 256;
inline constexpr int kHeadV2SubK = 128;
static_assert(kHeadV2N64Cols + kHeadV2N32Tiles * 32 == draft::kVocabPerRank);
static_assert(kHiddenSize % kHeadV2PanelK == 0 && kHeadV2PanelK == 2 * kHeadV2SubK);

// Transform one N tile (columns in {128, 64, 32}) from NZ [N/16, D/16, 16, 16]
// to [D/256, 2, N/16, 128/16, 16, 16]. Every memcpy copies a contiguous 4 KiB
// (128 x 16 BF16) NZ sub-slab.
inline void pack_head_tile_k256(const std::byte* nz, uint8_t* packed, int columns)
{
    constexpr size_t slab_stride = kHiddenSize * draft::kHeadFractal * sizeof(uint16_t);
    constexpr size_t sub_segment = kHeadV2SubK * draft::kHeadFractal * sizeof(uint16_t);
    const int slabs = columns / draft::kHeadFractal;
    constexpr int total_subs = kHiddenSize / kHeadV2SubK;  // 40
    for (int sub = 0; sub < total_subs; ++sub) {
        for (int slab = 0; slab < slabs; ++slab) {
            std::memcpy(packed + (sub * slabs + slab) * sub_segment,
                        nz + slab * slab_stride + sub * sub_segment, sub_segment);
        }
    }
}

// Legacy helper kept for source compatibility.
inline void pack_head_tile(const std::byte* nz, uint8_t* packed, int columns)
{
    pack_head_tile_k256(nz, packed, columns);
}

}  // namespace dsv41_k7::runtime
