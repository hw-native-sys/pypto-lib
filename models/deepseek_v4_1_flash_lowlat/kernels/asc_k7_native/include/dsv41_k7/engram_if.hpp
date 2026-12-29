#pragma once
#include <stdint.h>

#include "config.hpp"

namespace dsv41_k7::engram {

inline constexpr int kBanks = 2;
inline constexpr int kFeatures = 24;
inline constexpr int kFeatureWidth = 256;
inline constexpr int kWidth = kFeatures * kFeatureWidth;
inline constexpr int kGroupWidth = 32;
inline constexpr int kScaleBytes = kFeatureWidth / kGroupWidth;
inline constexpr int32_t kBankRows[kBanks] = {384006168, 384016682};
inline constexpr int32_t kShardRows = (kBankRows[1] + kTpWorldSize - 1) / kTpWorldSize;
inline constexpr uint64_t kTotalShardRows = kBanks * uint64_t{kShardRows};
inline constexpr uint64_t kPayloadStart = (kTotalShardRows * kScaleBytes + 63) / 64 * 64;
inline constexpr uint64_t kSlabBytes = (kPayloadStart + kTotalShardRows * kFeatureWidth + 4095) / 4096 * 4096;
static_assert(kSlabBytes == 25345101824);

struct RowLocation {
    int32_t owner;
    uint64_t payload;
    uint64_t scale_page;
    int32_t scale_lane;
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr RowLocation locate(int bank, int32_t id)
{
    if (bank < 0 || bank >= kBanks || id < 0 || id >= kBankRows[bank]) return {-1, 0, 0, 0};
    const int owner = id / kShardRows;
    const uint64_t row = uint64_t{static_cast<uint32_t>(bank)} * kShardRows + id % kShardRows;
    return {owner, kPayloadStart + row * kFeatureWidth, (row / 4) * 32,
            static_cast<int32_t>(row % 4) * kScaleBytes};
}

struct alignas(64) ShardBases {
    // Peer-visible read-only slab addresses in logical owner order.
    uint64_t base[kTpWorldSize];
};
static_assert(sizeof(ShardBases) == 64);

struct LookupArgs {
    uint64_t shard_bases;
    uint64_t hashes;
    uint64_t active_rows;
    uint64_t payload;
    uint64_t scales;
    uint64_t faults;
    uint32_t bank;
    uint32_t reserved;
};
static_assert(sizeof(LookupArgs) == 56);

struct LayerPacket {
    uint64_t lookup;
    uint64_t exchange;
    uint64_t epoch_base;
};
static_assert(sizeof(LayerPacket) == 24);

#ifdef __CCE_AICORE__
__aicore__ void prepare_layer_lookup(const __gm__ LayerPacket &packet, int cluster, int role);
__aicore__ void prepare_layer_projection(const __gm__ LayerPacket &packet);
__aicore__ void finish_layer(const __gm__ LayerPacket &packet);
#endif

}  // namespace dsv41_k7::engram
