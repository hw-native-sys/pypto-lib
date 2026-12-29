#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <dsv41_k7/comm_if.hpp>
#include <dsv41_k7/global_contract.hpp>
#include "target_stage_bindings.hpp"

namespace dsv41_k7::runtime {

// The Target prefix uses two symmetric windows shared by the sequential H0
// and H1 calls. Source, Engram and Draft continue to own disjoint IPC ranges.
struct alignas(128) TargetHcWindow {
    uint16_t scatter[kTpWorldSize][kStepRows][kShardedHcCols];
    uint16_t collapse[kStepRows][kHiddenSize];
    comm::HcAssembledMeta metadata;
    comm::WireTag ready[3][2 * kTpWorldSize];
    comm::WireTag retired[3][2 * kTpWorldSize];
};
static_assert(sizeof(TargetHcWindow) == 243712);

inline constexpr size_t kTargetHcWindowBytes = 2 * sizeof(TargetHcWindow);

struct TargetHcLocal {
    uint64_t producer;       // BF16 [S][5120]
    uint64_t residual_in;    // FP32 [S][4][640]
    uint64_t residual_out;   // FP32 [S][4][640]
    uint64_t collapse;       // BF16 [S][640]
    uint64_t coefficients_pre;
    uint64_t coefficients_post;
    uint64_t coefficients_mix;
    uint64_t next_weight;    // rank-owned [24][4][640]
    uint64_t compact_meta;   // local HcCompactMeta, written by the post and Cube roles
    uint64_t scratch;
};

struct TargetHcEpoch {
    uint32_t bank;
    uint32_t current;
    uint32_t previous;
};

// Count only calls that actually use this bank pair. A boundary kept on
// RingPull cannot be counted on these banks.
inline constexpr TargetHcEpoch target_hc_epoch_for_ordinal(uint32_t ordinal)
{
    if (ordinal >= GlobalRingContract::epoch_limit)
        throw std::invalid_argument("Target HC640 epoch exceeds the HC640 epoch range");
    const auto current = ordinal + 1;
    return {ordinal % 2, current, current > 2 ? current - 2 : 0};
}

// target_epoch uses the same 1-based layer epoch preserved by Accept/Commit.
// This mapping is for both handoffs at every layer.
inline constexpr TargetHcEpoch target_hc_epoch(uint32_t target_epoch, uint32_t layer, bool ffn)
{
    if (!target_epoch || target_epoch % kTargetLayers != 1 || layer >= kTargetLayers ||
        target_epoch > GlobalRingContract::target_epoch_limit - kTargetLayers)
        throw std::invalid_argument("Invalid Target layer epoch for HC640");
    return target_hc_epoch_for_ordinal(target_hc_generation(target_epoch, layer, ffn) - 1);
}

inline comm::FusedHc640Packet bind_target_hc_direct(
    const std::array<uint64_t, kTpWorldSize> &peer_bases, uint32_t rank, uint32_t bank,
    size_t window_offset, size_t mutable_bytes, const TargetHcLocal &local)
{
    if (rank >= kTpWorldSize || bank >= GlobalRingContract::hc640_bank_count || window_offset % alignof(TargetHcWindow) ||
        window_offset > mutable_bytes || kTargetHcWindowBytes > mutable_bytes - window_offset)
        throw std::invalid_argument("Invalid symmetric window for the Target HC640 banks");
    for (const auto addr : {local.producer, local.residual_in, local.residual_out, local.collapse,
                             local.coefficients_pre, local.coefficients_post, local.coefficients_mix,
                             local.next_weight, local.compact_meta, local.scratch}) {
        if (!addr || addr % 64) throw std::invalid_argument("Missing or unaligned Target HC640 device address");
    }
    if (local.scratch % 128 || local.compact_meta % 128 ||
        local.compact_meta > std::numeric_limits<uint64_t>::max() - sizeof(comm::HcCompactMeta))
        throw std::invalid_argument("Invalid Target HC640 scratch or metadata layout");

    comm::FusedHc640Packet packet{};
    packet.rank = rank;
    packet.metadata_layout = comm::HcMetadataLayout::kAssembledSplitGm;
    packet.scatter.source = local.producer;
    packet.collapse.source = local.collapse;
    packet.metadata.source = local.compact_meta;
    constexpr size_t tags = sizeof(TargetHcWindow::ready[0]);
    for (uint32_t peer = 0; peer < peer_bases.size(); ++peer) {
        const auto base = peer_bases[peer];
        if (!base || base % alignof(TargetHcWindow) ||
            base > std::numeric_limits<uint64_t>::max() - mutable_bytes ||
            std::find(peer_bases.begin(), peer_bases.begin() + peer, base) != peer_bases.begin() + peer)
            throw std::invalid_argument("Invalid imported peer window for Target HC640");
        const auto window = base + window_offset + bank * sizeof(TargetHcWindow);
        const auto ready = window + offsetof(TargetHcWindow, ready);
        const auto retired = window + offsetof(TargetHcWindow, retired);
        packet.scatter.peer[peer] = {window + offsetof(TargetHcWindow, scatter), ready, retired};
        packet.collapse.peer[peer] = {window + offsetof(TargetHcWindow, collapse), ready + tags, retired + tags};
        packet.metadata.peer[peer] = {window + offsetof(TargetHcWindow, metadata), ready + 2 * tags, retired + 2 * tags};
    }
    const auto assembled = packet.metadata.peer[rank].payload;
    const auto compact = local.compact_meta;
    packet.hc = {
        packet.scatter.peer[rank].payload, local.residual_in, local.residual_out, local.collapse,
        compact + offsetof(comm::HcCompactMeta, residual_squares),
        compact + offsetof(comm::HcCompactMeta, collapse_squares),
        local.coefficients_pre, local.coefficients_post, local.coefficients_mix, local.next_weight,
        compact + offsetof(comm::HcCompactMeta, projection), comm::HcPhase::kPost,
    };
    packet.scratch = local.scratch;
    packet.next_parts = assembled + offsetof(comm::HcAssembledMeta, projection);
    packet.next_residual_squares = assembled + offsetof(comm::HcAssembledMeta, residual_squares);
    packet.next_collapse_squares = assembled + offsetof(comm::HcAssembledMeta, collapse_squares);
    return packet;
}

}  // namespace dsv41_k7::runtime
