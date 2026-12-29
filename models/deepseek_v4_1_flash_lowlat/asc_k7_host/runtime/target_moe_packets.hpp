#pragma once

#include <cstddef>
#include "target_rank.hpp"
#include <dsv41_k7/moe_draft_local_contract.hpp>

namespace dsv41_k7::runtime {

// Fixed storage geometry of the S=8 adaptive leaf. Draft's smaller routed
// top-k constrains live data, while the grouped leaf still scans 48 slots.
inline constexpr uint32_t kGroupedMoeSlots = dsv41_k7::PacketAbiContract::kTargetMoeRows;
inline constexpr uint32_t kGroupedMoeRows = 16;
inline constexpr uint32_t kGroupedMoePackRows = dsv41_k7::PacketAbiContract::kTargetMoePackedRows;
inline constexpr uint32_t kGroupedMoePackedBytes = dsv41_k7::PacketAbiContract::kTargetMoePackedBytes;
inline constexpr uint32_t kGroupedMoePackedScaleBytes = dsv41_k7::PacketAbiContract::kTargetMoePackedScaleBytes;
inline constexpr uint32_t kGroupedMoeFp8Stride = dsv41_k7::PacketAbiContract::kTargetMoeFp8Stride;
inline constexpr uint32_t kGroupedMoeFp8ScaleBytes = dsv41_k7::PacketAbiContract::kTargetMoeFp8ScaleBytes;

struct TargetMoeWorkspace {
    uint64_t normalized;
    uint64_t payload;
    uint64_t scales;
    uint64_t wire;
    uint64_t gate;
    uint64_t up;
    uint64_t activate;
    TargetRouterInputs router;
    TargetMoeInputs leaf;
};

static_assert(offsetof(TargetMoeWorkspace, router) == 7 * sizeof(uint64_t));
static_assert(offsetof(TargetMoeWorkspace, leaf) ==
              7 * sizeof(uint64_t) + sizeof(TargetRouterInputs));
static_assert(sizeof(TargetMoeWorkspace) ==
              7 * sizeof(uint64_t) + sizeof(TargetRouterInputs) + sizeof(TargetMoeInputs));

TargetMoeWorkspace make_target_moe_workspace(StagedTargetRank &rank, uint64_t active,
                                               const std::filesystem::path &activation_lut, uint64_t ipc_wire);
void bind_target_moe_layer(StagedTargetRank &rank, const TargetMoeWorkspace &work, uint32_t layer,
                            TargetLayerInputs &inputs);

}  // namespace dsv41_k7::runtime
