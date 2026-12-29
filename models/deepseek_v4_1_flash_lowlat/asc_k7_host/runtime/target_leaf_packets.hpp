#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <dsv41_k7/comm_if.hpp>
#include <dsv41_k7/engram_if.hpp>
#include <dsv41_k7/indexer_if.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>

#include "target_stage_bindings.hpp"

namespace dsv41_k7::runtime {

using LeafArguments = std::array<uint64_t, dsv41_k7::PacketAbiContract::kLeafArgumentWords>;
static_assert(sizeof(LeafArguments) == dsv41_k7::PacketAbiContract::kLeafArgumentBytes);

struct TargetMlaInputs {
    // Ordered Tensor descriptor addresses, from Query through Scales B.
    std::array<uint64_t, dsv41_k7::PacketAbiContract::kTargetMlaTensorWords> tensors;
    uint64_t wire_row;
    uint64_t gather_plan;
    uint64_t latent_ready;
    uint64_t stripe_ready;
    uint64_t fault;
    uint64_t trace;
    uint32_t epoch;
    uint32_t layer;
};

static_assert(offsetof(TargetMlaInputs, wire_row) ==
              dsv41_k7::PacketAbiContract::kTargetMlaTensorWords * sizeof(uint64_t));
static_assert(offsetof(TargetMlaInputs, epoch) == 24 * sizeof(uint64_t));
static_assert(sizeof(TargetMlaInputs) == 25 * sizeof(uint64_t));

LeafArguments make_target_mla_args(const TargetMlaInputs &inputs);

struct TargetMoeInputs {
    std::array<uint64_t, dsv41_k7::PacketAbiContract::kTargetMoeTensorWords> tensors;
    uint64_t wire_row;
    uint64_t stripe_ready;
    uint64_t fault;
    uint64_t trace;
    uint64_t w13_bytes;
    uint64_t w13_scale_bytes;
    uint64_t w2_bytes;
    uint64_t w2_scale_bytes;
    uint64_t w2_layout;
    uint64_t p5_control;
    uint64_t scatter_plan;
    uint64_t scatter_schedule;
    uint32_t epoch;
    uint32_t layer;
    // Host-only. Validate the original producer descriptors before
    // lowering the leaf argument vector to physical bases.
    std::array<uint64_t, dsv41_k7::PacketAbiContract::kTargetMoeTensorWords> physical{};
};

static_assert(offsetof(TargetMoeInputs, wire_row) ==
              dsv41_k7::PacketAbiContract::kTargetMoeTensorWords * sizeof(uint64_t));
static_assert(offsetof(TargetMoeInputs, epoch) == 36 * sizeof(uint64_t));
static_assert(offsetof(TargetMoeInputs, physical) == 37 * sizeof(uint64_t));
static_assert(sizeof(TargetMoeInputs) == 61 * sizeof(uint64_t));

LeafArguments make_target_moe_args(const TargetMoeInputs &inputs);

void validate_target_source(const indexer::Packet &source, uint32_t layer);
void validate_target_engram(const engram::LookupArgs &lookup, uint32_t layer);
void validate_target_hc(const comm::FusedHc640Packet &hc, uint32_t rank);

}  // namespace dsv41_k7::runtime
