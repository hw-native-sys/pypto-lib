#pragma once

#include <cstddef>
#include "target_binder.hpp"
#include "target_leaf_packets.hpp"
#include "w13_loader.hpp"
#include <dsv41_k7/select_if.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>

namespace dsv41_k7::runtime {

struct TargetRouterInputs {
    std::array<uint64_t, 3> gate;
    std::array<uint64_t, 4> select;
    std::array<uint64_t, 6> compact;
    uint64_t union_count;
};
static_assert(sizeof(TargetRouterInputs) ==
              (dsv41_k7::PacketAbiContract::kRouterGateWords +
               dsv41_k7::PacketAbiContract::kRouterSelectWords +
               dsv41_k7::PacketAbiContract::kRouterCompactWords + 1) * sizeof(uint64_t));
static_assert(offsetof(TargetRouterInputs, select) ==
              dsv41_k7::PacketAbiContract::kRouterGateWords * sizeof(uint64_t));
static_assert(offsetof(TargetRouterInputs, compact) ==
              (dsv41_k7::PacketAbiContract::kRouterGateWords +
               dsv41_k7::PacketAbiContract::kRouterSelectWords) * sizeof(uint64_t));

struct TargetLayerInputs {
    uint64_t front;
    uint64_t resident_attention;
    uint64_t active_rows;
    uint64_t epoch_base;
    TargetMlaInputs mla;
    TargetRouterInputs router;
    TargetMoeInputs moe;
    uint64_t shared_moe;
    uint64_t moe_wire_post;
    uint64_t attn_hc;
    uint64_t ffn_hc;
    uint64_t mesh0;
    uint64_t mesh1;
    select::SourceStage source;
    uint64_t engram;
};

size_t target_expert_descriptor_bytes();
void bind_target_w2(TargetMoeInputs &inputs, const W2DeviceBuffers &weights,
                    uint64_t descriptor_address, size_t allocated_bytes);
void bind_target_w2_burst(TargetMoeInputs &inputs, const W2BurstDeviceBuffer &weights,
                          uint64_t descriptor_address, size_t allocated_bytes);
void bind_target_w13_records(TargetMoeInputs &inputs, const W13RecordBuffer &weights,
                             uint64_t descriptor_address, size_t allocated_bytes);
void bind_target_w13(TargetMoeInputs &inputs, const W13DeviceBuffers &weights,
                     uint64_t descriptor_address, size_t allocated_bytes);

// All Tensor descriptor addresses and runtime buffers must already be live
// on the same device. Leaf argument storage is owned by this upload.
size_t target_layer_packet_bytes();

std::array<LayerDesc, kTargetLayers> upload_target_layers(
    const std::array<TargetLayerInputs, kTargetLayers> &inputs, const TargetStateCoverage &state,
    uint64_t device_address, size_t allocated_bytes);

}  // namespace dsv41_k7::runtime
