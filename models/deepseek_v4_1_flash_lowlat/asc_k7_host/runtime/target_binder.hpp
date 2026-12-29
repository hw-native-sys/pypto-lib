#pragma once

#include <acl/acl.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "target_stage_bindings.hpp"
#include "draft_binder.hpp"
#include "w2_compact_loader.hpp"
#include "weights_mmap.hpp"

namespace dsv41_k7::runtime {

struct TargetWeightSlice {
    const char *tensor;
    uint64_t offset;
    uint64_t bytes;
};

struct TargetLayerWeights {
    std::vector<TargetWeightSlice> dense;
    std::vector<TargetWeightSlice> routed;
    std::vector<TargetWeightSlice> source;
    std::vector<TargetWeightSlice> engram;
};

std::array<TargetLayerWeights, kTargetLayers> plan_target_weights(const Weights &weights);

// The caller owns the device context and the destination allocation. Only
// this rank's requested ranges are mapped, directly from the original files.
std::vector<std::byte> pack_target_reuse_v2(const Weights &, uint32_t rank, const TargetLayerWeights &);
std::vector<std::byte> pack_target_source_v2(const Weights &, uint32_t rank, const TargetLayerWeights &);
void require_target_mla_l0b(const Weights &weights);
void upload_target_weight(const Weights &weights, uint32_t rank, const TargetWeightSlice &slice,
                          uint64_t destination, uint64_t destination_bytes);

inline constexpr uint64_t kTargetHcShardBytes = 24ULL * 4 * kShardedHcCols * sizeof(float);
void upload_target_hc640(const Weights &weights, uint32_t rank, const TargetWeightSlice &slice,
                         uint64_t destination, uint64_t destination_bytes);

void require_target_w2_filepin(const Weights &weights);

// The caller retains the two device banks. Publish layer views only after the
// complete DMA succeeds, so packet builders never see a partially loaded bank.
W2LoadStats upload_target_w2(const Weights &weights, uint32_t rank, const W2DeviceBuffers &storage,
                             std::array<W2DeviceBuffers, kTargetLayers> &layers);

struct TargetStateCoverage {
    uint32_t position;
    uint32_t active_rows;
    uint32_t window_committed;
    uint32_t source_committed;
    uint32_t draft_committed;
};

// Validate metadata read back from the actual restored device state.
void validate_target_state(const TargetStateCoverage &state);

struct TargetRunBuffers {
    uint64_t layers;
    uint64_t packet;
    uint64_t run;
    uint64_t input;
    uint64_t steps;
    uint64_t lane_status;
    uint64_t batch_receipt;
    uint64_t trace;
    uint32_t trace_cap_per_core;
};

struct TargetTail {
    uint64_t draft;
    uint64_t lm_head;
};

TargetTail attach_draft(const DraftLaunchBinding &draft);


struct TargetLaunch {
    std::array<LayerDesc, kTargetLayers> layers;
    TargetInputs inputs;
    EnginePacket packet;
    EngineRun run;
};

TargetLaunch bind_target_launch(const std::array<LayerDesc, kTargetLayers> &layers,
                                const TargetInputs &inputs, const TargetRunBuffers &buffers,
                                const TargetStateCoverage &state, TargetTail tail,
                                uint32_t rank, CommTransport transport, bool profile,
                                uint32_t steps, int32_t limit);

void upload_target_launch(const TargetLaunch &launch, const TargetRunBuffers &buffers);

}  // namespace dsv41_k7::runtime
