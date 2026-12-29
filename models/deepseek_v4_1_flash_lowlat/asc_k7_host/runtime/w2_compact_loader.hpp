#pragma once

#include <cstddef>
#include <cstdint>

#include <dsv41_k7/config.hpp>
#include <dsv41_k7/moe_if.hpp>
#include "stream_expert_weights.hpp"

namespace dsv41_k7::runtime {

inline constexpr size_t kW2OriginalExpertBytes = kHiddenSize * 320 / 2;
inline constexpr size_t kW2OriginalExpertScaleBytes = kHiddenSize * (320 / 32);
inline constexpr size_t kW2CompactExpertBytes = kHiddenSize * kTp8ExpertInter / 2;
inline constexpr size_t kW2CompactExpertScaleBytes = kHiddenSize * (kTp8ExpertInter / 32);
inline constexpr size_t kW2CompactLayerBytes = kTargetExperts * kW2CompactExpertBytes;
inline constexpr size_t kW2CompactLayerScaleBytes = kTargetExperts * kW2CompactExpertScaleBytes;
inline constexpr size_t kW2BurstExpertBytes = kNumClusters * moe::kW2BurstPanelBytes;
inline constexpr size_t kW2BurstLayerBytes = kTargetExperts * kW2BurstExpertBytes;
inline constexpr unsigned kW2LoaderThreads = kExpertLoaderThreads;

// Each call converts one expert. The destination contains 32 N160 owners.
// For each owner, payloads store four K64 planes followed by K32; scales
// store eight grouped E8M0 lanes followed by the ninth lane.
void pack_w2_payload(const uint8_t* source, uint8_t* destination);
void pack_w2_scales(const uint8_t* source, uint8_t* destination);
void pack_w2_burst(const uint8_t* payload, const uint8_t* scales, uint8_t* destination);

struct W2DeviceBuffers {
    void* payload;
    size_t payload_bytes;
    void* scales;
    size_t scale_bytes;
};

struct W2BurstDeviceBuffer {
    void* data;
    size_t bytes;
};

struct W2LoadStats {
    size_t experts;
    size_t source_bytes;
    size_t uploaded_bytes;
    double wall_seconds;
};

// Uses the caller's current ACL context. Destination starts at first_layer,
// with one contiguous compact payload bank and one scale bank. Returns only
// after both streams retire. On failure, discard the partially filled range.
W2LoadStats load_target_w2(const Weights& weights, uint32_t rank, uint32_t first_layer,
                          uint32_t layer_count, const W2DeviceBuffers& destination);
W2LoadStats load_target_w2_burst(const Weights& weights, uint32_t rank, uint32_t first_layer,
                                uint32_t layer_count, const W2BurstDeviceBuffer& destination);

}  // namespace dsv41_k7::runtime
