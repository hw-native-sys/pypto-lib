#include "target_layer_packets.hpp"
#include "target_moe_flat.hpp"
#include "host_build_graph/tensor.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace dsv41_k7::runtime {
namespace {

// Router steps consume Tensor descriptors whose content is shared with the
// downstream MoE packet. The last field is the resolved raw U word.
struct RouterPacket {
    uint64_t gate;
    uint64_t select;
    uint64_t compact;
    uint64_t union_count;
};

struct alignas(64) LayerPackets {
    LeafArguments mla;
    LeafArguments moe;
    std::array<uint64_t, 3> gate;
    std::array<uint64_t, 4> select;
    std::array<uint64_t, 6> compact;
    RouterPacket router;
    TargetMlaBinding attention;
    TargetMoeBinding experts;
    select::SourceStage source;
};
static_assert(sizeof(LayerPackets) % 64 == 0);
static_assert(offsetof(LayerPackets, gate) % dsv41_k7::PacketAbiContract::kDescriptorAlignment == 0);
static_assert(offsetof(LayerPackets, select) ==
              offsetof(LayerPackets, gate) + 3 * sizeof(uint64_t));
static_assert(offsetof(LayerPackets, compact) ==
              offsetof(LayerPackets, select) + 4 * sizeof(uint64_t));

bool address(uint64_t ptr) { return ptr && ptr % 8 == 0; }

template <typename Array>
bool all_addresses(const Array &array)
{
    return std::all_of(array.begin(), array.end(), address);
}

void validate_layer(const TargetLayerInputs &input, uint32_t layer, uint64_t active_rows)
{
    if (static_cast<bool>(input.front) == static_cast<bool>(input.resident_attention) ||
        !address(input.resident_attention ? input.resident_attention : input.front) ||
        !address(input.active_rows) || input.active_rows != active_rows ||
        !address(input.epoch_base) || !address(input.attn_hc) || !address(input.ffn_hc) || !address(input.shared_moe) ||
        !address(input.mesh0) || !address(input.mesh1) ||
        !all_addresses(input.router.gate) || !all_addresses(input.router.select) ||
        !all_addresses(input.router.compact) || !address(input.router.union_count))
        throw std::invalid_argument("Incomplete Target producer or collective at layer " + std::to_string(layer));
    if (input.moe.layer != layer || (!input.resident_attention &&
        (input.mla.layer != layer || input.mla.epoch != input.moe.epoch)))
        throw std::invalid_argument("Target MLA and MoE must agree on the layer and kickoff generation");
    // Avoid a second gate or compaction buffer sneaking into the pipeline.
    if (input.router.gate[2] != input.router.select[0] ||
        input.router.select[2] != input.router.compact[0] || input.router.select[3] != input.router.compact[1] ||
        input.router.compact[2] != input.moe.tensors[2] || input.router.compact[3] != input.moe.tensors[9] ||
        input.router.compact[4] != input.moe.tensors[14] || input.router.compact[5] != input.moe.tensors[8])
        throw std::invalid_argument("Target router and TP8 MoE must share the same producer buffers");
    const bool is_source = std::find(std::begin(kSourceLayers), std::end(kSourceLayers), layer) != std::end(kSourceLayers);
    const bool is_engram = layer == kEngramLayers[0] || layer == kEngramLayers[1];
    if (static_cast<bool>(input.source.publication) != is_source || static_cast<bool>(input.engram) != is_engram ||
        (input.source.publication && !address(input.source.publication)) ||
        (input.source.lightning && (!is_source || !address(input.source.lightning))) ||
        (input.engram && !address(input.engram)))
        throw std::invalid_argument("Invalid Source or Engram coverage at layer " + std::to_string(layer));
}

std::array<uint64_t, 2> bind_expert_descriptors(const ExpertWeightBuffers &weights, uint32_t groups,
                                               size_t payload_bytes, size_t scale_bytes,
                                               uint64_t descriptor_address, size_t allocated_bytes,
                                               uint64_t *physical=nullptr)
{
    if (!weights.payload || !weights.scales || weights.payload_bytes != kTargetExperts * payload_bytes ||
        weights.scale_bytes != kTargetExperts * scale_bytes)
        throw std::invalid_argument("Routed descriptor requires one loaded compact layer");
    if (!descriptor_address || descriptor_address % dsv41_k7::PacketAbiContract::kDescriptorAlignment || allocated_bytes < target_expert_descriptor_bytes() ||
        descriptor_address > std::numeric_limits<uint64_t>::max() - target_expert_descriptor_bytes())
        throw std::invalid_argument("Routed descriptor storage must fit both aligned descriptors");
    const uint32_t payload_shape[]{kTargetExperts, groups, static_cast<uint32_t>(payload_bytes / groups)};
    const uint32_t scale_shape[]{kTargetExperts, groups, static_cast<uint32_t>(scale_bytes / groups)};
    const std::array descriptors{
        simpler::hbg::make_tensor_external(weights.payload, payload_shape, 3, DataType::UINT8),
        simpler::hbg::make_tensor_external(weights.scales, scale_shape, 3, DataType::FP8E8M0),
    };
    if (physical) {
        physical[0]=moe_flat_address(descriptors[0],weights.payload_bytes);
        physical[1]=moe_flat_address(descriptors[1],weights.scale_bytes);
    }
    const auto rc = aclrtMemcpy(reinterpret_cast<void *>(descriptor_address), allocated_bytes,
                                descriptors.data(), sizeof(descriptors), ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error("Routed descriptor upload ACL " + std::to_string(rc));
    return {descriptor_address, descriptor_address + sizeof(descriptors.front())};
}
}  // namespace

size_t target_expert_descriptor_bytes() { return 2 * sizeof(simpler::hbg::Tensor); }

void bind_target_w2(TargetMoeInputs &inputs, const W2DeviceBuffers &weights,
                    uint64_t descriptor_address, size_t allocated_bytes)
{
    const auto bound = bind_expert_descriptors({weights.payload, weights.payload_bytes, weights.scales, weights.scale_bytes},
                                                32, kW2CompactExpertBytes, kW2CompactExpertScaleBytes,
                                               descriptor_address, allocated_bytes);
    inputs.tensors[0] = bound[0];
    inputs.tensors[1] = bound[1];
    inputs.w2_bytes = weights.payload_bytes;
    inputs.w2_scale_bytes = weights.scale_bytes;
    inputs.w2_layout = 0;
}

void bind_target_w2_burst(TargetMoeInputs &inputs, const W2BurstDeviceBuffer &weights,
                          uint64_t descriptor_address, size_t allocated_bytes)
{
    if (!weights.data || reinterpret_cast<uintptr_t>(weights.data) % 64 || weights.bytes != kW2BurstLayerBytes ||
        !descriptor_address || descriptor_address % dsv41_k7::PacketAbiContract::kDescriptorAlignment || allocated_bytes < target_expert_descriptor_bytes() ||
        descriptor_address > std::numeric_limits<uint64_t>::max() - target_expert_descriptor_bytes())
        throw std::invalid_argument("Interleaved W2 binding requires an aligned complete layer and two descriptors");
    const uint32_t packet_shape[]{kTargetExperts, kNumClusters, moe::kW2BurstPanelBytes};
    const uint32_t scale_shape[]{moe::kW2BurstPanelScaleBytes};
    // The second slot aliases the first panel's scale tile. The burst leaf
    // reads both planes through the first descriptor and its panel stride.
    auto* first_scales = static_cast<std::byte*>(weights.data) + moe::kW2BurstPanelPayloadBytes;
    const std::array descriptors{
        simpler::hbg::make_tensor_external(weights.data, packet_shape, 3, DataType::UINT8),
        simpler::hbg::make_tensor_external(first_scales, scale_shape, 1, DataType::FP8E8M0),
    };
    inputs.physical[0]=moe_flat_address(descriptors[0],weights.bytes);
    inputs.physical[1]=moe_flat_address(descriptors[1],moe::kW2BurstPanelScaleBytes);
    const auto rc = aclrtMemcpy(reinterpret_cast<void *>(descriptor_address), allocated_bytes,
                                descriptors.data(), sizeof(descriptors), ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error("Interleaved W2 descriptor upload ACL " + std::to_string(rc));
    inputs.tensors[0] = descriptor_address;
    inputs.tensors[1] = descriptor_address + sizeof(descriptors.front());
    inputs.w2_bytes = weights.bytes;
    inputs.w2_scale_bytes = 0;
    inputs.w2_layout = moe::kW2BurstLayout;
}

void bind_target_w13_records(TargetMoeInputs &inputs, const W13RecordBuffer &weights,
                             uint64_t descriptor_address, size_t allocated_bytes)
{
    if (!weights.data || reinterpret_cast<uintptr_t>(weights.data) % 64 || weights.bytes != kW13RecordLayerBytes ||
        !descriptor_address || descriptor_address % dsv41_k7::PacketAbiContract::kDescriptorAlignment || allocated_bytes < target_expert_descriptor_bytes() ||
        descriptor_address > std::numeric_limits<uint64_t>::max() - target_expert_descriptor_bytes())
        throw std::invalid_argument("W13 record binding requires a full layer and two aligned descriptors");
    const uint32_t shape[]{kTargetExperts, static_cast<uint32_t>(kW13RecordExpertBytes)};
    const uint32_t scale_shape[]{kW13FirstScaleBytes};
    auto* first = static_cast<std::byte*>(weights.data) + kW13FirstScale;
    const std::array pair{
        simpler::hbg::make_tensor_external(weights.data, shape, 2, DataType::UINT8),
        simpler::hbg::make_tensor_external(first, scale_shape, 1, DataType::FP8E8M0)};
    inputs.physical[5] = moe_flat_address(pair[0], weights.bytes);
    inputs.physical[6] = moe_flat_address(pair[1], kW13FirstScaleBytes);
    const auto rc = aclrtMemcpy(reinterpret_cast<void*>(descriptor_address), allocated_bytes,
                                pair.data(), sizeof(pair), ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error("W13 record descriptor upload ACL " + std::to_string(rc));
    inputs.tensors[5] = descriptor_address;
    inputs.tensors[6] = descriptor_address + sizeof(pair.front());
    inputs.w13_bytes = weights.bytes;
    inputs.w13_scale_bytes = 0;
}

void bind_target_w13(TargetMoeInputs &inputs, const W13DeviceBuffers &weights,
                     uint64_t descriptor_address, size_t allocated_bytes)
{
    const auto bound = bind_expert_descriptors(weights, 2, kW13CompactExpertBytes, kW13CompactExpertScaleBytes,
                                               descriptor_address, allocated_bytes
                                               , &inputs.physical[5]
                                               );
    // Weight and WeightScale in grouped_w13, gate half followed by up half.
    inputs.tensors[5] = bound[0];
    inputs.tensors[6] = bound[1];
    inputs.w13_bytes = weights.payload_bytes;
    inputs.w13_scale_bytes = weights.scale_bytes;
}

size_t target_layer_packet_bytes() { return sizeof(LayerPackets) * kTargetLayers; }

std::array<LayerDesc, kTargetLayers> upload_target_layers(
    const std::array<TargetLayerInputs, kTargetLayers> &inputs, const TargetStateCoverage &state,
    uint64_t device_address, size_t allocated_bytes)
{
    validate_target_state(state);
    const auto bytes = target_layer_packet_bytes();
    if (!device_address || device_address % dsv41_k7::PacketAbiContract::kDescriptorAlignment || allocated_bytes < bytes ||
        device_address > std::numeric_limits<uint64_t>::max() - bytes)
        throw std::invalid_argument("Target layer packet storage must be a complete aligned device allocation");
    std::array<LayerDesc, kTargetLayers> desc{};
    std::array<LayerPackets, kTargetLayers> bound{};
    for (uint32_t layer = 0; layer < kTargetLayers; ++layer) {
        const auto &input = inputs[layer];
        validate_layer(input, layer, inputs[0].active_rows);
        const auto base = device_address + layer * sizeof(LayerPackets);
        auto &pack = bound[layer];
        if (!input.resident_attention) pack.mla = make_target_mla_args(input.mla);
        pack.moe = make_target_moe_args(input.moe);
        // validate_layer above still proves Router/leaf descriptor
        // identity. Only this wire image is lowered, never the Router.
        const auto& raw = input.moe.physical;
        if (!all_addresses(raw) || raw[8]!=input.router.union_count ||
            raw[1]!=raw[0]+moe::kW2BurstPanelPayloadBytes ||
            (input.moe.w13_scale_bytes==0 && raw[6]!=raw[5]+kW13FirstScale))
            throw std::invalid_argument("Invalid flat Target MoE layer");
        std::copy(raw.begin(),raw.end(),pack.moe.begin());
        pack.gate = input.router.gate;
        pack.select = input.router.select;
        pack.compact = input.router.compact;
        pack.router = {base + offsetof(LayerPackets, gate), base + offsetof(LayerPackets, select),
                       base + offsetof(LayerPackets, compact), input.router.union_count};
        pack.attention = {input.front, base + offsetof(LayerPackets, mla), input.active_rows, input.epoch_base};
        pack.experts = {base + offsetof(LayerPackets, router), base + offsetof(LayerPackets, moe),
                        input.active_rows, input.shared_moe, input.moe_wire_post};
        pack.source = input.source;
        const auto attention = input.resident_attention ? input.resident_attention : base + offsetof(LayerPackets, attention);
        desc[layer] = {attention, base + offsetof(LayerPackets, experts),
                       input.attn_hc, input.ffn_hc, input.mesh0, input.mesh1,
                       input.source.publication ? base + offsetof(LayerPackets, source) : 0, input.engram};
    }
    const auto rc = aclrtMemcpy(reinterpret_cast<void *>(device_address), allocated_bytes, bound.data(),
                                bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error("Target layer packet upload ACL " + std::to_string(rc));
    return desc;
}
}  // namespace dsv41_k7::runtime
