#include <dsv41_k7/hc_scale.hpp>
#include "target_moe_packets.hpp"
#include "target_moe_flat.hpp"

#include "host_build_graph/tensor.h"
#include <dsv41_k7/moe_p5.hpp>
#include <dsv41_k7/moe_scatter.hpp>
#include <fstream>
#include <initializer_list>
#include <stdexcept>

namespace dsv41_k7::runtime {
namespace {
constexpr uint32_t kRows = dsv41_k7::PacketAbiContract::kTargetMoeRows;
constexpr uint32_t kShared = dsv41_k7::PacketAbiContract::kTargetMoeSharedK;
constexpr uint32_t kSlots = dsv41_k7::PacketAbiContract::kTargetMoeRows;
static_assert(kRows == kGroupedMoeSlots && kSlots == dsv41_k7::PacketAbiContract::kTargetMoeRows);

uint64_t byte_view(StagedTargetRank &rank, uint64_t data, size_t bytes, uint64_t *physical=nullptr)
{
    const uint32_t shape[]{static_cast<uint32_t>(bytes)};
    const auto tensor = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(data), shape, 1, DataType::UINT8);
    if (physical) *physical=moe_flat_address(tensor,bytes);
    return rank.upload(&tensor, sizeof(tensor));
}

uint64_t weight_view(StagedTargetRank &rank, uint32_t layer, const char *name, uint64_t *physical=nullptr)
{
    const auto &data = rank.weight(layer, name);
    return byte_view(rank, data.address, data.bytes,physical);
}
}

TargetMoeWorkspace make_target_moe_workspace(StagedTargetRank &rank, uint64_t active,
                                               const std::filesystem::path &activation_lut, uint64_t ipc_wire)
{
    std::array<uint8_t, dsv41_k7::PacketAbiContract::kTargetMoeActivationLutBytes> host_lut;
    std::ifstream file(activation_lut, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(host_lut.data()), host_lut.size()) || file.peek() != EOF)
        throw std::runtime_error("Invalid 1017 grouped activation lookup table extent");
    constexpr size_t front_rows = moe::p5::TokenRows;
    constexpr std::array<size_t, dsv41_k7::PacketAbiContract::kTargetMoeWorkspaceSlots> bytes{0, 0, kSlots * 4,
        kRows * kHiddenSize, hc_scale::Bytes, 0, 0, host_lut.size(), 4, kSlots * 4,
        kRows * kShared, kRows * kShared / 32, 0, 0, kSlots * kRows * 4,
        kStepRows * kHiddenSize * 2, kSlots * kRows * 4, kSlots * kRows * 4,
        kSlots * kGroupedMoePackRows * kGroupedMoePackedBytes,
        kSlots * kGroupedMoePackRows * kGroupedMoePackedScaleBytes,
        kSlots * kRows * kGroupedMoeFp8Stride, kSlots * kGroupedMoeFp8ScaleBytes,
        front_rows * 2560, front_rows * 160};
    TargetMoeWorkspace work{};
    std::array<uint64_t, dsv41_k7::PacketAbiContract::kTargetMoeWorkspaceSlots> raw{};
    for (size_t slot = 0; slot < raw.size(); ++slot) {
        if (!bytes[slot]) continue;
        raw[slot] = slot == dsv41_k7::PacketAbiContract::kWorkspaceActivationLutSlot
                        ? rank.upload(host_lut.data(), host_lut.size())
                    : slot == dsv41_k7::PacketAbiContract::kWorkspaceWireSlot
                        ? ipc_wire : rank.reserve(bytes[slot]);
        work.leaf.tensors[slot] = byte_view(rank, raw[slot], bytes[slot]
            , &work.leaf.physical[slot]
        );
    }
    work.normalized = rank.reserve(kRows * kHiddenSize * 2);
    work.payload = raw[3];
    work.scales = raw[4];
    work.wire = raw[dsv41_k7::PacketAbiContract::kWorkspaceWireSlot];
    work.gate = rank.reserve(kRows * kShared * 2);
    work.up = rank.reserve(kRows * kShared * 2);
    std::array<float, kRows> ones;
    ones.fill(1.f);
    const auto weights = rank.upload(ones.data(), sizeof(ones));
    const std::array<uint64_t, 8> activate{
        byte_view(rank, work.gate, kRows * kShared * 2), byte_view(rank, work.up, kRows * kShared * 2),
        byte_view(rank, weights, sizeof(ones)), byte_view(rank, active, sizeof(uint32_t)),
        work.leaf.tensors[10], work.leaf.tensors[11], kShared, kTp8ExpertInter,
    };
    work.activate = rank.upload(activate.data(), sizeof(activate));
    const auto logits_bytes = kRows * kTargetExperts * sizeof(float);
    const auto logits = byte_view(rank, rank.reserve(logits_bytes), logits_bytes);
    constexpr auto kIdBytes = dsv41_k7::PacketAbiContract::kTargetMoeIdBytes;
    const auto ids = byte_view(rank, rank.reserve(kIdBytes), kIdBytes);
    const auto gains = byte_view(rank, rank.reserve(kIdBytes), kIdBytes);
    work.router.gate = {byte_view(rank, work.normalized, kRows * kHiddenSize * 2), 0, logits};
    work.router.select = {logits, 0, ids, gains};
    work.router.compact = {ids, gains, work.leaf.tensors[2], work.leaf.tensors[9],
                           work.leaf.tensors[14], work.leaf.tensors[8]};
    work.router.union_count = raw[8];
    work.leaf.fault = rank.reserve(kTotalCores * sizeof(uint32_t));
    work.leaf.stripe_ready = rank.reserve(kNumClusters * 64);
    work.leaf.p5_control = rank.reserve(moe::p5::GroupControlBytes);
    static const auto schedule = moe::hybrid::make_rank_schedule(true,true);
    work.leaf.scatter_schedule = rank.upload(&schedule, sizeof(schedule));
    work.leaf.scatter_plan = rank.reserve(sizeof(moe::hybrid::Plan));
    work.leaf.epoch = 1;
    return work;
}

void bind_target_moe_layer(StagedTargetRank &rank, const TargetMoeWorkspace &work, uint32_t layer,
                            TargetLayerInputs &inputs)
{
    inputs.router = work.router;
    inputs.router.gate[1] = weight_view(rank, layer, "gate_weight");
    inputs.router.select[1] = weight_view(rank, layer, "correction_bias");
    inputs.moe = work.leaf;
    inputs.moe.layer = layer;
    for (int slot : {static_cast<int>(dsv41_k7::PacketAbiContract::kWorkspaceW13WeightSlot),
                     static_cast<int>(dsv41_k7::PacketAbiContract::kWorkspaceW13ScaleSlot)})
        inputs.moe.tensors[slot] = weight_view(rank, layer, slot==12 ? "shared_w2" : "shared_w2_scale"
            , &inputs.moe.physical[slot]
        );
    rank.bind_routed(layer, inputs.moe);
    const TargetSharedMoe shared{work.payload, work.scales, rank.weight(layer, "shared_w1").address,
                                 rank.weight(layer, "shared_w1_scale").address, rank.weight(layer, "shared_w3").address,
                                 rank.weight(layer, "shared_w3_scale").address, work.gate, work.up, work.activate};
    inputs.shared_moe = rank.upload(&shared, sizeof(shared));
}

}  // namespace dsv41_k7::runtime
