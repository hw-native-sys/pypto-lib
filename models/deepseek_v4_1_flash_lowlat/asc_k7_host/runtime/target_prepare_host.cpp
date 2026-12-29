#include "target_prepare_host.hpp"

#include "host_build_graph/tensor.h"
#include <dsv41_k7/engram_if.hpp>
#include <algorithm>
#include <fstream>
#include <initializer_list>
#include <stdexcept>

namespace dsv41_k7::runtime {
namespace {
constexpr int kRows = 16, kRope = 32, kWindowSlots = 160, kHcStreams = 4;
constexpr int kVocab = draft::kVocabPerRank * kTpWorldSize;
inline constexpr size_t kEpochWords = 7 * 16;

void read_exact(const std::filesystem::path &path, void *data, size_t bytes)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(static_cast<char *>(data), bytes) || stream.peek() != EOF)
        throw std::runtime_error("Wrong K7 Prepare fixture extent: " + path.string());
}

simpler::hbg::Tensor view(uint64_t address, DataType dtype, std::initializer_list<uint32_t> shape)
{
    return simpler::hbg::make_tensor_external(reinterpret_cast<void *>(address), shape.begin(), shape.size(), dtype);
}
}  // namespace

TargetPrepareBinding bind_target_prepare(StagedTargetRank &rank, const std::filesystem::path &fixture,
                                         const TargetStateCoverage &coverage)
{
    validate_target_state(coverage);
    if (!rank.embedding_bases()) throw std::invalid_argument("Prepare needs all eight IPC embedding bases");
    std::array<uint32_t, 3> plan{};
    read_exact(fixture / "plan.bin", plan.data(), sizeof(plan));
    const auto [position, rows, rope] = plan;
    if (position != coverage.position || rows != coverage.active_rows || rope < position + rows || rope > 131072)
        throw std::invalid_argument("Prepare position, rows or RoPE capacity disagree with the restored state");

    TargetPrepareBinding out{};
    const auto tensor = [&](uint32_t slot, DataType dtype, size_t item_bytes,
                            std::initializer_list<uint32_t> shape, bool seed) {
        auto bytes = item_bytes;
        for (const auto axis : shape) bytes *= axis;
        if (seed) {
            std::vector<std::byte> host(bytes);
            read_exact(fixture / ("input" + std::to_string(slot) + ".bin"), host.data(), host.size());
            out.data[slot] = rank.upload(host.data(), host.size());
        } else {
            out.data[slot] = rank.reserve(bytes);
        }
        const auto descriptor = view(out.data[slot], dtype, shape);
        out.descriptors[slot] = rank.upload(&descriptor, sizeof(descriptor));
    };
    tensor(0, DataType::INT32, 4, {kRows}, true);
    tensor(1, DataType::INT32, 4, {kStepRows}, true);
    tensor(2, DataType::INT32, 4, {kSpecDraftTokens, kRows}, true);
    tensor(3, DataType::INT32, 4, {kVocab}, true);
    tensor(4, DataType::INT64, 8, {engram::kBanks, kEngramNgram}, true);
    tensor(5, DataType::INT32, 4, {engram::kBanks, engram::kFeatures, 2}, true);
    tensor(6, DataType::FLOAT32, 4, {2, rope, kRope}, true);
    tensor(7, DataType::FLOAT32, 4, {2, rope, kRope}, true);
    tensor(8, DataType::INT32, 4, {kStepRows}, false);
    tensor(9, DataType::INT32, 4, {kRows}, false);
    tensor(10, DataType::INT32, 4, {kRows}, false);
    tensor(11, DataType::INT32, 4, {kStepRows}, false);
    tensor(12, DataType::INT32, 4, {kTargetLayers, kRows}, false);
    tensor(13, DataType::INT32, 4, {kTargetLayers, kWindowSlots}, false);
    tensor(14, DataType::INT32, 4, {kWindowSlots}, false);
    tensor(15, DataType::FLOAT32, 4, {2, kRows, kRope}, false);
    tensor(16, DataType::FLOAT32, 4, {2, kRows, kRope}, false);
    tensor(17, DataType::FLOAT32, 4, {4, kRows, kRope}, false);
    tensor(18, DataType::FLOAT32, 4, {4, kRows, kRope}, false);
    tensor(19, DataType::INT32, 4, {engram::kBanks, kStepRows, engram::kFeatures}, false);

    std::array<uint64_t, 22> prepare{};
    std::copy(out.descriptors.begin(), out.descriptors.end(), prepare.begin());
    prepare[20] = rows;
    prepare[21] = rope;
    out.residual = rank.reserve(kRows * kHcStreams * kHiddenSize * sizeof(float));
    out.mix = rank.reserve(kRows * kHcStreams * sizeof(float));
    const auto residual = view(out.residual, DataType::FLOAT32, {kRows, kHcStreams, kHiddenSize});
    const auto mix = view(out.mix, DataType::FLOAT32, {kRows, kHcStreams});
    const auto owners = view(rank.embedding_bases(), DataType::INT64, {kTpWorldSize});
    out.residual_desc = rank.upload(&residual, sizeof(residual));
    out.mix_desc = rank.upload(&mix, sizeof(mix));
    const auto descriptor = rank.upload(&owners, sizeof(owners));
    const std::array embed{out.descriptors[9], out.residual_desc, descriptor};
    out.inputs.prepare = rank.upload(prepare.data(), sizeof(prepare));
    out.inputs.embedding = rank.upload(embed.data(), sizeof(embed));
    out.inputs.identity = rank.upload(&out.mix_desc, sizeof(out.mix_desc));
    out.inputs.active_rows = out.data[11];
    out.inputs.hc_epoch = rank.reserve(64);
    out.inputs.epoch_snapshot = rank.reserve(kEpochWords * sizeof(uint32_t));
    std::array<uint32_t, kEpochWords> epochs{};
    for (size_t phase = 0; phase < 7; ++phase) epochs[phase * 16] = 1;
    out.inputs.epoch_source = rank.upload(epochs.data(), sizeof(epochs));
    out.rope_capacity = rope;
    return out;
}

}  // namespace dsv41_k7::runtime
