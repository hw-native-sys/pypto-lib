#include "target_binder.hpp"
#include "nz_pack.hpp"
#include "target_moe_panels.hpp"
#include "reuse_pack.hpp"
#include "reuse_v2_pack.hpp"
#include "source_v2_pack.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace dsv41_k7::runtime {
namespace {

struct Bank {
    const char *name;
    const char *dtype;
    uint64_t slice_bytes;
};

constexpr uint64_t K = kHiddenSize, Q = 1280, Qb = 4096, Kv = 512, O = 1024;
constexpr uint64_t Fp8 = 1, Bf16 = 2, Fp32 = 4, MxGroup = 32;
constexpr uint64_t Experts = kTargetExperts, ExpertN = kTp8ExpertInter;
constexpr uint64_t ExpertPadded = 320, HcCoeff = 24, HcWidth = K * 4;
constexpr uint64_t RoutedW13 = K * ExpertPadded;
constexpr uint64_t RoutedW2 = K * ExpertPadded / 2;
constexpr size_t EngramInput = 6144, EngramBandCount = 5;
constexpr size_t EngramBandCols = K / kTpWorldSize, EngramLocalCols = EngramBandCount * EngramBandCols;
constexpr size_t EngramNzCols = 32;
static_assert(EngramBandCols % EngramNzCols == 0);
constexpr std::array<Bank, 30> DenseBanks{{
    {"hc_attn_fn", "float32", HcCoeff * HcWidth * Fp32},
    {"hc_attn_scale", "float32", 3 * Fp32},
    {"hc_attn_base", "float32", HcCoeff * Fp32},
    {"attn_norm_weight", "bfloat16", K * Bf16},
    {"hc_ffn_fn", "float32", HcCoeff * HcWidth * Fp32},
    {"hc_ffn_scale", "float32", 3 * Fp32},
    {"hc_ffn_base", "float32", HcCoeff * Fp32},
    {"ffn_norm_weight", "bfloat16", K * Bf16},
    {"q_norm_weight", "bfloat16", Q * Bf16},
    {"kv_norm_weight", "bfloat16", Kv * Bf16},
    {"attn_sink", "float32", 8 * Fp32},
    {"gate_weight", "bfloat16", Experts * K * Bf16},
    {"correction_bias", "float32", Experts * Fp32},
    {"wq_a", "float8_e4m3fn", K * Q * Fp8},
    {"wq_a_scale", "float8_e8m0fnu", K / MxGroup * Q},
    {"wq_b", "float8_e4m3fn", Q * Qb * Fp8},
    {"wq_b_scale", "float8_e8m0fnu", Q / MxGroup * Qb},
    {"wkv", "float8_e4m3fn", K * Kv * Fp8},
    {"wkv_scale", "float8_e8m0fnu", K / MxGroup * Kv},
    {"wo_a", "float8_e4m3fn", Qb * O * Fp8},
    {"wo_a_scale", "float8_e8m0fnu", Qb / MxGroup * O},
    {"wo_b", "float8_e4m3fn", O * K * Fp8},
    {"wo_b_scale", "float8_e8m0fnu", O / MxGroup * K},
    {"shared_w1", "float8_e4m3fn", K * ExpertN * Fp8},
    {"shared_w1_scale", "float8_e8m0fnu", K / MxGroup * ExpertN},
    {"shared_w3", "float8_e4m3fn", K * ExpertN * Fp8},
    {"shared_w3_scale", "float8_e8m0fnu", K / MxGroup * ExpertN},
    {"shared_w2", "float8_e4m3fn", ExpertPadded * K * Fp8},
    {"shared_w2_scale", "float8_e8m0fnu", ExpertPadded / MxGroup * K},
    {"final_norm_weight", "bfloat16", K * Bf16},
}};
constexpr std::array<Bank, 4> RoutedBanks{{
    {"routed_w13", "uint8", Experts * RoutedW13},
    {"routed_w13_scale", "float8_e8m0fnu", Experts * 2 * RoutedW13 / MxGroup},
    {"routed_w2", "uint8", Experts * RoutedW2},
    {"routed_w2_scale", "float8_e8m0fnu", Experts * 2 * RoutedW2 / MxGroup},
}};
constexpr std::array<Bank, 5> IndexBanks{{
    {"index_wk", "bfloat16", 512 * 128 * Bf16},
    {"index_norm_weight", "bfloat16", 128 * Bf16},
    {"index_wq_b", "float8_e4m3fn", Q * 4096 * Fp8},
    {"index_wq_b_scale", "float8_e8m0fnu", Q / MxGroup * 4096},
    {"index_weights_proj", "bfloat16", K * 32 * Bf16},
}};
constexpr std::array<Bank, 3> EngramBanks{{
    {"engram_wkv", "float8_e4m3fn", EngramInput * EngramLocalCols * Fp8},
    {"engram_wkv_scale", "float8_e8m0fnu", EngramInput / MxGroup * EngramLocalCols},
    {"engram_weight", "float32", 4 * K * Fp32},
}};

TargetWeightSlice select_slice(const Weights &weights, Bank bank, uint32_t index, uint32_t count)
{
    const auto &tensor = weights.tensor(bank.name);
    if (index >= count || tensor.dtype != bank.dtype || tensor.bytes != kTpWorldSize * bank.slice_bytes * count)
        throw std::runtime_error(std::string("Invalid 1017 Target slice for ") + bank.name);
    return {bank.name, index * bank.slice_bytes, bank.slice_bytes};
}

void require_address(uint64_t ptr, const char *what)
{
    if (!ptr || ptr % 8) throw std::invalid_argument(std::string("Missing or misaligned ") + what);
}

void copy_packet(uint64_t address, const void *source, size_t bytes)
{
    auto rc = aclrtMemcpy(reinterpret_cast<void *>(address), bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error("Target packet upload returned ACL " + std::to_string(rc));
}

void upload_engram_projection(const Weights &weights, uint32_t rank, const TargetWeightSlice &slice,
                              uint64_t destination, uint64_t destination_bytes, bool scale)
{
    const auto &bank = EngramBanks[scale ? 1 : 0];
    if (rank >= kTpWorldSize || slice.bytes != bank.slice_bytes ||
        (slice.offset != 0 && slice.offset != bank.slice_bytes))
        throw std::invalid_argument("Invalid 1017 Engram projection slice");

    // The checkpoint pack shards consecutive output columns. The distributed
    // gate owns one stripe from each of the four Key bands and the Value band.
    std::vector<std::byte> packed(slice.bytes);
    for (size_t band = 0; band < EngramBandCount; ++band) {
        const size_t stripe = band * kTpWorldSize + rank;
        const uint32_t source_rank = stripe / EngramBandCount;
        const size_t source_col = (stripe % EngramBandCount) * EngramBandCols;
        const size_t dest_col = band * EngramBandCols;
        const auto source = weights.rank_view(slice.tensor, source_rank, slice.offset, slice.bytes);
        if (scale) {
            constexpr size_t groups = EngramInput / MxGroup;
            // A stripe is a whole number of MX_B_NN N16 panels.
            std::memcpy(packed.data() + dest_col * groups, source.data() + source_col * groups,
                        EngramBandCols * groups);
        } else {
            // Convert logical [K,N] rows to NZ [N/32,K/16,16,32] panels.
            for (size_t col = 0; col < EngramBandCols; col += EngramNzCols) {
                auto *panel = packed.data() + (dest_col + col) * EngramInput;
                const auto *first = source.data() + source_col + col;
                for (size_t row = 0; row < EngramInput; ++row) {
                    std::memcpy(panel + row * EngramNzCols, first + row * EngramLocalCols, EngramNzCols);
                }
            }
        }
    }
    const auto rc = aclrtMemcpy(reinterpret_cast<void *>(destination), destination_bytes,
                                packed.data(), packed.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error(std::string(slice.tensor) + " upload ACL " + std::to_string(rc));
}

}  // namespace

std::array<TargetLayerWeights, kTargetLayers> plan_target_weights(const Weights &weights)
{
    std::array<TargetLayerWeights, kTargetLayers> plan;
    for (int lid = 0; lid < kTargetLayers; ++lid) {
        auto &layer = plan[lid];
        for (const auto &bank : DenseBanks) {
            if (std::string(bank.name) == "final_norm_weight") {
                if (lid == kTargetLayers - 1) layer.dense.push_back(select_slice(weights, bank, 0, 1));
            } else {
                layer.dense.push_back(select_slice(weights, bank, lid, kTargetLayers));
            }
        }
        for (const auto &bank : RoutedBanks)
            layer.routed.push_back(select_slice(weights, bank, lid, kTargetLayers));

        const auto source = std::find(std::begin(kSourceLayers), std::end(kSourceLayers), lid);
        if (source != std::end(kSourceLayers)) {
            const auto source_index = static_cast<uint32_t>(source - std::begin(kSourceLayers));
            for (const auto &bank : IndexBanks)
                layer.source.push_back(select_slice(weights, bank, source_index, 8));
        }
        if (lid == 2 || lid == 8 || lid == 14) {
            const auto owner = static_cast<uint32_t>((lid - 2) / 6);
            layer.source.push_back(select_slice(weights, {"c2a_compressor_wkv", "bfloat16", K * Kv * Bf16}, owner, 3));
            layer.source.push_back(select_slice(weights, {"c2a_compressor_wgate", "bfloat16", K * Kv * Bf16}, owner, 3));
            layer.source.push_back(select_slice(weights, {"compressor_norm_weight", "bfloat16", Kv * Bf16}, owner, 4));
        } else if (lid == 20) {
            layer.source.push_back(select_slice(weights, {"c1a_compressor_wkv", "bfloat16", K * Kv * Bf16}, 0, 1));
            layer.source.push_back(select_slice(weights, {"compressor_norm_weight", "bfloat16", Kv * Bf16}, 3, 4));
        }
        if (lid == kEngramLayers[0] || lid == kEngramLayers[1]) {
            const uint32_t bank_id = lid == kEngramLayers[0] ? 0 : 1;
            for (const auto &bank : EngramBanks)
                layer.engram.push_back(select_slice(weights, bank, bank_id, 2));
        }
    }
    return plan;
}

namespace {
constexpr std::array<std::string_view, 5> MlaL0bBanks{"wq_a", "wkv", "wq_b", "wo_a", "wo_b"};

std::filesystem::path mla_l0b_path(std::string_view name)
{
    const char *root = std::getenv("DSV41_TARGET_MLA_L0B");
    if (!root || !*root)
        throw std::runtime_error("Target MLA requires its prepacked 1017 L0B carriers");
    return std::filesystem::path(root) / (std::string(name) + ".l0b.bin");
}
}  // namespace

void require_target_mla_l0b(const Weights &weights)
{
    if (weights.routed_nz()) return;
    for (const auto name : MlaL0bBanks) {
        const auto path = mla_l0b_path(name);
        if (std::filesystem::file_size(path) != weights.tensor(std::string(name)).bytes)
            throw std::runtime_error("Invalid Target MLA L0B extent " + path.string());
    }
}

static WeightView target_weight_view(const Weights &weights,uint32_t rank,const TargetWeightSlice &slice)
{
    const std::string_view name(slice.tensor);
    const bool packed = std::find(MlaL0bBanks.begin(), MlaL0bBanks.end(), name) != MlaL0bBanks.end();
    if (!packed || weights.routed_nz()) return weights.rank_view(slice.tensor, rank, slice.offset, slice.bytes);
    const auto total = weights.tensor(std::string(name)).bytes;
    if (rank >= kTpWorldSize || total % kTpWorldSize)
        throw std::invalid_argument("Invalid Target MLA L0B rank slice");
    const uint64_t rank_bytes = total / kTpWorldSize;
    if (slice.offset > rank_bytes || slice.bytes > rank_bytes - slice.offset)
        throw std::invalid_argument("Target MLA L0B slice crosses ranks");
    return WeightView(mla_l0b_path(name), total, rank * rank_bytes + slice.offset, slice.bytes);
}

class TargetWeightView {
public:
    TargetWeightView(const Weights &weights, uint32_t rank, const TargetWeightSlice &slice)
        : mapped_(target_weight_view(weights, rank, slice))
    {
        const std::string_view name(slice.tensor);
        if (weights.routed_nz() && std::find(MlaL0bBanks.begin(), MlaL0bBanks.end(), name) != MlaL0bBanks.end())
            packed_ = pack_target_mla_l0b_nz(name, mapped_.data(), mapped_.size());
    }

    const std::byte* data() const { return packed_.empty() ? mapped_.data() : packed_.data(); }
    size_t size() const { return mapped_.size(); }

private:
    WeightView mapped_;
    std::vector<std::byte> packed_;
};

std::vector<std::byte> pack_target_reuse_v2(const Weights &weights, uint32_t rank, const TargetLayerWeights &bank)
{
    reuse_v2::Image image;
    for(const auto &slice:bank.dense) {
        if(!reuse_v2::component(slice.tensor)) continue;
        const TargetWeightView view(weights, rank, slice);
        image.append(slice.tensor,view.data(),view.size());
    }
    return std::move(image).take();
}

std::vector<std::byte> pack_target_source_v2(const Weights &weights, uint32_t rank, const TargetLayerWeights &bank)
{
    source_v2::Image image;
    for (const auto *set : {&bank.dense, &bank.source}) {
        for (const auto &slice : *set) {
            if (!source_v2::component(slice.tensor)) continue;
            const TargetWeightView view(weights, rank, slice);
            image.append(slice.tensor,view.data(),view.size());
        }
    }
    return std::move(image).take();
}

void upload_target_weight(const Weights &weights, uint32_t rank, const TargetWeightSlice &slice,
                          uint64_t destination, uint64_t destination_bytes)
{
    require_address(destination, "weight destination");
    if (slice.bytes == 0 || slice.bytes > destination_bytes || slice.bytes > SIZE_MAX)
        throw std::invalid_argument("Target weight destination is smaller than its checked mmap slice");
    const std::string_view name(slice.tensor);
    if (name == EngramBanks[0].name || name == EngramBanks[1].name) {
        upload_engram_projection(weights, rank, slice, destination, destination_bytes, name == EngramBanks[1].name);
        return;
    }
    const TargetWeightView view(weights, rank, slice);
    const auto* payload = view.data();
    std::vector<std::byte> repacked;
    if (is_moe_panel(name)) {
        repacked.resize(slice.bytes);
        pack_moe_panel(name,payload,repacked.data(),slice.bytes);
        payload = repacked.data();
    } else if (name == "wq_a" && reuse_mla(slice.offset / (K * Q))) {
        if (slice.bytes != K * Q || slice.offset % (K * Q)) throw std::invalid_argument("Invalid QA panel range");
        repacked.resize(K * Q);
        pack_reuse_qa(repacked.data(), payload);
        payload = repacked.data();
    } else if (name == "wq_b" && reuse_mla(slice.offset / (Q * Qb))) {
        // All 32 readers consume native N128 panels.
        if (slice.bytes != Q * Qb || slice.offset % (Q * Qb)) throw std::invalid_argument("Invalid QB panel range");
    } else if (name == "wo_b" && reuse_mla(slice.offset / (O * K))) {
        // All 32 OB producers consume the original N160 panel sequence.
        if (slice.bytes != O * K || slice.offset % (O * K)) throw std::invalid_argument("Invalid OB panel range");
    }
    const auto rc = aclrtMemcpy(reinterpret_cast<void *>(destination), destination_bytes,
                                payload, view.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error(std::string(slice.tensor) + " upload ACL " + std::to_string(rc));
}

void upload_target_hc640(const Weights &weights, uint32_t rank, const TargetWeightSlice &slice,
                         uint64_t destination, uint64_t destination_bytes)
{
    require_address(destination, "Target HC shard destination");
    const std::string name(slice.tensor);
    constexpr size_t src_pitch = kHiddenSize * sizeof(float);
    constexpr size_t dst_pitch = kShardedHcCols * sizeof(float);
    constexpr size_t lines = HcCoeff * 4;
    if ((name != "hc_attn_fn" && name != "hc_ffn_fn") || rank >= kTpWorldSize ||
        slice.bytes != src_pitch * lines || destination_bytes < kTargetHcShardBytes)
        throw std::invalid_argument("Expected a 1017 Target HC matrix and its rank-local 640-column device tile");
    const auto view = weights.rank_view(name, rank, slice.offset, slice.bytes);
    const auto start = view.data() + rank * dst_pitch;
    // Read each owned stripe directly from the immutable replicated matrix.
    // This writes only the final compact device tile without a CPU repack.
    const auto rc = aclrtMemcpy2d(reinterpret_cast<void *>(destination), dst_pitch,
                                  start, src_pitch, dst_pitch, lines, ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error(name + " shard upload ACL " + std::to_string(rc));
}

void require_target_w2_filepin(const Weights &weights)
{
    for (const auto *name : {"routed_w2", "routed_w2_scale"}) {
        if (!weights.accepts_tensor_carrier(name))
            throw std::runtime_error(std::string("Target W2 requires an approved weight carrier for ") + name);
    }
}

W2LoadStats upload_target_w2(const Weights &weights, uint32_t rank, const W2DeviceBuffers &storage,
                             std::array<W2DeviceBuffers, kTargetLayers> &layers)
{
    require_target_w2_filepin(weights);
    require_address(reinterpret_cast<uint64_t>(storage.payload), "Target compact W2 payload");
    require_address(reinterpret_cast<uint64_t>(storage.scales), "Target compact W2 scales");
    const auto stats = load_target_w2(weights, rank, 0, kTargetLayers, storage);
    auto *payload = static_cast<std::byte *>(storage.payload);
    auto *scales = static_cast<std::byte *>(storage.scales);
    for (size_t layer = 0; layer < layers.size(); ++layer) {
        layers[layer] = {payload + layer * kW2CompactLayerBytes, kW2CompactLayerBytes,
                         scales + layer * kW2CompactLayerScaleBytes, kW2CompactLayerScaleBytes};
    }
    return stats;
}

void validate_target_state(const TargetStateCoverage &state)
{
    if ((state.position != 16384 && state.position != 16385) || state.active_rows != kStepRows)
        throw std::invalid_argument("Target v0 requires eight live rows at the Repo Coding 16K boundary");
    if (state.window_committed != state.position || state.source_committed != state.position ||
        state.draft_committed != state.position)
        throw std::invalid_argument("Window, Source and Draft caches must be committed through position minus one");
}

TargetTail attach_draft(const DraftLaunchBinding &draft)
{
    if (!draft.tail || draft.tail % 64 || !draft.target_head || draft.target_head % 64 ||
        !draft.draft_head.packet || !draft.enabled || !draft.fault)
        throw std::invalid_argument("Expected a complete rank-local DraftBinder tail");
    return {draft.tail, draft.target_head};
}

TargetLaunch bind_target_launch(const std::array<LayerDesc, kTargetLayers> &layers,
                                const TargetInputs &inputs, const TargetRunBuffers &buffers,
                                const TargetStateCoverage &state, TargetTail tail, uint32_t rank,
                                CommTransport transport, bool profile, uint32_t steps, int32_t limit)
{
    validate_target_state(state);
    if (rank >= kTpWorldSize || steps == 0 || steps > kMaxPersistentSteps ||
        limit < static_cast<int64_t>(state.position) + kStepRows)
        throw std::invalid_argument("Invalid rank, step budget or position limit");
    if (transport != CommTransport::kHccsPush && transport != CommTransport::kHccsStripedPull &&
        transport != CommTransport::kHccsRingPull && transport != CommTransport::kHccsHc640Direct &&
        transport != CommTransport::kHccsOneHop)
        throw std::invalid_argument("Unsupported Target HCCS transport");
    for (int lid = 0; lid < kTargetLayers; ++lid) {
        const auto &l = layers[lid];
        for (const auto ptr : {l.attn_pkt, l.moe_pkt, l.attn_hc_pkt, l.ffn_hc_pkt, l.h0_comm_pkt, l.h1_comm_pkt})
            require_address(ptr, "Target layer packet");
        const bool source = std::find(std::begin(kSourceLayers), std::end(kSourceLayers), lid) != std::end(kSourceLayers);
        const bool engram = lid == kEngramLayers[0] || lid == kEngramLayers[1];
        if (static_cast<bool>(l.source_pkt) != source || static_cast<bool>(l.engram_pkt) != engram)
            throw std::invalid_argument("Incorrect Source or Engram coverage at Target layer " + std::to_string(lid));
        if (source) require_address(l.source_pkt, "Source packet");
        if (engram) require_address(l.engram_pkt, "Engram packet");
    }
    for (const auto ptr : {inputs.prepare, inputs.embedding, inputs.identity, inputs.active_rows, inputs.hc_notice,
                           inputs.hc_epoch, inputs.epoch_source, inputs.epoch_snapshot})
        require_address(ptr, "K7 prepare input");
    for (const auto ptr : {buffers.layers, buffers.packet, buffers.input, buffers.run, buffers.steps,
                           buffers.batch_receipt, buffers.lane_status, tail.draft, tail.lm_head}) {
        if (!ptr || ptr % 64) throw std::invalid_argument("Missing 64-byte-aligned Engine or Draft packet");
    }
    if (profile) {
        if (!buffers.trace || buffers.trace % 64 || buffers.trace_cap_per_core % (64 / sizeof(ProfEvent)) ||
            buffers.trace_cap_per_core < steps * kEngineTraceReservePerStep)
            throw std::invalid_argument("Mode B needs an aligned 96-lane trace ring");
    } else if (buffers.trace || buffers.trace_cap_per_core) {
        throw std::invalid_argument("Mode A must have no trace ring");
    }
    const EnginePacket packet{kAbiVersion, rank, kTpWorldSize, kTargetLayers, static_cast<uint32_t>(transport),
                              profile ? 1u : 0u, buffers.layers, tail.draft, tail.lm_head,
                              buffers.steps, buffers.trace, buffers.trace_cap_per_core, 0};
    const EngineRun run{buffers.lane_status, buffers.batch_receipt, steps, limit};
    return {layers, inputs, packet, run};
}

void upload_target_launch(const TargetLaunch &launch, const TargetRunBuffers &buffers)
{
    copy_packet(buffers.layers, launch.layers.data(), sizeof(launch.layers));
    copy_packet(buffers.input, &launch.inputs, sizeof(launch.inputs));
    copy_packet(buffers.run, &launch.run, sizeof(launch.run));
    copy_packet(buffers.packet, &launch.packet, sizeof(launch.packet));
}
}  // namespace dsv41_k7::runtime
