#include "draft_rank_packets.hpp"
#include "host_build_graph/tensor.h"
#include "target_moe_packets.hpp"
#include <dsv41_k7/hc_scale.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>

#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace dsv41_k7::runtime {
namespace {

constexpr uint32_t kRows = dsv41_k7::PacketAbiContract::kDraftRows;
constexpr uint32_t kRope = dsv41_k7::PacketAbiContract::kDraftRopeColumns;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kWidth = kHiddenSize;
constexpr uint32_t kDraftKv = dsv41_k7::PacketAbiContract::kDraftKvWidth;
static_assert(kDraftKv == 512);
constexpr uint32_t kWindow = 128;
constexpr uint32_t kKvRowBytes = dsv41_k7::PacketAbiContract::kDraftKvRowBytes;
constexpr uint32_t kDraftPackedWindow = dsv41_k7::PacketAbiContract::kDraftPackedWindow;
constexpr uint32_t kHistoryPages = dsv41_k7::PacketAbiContract::kDraftHistoryPages;
constexpr uint32_t kRingWidth = dsv41_k7::PacketAbiContract::kDraftRingWidth;
constexpr uint32_t kSourceBranches = dsv41_k7::PacketAbiContract::kDraftSourceBranches;
constexpr uint32_t kVocabWorkers = dsv41_k7::PacketAbiContract::kDraftVocabWorkers;
constexpr size_t kDraftWireStart = dsv41_k7::PacketAbiContract::kDraftWireStart;
constexpr size_t kDraftWireEnd = dsv41_k7::PacketAbiContract::kDraftWireEnd;

using DT = DataType;

struct TensorRef {
    uint64_t data;
    uint64_t desc;
};

struct MeshWords {
    uint64_t inbox;
    uint64_t flags;
    uint64_t context;
    uint64_t fault;
    uint32_t rank;
    uint32_t world;
    uint32_t epoch;
    uint32_t phase;
};
static_assert(sizeof(MeshWords) == dsv41_k7::PacketAbiContract::kDraftMeshWordsBytes);

struct VocabJoinWords {
    uint64_t fold;
    uint64_t scores;
    uint64_t ids;
    uint64_t local;
    uint64_t winner_scores;
    uint64_t winner_ids;
};

struct NativeTargetHead {
    MeshWords mesh;
    VocabJoinWords select;
    uint64_t norm;
    uint64_t projection;
    uint64_t receipt;
    uint32_t rows;
    uint32_t emit_draft_logits;
};
static_assert(sizeof(NativeTargetHead) == dsv41_k7::PacketAbiContract::kDraftNativeHeadBytes);

uint64_t float_bits(float value)
{
    uint32_t bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void acl_check(aclError code, const char* op)
{
    if (code != ACL_SUCCESS) throw std::runtime_error(std::string(op) + " ACL " + std::to_string(code));
}

class Packets {
public:
    Packets(StagedTargetRank& staged, uint64_t peer_base) : rank(staged), base(peer_base) {}

    template <typename T>
    uint64_t object(const T& value) { return rank.upload(&value, sizeof(value)); }

    uint64_t words(std::initializer_list<uint64_t> args)
    {
        return rank.upload(args.begin(), args.size() * sizeof(uint64_t));
    }

    uint64_t tensor(uint64_t address, DT dtype, std::initializer_list<uint32_t> dims)
    {
        if (!address) throw std::invalid_argument("Draft packet is missing a real device Tensor buffer");
        const auto view = simpler::hbg::make_tensor_external(reinterpret_cast<void*>(address),
                                                             dims.begin(), dims.size(), dtype);
        if (view.start_offset || !view.is_contiguous || !view.nbytes() || view.nbytes() > view.buffer.size ||
            view.buffer.addr != address || address > UINT64_MAX - view.buffer.size)
            throw std::invalid_argument("Invalid dense Draft operand");
        const auto descriptor = object(view);
        if (!addresses.emplace(descriptor, address).second)
            throw std::logic_error("Reused live Draft descriptor");
        return descriptor;
    }

    uint64_t resolve(uint64_t descriptor) const
    {
        // Only zero-offset tensors constructed in this packet set may participate.
        return addresses.at(descriptor);
    }

    TensorRef reserve(DT dtype, std::initializer_list<uint32_t> dims)
    {
        size_t bytes = get_element_size(dtype);
        for (auto axis : dims) bytes *= axis;
        const auto addr = rank.reserve(bytes);
        return {addr, tensor(addr, dtype, dims)};
    }

    uint64_t weight(const char* name, int layer, DT dtype, std::initializer_list<uint32_t> dims)
    {
        const auto bank = rank.draft().weight(name, layer);
        size_t bytes = get_element_size(dtype);
        for (auto axis : dims) bytes *= axis;
        if (bank.bytes != bytes)
            throw std::invalid_argument(std::string("Draft Tensor does not match 1017 weight extent: ") + name);
        return tensor(bank.address, dtype, dims);
    }

    uint64_t ipc(size_t bytes)
    {
        const auto aligned = (cursor + 127) & ~size_t{127};
        if (!base || aligned > kDraftWireEnd || bytes > kDraftWireEnd - aligned)
            throw std::runtime_error("Draft IPC exceeds its 8 MiB rank-symmetric region");
        cursor = aligned + bytes;
        const auto addr = base + aligned;
        acl_check(aclrtMemset(reinterpret_cast<void*>(addr), bytes, 0, bytes), "Clear Draft IPC");
        return addr;
    }

    MeshWords mesh(uint32_t logical_rank, uint32_t phases, size_t payload_bytes)
    {
        return {ipc(phases * kTpWorldSize * payload_bytes), ipc(phases * kTpWorldSize * 128),
                rank.communication_context(), rank.reserve(kNumClusters * 128), logical_rank, kTpWorldSize, 1, 0};
    }

    StagedTargetRank& rank;

private:
    uint64_t base;
    std::unordered_map<uint64_t, uint64_t> addresses;
    size_t cursor{kDraftWireStart};
};

struct DraftFeedback {
    TensorRef anchor;
    TensorRef context_active;
    TensorRef query_active;
    TensorRef context_slots;
    TensorRef query_slots;
    TensorRef query_ids;
    TensorRef window;
    TensorRef context_cos;
    TensorRef context_sin;
    TensorRef query_cos;
    TensorRef query_sin;
};

DraftFeedback bind_control(Packets& p, DraftTailInputs& input, const TargetPrepareBinding& prepared,
                           DraftTargetCarry carry, uint32_t logical_rank, uint32_t history)
{
    const auto head_mesh = p.mesh(logical_rank, 1, kStepRows * 16 * sizeof(int32_t));
    const auto candidate_scores = p.reserve(DT::FLOAT32, {kStepRows, kVocabWorkers});
    const auto candidate_ids = p.reserve(DT::INT32, {kStepRows, kVocabWorkers});
    const auto local_scores = p.reserve(DT::FLOAT32, {kStepRows, 16});
    const auto local_ids = p.reserve(DT::INT32, {kStepRows, 16});
    const auto winners = p.reserve(DT::INT32, {kStepRows, 16});
    const auto winner_scores = p.reserve(DT::FLOAT32, {kStepRows, 16});
    const auto local_pair = p.reserve(DT::INT32, {kStepRows, 2});
    const auto vocab_base = uint64_t{logical_rank} * draft::kVocabPerRank;
    const auto fold = p.words({candidate_scores.desc, candidate_ids.desc, prepared.descriptors[11],
                               local_scores.desc, local_ids.desc, vocab_base, 0});
    const NativeTargetHead head{head_mesh,
        {fold, local_scores.data, local_ids.data, local_pair.data, winner_scores.data, winners.data},
        0, 0, 0, kStepRows, 0};
    input.selection = {p.object(head), candidate_scores.data, candidate_ids.data};

    const auto acceptance = p.reserve(DT::INT32, {8});
    DraftFeedback feedback{p.reserve(DT::INT32, {1, 16}),
        p.reserve(DT::INT32, {8}), p.reserve(DT::INT32, {8}),
        p.reserve(DT::INT32, {kDraftLayers, kRows}), p.reserve(DT::INT32, {kRows}),
        p.reserve(DT::INT32, {kRows}), p.reserve(DT::INT32, {kDraftPackedWindow}),
        p.reserve(DT::FLOAT32, {kRows, kRope}), p.reserve(DT::FLOAT32, {kRows, kRope}),
        p.reserve(DT::FLOAT32, {kRows, kRope}), p.reserve(DT::FLOAT32, {kRows, kRope})};
    const auto& d = prepared.descriptors;
    input.accept = {d[0], d[1], d[9], winners.desc, d[8], d[6], d[7], acceptance.desc, 0, 0,
        feedback.context_active.desc, feedback.query_active.desc, feedback.context_slots.desc,
        feedback.query_slots.desc, feedback.query_ids.desc, feedback.window.desc, feedback.context_cos.desc,
        feedback.context_sin.desc, feedback.query_cos.desc, feedback.query_sin.desc, prepared.rope_capacity, 1};
    input.promote = p.words({
        p.tensor(p.rank.cache(TargetCacheBlock::kWindow), DT::UINT8, {kTargetLayers, 2, kWindow, kKvRowBytes}),
        p.tensor(p.rank.cache(TargetCacheBlock::kCompressed), DT::UINT8, {kSourceBranches, history + kRows, 320}),
        p.tensor(p.rank.cache(TargetCacheBlock::kIndex), DT::UINT8, {kSourceBranches, history + kRows, 68}),
        p.tensor(p.rank.cache(TargetCacheBlock::kCompressor), DT::FLOAT32, {kSourceBranches, 8, 1024}),
        p.tensor(carry.source_journal, DT::FLOAT32, {kSourceBranches, kRows, 1024}),
        p.tensor(p.rank.cache(TargetCacheBlock::kPages), DT::INT32, {kSourceBranches, history / kHistoryPages}),
        d[8], acceptance.desc, history, history / kHistoryPages});
    const auto pending_confidence = p.reserve(DT::FLOAT32, {kSpecDraftTokens, 8});
    input.commit = {prepared.data[0], prepared.data[1], acceptance.data, 0, prepared.data[2],
                    pending_confidence.data, 0, 0, prepared.inputs.epoch_source, prepared.inputs.epoch_snapshot};
    const auto markov_mesh = p.mesh(logical_rank, kSpecDraftTokens, 64);
    std::memcpy(input.markov_mesh.data(), &markov_mesh, sizeof(markov_mesh));
    input.anchor = feedback.anchor.data;
    input.initial_mode = draft::kDraftPropose;
    return feedback;
}

struct DraftActivation {
    TensorRef residual;
    TensorRef mix;
    TensorRef normalized;
    TensorRef squares;
    TensorRef rms_squares;
    TensorRef hc_squares;
};

DraftActivation activation(Packets& p)
{
    return {p.reserve(DT::FLOAT32, {kRows, kStreams, kWidth}), p.reserve(DT::FLOAT32, {kRows, kStreams}),
            p.reserve(DT::FLOAT32, {kRows, kWidth}), p.reserve(DT::FLOAT32, {kRows, 32}),
            p.reserve(DT::FLOAT32, {kRows, kOneHopSquareRowWords}),
            p.reserve(DT::FLOAT32, {kRows, kNumClusters * kAivPerCluster})};
}

uint64_t norm_args(Packets& p, const DraftActivation& input, uint64_t weight, uint64_t active,
                   TensorRef normalized, TensorRef payload, TensorRef scales)
{
    return p.words({input.normalized.desc, input.rms_squares.desc, weight, active, normalized.desc,
                    payload.desc, scales.desc, kSpecDraftTokens, 1, 0, float_bits(kRmsNormEps), 0,
                    p.resolve(weight), p.resolve(active), normalized.data, payload.data, scales.data});
}

struct HcBundle {
    uint64_t linear;
    uint64_t packet;
};

HcBundle hc_args_bundle(Packets& p, const DraftActivation& from, uint64_t coeff, uint64_t gain, uint64_t bias,
                        uint64_t pre, uint64_t post, uint64_t blend, bool cached)
{
    const auto parts = p.reserve(DT::FLOAT32, {512, 32});
    const auto fresh = p.reserve(DT::FLOAT32, {kRows, 20});
    const auto rms = p.words({from.residual.desc, fresh.desc, kSpecDraftTokens});
    const auto linear = p.words({from.residual.desc, coeff, parts.desc, kSpecDraftTokens, 16,
                                 from.residual.data, p.resolve(coeff), parts.data});
    const auto sinkhorn = p.words({parts.desc, cached ? from.hc_squares.desc : fresh.desc, gain, bias,
        pre, post, blend, kSpecDraftTokens, float_bits(1e-6f), 20, 32, 16});
    return {linear, p.words({linear, rms, sinkhorn})};
}

uint64_t hc_args(Packets& p, const DraftActivation& from, uint64_t coeff, uint64_t gain, uint64_t bias,
                 uint64_t pre, uint64_t post, uint64_t blend, bool cached)
{
    return hc_args_bundle(p, from, coeff, gain, bias, pre, post, blend, cached).packet;
}

void bind_context(Packets& p, DraftTailInputs& in, DraftTargetCarry carry, const TargetPrepareBinding& prepared,
                  const DraftFeedback& feedback, const DraftActivation& first, uint32_t logical_rank,
                  uint64_t ones, bool mla_v9)
{
    constexpr uint32_t width = 3 * kWidth;
    constexpr uint32_t local = kShardedHcCols;
    const auto taps = p.tensor(carry.taps, DT::BFLOAT16, {kRows, width});
    const auto main_q = p.reserve(DT::FP8E4M3FN, {kRows, width});
    const auto main_s = p.reserve(DT::UINT8, {1, width / 2});
    const auto partial = p.reserve(DT::BFLOAT16, {kRows, local});
    const auto full = p.reserve(DT::BFLOAT16, {kRows, kWidth});
    const auto hidden = p.reserve(DT::BFLOAT16, {kRows, kWidth});
    const auto context_q = p.reserve(DT::FP8E4M3FN, {kRows, kWidth});
    const auto context_s = p.reserve(DT::UINT8, {1, mla_v9 ? static_cast<uint32_t>(hc_scale::Bytes) : (kWidth / 2)});
    if (mla_v9) {
        acl_check(aclrtMemset(reinterpret_cast<void*>(context_s.data), hc_scale::Bytes, 0x7f, hc_scale::Bytes),
                  "Init Draft context hc_scale neutral");
    }
    in.context.main_quant = p.words({taps, taps, ones, prepared.descriptors[11], main_q.desc, main_s.desc,
                                     width, width, 1, 0});
    const auto sb = p.rank.draft().weight("draft_main_proj_scale");
    uint64_t w = 0;
    if (mla_v9) {
        const auto packed = p.rank.draft().mla_v9_rank_weight("draft_main_proj_weight");
        w = p.tensor(packed.address, DT::FP8E4M3FN, {width, local});
    } else {
        const auto b = p.rank.draft().weight("draft_main_proj_weight");
        w = p.tensor(b.address + uint64_t{logical_rank} * width * local, DT::FP8E4M3FN, {width, local});
    }
    const auto sc = p.tensor(sb.address + uint64_t{logical_rank} * (width / 32) * local,
                             DT::FP8E8M0, {width / 32, local});
    in.context.main_project = p.words({main_q.desc, main_s.desc, w, sc, partial.desc,
                                      width, local, 1, 0, 64, 0, local, 1, uint64_t{mla_v9}});
    in.context.main_partial = partial.data;
    in.context.main_full = full.data;
    const auto main_mesh = p.mesh(logical_rank, 1, kStepRows * local * sizeof(uint16_t));
    in.context.main_mesh = p.object(main_mesh);
    const auto main_norm = p.weight("draft_main_norm_weight", -1, DT::BFLOAT16, {kWidth});
    in.context.main_rms = p.words({feedback.context_slots.desc, full.desc, main_norm, hidden.desc});
    in.context.context_quant = p.words({hidden.desc, hidden.desc, ones, feedback.context_active.desc,
                                        context_q.desc, context_s.desc, kWidth, kWidth, 1, 0});
    const auto slots_bytes = kRows * sizeof(int32_t);
    for (uint32_t layer = 0; layer < kDraftLayers; ++layer) {
        const auto kv = mla_v9
            ? p.tensor(p.rank.draft().mla_v9_weight("draft_wkv", layer).address, DT::FP8E4M3FN, {kWidth, kDraftKv})
            : p.weight("draft_wkv", layer, DT::FP8E4M3FN, {kWidth, kDraftKv});
        const auto scale = p.weight("draft_wkv_scale", layer, DT::FP8E8M0, {kWidth / 32, kDraftKv});
        const auto kv_norm = p.weight("draft_kv_norm_weight", layer, DT::BFLOAT16, {kDraftKv});
        const auto output = p.reserve(DT::BFLOAT16, {kRows, kDraftKv});
        in.context.context_project[layer] = p.words({context_q.desc, context_s.desc, kv, scale,
            output.desc, kWidth, kDraftKv, 1, 0, 64, 0, kDraftKv, 1, uint64_t{mla_v9}});
        const auto slots = p.tensor(feedback.context_slots.data + layer * slots_bytes, DT::INT32, {kRows});
        const auto cache = p.tensor(p.rank.cache(TargetCacheBlock::kDraft) + layer * 2 * kWindow * kKvRowBytes,
                                     DT::UINT8, {2 * kWindow, kKvRowBytes});
        in.context.context_publish[layer] = p.words({output.desc, kv_norm, feedback.context_cos.desc,
                                            feedback.context_sin.desc, slots, cache, kStepRows});
    }
    const auto embedding = p.tensor(p.rank.embedding_bases(), DT::INT64, {kTpWorldSize});
    in.context.query_embed = p.words({feedback.query_ids.desc, first.residual.desc, embedding});
    in.context.query_identity = p.words({first.mix.desc});
    in.context.first_prepare = p.words({first.residual.data, first.mix.data, first.normalized.data, first.squares.data});
}

struct WireArena {
    uint64_t inbox;
    uint64_t flags;
    TensorRef wire;
};

WireArena bind_wire_arena(Packets& p, unsigned banks)
{
    return {p.ipc(banks * kStepRows * kWidth * sizeof(uint16_t)),
            p.ipc(banks * kTpWorldSize * sizeof(draft::DraftHc640Tag)),
            p.reserve(DT::BFLOAT16, {kRows, kWidth})};
}

TargetMesh bind_mesh(Packets& p, const WireArena& w, const DraftActivation& previous, const DraftActivation& next,
                     TensorRef post, TensorRef blend, uint64_t notice, uint64_t epoch, uint32_t logical_rank,
                     uint32_t phase, uint64_t normalize, unsigned banks)
{
    const auto ctx = p.rank.communication_context();
    const auto error = p.rank.reserve(kNumClusters * sizeof(uint32_t));
    const auto send = p.words({w.wire.data, w.inbox, w.flags, epoch, logical_rank, kTpWorldSize, kStepRows,
                               2, kWidth / 2, phase, ctx, ctx, banks, 0});
    const auto recv = p.words({w.wire.data, w.inbox, w.flags, previous.residual.data, post.data, blend.data, epoch,
                               next.residual.data, next.mix.data, next.normalized.data, next.rms_squares.data,
                               logical_rank, kTpWorldSize, kStepRows, phase, error, banks, 0});
    return {send, recv, normalize, notice, epoch, normalize ? next.hc_squares.data : 0, 0};
}

struct DraftAttentionPlan {
    uint64_t mk1;
    uint64_t prenorm;
};

DraftAttentionPlan bind_attention(Packets& p, const DraftActivation& from, const DraftFeedback& f,
                                  const WireArena& wire, const TensorRef& positions,
                                  const TensorRef& visibility, int layer, bool mla_v9, uint64_t hc_linear)
{
    const auto mk1kv = p.tensor(p.rank.cache(TargetCacheBlock::kDraft) + layer * 2 * kWindow * kKvRowBytes,
                               DT::UINT8, {2 * kWindow, kKvRowBytes});
    const auto alloc = [&p](DT dtype, uint32_t rows, uint32_t cols) {
        return p.reserve(dtype, {rows, cols}).desc;
    };
    const auto b = [&p, layer](const char* name, std::initializer_list<uint32_t> shape) {
        return p.weight(name, layer, DT::BFLOAT16, shape);
    };
    const auto w = [&p, layer, mla_v9](const char* name, uint32_t k, uint32_t n) {
        if (!mla_v9) return p.weight(name, layer, DT::FP8E4M3FN, {k, n});
        const auto packed = p.rank.draft().mla_v9_weight(name, layer);
        if (packed.bytes != size_t{k} * n)
            throw std::invalid_argument(std::string("Incomplete packed Draft MLA bank: ") + name);
        return p.tensor(packed.address, DT::FP8E4M3FN, {k, n});
    };
    const auto s = [&p, layer](const char* name, uint32_t k, uint32_t n) {
        return p.weight(name, layer, DT::FP8E8M0, {k / 32, n});
    };
    const auto unused_sparse = alloc(DT::FLOAT32, kStepRows * 16 * 16, 512);
    const auto unused_sparse_stats = alloc(DT::FLOAT32, kStepRows * 16 * 16, 16);
    const auto gamma = b("draft_attn_norm_weight", {kWidth});
    const auto normalized = p.reserve(DT::BFLOAT16, {kRows, kWidth});
    const auto payload = p.reserve(DT::FP8E4M3FN, {kRows, kWidth});
    const auto scale = p.reserve(DT::UINT8, {1, mla_v9 ? static_cast<uint32_t>(hc_scale::Bytes) : 2560u});
    if (mla_v9) {
        acl_check(aclrtMemset(reinterpret_cast<void*>(scale.data), hc_scale::Bytes, 0x7f, hc_scale::Bytes),
                  "Init Draft MLA hc_scale neutral");
    }
    const auto scale_rows = mla_v9 ? p.reserve(DT::UINT8, {kRows, 8 * 32}).data : 0;
    const auto inverse = mla_v9 ? p.reserve(DT::FLOAT32, {kStepRows, 8}).data : 0;
    if (mla_v9 && (!scale_rows || !inverse || scale_rows == inverse ||
                   scale_rows % 32 != 0 || inverse % 32 != 0))
        throw std::runtime_error("Invalid Draft MLA Merge/QNorm scratch binding");
    const uint64_t descriptors[] = {
        from.normalized.desc, from.squares.desc, gamma, f.query_active.desc,
        normalized.desc, payload.desc, scale.desc,
        w("draft_wq_a",kWidth,1280), s("draft_wq_a_scale",kWidth,1280),
        w("draft_wkv",kWidth,512), s("draft_wkv_scale",kWidth,512),
        alloc(DT::BFLOAT16,kRows,1280), alloc(DT::BFLOAT16,kRows,512), b("draft_q_norm_weight",{1280}),
        alloc(DT::BFLOAT16,kRows,1280), alloc(DT::FP8E4M3FN,kRows,1280), alloc(DT::UINT8,1,640),
        w("draft_wq_b",1280,4096), s("draft_wq_b_scale",1280,4096), alloc(DT::BFLOAT16,kRows,4096),
        b("draft_kv_norm_weight",{512}), f.query_cos.desc, f.query_sin.desc, f.query_slots.desc, mk1kv,
        alloc(DT::BFLOAT16,kRows,4096), alloc(DT::FLOAT32,kStepRows*5*16,512),
        alloc(DT::FLOAT32,kStepRows*5*16,16), unused_sparse, unused_sparse_stats,
        p.weight("draft_attn_sink",layer,DT::FLOAT32,{8}), alloc(DT::FP8E4M3FN,kRows,4096),
        alloc(DT::UINT8,1,mla_v9 ? 8192u : 2048u), w("draft_wo_a",4096,1024), s("draft_wo_a_scale",4096,1024),
        alloc(DT::FP8E4M3FN,kRows,1024), alloc(DT::UINT8,1,mla_v9 ? 1024u : 512u), w("draft_wo_b",1024,kWidth),
        s("draft_wo_b_scale",1024,kWidth), wire.wire.desc, f.window.desc, visibility.desc, positions.desc,
        mk1kv, f.window.desc,
    };
    static_assert(std::size(descriptors) == draft::kDraftMlaDescriptors);
    draft::DraftMlaPacket packet{{}, scale_rows, inverse, hc_linear};
    std::copy(std::begin(descriptors), std::end(descriptors), packet.descriptors);
    draft::PackedDraftMla packed{packet, {}};
    if (mla_v9) {
        for (size_t i = 0; i < std::size(descriptors); ++i)
            packed.address[i] = p.resolve(descriptors[i]);
    }
    const auto mk1 = mla_v9 ? p.object(packed) : p.object(packet);
    const auto prenorm = layer == 0 ? 0 : norm_args(p, from, gamma, f.query_active.desc, normalized, payload, scale);
    return {mk1, prenorm};
}

draft::DraftMoeBinding bind_moe(Packets& p, const DraftActivation& attn, const DraftActivation& next,
                         const DraftFeedback& f, uint64_t ones, const WireArena& wire, int layer,
                         uint64_t notice, uint64_t epoch, int logical_rank, uint64_t lut,
                         std::array<uint64_t, dsv41_k7::PacketAbiContract::kLeafArgumentWords>& grouped, uint64_t& normalize, bool direct)
{
    constexpr int Shared = 320;
    const auto normalized = p.reserve(DT::BFLOAT16, {kRows,kWidth});
    const auto a = p.reserve(DT::FP8E4M3FN, {kRows,kWidth});
    const auto sa = p.reserve(DT::UINT8, {1, direct ? static_cast<uint32_t>(hc_scale::Bytes) : (kRows * kWidth / 32)});
    if (direct) {
        acl_check(aclrtMemset(reinterpret_cast<void*>(sa.data), hc_scale::Bytes, 0x7f, hc_scale::Bytes),
                  "Init Draft MoE hc_scale neutral");
    }
    const auto gate = p.reserve(DT::BFLOAT16, {kRows,Shared});
    const auto up = p.reserve(DT::BFLOAT16, {kRows,Shared});
    const auto sh = p.reserve(DT::FP8E4M3FN,{kRows,Shared});
    const auto shs = p.reserve(DT::UINT8,{1,kRows*Shared/32});
    const auto scores = p.reserve(DT::FLOAT32,{4,kRows,kDraftExperts});
    const auto weights = [&](const char* name, DT d, uint32_t k, uint32_t n) {
        return p.weight(name, layer, d, {k,n});
    };
    const auto d2d_pad = [&](const char* name, DT dtype, uint32_t k, int fill) {
        const size_t bytes = size_t{k} * Shared;
        const auto address = p.rank.reserve(bytes);
        if (fill) acl_check(aclrtMemset(reinterpret_cast<void*>(address), bytes, fill, bytes), "Draft shared padding");
        const auto data = p.rank.draft().weight(name, layer);
        acl_check(aclrtMemcpy(reinterpret_cast<void*>(address), bytes, reinterpret_cast<void*>(data.address), data.bytes,
                              ACL_MEMCPY_DEVICE_TO_DEVICE), "Draft shared NZ prefix");
        return p.tensor(address,dtype,{k,Shared});
    };
    const auto gamma = p.weight("draft_ffn_norm_weight", layer, DT::BFLOAT16, {kWidth});
    const auto bias = p.weight("draft_correction_bias", layer, DT::FLOAT32, {kDraftExperts});
    const auto gate_w = weights("draft_gate_weight", DT::BFLOAT16, kDraftExperts, kWidth);
    const auto ws1 = direct
        ? p.tensor(p.rank.draft().mla_v9_weight("draft_shared_w1", layer).address, DT::FP8E4M3FN, {kWidth, Shared})
        : d2d_pad("draft_shared_w1", DT::FP8E4M3FN, kWidth, 0);
    const auto ss1 = d2d_pad("draft_shared_w1_scale",DT::FP8E8M0,kWidth/32,127);
    const auto ws3 = direct
        ? p.tensor(p.rank.draft().mla_v9_weight("draft_shared_w3", layer).address, DT::FP8E4M3FN, {kWidth, Shared})
        : d2d_pad("draft_shared_w3", DT::FP8E4M3FN, kWidth, 0);
    const auto ss3 = d2d_pad("draft_shared_w3_scale",DT::FP8E8M0,kWidth/32,127);
    const auto ws2 = weights("draft_shared_w2",DT::FP8E4M3FN,Shared,kWidth);
    const auto ss2 = weights("draft_shared_w2_scale",DT::FP8E8M0,Shared/32,kWidth);
    std::array<std::array<uint64_t, 256>, kTotalCores> lanes{};
    for (auto& lane : lanes) {
        lane[0] = attn.normalized.desc;
        lane[1] = attn.squares.desc;
        lane[2] = gamma;
        lane[3] = f.query_active.desc;
        lane[4] = ones;
        lane[5] = gate_w;
        lane[6] = bias;
        lane[7] = ws1; lane[8] = ss1; lane[9] = ws3; lane[10] = ss3;
        lane[11] = ws2; lane[12] = ss2;
        lane[19] = normalized.desc; lane[20] = a.desc; lane[21] = sa.desc;
        lane[22] = scores.desc;
        lane[30] = gate.desc; lane[31] = up.desc;
        lane[32] = sh.desc; lane[33] = shs.desc; lane[37] = wire.wire.desc;
    }
    const auto lane_addr = p.rank.upload(lanes.data(), sizeof(lanes));
    const auto lane_desc = p.tensor(lane_addr, DT::INT64, {kTotalCores,256});
    std::array<uint64_t,32> outer{};
    outer[27] = lane_desc;
    outer[28] = p.reserve(DT::INT64,{kTotalCores,8}).desc;
    outer[30] = 1;
    outer[31] = logical_rank;
    const auto outer_addr = p.object(outer);
    const auto activation = p.words({gate.desc, up.desc, ones, f.query_active.desc, sh.desc, shs.desc, Shared, kTp8ExpertInter});
    const auto post = p.reserve(DT::FLOAT32,{kRows,4});
    const auto blend = p.reserve(DT::FLOAT32,{kRows,16});
    // The collective uses these exact producer coefficients, supplied in the
    // grouped host binding's sideband until the mesh packet is built.
    grouped[27] = post.data;
    grouped[28] = blend.data;
    const auto hc = hc_args(p, attn,
        weights("draft_hc_ffn_fn",DT::FLOAT32,24,4*kWidth),
        p.weight("draft_hc_ffn_scale",layer,DT::FLOAT32,{3}),
        p.weight("draft_hc_ffn_base",layer,DT::FLOAT32,{24}),
        next.mix.desc,post.desc,blend.desc,true);
    normalize = norm_args(p,attn,gamma,f.query_active.desc,normalized,a,sa);

    constexpr auto slots = kGroupedMoeSlots;
    grouped[2] = p.reserve(DT::INT32,{64}).desc;
    grouped[3] = a.desc; grouped[4] = sa.desc; grouped[7] = lut;
    grouped[8] = p.reserve(DT::INT32,{direct ? 32u : 16u}).desc;
    grouped[9] = p.reserve(DT::INT32,{slots,1}).desc;
    grouped[10] = sh.desc; grouped[11] = shs.desc; grouped[12] = ws2; grouped[13] = ss2;
    grouped[14] = p.reserve(DT::FLOAT32,{slots,16}).desc;
    grouped[15] = p.tensor(wire.inbox, DT::BFLOAT16, {draft::kDraftHcBanks, kStepRows, kWidth});
    grouped[16] = p.reserve(DT::INT32,{slots,16}).desc;
    grouped[17] = p.reserve(DT::INT32,{slots,16}).desc;
    grouped[18] = p.reserve(DT::UINT8,{slots,kGroupedMoePackRows,kGroupedMoePackedBytes}).desc;
    grouped[19] = p.reserve(DT::UINT8,{slots,kGroupedMoePackRows,kGroupedMoePackedScaleBytes}).desc;
    if (!direct) {
        grouped[20] = p.reserve(DT::UINT8,{slots,kGroupedMoeRows,kGroupedMoeFp8Stride}).desc;
        grouped[21] = p.reserve(DT::UINT8,{slots,kGroupedMoeFp8ScaleBytes}).desc;
    }
    grouped[22] = p.reserve(DT::UINT8,{kStepRows,6,kWidth/2}).desc;
    grouped[23] = p.reserve(DT::UINT8,{kStepRows,6,kWidth/32}).desc;
    grouped[43] = 1;
    grouped[44] = p.rank.reserve(kNumClusters * 64);
    draft::DraftMoeBinding binding{outer_addr, activation, 0, hc, notice, epoch,
        static_cast<uint32_t>(float_bits(1.5f)), 0, 0, p.rank.reserve(draft::kDraftRouteBytes)};
    if (direct) {
        binding.input = {p.resolve(gate_w), p.resolve(bias), p.resolve(ws1), p.resolve(ss1),
                         p.resolve(ws3), p.resolve(ss3), normalized.data, a.data, sa.data,
                         scores.data, gate.data, up.data};
    }
    return binding;
}

}  // namespace

DraftTargetCarry reserve_rank_draft_carry(StagedTargetRank& rank)
{
    return {rank.reserve(kRows * 3 * kWidth * sizeof(uint16_t)),
            rank.reserve(kSourceBranches * kRows * 1024 * sizeof(float))};
}

DraftLaunchBinding bind_rank_draft(StagedTargetRank& rank, const TargetPrepareBinding& prepared,
                                   uint64_t final_residual, uint64_t final_mix,
                                   const IpcMesh::Bases& peers, uint32_t logical_rank, uint32_t trace_capacity,
                                   DraftTargetCarry carry, uint32_t history_capacity, uint64_t activation_lut, bool pipeline, bool profile_pipeline)
{
    if (logical_rank >= kTpWorldSize || !carry.taps || !carry.source_journal ||
        !prepared.inputs.hc_notice || !history_capacity || history_capacity % kWindow)
        throw std::invalid_argument("Draft requires live Target taps, Source journal, HC notice and committed cache geometry");
    Packets packets(rank, peers[logical_rank]);
    DraftTailInputs input{};
    input.target_residual = final_residual;
    input.target_mix = final_mix;
    const auto feedback = bind_control(packets,input,prepared,carry,logical_rank,history_capacity);
    std::array<DraftActivation,kDraftLayers+1> residual{};
    for (auto& layer : residual) layer = activation(packets);
    input.draft_residual = residual.back().residual.data;
    input.draft_mix = residual.back().mix.data;

    std::vector<uint16_t> constant(kWidth, 0x3f80);
    const auto ones = packets.tensor(rank.upload(constant.data(), constant.size()*sizeof(uint16_t)),
                                     DT::BFLOAT16,{kWidth});
    bind_context(packets,input,carry,prepared,feedback,residual.front(),logical_rank,ones,pipeline);
    const auto visibility = packets.reserve(DT::INT32,{kDraftPackedWindow});
    const auto positions = packets.reserve(DT::INT32,{kRows});
    input.context.position_word = prepared.data[0] + 2 * sizeof(uint32_t);
    input.context.query_positions = positions.data;
    input.context.key_positions = visibility.data;
    const unsigned banks = pipeline ? 1 : draft::kDraftHcBanks;
    std::array<WireArena, kDraftLayers> attention_wires{}, moe_wires{};
    const auto first_wire = bind_wire_arena(packets, banks);
    for (uint32_t j = 0; j < kDraftLayers; ++j) {
        attention_wires[j] = pipeline && j ? bind_wire_arena(packets, banks) : first_wire;
        moe_wires[j] = pipeline ? bind_wire_arena(packets, banks) : first_wire;
    }
    const auto epoch = rank.reserve(64);
    if (!activation_lut) throw std::invalid_argument("Missing shared grouped activation lookup table");
    std::array<TensorRef, kDraftLayers> attn_post{}, attn_blend{};
    std::array<DraftActivation, kDraftLayers> intermediates{};
    std::array<HcBundle, kDraftLayers> attn_hcs{};
    std::array<DraftAttentionPlan, kDraftLayers> attention{};
    for (uint32_t j = 0; j < kDraftLayers; ++j) {
        attn_post[j] = packets.reserve(DT::FLOAT32, {kRows, 4});
        attn_blend[j] = packets.reserve(DT::FLOAT32, {kRows, 16});
        intermediates[j] = activation(packets);
        attn_hcs[j] = hc_args_bundle(packets, residual[j],
            packets.weight("draft_hc_attn_fn", j, DT::FLOAT32, {24, 4 * kWidth}),
            packets.weight("draft_hc_attn_scale", j, DT::FLOAT32, {3}),
            packets.weight("draft_hc_attn_base", j, DT::FLOAT32, {24}),
            intermediates[j].mix.desc, attn_post[j].desc, attn_blend[j].desc, j != 0);
        attention[j] = bind_attention(packets, residual[j], feedback, attention_wires[j], positions, visibility, j,
                                      pipeline, attn_hcs[j].linear);
    }
    for (uint32_t j = 0; j < kDraftLayers; ++j) {
        auto& layer = input.layers[j];
        const auto& a = attention_wires[j];
        const auto& m = moe_wires[j];
        const auto& post = attn_post[j];
        const auto& blend = attn_blend[j];
        const auto& intermediate = intermediates[j];
        const auto attn_hc = attn_hcs[j].packet;
        uint64_t normalize{};
        layer.moe = bind_moe(packets,intermediate,residual[j+1],feedback,ones,m,j,
                             prepared.inputs.hc_notice,epoch,logical_rank,activation_lut,layer.grouped_tp8,normalize,pipeline);
        layer.attention_collective = bind_mesh(packets,a,residual[j],intermediate,post,blend,
                                               prepared.inputs.hc_notice,epoch,logical_rank,2*j,normalize,banks);
        layer.attention = {attention[j].mk1, attn_hc, layer.attention_collective.post,
                           prepared.inputs.hc_notice, epoch, static_cast<uint32_t>(attention[j].prenorm != 0), pipeline};
        const auto next = j + 1 < kDraftLayers ? attention[j + 1] : DraftAttentionPlan{};
        layer.moe_collective = bind_mesh(packets,m,intermediate,residual[j+1],
            {layer.grouped_tp8[27],0},{layer.grouped_tp8[28],0},
            prepared.inputs.hc_notice,epoch,logical_rank,2*j+1,next.prenorm,banks);
        layer.next_attention = next.mk1;
        layer.attention_stream = a.flags;
        layer.moe_stream = m.flags;
        layer.moe.mesh_post = layer.moe_collective.post;
        layer.moe.reserved = pipeline;
        layer.grouped_tp8[draft::kPipelinePanelHitsArg] =
            pipeline && profile_pipeline ? rank.reserve(kNumClusters * 64) : 0;
        layer.grouped_tp8[draft::kPipelineLayoutArg] = pipeline ? 2 : 0;
    }
    return rank.draft().bind_tail(input, trace_capacity);
}
}  // namespace dsv41_k7::runtime
