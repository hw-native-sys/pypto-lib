#include "target_leaf_packets.hpp"
#include "w2_compact_loader.hpp"

#include <dsv41_k7/moe_p5.hpp>
#include <dsv41_k7/moe_scatter.hpp>

#include <algorithm>
#include <stdexcept>

namespace dsv41_k7::runtime {
namespace {
bool address(uint64_t value) { return value != 0 && value % 8 == 0; }

template <size_t N>
bool addresses(const std::array<uint64_t, N> &values)
{
    return std::all_of(values.begin(), values.end(), address);
}

void bind_common(LeafArguments &args, uint64_t stripe_ready, uint64_t fault, uint64_t trace,
                 uint32_t epoch, uint32_t layer)
{
    if (!epoch || layer >= kTargetLayers || !address(stripe_ready) || !address(fault) ||
        (trace != 0 && !address(trace)))
        throw std::invalid_argument("Invalid Target leaf epoch or recording binding");
    args[43] = epoch;
    args[44] = stripe_ready;
    args[45] = layer;
    args[46] = trace;
    args[47] = fault;
}
}

LeafArguments make_target_mla_args(const TargetMlaInputs &inputs)
{
    if (!addresses(inputs.tensors) || !address(inputs.gather_plan) || !address(inputs.latent_ready))
        throw std::invalid_argument("Missing Target MLA tensor, gather plan or readiness buffer");
    LeafArguments args{};
    std::copy(inputs.tensors.begin(), inputs.tensors.end(), args.begin());
    args[18] = kStepRows;
    args[19] = 8;  // heads per TP rank
    args[20] = 128;
    args[21] = 512;
    args[22] = 4;  // four-way 160-column lane layout
    args[23] = inputs.wire_row;
    args[24] = kStepRows;
    args[25] = inputs.gather_plan;
    args[26] = inputs.latent_ready;
    args[27] = inputs.epoch;
    bind_common(args, inputs.stripe_ready, inputs.fault, inputs.trace, inputs.epoch, inputs.layer);
    return args;
}

LeafArguments make_target_moe_args(const TargetMoeInputs &inputs)
{
    constexpr uint64_t w13_bytes = uint64_t{kTargetExperts} * kTp8ExpertInter * kHiddenSize;
    constexpr uint64_t w13_scale_bytes = 2 * w13_bytes / 32;
    const bool compact = inputs.w2_layout == 0 && inputs.w2_bytes == kW2CompactLayerBytes &&
                         inputs.w2_scale_bytes == kW2CompactLayerScaleBytes;
    const bool burst = inputs.w2_layout == moe::kW2BurstLayout && inputs.w2_bytes == kW2BurstLayerBytes &&
                       inputs.w2_scale_bytes == 0;
    const bool records = inputs.w13_bytes == w13_bytes + w13_scale_bytes && !inputs.w13_scale_bytes;
    const bool separate = inputs.w13_bytes == w13_bytes && inputs.w13_scale_bytes == w13_scale_bytes;
    if ((!records && !separate) || (!compact && !burst))
        throw std::invalid_argument("Invalid 288-wide W13 or tagged Target W2 carrier extent");
    if (!addresses(inputs.tensors))
        throw std::invalid_argument("Missing Target MoE activation, routes, weight descriptor or scratch");
    if (!burst || inputs.p5_control == 0 || inputs.p5_control % 64)
        throw std::invalid_argument("P5 Target MoE requires interleaved W2 and an aligned readiness buffer");
    LeafArguments args{};
    std::copy(inputs.tensors.begin(), inputs.tensors.end(), args.begin());
    args[24] = kTpWorldSize;
    args[25] = 1;
    args[26] = inputs.wire_row;
    args[moe::kW2BurstLayoutArg] = inputs.w2_layout;
    args[moe::p5::ControlArg] = inputs.p5_control;
    // Draft still uses its original grouped packet and leaves these slots empty.
    args[moe::hybrid::PlanArg] = inputs.scatter_plan;
    args[moe::hybrid::ScheduleArg] = inputs.scatter_schedule;
    args[moe::hybrid::RecordArg] = records ? moe::hybrid::Record : 0;
    bind_common(args, inputs.stripe_ready, inputs.fault, inputs.trace, inputs.epoch, inputs.layer);
    return args;
}

void validate_target_source(const indexer::Packet &p, uint32_t layer)
{
    const bool source = std::find(std::begin(kSourceLayers), std::end(kSourceLayers), layer) != std::end(kSourceLayers);
    const auto page_rows = static_cast<uint32_t>(p.ratio == 2 ? indexer::kC2APageRows : indexer::kC1APageRows);
    if (!source || p.version != indexer::kB1IndexerVersion || p.layer != layer ||
        (p.anchor != 16384 && p.anchor != 16385) ||
        (p.ratio != 1 && p.ratio != 2) || p.score_page_rows != page_rows ||
        !p.score_pages || !p.score_table_entries || !p.attention_page_rows ||
        !p.attention_table_entries || p.committed_attention_rows >= p.attention_rows || !p.window_rows)
        throw std::invalid_argument("Invalid frozen Source indexer geometry");
    for (auto ptr : {p.query_payload, p.query_scale, p.query_weights, p.key_payload, p.key_scale,
                     p.score_table, p.attention_table, p.window_indices, p.candidate_keys, p.candidate_ids,
                     p.logical_top, p.physical_top, p.run_plan, p.faults}) {
        if (!address(ptr)) throw std::invalid_argument("Incomplete Target Source indexer binding");
    }
    if (p.trace && (!address(p.trace) || !p.trace_capacity))
        throw std::invalid_argument("Invalid Source trace buffer");
}

void validate_target_engram(const engram::LookupArgs &p, uint32_t layer)
{
    if ((layer != kEngramLayers[0] && layer != kEngramLayers[1]) ||
        p.bank != static_cast<uint32_t>(layer == kEngramLayers[1]) || p.reserved ||
        !addresses(std::array{p.shard_bases, p.hashes, p.active_rows, p.payload, p.scales, p.faults}))
        throw std::invalid_argument("Invalid Target Device Engram packet");
}

void validate_target_hc(const comm::FusedHc640Packet &p, uint32_t rank)
{
    if (rank >= kTpWorldSize || p.rank != rank || p.scratch % 128 ||
        !addresses(std::array{p.hc.inbox_bf16, p.hc.residual_in, p.hc.residual_out, p.hc.collapse_bf16,
                             p.hc.residual_squares, p.hc.collapse_squares, p.hc.coeff_pre, p.hc.coeff_post,
                             p.hc.coeff_mix, p.hc.weight_fn, p.hc.projection, p.scratch, p.next_parts,
                             p.next_residual_squares, p.next_collapse_squares}))
        throw std::invalid_argument("Incomplete Target fused HCCS/HC640 state");
    if (p.metadata_layout != comm::HcMetadataLayout::kAssembledDirect)
        throw std::invalid_argument("Target fused HC requires assembled-direct metadata");
    for (const auto *bank : {&p.scatter, &p.collapse, &p.metadata}) {
        if (!address(bank->source)) throw std::invalid_argument("Missing HCCS producer window");
        for (const auto &peer : bank->peer) {
            if (!address(peer.payload) || !peer.ready || peer.ready % 128 || !peer.retired || peer.retired % 128)
                throw std::invalid_argument("HCCS peer bank must contain cacheline-aligned readiness and credits");
        }
    }
}
}  // namespace dsv41_k7::runtime
