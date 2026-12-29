#include <dsv41_k7/hc_scale.hpp>
#include "target_model_packets.hpp"
#include "ascend_kernels/mla/reuse_v2/packet.hpp"
#include <dsv41_k7/reuse_mla.hpp>

#include "host_build_graph/tensor.h"
#include <dsv41_k7/engram_if.hpp>
#include "target_moe_packets.hpp"
#include "target_hc640_v1.hpp"
#include "ascend_kernels/select/indexer_resident_plan.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace dsv41_k7::runtime {
namespace {
using comm::kHcStreams;
constexpr uint32_t M = 16, S = kStepRows, H = kHiddenSize;
constexpr uint32_t X = M * 4 * H * sizeof(float), Z = M * H * sizeof(float);
constexpr uint32_t kWindowCacheRows = 2 * 128, kWindowRowBytes = 544, kCompressedRowBytes = 320;
constexpr uint32_t KV = kWindowCacheRows * kWindowRowBytes, Specs = S * 512;

uint64_t pair(uint32_t a, uint32_t b) { return a | (uint64_t{b} << 32); }
uint64_t fp32(float value)
{
    uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

struct Pack {
    StagedTargetRank &rank;
    uint64_t base;
    size_t offset = 0;

    uint64_t words(std::initializer_list<uint64_t> args) {
        return rank.upload(args.begin(), args.size() * sizeof(uint64_t));
    }
    template <size_t N>
    uint64_t words(const std::array<uint64_t, N> &args) {
        return rank.upload(args.data(), sizeof(args));
    }
    uint64_t view(uint64_t address, uint32_t bytes) {
        const auto t = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(address), &bytes, 1, DataType::UINT8);
        return rank.upload(&t, sizeof(t));
    }
    uint64_t cache_view(uint64_t address, uint32_t rows, uint32_t row_bytes) {
        const uint32_t shape[]{rows, row_bytes};
        const auto t = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(address), shape, 2, DataType::UINT8);
        return rank.upload(&t, sizeof(t));
    }
    uint64_t scratch(uint32_t bytes) { return view(rank.reserve(bytes), bytes); }
    uint64_t weight(uint32_t layer, const char *name) {
        const auto &weight = rank.weight(layer, name);
        return view(weight.address, weight.bytes);
    }
    uint64_t window(size_t bytes) {
        const auto low = (offset + 127) & ~size_t{127};
        offset = low + bytes;
        if (offset > 8 * 1024 * 1024) throw std::runtime_error("Target IPC layout overlaps Draft");
        return base + low;
    }
};

struct SourceWindow {
    uint64_t fine;
    uint64_t coarse;
    uint64_t fine_signal;
    uint64_t coarse_signal;
};

struct SourcePackets {
    uint64_t packet;
    uint64_t project;
    uint64_t score;
};

SourcePackets bind_source(Pack &p, const TargetPrepareBinding &prep, const SourceWindow &ipc,
                          uint32_t layer, uint32_t rank, uint32_t history, TargetSourceCarry carry,
                          const std::array<uint64_t, 47> &mla, uint64_t pool,
                          SourceL2Probe *probe, uint64_t physical_top)
{
    const uint32_t owner = std::find(std::begin(kSourceLayers), std::end(kSourceLayers), layer) - std::begin(kSourceLayers);
    const uint32_t bank = std::min(3u, owner), ratio = layer < 20 ? 2 : 1, page = ratio == 2 ? 64 : 128;
    const uint32_t producer = kSourceLayers[bank], page_count = history / 64;
    const uint64_t cache_rows = history + 16;
    const auto idx = p.rank.cache(TargetCacheBlock::kIndex) + bank * cache_rows * 68;
    const auto cmp = p.rank.cache(TargetCacheBlock::kCompressed) + bank * cache_rows * 320;
    const auto pages = p.rank.cache(TargetCacheBlock::kPages) + bank * page_count * 4;
    const auto ring = p.rank.cache(TargetCacheBlock::kCompressor) + bank * 8 * 1024 * 4;
    const auto journal = carry.journal + bank * M * 1024 * 4;
    const auto idxd = p.view(idx, cache_rows * 68);
    const auto cmpd = p.view(cmp, cache_rows * 320);
    const auto table = p.view(pages, page_count * 4);
    const auto request = prep.descriptors[8];

    const auto rawq = p.rank.reserve(M * 4096 * 4), weights = p.rank.reserve(M * 32 * 4);
    const auto projected = p.rank.reserve(M * kOneHopSquareRowWords * 4), gates = p.rank.reserve(M * kOneHopSquareRowWords * 4);
    const auto latent = p.rank.reserve(M * 512 * 2), idx_proj = p.rank.reserve(M * 128 * 4);
    const auto key = p.rank.reserve(M * 128 * 2), local_top = p.rank.reserve(S * 1024 * 4);
    const auto local_pool = p.rank.reserve(S * 4096 * 4), plan = p.scratch(S * 2064 * 4);
    const auto query_data = p.rank.reserve(S * 2048), query = p.view(query_data, S * 2048);
    const auto query_scale_data = p.rank.reserve(S * 128), query_scales = p.view(query_scale_data, S * 128);
    if (probe) {
        probe->fields = {{
            {"index-query", query_data, S * 2048},
            {"index-query-scales", query_scale_data, S * 128},
            {"source-factors", weights, S * 32 * sizeof(float)},
            {"latent-bf16", latent, S * 512 * sizeof(uint16_t)},
            {"index-wk-fp32", idx_proj, S * 128 * sizeof(float)},
            {"provisional-index", idx + history * 68, S * 68},
            {"provisional-kv", cmp + history * 320, S * 320},
            {"logical-page-table", pages, page_count * sizeof(int32_t)},
            {"physical-top512", physical_top, Specs * sizeof(int32_t)},
            {"remap-dma-plan", physical_top + Specs * sizeof(int32_t),
                 track3::indexer::ResidentSelectedBytes - Specs * sizeof(int32_t)},
            {"peer-local-offers", ipc.fine, S * 1024 * sizeof(uint32_t)},
        }};
    }
    const auto rawqd = p.view(rawq, M * 4096 * 4), weightd = p.view(weights, M * 32 * 4);
    const auto projd = p.view(projected, M * kOneHopSquareRowWords * 4), gatesd = p.view(gates, M * kOneHopSquareRowWords * 4);
    const auto latentd = p.view(latent, M * 512 * 2), idxprojd = p.view(idx_proj, M * 128 * 4);
    const auto keyd = p.view(key, M * 128 * 2), local_topd = p.view(local_top, S * 1024 * 4);
    const auto local_poold = p.view(local_pool, S * 4096 * 4);
    const auto qcos = p.view(prep.data[15] + M * 32 * 4, M * 32 * 4);
    const auto qsin = p.view(prep.data[16] + M * 32 * 4, M * 32 * 4);
    const auto ccos = p.view(prep.data[17] + bank * M * 32 * 4, M * 32 * 4);
    const auto csin = p.view(prep.data[18] + bank * M * 32 * 4, M * 32 * 4);
    const auto w = p.weight(producer, ratio == 2 ? "c2a_compressor_wkv" : "c1a_compressor_wkv");
    const auto pair_proj = ratio == 2 ? p.words({mla[4], w, p.weight(producer, "c2a_compressor_wgate"),
                                                projd, gatesd, H, 512}) : 0;
    const auto project = p.words({mla[4], w, projd, H, 512});
    const auto project_idx = p.words({latentd, p.weight(producer, "index_wk"), idxprojd, 512, 128});
    const auto publish = p.words({latentd, keyd, ccos, csin, request, cmpd, idxd, S, ratio, history});
    const auto quant_query = p.words({rawqd, qcos, qsin, query, query_scales, S});
    const auto reindex = layer > 20 ? 1u : 0u, coarse = layer == 20 ? 1u : 0u;
    const auto scan = p.words({query, query_scales, weightd, idxd, table, request, plan, p.scratch(S * 2176),
                               local_topd, local_poold, rank, page, page_count, history, ratio, 2, reindex, coarse, S, 8
                               , p.rank.source_archive(bank), p.rank.source_archive_position()
                               });
    const auto merge_fine = p.words({local_topd, request, table, mla[44], 0, 0, S, 512, 8, page, page_count, history, ratio, 1});
    const auto merge_coarse = p.words({local_poold, request, table, pool, 0, 0, S, 2048, 8, page, page_count, history, ratio, 0});
    const auto context = p.rank.communication_context();
    const auto faults = p.rank.reserve(2 * 32 * 32 * 4);
    const auto packet = p.words({ipc.fine, ipc.fine_signal, context, faults, pair(rank, 8), pair(owner + 1, owner),
                                 ipc.coarse, ipc.coarse_signal, context, faults + 32 * 32 * 4, pair(rank, 8), pair(owner + 1, 0),
                                 pair_proj, project, project_idx, publish, quant_query,
                                 p.words({pool, request, table, plan, page, page_count, history}), scan, merge_fine, merge_coarse,
                                 projected, gates, p.rank.weight(producer, "compressor_norm_weight").address,
                                 prep.data[8], ring, journal, latent, idx_proj,
                                 p.rank.weight(producer, "index_norm_weight").address, key, local_top, local_pool,
                                 0, pair(S, ratio), pair(reindex, coarse)});
    // SourceBridge uses the FP32 N128 specialization on the TP8 window path.
    using Geometry = SourceMlaContract::Geometry;
    static_assert(Geometry::dim == 128 && Geometry::index_heads * Geometry::dim == 4096);
    const auto query_project = p.words({mla[15], mla[16], p.weight(layer, "index_wq_b"), p.weight(layer, "index_wq_b_scale"),
                                        rawqd, Geometry::query_width, 4096, 1, 1, Geometry::dim, 0, 4096, 1,
                                        p.rank.weight(layer,"source_v2").address});
    return {packet, query_project, p.words({mla[4], p.weight(layer, "index_weights_proj"), weightd, H, 32})};
}

struct Halo { uint64_t inbox; uint64_t flags; };

uint64_t bind_hc(Pack &p, uint32_t layer, uint64_t residual, uint64_t pre, uint64_t post,
                 uint64_t combine, bool ffn, uint64_t panel_squares, reuse_v2::Frame *frame = nullptr)
{
    const auto x = p.view(residual, X);
    const auto partial = p.rank.reserve(32 * M * 32 * 4);
    const auto parts = p.view(partial, 32 * M * 32 * 4);
    const auto stats = panel_squares ? p.view(panel_squares, M * kOneHopSquareRowWords * sizeof(float))
                                    : p.scratch(M * 20 * sizeof(float));
    const auto linear = p.words({x, p.weight(layer, ffn ? "hc_ffn_fn_full" : "hc_attn_fn_full"), parts, S, M});
    const auto rms = p.words({x, stats, S});
    const auto coeff = p.words({parts, stats, p.weight(layer, ffn ? "hc_ffn_scale" : "hc_attn_scale"),
                                p.weight(layer, ffn ? "hc_ffn_base" : "hc_attn_base"), p.view(pre, M * 4 * 4),
                                p.view(post, M * 4 * 4), p.view(combine, M * 16 * 4), S, fp32(1e-6f), 20, 32u, M});
    if (frame) {
        frame->address[45] = residual;
        frame->address[46] = p.rank.weight(layer, "hc_attn_fn_full").address;
        frame->address[47] = partial;
        frame->coeff = coeff;
    }
    return p.words({linear, rms, coeff});
}

struct EngramWindows { Halo values; Halo stats; };

uint64_t bind_engram(Pack &p, const TargetPrepareBinding &prep, const EngramWindows &ipc, uint32_t rank,
                     uint32_t layer, uint64_t residual, uint64_t output)
{
    const uint32_t bank = layer == kEngramLayers[1] ? 1 : 0;
    const auto payload = p.rank.reserve(M * engram::kWidth);
    const auto scales = p.rank.reserve(M * engram::kWidth / 32);
    const auto lookup_fault = p.rank.reserve(64 * 64);
    const auto hashes = prep.data[19] + bank * S * engram::kFeatures * 4;
    const auto lookup = p.words({p.rank.shard_bases(), hashes, prep.inputs.active_rows, payload, scales, lookup_fault, bank});
    const auto projected = p.scratch(M * 3200 * 2), squared = p.scratch(M * 16 * 4);
    const auto local = p.rank.reserve(S * 8 * 4), x_sq = p.rank.reserve(S * 4 * 16 * 4);
    const auto gates = p.rank.reserve(S * 4 * 16 * 4), packed = p.rank.reserve(S * 8 * 4);
    const auto local_desc = p.view(local, S * 8 * 4);
    const auto x = p.view(residual, X), out = p.view(output, X);
    const auto epoch = prep.inputs.epoch_snapshot + 2 * 64;
    const auto context = p.rank.communication_context();
    const auto faults = p.rank.reserve(2 * 32 * 32 * 4);
    const auto project = p.words({p.view(payload, M * engram::kWidth), p.view(scales, M * engram::kWidth / 32),
                                  p.weight(layer, "engram_wkv"), p.weight(layer, "engram_wkv_scale"),
                                  projected, engram::kWidth, 3200, 1, 0, 128, 0, 3200, 1});
    const auto square = p.words({projected, squared});
    const auto dot = p.words({projected, x, p.weight(layer, "engram_weight"), squared,
                              local_desc, p.view(x_sq, S * 4 * 16 * 4), rank});
    const auto gate = p.words({epoch, p.view(x_sq, S * 4 * 16 * 4), local_desc, ipc.stats.inbox,
                               p.view(gates, S * 4 * 16 * 4), context});
    const auto apply = p.words({epoch, x, p.view(gates, S * 4 * 16 * 4), projected, ipc.values.inbox,
                                out, 64, rank, context});
    const auto owned = ipc.values.inbox + (bank * 8 + rank) * S * 640 * 2;
    const auto exchange = p.words({ipc.values.inbox, ipc.values.flags, context, faults,
        pair(rank, 8), pair(bank + 1, bank),
        ipc.stats.inbox, ipc.stats.flags, context, faults + 32 * 32 * 4, pair(rank, 8), pair(bank + 1, bank),
        lookup, 0, project, square, dot, gate, apply, local, packed, bank, owned});
    return p.words({lookup, exchange, epoch});
}

}  // namespace

TargetModelBinding bind_target_model(StagedTargetRank &rank, TargetPrepareBinding &prep,
                                      const IpcMesh::Bases &peers, uint32_t logical_rank,
                                      uint32_t history, TargetSourceCarry carry,
                                      const std::filesystem::path &activation_lut,
                                      TargetDiagPacket *diagnostic, SourceL2Probe *source_probe)
{
    if (logical_rank >= kTpWorldSize || !peers.at(logical_rank) || !carry.journal || !carry.taps ||
        !prep.inputs.hc_notice || !rank.communication_context() || !rank.shard_bases() || history % 128)
        throw std::invalid_argument("Missing real Target rank runtime state");
    Pack p{rank, peers[logical_rank]};
    std::array<uint64_t, kOneHopBanks> wire_windows{};
    for (auto &window : wire_windows) window = p.window(sizeof(TargetOneHopWindow));
    const SourceWindow source_ipc{p.window(8 * 8 * S * 1024 * 4), p.window(8 * S * 4096 * 4),
                                   p.window(64 * 32 * 4), p.window(8 * 32 * 4)};
    const EngramWindows engram_ipc{{p.window(2 * 8 * S * 640 * 2), p.window(32 * 32 * 4)},
                                    {p.window(16 * S * 8 * 4), p.window(16 * 32 * 4)}};
    const auto make_wire = [](uint64_t base) { return base + offsetof(TargetOneHopWindow, wire); };
    const auto first_h1 = target_onehop_bank(target_hc_generation(1, 0, true));
    const auto second_h1 = target_onehop_bank(target_hc_generation(1, 1, true));
    const auto local_ring = p.base + target_hc80_ipc_offset();
    const auto first_wire = target_hc80_wire(local_ring, 1, 0, false);
    auto moe = make_target_moe_workspace(rank, prep.inputs.active_rows, activation_lut, first_wire);
    moe.leaf.tensors[15] = p.view(first_wire, 2 * kHc80Hops * kHc80WireBytes);
    (void)second_h1;
    const auto ob_ready = rank.reserve(kNumClusters * sizeof(comm::HcProducerStripe));
    const auto w2_ready = rank.reserve(kNumClusters * sizeof(comm::HcProducerStripe));
    const auto z = rank.reserve(Z), z_sq = rank.reserve(M * kOneHopSquareRowWords * 4);
    const auto ffn_sq = rank.reserve(M * kOneHopSquareRowWords * 4), after_engram = rank.reserve(X);
    const auto after_a = rank.reserve(X), after_m = rank.reserve(X);
    const auto pre = rank.reserve(M * 4 * 4), post = rank.reserve(M * 4 * 4), comb = rank.reserve(M * 16 * 4);
    const auto ffn_pre = rank.reserve(M * 4 * 4), ffn_post = rank.reserve(M * 4 * 4), ffn_comb = rank.reserve(M * 16 * 4);
    const auto win = p.scratch(S * 5 * M * kOneHopSquareRowWords * 4), win_stats = p.scratch(S * 5 * M * 16 * 4);
    reuse_v2::Frame common{};
    auto scratch = [&](unsigned index, uint32_t bytes) {
        common.address[index] = rank.reserve(bytes);
        return p.view(common.address[index], bytes);
    };
    static_assert(S * 16 * M * kOneHopSquareRowWords * 4 >= 4 * 1024 * 1024);
    const auto sparse = scratch(28, S * 16 * M * kOneHopSquareRowWords * 4);
    common.ordered = common.address[28] + reuse_v2::Ordered::base;
    common.request = prep.data[8];
    const auto sparse_stats = scratch(29, S * 16 * M * 16 * 4);
    const auto norm_data = rank.reserve(M * H * 2);
    const auto norm = p.view(norm_data, M * H * 2);
    const auto q_raw_payload = rank.reserve(M * H);
    const auto in_q = p.view(q_raw_payload, M * H);
    const auto q_raw_scales = rank.reserve(hc_scale::Bytes);
    const auto in_s = p.view(q_raw_scales, hc_scale::Bytes);
    const auto q_raw_data = rank.reserve(M * 1280 * 2), kv_raw_data = rank.reserve(M * 512 * 2);
    const auto q_raw = p.view(q_raw_data, M * 1280 * 2), kv_raw = p.view(kv_raw_data, M * 512 * 2);
    if (diagnostic) {
        diagnostic->raw_query = q_raw_data;
        diagnostic->raw_kv = kv_raw_data;
    }
    common.activation = rank.reserve(reuse_v2::Delivery::Bytes);
    common.address[5] = q_raw_payload;
    common.address[6] = q_raw_scales;
    common.address[11] = q_raw_data;
    common.address[12] = kv_raw_data;
    const auto q_norm = p.scratch(M * 1280 * 2), qdata = scratch(15, M * 1280), qs = scratch(16, M * 1280 / 32);
    const auto unrot = scratch(19, M * 4096 * 2), query = p.scratch(M * 4096 * 2);
    const auto merge = scratch(31, M * 4096), merge_s = scratch(32, M * 4096 / 8);
    const auto ob = scratch(35, M * 1024), ob_s = scratch(36, M * 1024 / 16);
    const auto merge_scales = rank.reserve(M * 8 * 32);
    const auto q_inverse = rank.reserve(kStepRows * 32);
    const auto pool = p.scratch(S * 2048 * 4);
    std::array<uint64_t, 8> tops{}, top_data{};
    uint64_t first_top = 0;
    for (auto &top : tops) {
        static_assert(Specs == track3::indexer::ResidentIds);
        const auto address = rank.reserve(track3::indexer::ResidentSelectedBytes);
        if (!first_top) first_top = address;
        top_data[&top - tops.data()] = address;
        top = p.view(address, Specs * sizeof(int32_t));
    }
    const auto empty_top = p.scratch(Specs * 4);
    std::array<uint64_t, kOneHopBanks> wire_views{};
    for (size_t bank = 0; bank < wire_views.size(); ++bank)
        wire_views[bank] = p.view(make_wire(wire_windows[bank]), S * H * sizeof(uint16_t));
    std::array<uint64_t, kTargetLayers> attention_stats{};
    for (int layer = 1; layer < kTargetLayers; ++layer)
        if (h1_primes_target_layer(layer)) attention_stats[layer] = rank.reserve(M * kOneHopSquareRowWords * sizeof(float));
    const auto ffn_panels = rank.reserve(M * kOneHopSquareRowWords * sizeof(float));
    const auto qz = p.view(z, Z), qsq = p.view(z_sq, M * 64 * 4);
    const auto mn = p.view(moe.normalized, M * H * 2), mp = p.view(moe.payload, M * H);
    const auto ms = p.view(moe.scales, hc_scale::Bytes);
    const auto active = prep.descriptors[11];
    const auto epoch = prep.inputs.epoch_snapshot;

    TargetModelBinding model{};
    uint64_t residual = prep.residual, identity = prep.mix;
    const auto make_mesh = [&](int bank, uint64_t ready, uint64_t source, uint64_t output,
                                uint64_t before, uint64_t after, uint64_t mix, uint64_t normalize,
                                uint64_t tap, uint64_t coeff, uint64_t next_squares
                                , uint64_t carry_z = 0
                                , uint32_t current_layer = kTargetLayers
                                ) {
        TargetOneHop mesh{};
        for (uint32_t peer = 0; peer < kTpWorldSize; ++peer) {
            mesh.peers[peer] = peers[peer] + wire_windows[bank] - p.base;
            mesh.ring[peer] = peers[peer] + target_hc80_ipc_offset();
        }
        mesh.producer_ready = ready;
        mesh.epoch_snapshot = epoch;
        mesh.residual = source;
        mesh.output = output;
        mesh.pre = before;
        mesh.post = after;
        mesh.mix = mix;
        mesh.normalize = normalize;
        mesh.tap = tap;
        mesh.coeff = coeff;
        mesh.next_squares = next_squares;
        mesh.carry_z = carry_z;
        if (normalize) {
            mesh.rms = {ffn_sq, rank.weight(current_layer, "ffn_norm_weight").address,
                        prep.inputs.active_rows, moe.normalized, moe.payload, moe.scales, moe.normalized};
        } else if (carry_z) {
            if (!h1_primes_target_layer(current_layer+1)) throw std::logic_error("Invalid H1 prime layer");
            mesh.rms = {z_sq, rank.weight(current_layer+1, "attn_norm_weight").address,
                        prep.inputs.active_rows, norm_data, q_raw_payload, q_raw_scales, 0};
        }
        mesh.rank = logical_rank;
        return rank.upload(&mesh, sizeof(mesh));
    };
    for (uint32_t layer = 0; layer < kTargetLayers; ++layer) {
        auto &input = model.layers[layer];
        const bool is_engram = layer == kEngramLayers[0] || layer == kEngramLayers[1];
        const bool fresh = layer == 0 || is_engram;
        const bool tap_layer = layer >= 36 && layer <= 38;
        const auto x = is_engram ? after_engram : residual;
        const auto h0_bank = target_onehop_bank(target_hc_generation(1, layer, false));
        const auto h1_bank = target_onehop_bank(target_hc_generation(1, layer, true));
        const auto awire = target_hc80_wire(local_ring, 1, layer, false);
        const auto mwire = target_hc80_wire(local_ring, 1, layer, true);
        const auto &layer_moe = moe;
        (void)first_h1;
        const auto next = after_m;
        if (is_engram) input.engram = bind_engram(p, prep, engram_ipc, logical_rank, layer, residual, x);
        const auto group = std::upper_bound(std::begin(kSourceLayers), std::end(kSourceLayers), layer);
        const auto owner = group == std::begin(kSourceLayers) ? 0u : static_cast<uint32_t>(group - std::begin(kSourceLayers) - 1);
        const auto bank = std::min(owner, 3u);
        const auto comp = rank.cache(TargetCacheBlock::kCompressed) + bank * uint64_t{history + M} * kCompressedRowBytes;
        const auto window = rank.cache(TargetCacheBlock::kWindow) + layer * KV;
        const auto rotary = (layer < 2 ? 0 : M * 32 * 4);
        const auto cos = p.view(prep.data[15] + rotary, M * 32 * 4), sin = p.view(prep.data[16] + rotary, M * 32 * 4);
        const bool reuse = reuse_mla(layer);
        // Only the paired smoke needs both raw and packed weight views.
        // The H1 consumer uses the leading activation fields of mk1.
        auto projection = [&](const char *name) -> uint64_t {
            return reuse && !rank.keep_reuse_reference() ? 0 : p.weight(layer, name);
        };
        std::array<uint64_t, 47> mla{
            qz, qsq, p.weight(layer, "attn_norm_weight"), active, norm, in_q, in_s,
            projection("wq_a"), projection("wq_a_scale"), projection("wkv"), projection("wkv_scale"),
            q_raw, kv_raw, p.weight(layer, "q_norm_weight"), q_norm, qdata, qs, projection("wq_b"),
            projection("wq_b_scale"), unrot, p.weight(layer, "kv_norm_weight"), cos, sin,
            prep.descriptors[12], p.cache_view(window, kWindowCacheRows, kWindowRowBytes), query, win, win_stats, sparse, sparse_stats,
            p.weight(layer, "attn_sink"), merge, merge_s, projection("wo_a"), projection("wo_a_scale"),
            ob, ob_s, projection("wo_b"), projection("wo_b_scale"), wire_views[h0_bank],
            prep.descriptors[13], prep.descriptors[14], prep.descriptors[10], p.cache_view(comp, history + M, kCompressedRowBytes),
            layer < 2 ? empty_top : tops[owner], merge_scales, q_inverse};
        SourcePackets source{};
        if (layer == static_cast<uint32_t>(kSourceLayers[owner]))
            source = bind_source(p, prep, source_ipc, layer, logical_rank, history, carry, mla, pool,
                                 layer == 2 ? source_probe : nullptr, first_top);
        const auto prepare_input = p.words({x, identity, z, z_sq});
        reuse_v2::Layer entry{};
        auto &frame = entry.frame;
        if (reuse) {
            frame = common;
            const auto bank_address = rank.weight(layer, "reuse_v2").address;
            frame.address[7] = bank_address;
            frame.address[13] = rank.weight(layer, "q_norm_weight").address;
            frame.address[17] = bank_address + 28 * reuse_v2::Bank::qa;
            frame.address[20] = rank.weight(layer, "kv_norm_weight").address;
            frame.address[21] = prep.data[15] + rotary;
            frame.address[22] = prep.data[16] + rotary;
            frame.address[23] = prep.data[12];
            frame.address[24] = window;
            frame.address[30] = rank.weight(layer, "attn_sink").address;
            frame.address[33] = frame.address[17] + 32 * reuse_v2::Bank::qb;
            frame.address[40] = prep.data[13];
            frame.address[43] = comp;
            frame.address[44] = top_data.at(owner);
            frame.layer = layer;
            frame.ring = local_ring;
            frame.ready = ob_ready;
        }
        const auto hc0 = bind_hc(p, layer, x, pre, post, comb, false, attention_stats[layer], reuse ? &frame : nullptr);
        const auto hc1 = bind_hc(p, layer, after_a, ffn_pre, ffn_post, ffn_comb, true, ffn_panels);
        const auto ffn_norm = p.words({0, p.view(ffn_sq, M * 64 * 4), p.weight(layer, "ffn_norm_weight"),
                                       active, mn, mp, ms, S, 1, fp32(1e-20f), 0});
        const auto tap = tap_layer ? p.words({carry.taps + (layer - 36) * H * 2, prep.data[8]}) : 0;
        // The ordinary path never publishes a Z descriptor to the next
        // layer. Keep the original pointer only as the boundary marker.
        const uint64_t carry_front = fresh ? 0 : qz;
        const TargetOneHopAttention attn{prepare_input, hc0, fresh, carry_front};
        input.active_rows = prep.inputs.active_rows;
        input.epoch_base = epoch;
        input.attn_hc = rank.upload(&attn, sizeof(attn));
        input.mesh0 = make_mesh(h0_bank, ob_ready, x, after_a, pre, post, comb, ffn_norm, 0, hc0, ffn_panels
                                , 0, layer
                                );
        const auto following_stats = layer + 1 < kTargetLayers ? attention_stats[layer + 1] : 0;
        input.mesh1 = make_mesh(h1_bank, w2_ready, after_a, next, ffn_pre, ffn_post, ffn_comb, 0, tap,
                                hc1, following_stats
                                , h1_primes_target_layer(layer + 1) ? z : 0
                                , layer
                                );
        input.ffn_hc = input.mesh0;
        // The leading words stay compatible with shared H1 input preparation.
        // Only Reuse has the trailing flat address table for the v2 kernel.
        const std::array<uint64_t, 16> base{p.words(mla), 0, reuse ? hc0 : 0, 0, awire, 0, 0, 0,
            prepare_input, ffn_norm, 0, source.packet, source.project, source.score, input.engram, tap};
        if (reuse) {
            std::copy(base.begin(), base.end(), entry.target);
            input.resident_attention = rank.upload(&entry, sizeof(entry));
        } else {
            input.resident_attention = p.words(base);
        }
        if (source.packet) input.source = {input.resident_attention, 0};
        bind_target_moe_layer(rank, layer_moe, layer, input);
        if (diagnostic) {
            diagnostic->layers[layer] = {{x, norm_data, awire, after_a, layer_moe.normalized, mwire, next}};
        }
        residual = next;
        // H1's FFN pre mix is the next attention's carry, including after Engram.
        identity = ffn_pre;
    }
    model.final_residual = residual;
    model.final_mix = identity;
    model.activation_lut = moe.leaf.tensors[7];
    return model;
}

}  // namespace dsv41_k7::runtime
