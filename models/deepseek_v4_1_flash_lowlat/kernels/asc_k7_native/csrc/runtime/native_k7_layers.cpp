#include <pto/pto-inst.hpp>

#ifdef __CCE_AICORE__
#include <dsv41_k7/config.hpp>
#include <dsv41_k7/moe_if.hpp>
#include <dsv41_k7/select_if.hpp>
#include "native_mk1_k7.hpp"
#include "ascend_kernels/mla/reuse_v2/reuse_v2.hpp"
#include "target_onehop_device.hpp"
#include "engram_layer_s8.hpp"

#include "target_route_c_projection.hpp"
#include "target_ffn_projection.hpp"

namespace resident {

using MarkovK7 = dsv41::aux::MarkovPacket<dsv41_k7::kSpecDraftTokens>;
static_assert(sizeof(MarkovK7) == 536);
#ifdef __DAV_VEC__
static_assert(resident_state::dsv41::Spec == dsv41_k7::kSpecDraftTokens);
static_assert(resident_state::dsv41::Verify == dsv41_k7::kStepRows);
#endif

__aicore__ inline void accept_k7(const __gm__ dsv41::aux::AcceptArgs &args, int cluster, int role)
{
    dsv41::aux::run_accept(args, cluster, role);
}

__aicore__ inline void commit_k7(const __gm__ dsv41::aux::CommitArgs &args, int cluster, int role)
{
    dsv41::aux::commit_cycle(args, cluster, role);
}

__aicore__ void run_markov_k7(const __gm__ MarkovK7 &packet, bool first_ready)
{
    if (first_ready) {
        dsv41::aux::run_markov_pipelined(packet);
        return;
    }
    dsv41::aux::run_markov(packet, first_ready);
}

}  // namespace resident

namespace dsv41_k7::runtime {

// Adjacent generations that can overlap the Reuse prologue or epilogue.
// AIC and AIV FFTS are separate namespaces. Local flags share both banks.
static_assert(sizeof(resident::TargetLayer)==offsetof(reuse_v2::Layer, frame));
constexpr unsigned kOneHopLocalMask = (1u<<Hc80H1Local) | (1u<<mk1::InputRmsReady) |
    (1u<<Hc80ProducerLocal) | (1u<<HcAsyncNormLocal) |
    (1u<<route_c::GateLocal) | (1u<<route_c::SharedLocal) | (1u<<route_c::CoeffLocal);
constexpr unsigned kOneHopVectorMask = ((1u<<kOneHopRowPairs)-1u) |
    (((1u<<kOneHopRowPairs)-1u)<<mk1_stage_rms::CarryStatsFirst) |
    (1u<<HcAsyncAivReady) | (1u<<pto::SYNC_AIV_ONLY_ALL);
constexpr unsigned kOneHopCubeMask = (1u<<pto::SYNC_AIC_FLAG) | (1u<<route_c::GateFfts) |
    (1u<<route_c::SharedFfts);
static_assert(pto::SYNC_FLAG_ID_MAX==16 && mk1_stage_rms::CarryZFirst==0);
static_assert(!(reuse_v2::kLocalBoth & (kOneHopLocalMask | (kOneHopLocalMask<<16))));
static_assert(!(reuse_v2::kVectorMask & kOneHopVectorMask));
static_assert(!(reuse_v2::kCubeMask & kOneHopCubeMask));
#ifdef __DAV_VEC__
static_assert(kFirstRmsFlag==0 && kHcTmp+64<=reuse::PACK_BASE);
#endif

#if defined(__DAV_CUBE__)
__aicore__ __attribute__((noinline)) void prime_after_w2(TargetTrace& trace, int layer, int cluster)
{
    const auto start = trace.begin();
    const auto& next = *reinterpret_cast<__gm__ const resident::TargetLayer*>(trace.prime_mla);
    // W2 MTE1 -> MTE2 has already ordered the final readers. QA/KV
    // activations are queued on the same MTE2 and publish their own
    // MTE2 -> MTE1 flags. No PIPE_ALL on the way out of W2.
    if (reuse_mla(layer + 1)) {
        // W2 has released L1. The immutable panel lives until the H1
        // release and the last K512 extract in the new Reuse stream.
        const auto &f = reinterpret_cast<const __gm__ reuse_v2::Layer*>(trace.prime_mla)->frame;
        reuse_v2::prime(f, cluster);
    } else if (layer + 1 >= 2 && source_mla::indexed_full(next)) {
        source_mla::linear::prime(next, cluster);
    } else {
        resident::prime_attention_layout<true, true>(next.layer.base.mk1, cluster);
    }
    trace.end(start, kStageT8L1, layer, 1);
    trace.end(start, kStageMlaFrontV7, layer + 1, 0x98);
}
#endif

__aicore__ __attribute__((noinline,section(".text.hot.reuse_entry")))
void target_reuse_attention(uint64_t packet, uint64_t onehop, int layer, int cluster,
                            int role, TargetTrace& trace, bool primed) {
    const auto &f = reinterpret_cast<const __gm__ reuse_v2::Layer*>(packet)->frame;
    reuse_v2::stream(f, cluster, role, trace, primed, nullptr);
}

__aicore__ inline void target_route_c_preload(uint64_t packet, int layer, int cluster, TargetTrace& trace)
{
#ifdef __DAV_CUBE__
    const bool shared_owner = route_c::shared_owner(cluster);
    // Back has retired the local OB operands. In H0 the leased owners
    // arrive here only after the final credit for their group has gone out.
    pipe_barrier(PIPE_ALL);
    const auto start = trace.begin();
    const auto& binding = *reinterpret_cast<__gm__ const TargetMoeBinding*>(packet);
    const bool gate = route_c::gate_owner(cluster);
    if (gate) {
        const auto& router = *reinterpret_cast<__gm__ const moe::TargetRouterS8*>(binding.router);
        const int col = (cluster - moe::kSharedProjectionOwners) * route_c::GateColumns;
        route_c::preload_gate(dsv41::data<bfloat16_t>(reinterpret_cast<__gm__ int64_t*>(router.gate), 1), col);
    } else if (shared_owner) {
        using namespace dsv41;
        const auto& shared = *reinterpret_cast<__gm__ const TargetSharedMoe*>(binding.shared);
        constexpr int groups = moe::kSharedProjectionOwners / 2;
        const bool w1 = cluster < groups;
        const int col = (cluster % groups) * route_c::GateColumns;
        route_c::preload_shared(aux::pointer<F>(w1 ? shared.gate_weight : shared.up_weight),
                                aux::pointer<S>(w1 ? shared.gate_scales : shared.up_scales), col);
    }
    // Gate needs the normalized input first. Its FFN weight is issued
    // with PrimeRows after the three input loads. The other 20 owners
    // keep their original preload, including the two idle projections.
    if (trace.prime_ffn && !gate) {
        const auto t = trace.begin();
        ffn_projection::preload(ffn_projection::linear(trace.prime_ffn), cluster);
        trace.end(t, kStageHcProjection, layer, shared_owner ? 0x41 : 0x42);
    }
    pipe_barrier(PIPE_MTE2);
    if (shared_owner || gate) trace.end(start, kStageRouteCPreload, layer, gate);
#endif
}

__aicore__ __attribute__((noinline)) void target_route_c_finish_hc(
    uint64_t boundary, int layer, int cluster, TargetTrace& trace)
{
#ifdef __DAV_CUBE__
    const auto t = trace.begin();
    if (!boundary || trace.prime_ffn != boundary) trap();
    ffn_projection::finish(ffn_projection::linear(boundary), cluster);
    trace.prime_ffn = 0;
    trace.end(t, kStageHcProjection, layer, 1);
#endif
}

__aicore__ __attribute__((noinline)) void target_route_c_gate(uint64_t gate, int cluster, TargetTrace& trace, int layer)
{
#ifdef __DAV_CUBE__
    auto* args = reinterpret_cast<__gm__ int64_t*>(gate);
    // The two tensor views are immutable across the resident launch.
    route_c::gate(route_c::gate_view<bfloat16_t>(args,0),
                  route_c::gate_view<float>(args,2),
                  (cluster - moe::kSharedProjectionOwners) * route_c::GateColumns,
                  ffn_projection::GatePrimeRows{{trace.prime_ffn,cluster}, trace, layer});
#endif
}

__aicore__ __attribute__((noinline)) void target_route_c_shared(uint64_t packet, int cluster, uint64_t ffn)
{
#ifdef __DAV_CUBE__
    using namespace dsv41;
    const auto& shared = *reinterpret_cast<__gm__ const TargetSharedMoe*>(packet);
    constexpr int groups = moe::kSharedProjectionOwners / 2;
    const int col = (cluster % groups) * route_c::GateColumns;
    const bool w1 = cluster < groups;
    route_c::shared(aux::pointer<F>(shared.input), aux::pointer<S>(shared.input_scales),
                    aux::pointer<bfloat16_t>(w1 ? shared.gate : shared.up) + col,
                    ffn_projection::PrimeRows{ffn,cluster});
#endif
}


// Route C exclusively. Each of the five V1s writes one K64 panel.
// Stage in the high UB, above both the W2 prefetch and its Shared total.
__aicore__ __attribute__((noinline))
void route_shared_s8(uint64_t packet, const __gm__ int64_t* leaf, int cluster)
{
#ifdef __DAV_VEC__
    using namespace dsv41;
    constexpr int base = 208 * 1024;
    constexpr int bytes = M * KTile * sizeof(bfloat16_t);
    constexpr int pitch = 320;
    static_assert(kTp8ExpertInter == 288 && kStepRows == 8 && M == 16 && KTile == 64);
    static_assert(base + 2 * bytes + 64 + M * KTile + 32 <= PTO_UBUF_SIZE_BYTES);
    const int col = (cluster - 8) * KTile;
    const auto& p = *reinterpret_cast<const __gm__ TargetSharedMoe*>(packet);
    using Live = Tile<TileType::Vec, bfloat16_t, kStepRows, KTile>;
    using Weight = Tile<TileType::Vec, float, 1, M>;
    using Padding = Tile<TileType::Vec, uint8_t, M-kStepRows, KTile>;
    Live gate, up;
    Vec64<bfloat16_t> g, u;
    Vec64<F> q;
    ScalePair codes;
    Weight unit;
    Padding pad;
    TASSIGN(gate, base);
    TASSIGN(up, base + bytes);
    TASSIGN(g, base);
    TASSIGN(u, base + bytes);
    TASSIGN(unit, base + 2 * bytes);
    TASSIGN(q, base + 2 * bytes + 64);
    TASSIGN(pad, base + 2 * bytes + 64 + kStepRows * KTile);
    TASSIGN(codes, base + 2 * bytes + 64 + M * KTile);
    using Source = dsv41::GM<bfloat16_t, kStepRows, KTile>;
    Source gate_in(aux::pointer<bfloat16_t>(p.gate)+col, {kStepRows,KTile}, {kStepRows,pitch});
    Source up_in(aux::pointer<bfloat16_t>(p.up)+col, {kStepRows,KTile}, {kStepRows,pitch});
    TLOAD(gate, gate_in);
    TLOAD(up, up_in);
    TEXPANDS(unit, 1.0f);
    TEXPANDS(pad, static_cast<uint8_t>(0));
    TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    quantize_panel<true,true>(q.data(), codes.data(), g.data(), u.data(), unit.data(),
                              kStepRows, cluster == 12 ? 32 : 64);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    dsv41::GM<F,M,KTile> dst(aux::pointer<F>(leaf[10])+col, {M,KTile}, {M,pitch});
    dsv41::GM<uint8_t,1,M*Groups> sc(aux::pointer<uint8_t>(leaf[11])+col/Group*M,
                                     {1,M*Groups}, {1,M*Groups});
    TSTORE(dst, q);
    TSTORE(sc, codes);
#endif
}

__aicore__ void run_target_shared_activation(uint64_t packet, int cluster)
{
#ifdef __DAV_VEC__
    static_assert(!route_c::activation_owner(7) && route_c::activation_owner(8) &&
                  route_c::activation_owner(12) && !route_c::activation_owner(13));
    if (route_c::activation_owner(cluster)) {
        const auto &p = *reinterpret_cast<__gm__ const TargetSharedMoe *>(packet);
        mk2_target_shared_activation::mk2_target_shared_activate_entry(dsv41::aux::pointer<int64_t>(p.activate));
    }
#endif
}

__aicore__ uint32_t target_prepare(const __gm__ TargetInputs &input, const __gm__ LayerDesc *layers,
                                   int cluster, int role)
{
#ifdef __DAV_VEC__
    auto *epochs = reinterpret_cast<__gm__ uint32_t *>(input.epoch_source);
    auto *snap = reinterpret_cast<__gm__ uint32_t *>(input.epoch_snapshot);
    if (cluster == 0 && role == 1) {
        const auto notice = static_cast<uint32_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t *>(input.hc_notice), 0));
        const auto epoch = notice / resident::hc_overlap::CreditsPerEpoch + 1;
        __builtin_cce_st_dev(epoch, reinterpret_cast<__gm__ uint32_t *>(input.hc_epoch), 0);
    }
    if (role == 2 && cluster < 7) {
        const int offset = cluster * 16;
        const auto value = static_cast<uint32_t>(__builtin_cce_ld_dev(epochs + offset, 0));
        __builtin_cce_st_dev(value, snap + offset, 0);
    }
    if (role == 2 && cluster < 8) {
        auto *stage = reinterpret_cast<__gm__ select::SourceStage *>(layers[kSourceLayers[cluster]].source_pkt);
        auto *layer = reinterpret_cast<__gm__ resident::TargetLayer *>(stage->publication);
        auto *source = reinterpret_cast<__gm__ dsv41::aux::SourceArgs *>(layer->source);
        if (source) {
            const auto next = static_cast<uint32_t>(__builtin_cce_ld_dev(epochs + 16, 0)) + cluster;
            source->fine.epoch = source->coarse.epoch = next;
            dcci(&source->fine, SINGLE_CACHE_LINE);
            dcci(&source->coarse.epoch, SINGLE_CACHE_LINE);
        }
    }
#endif
    // Device preparation is a real K7 path that writes active rows, RoPE,
    // cache slots and global Engram IDs before entering the 40-layer loop.
    dsv41::aux::cycle_prepare(input.prepare, input.embedding, input.identity, cluster, role);
    join_dispatch();
#ifdef __DAV_VEC__
    if (role == 2 && cluster < 8) {
        auto *stage = reinterpret_cast<__gm__ select::SourceStage *>(layers[kSourceLayers[cluster]].source_pkt);
        if (stage->lightning) {
            auto *index = reinterpret_cast<__gm__ indexer::Packet *>(stage->lightning);
            auto *prepare = reinterpret_cast<__gm__ int64_t *>(input.prepare);
            auto *request = dsv41::phase2_data<uint32_t>(prepare, 8);
            const auto position = static_cast<uint32_t>(__builtin_cce_ld_dev(request, 0));
            __builtin_cce_st_dev(position, &index->anchor, 0);
        }
    }
#endif
    join_dispatch();
    return static_cast<uint32_t>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t *>(input.active_rows), 0));
}

}  // namespace dsv41_k7::runtime
#endif
