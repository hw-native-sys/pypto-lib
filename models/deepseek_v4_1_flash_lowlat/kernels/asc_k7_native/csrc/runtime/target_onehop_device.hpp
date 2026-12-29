#pragma once

#include "comm/hccs_950.hpp"
#include "target_stage_bindings.hpp"
#include "target_h1_feed.hpp"

#include "target_route_c.hpp"
#include <dsv41_k7/hc_scale.hpp>
#include <dsv41_k7/global_contract.hpp>

namespace dsv41_k7::runtime {
namespace {
using comm::hccs::addr;
using comm::hccs::set_tag;

constexpr int kColumns = GlobalTopology::hidden_columns_per_rank;
static_assert(kColumns * kTpWorldSize == kHiddenSize);
static_assert(kStepRows * kTpWorldSize == kNumClusters * kAivPerCluster);

#include "target_ring_lease.hpp"
#include "target_transport.hpp"
#include "target_route_c_stage.hpp"

__aicore__ inline bool target_onehop_failed(uint64_t boundary, uint32_t epoch)
{
    return boundary && failed(local_window(*addr<const TargetOneHop>(boundary)), epoch);
}

__aicore__ void target_onehop_fail(uint64_t boundary, uint32_t epoch)
{
    auto& local = local_window(*addr<const TargetOneHop>(boundary));
    set_tag(local.failure, epoch);
}

#ifdef __DAV_VEC__
namespace fresh_coeff {
#define get_block_idx(args) (get_block_idx() - dsv41_k7::kStepRows)
#define get_block_num(args) dsv41_k7::kStepRows
#define kernel_entry fresh_coeff_entry
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
#undef get_block_num
#undef get_block_idx
} // namespace fresh_coeff
#endif

__aicore__ void target_onehop_attention(uint64_t packet, uint64_t boundary, int layer,
                                        int cluster, int role, TargetTrace& trace)
{
    const auto& p = *addr<const TargetOneHopAttention>(packet);
    // The front retains the MTE3->S/DDR edge and all InputRmsReady
    // signals. The ordinary H1 already issued the full payload in UB.
    if (p.carry_front) return;
#if defined(__DAV_CUBE__)
    if (p.fresh) {
        const auto& hw = *addr<const resident::HcProjectionPacket>(p.coeff);
        resident_hc_linear::project(addr<int64_t>(hw.linear_args), kNumClusters, 0, 128 * 1024);
    }
#elif defined(__DAV_VEC__)
    if (role == GlobalTopology::vector_role_v0 && cluster < kStepRows)
        resident_prepare::run(addr<const uint64_t>(p.collapse), cluster);
    if (p.fresh) resident::hc_fresh_squares(p.coeff, cluster, role);
#endif
#if defined(__DAV_CUBE__)
    if (p.carry_front) return;
#endif
    // The eight projection receipts go only to the V0 Sinkhorn
    // workers. Other lanes can start RMS once collapse is visible.
#ifdef __DAV_CUBE__
    t8::cube_fence();
    if (p.fresh && fresh_coeff_owner(cluster))
        set_intra_block(PIPE_S, GlobalIntraFlags::ready_local);
#else
    t8::vector_fence();
    if (p.fresh && role == GlobalTopology::vector_role_v0 && fresh_coeff_owner(cluster)) {
        wait_intra_block(PIPE_S, GlobalIntraFlags::ready_local);
        dsb(DSB_DDR);
        const auto start = trace.begin();
        const auto& hw = *addr<const resident::HcProjectionPacket>(p.coeff);
        fresh_coeff::fresh_coeff_entry(addr<int64_t>(hw.coefficient_args));
        // sinkhorn drains its MTE3 stores before returning.
        dsb(DSB_DDR);
        trace.end(start, kStageHcCoeff, layer);
    }
#endif
}

__aicore__ void target_onehop_project(uint64_t boundary, int layer, bool ffn, TargetTrace& trace)
{
#if defined(__DAV_CUBE__)
    const auto& mesh = *addr<const TargetOneHop>(boundary);
    const auto start = trace.begin();
    const auto& hw = *addr<const resident::HcProjectionPacket>(mesh.coeff);
    constexpr int base = 48 * 1024;
    constexpr int stride = 128 * 1024;
    static_assert(base + resident_hc_linear::L1_SLOT_BYTES == 108 * 1024);
    // project() consumes both last MTE1 -> M events and drains FIX/PIPE_ALL
    // before returning. Only the following MLA Back or MoE W13 may reuse L1.
    resident_hc_linear::project(addr<int64_t>(hw.linear_args), kNumClusters, base, stride);
    dsb(DSB_DDR);
    trace.end(start, kStageHcProjection, layer, ffn);
#endif
}

__aicore__ inline void target_onehop_projection_ready(uint64_t boundary, uint32_t epoch, int cluster)
{
#if defined(__DAV_CUBE__)
    if (cluster == GlobalTopology::shared_owner_first)
        set_tag(local_window(*addr<const TargetOneHop>(boundary)).projection_ready, epoch);
#endif
}

__aicore__ inline void target_onehop_coeff(uint64_t boundary, uint32_t epoch, int layer, bool ffn,
                                    int cluster, int role, TargetTrace& trace, bool hardware_ready)
{
#if defined(__DAV_VEC__)
    if (role == GlobalTopology::vector_role_v1 && cluster < kStepRows) {
        auto start = trace.begin();
        const auto& mesh = *addr<const TargetOneHop>(boundary);
        auto& local = local_window(mesh);
        if (!hardware_ready && !onehop_wait(local.projection_ready, local, epoch, epoch)) {
            set_tag(local.failure, epoch);
            return;
        }
        dsb(DSB_DDR);
        trace.end(start, kStageHcSidecarWait, layer, 2 + ffn);
        start = trace.begin();
        const auto& hw = *addr<const resident::HcProjectionPacket>(mesh.coeff);
        cached_coeff::onehop_coeff_entry(addr<int64_t>(hw.coefficient_args));
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        trace.end(start, kStageHcCoeff, layer, ffn);
    }
#endif
}

__aicore__ void target_route_c_coeff(uint64_t boundary, int layer, TargetTrace& trace)
{
#ifdef __DAV_VEC__
    auto start = trace.begin();
    wait_intra_block(PIPE_S, route_c::CoeffLocal);
    dsb(DSB_DDR);
    trace.end(start, kStageHcSidecarWait, layer, 3);
    start = trace.begin();
    const auto& mesh = *addr<const TargetOneHop>(boundary);
    const auto& hw = *addr<const resident::HcProjectionPacket>(mesh.coeff);
    cached_coeff::onehop_coeff_entry(addr<int64_t>(hw.coefficient_args));
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    t8::HotText::issue<2>(trace.hot.pull);
    trace.end(start, kStageHcCoeff, layer, true);
#endif
}

__aicore__ uint32_t target_onehop(uint64_t boundary, int layer, bool ffn, int cluster, int role,
                                  TargetTrace& trace, uint64_t next_attention, uint64_t h0_moe,
                                  uint64_t reserve_h1, uint64_t draft_tail)
{
#ifdef __DAV_VEC__
    const auto publish_start = ffn ? trace.begin() : 0;
    if (ffn) {
        // Aborted producers have already recorded failure. A seeded
        // replay H1 has an external wire and also owes one arrival.
        if (!trace.wire_posted)
            ffts_cross_core_sync(PIPE_MTE3,pto::getFFTSMsg(0,HcAsyncAivReady));
        trace.wire_posted=false;
    }
#endif
    const bool draft_ahead = draft_tail && draft_hc80_overlap(draft_tail);
    const auto& packet = *addr<const TargetOneHop>(boundary);
    auto& local = local_window(packet);
    const auto base = trace.hc_base;
    const auto epoch = target_hc_generation(base, layer, ffn);
#if defined(__DAV_CUBE__)
    bool outcome_ok = false;
    const bool cube_publishes = !ffn;
    if (ffn) t8::HotText::issue<3>(trace.hot.attention);
    else t8::HotText::issue<2>(trace.hot.route);
    if (cube_publishes) {
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
        if (cluster == Hc80Publisher) {
            const auto start = trace.begin();
            wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
            auto& own = hc80_ring(packet, packet.rank);
            const auto seq = target_hc80_seq(base, layer, ffn);
            if (failed(local, epoch)) h1_feed::poison(local,own,seq,epoch);
            else hc80_write(own.ready, seq);
            set_intra_block(PIPE_S, Hc80ProducerLocal);
            set_intra_block(PIPE_S, Hc80ProducerLocal + pto::SYNC_FLAG_ID_MAX);
            trace.end(start, kStageHcRsPublish, layer, ffn);
        }
        else {
            // Every vector now consumes one local ticket. FFTS #11 is
            // consumed exactly once on FIX, leaving MTE2 free to prime.
            wait_flag_dev(PIPE_FIX, pto::SYNC_AIC_FLAG);
            set_intra_block(PIPE_FIX, Hc80ProducerLocal);
            set_intra_block(PIPE_FIX, Hc80ProducerLocal + pto::SYNC_FLAG_ID_MAX);
        }
    }
    // Immutable preloads need only local OB retirement. Each actual
    // activation reader below still requires both peer classes and #6.
    if (h0_moe && !ffn)
        target_route_c_preload(h0_moe, layer, cluster, trace);
#elif defined(__DAV_VEC__)
    const int lane = cluster * kAivPerCluster + role - 1;
    t8::HotText::issue<2>(trace.hot.pull);
    // Every AIV must consume both set grants, even on failure.
    const bool outcome_ok = pull_and_post(packet, local, lane, epoch, layer, ffn, trace, publish_start);
    trace.split_h1=false;
    if (!ffn) {
        // Success queues the full row (residual, statistics, BF16, FP8
        // and E8M0) before this ticket. Failure drains the same generation.
        // No local or peer consumer uses this row before release_h0_input.
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, HcAsyncAivReady));
        release_h0_input(lane, layer, trace, outcome_ok);
    }
#endif
    const auto retire_start = trace.begin();
    if (!ffn) {
#if defined(__DAV_CUBE__)
        // Admit the command stream on the common outcome, well before
        // the normalization stores. The independent #6 gates all MTE2
        // readers, including the later FFN residual read on C30..31.
        wait_intra_block(PIPE_S, Hc80H1Local);
        dsb(DSB_DDR);
        outcome_ok = h1_feed::valid(local,2*cluster,epoch);
        if (outcome_ok) {
            wait_intra_block(PIPE_MTE2, HcAsyncNormLocal);
            trace.end(retire_start, kStageRouteQueued, layer, 0);
        } else {
            // No data reader on failure. Still retire the one local credit.
            wait_intra_block(PIPE_S, HcAsyncNormLocal);
        }
        const bool gate = route_c::gate_owner(cluster);
        const bool shared = route_c::shared_owner(cluster);
        if (gate && outcome_ok) {
            const auto begin = trace.begin();
            const auto& binding = *addr<const TargetMoeBinding>(h0_moe);
            const auto& router = *addr<const moe::TargetRouterS8>(binding.router);
            target_route_c_gate(router.gate, cluster, trace, layer);
            trace.end(begin, kStageRouteCGateReady, layer);
        }
        trace.end(retire_start, kStageHcAsyncEvent, layer, 1);
        if (outcome_ok) {
            // Every Cube sends both arrivals, with its real writes
            // preceding the corresponding event. Top6 needs only Gate.
            route_c::arrive_cube(route_c::GateFfts);
            if (cluster < route_c::Top6Rows) {
                wait_flag_dev(PIPE_FIX, route_c::GateFfts);
                set_intra_block(PIPE_FIX, route_c::GateLocal);
            }
            if (shared) {
                const auto begin = trace.begin();
                const auto& binding = *addr<const TargetMoeBinding>(h0_moe);
                target_route_c_shared(binding.shared, cluster, trace.prime_ffn);
                trace.end(begin, kStageT8Shared, layer);
            }
            route_c::arrive_cube(route_c::SharedFfts);
        }
#endif
    } else if (packet.carry_z) {
#if defined(__DAV_CUBE__)
        wait_intra_block(PIPE_S, Hc80H1Local);
        wait_intra_block(PIPE_S, Hc80H1Local + pto::SYNC_FLAG_ID_MAX);
        outcome_ok = h1_feed::valid(local,2*cluster,epoch);
        if (outcome_ok) {
            wait_intra_block(PIPE_FIX, mk1::InputRmsReady);
            wait_intra_block(PIPE_FIX, mk1::InputRmsReady + pto::SYNC_FLAG_ID_MAX);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, pto::SYNC_AIC_FLAG));
        }
#endif
        trace.end(retire_start, kStageHcAsyncEvent, layer, 3);
    } else
    {
        // L0/L13 require both Engram lookahead and the post stores.
        // For L39 only the reader side needs to reach Done first.
        if (layer + 1 == kTargetLayers) t8::release_vector_stores();
        else t8::exchange_ready();
        trace.end(retire_start, kStageHcRetire, layer, ffn);
    }
    if (ffn && layer + 1 == kTargetLayers) {
#if defined(__DAV_CUBE__)
        if (cluster == Hc80Publisher) {
            const auto start = trace.begin();
            auto& own = hc80_ring(packet, packet.rank);
            const auto seq = target_hc80_seq(base, 0, false);
            if (!failed(local, epoch)) {
                // The final release covers every local reader. A peer's
                // Done proves its last read before either bank can be reused.
                hc80_write(own.done, seq);
                for (unsigned rank = 0; rank < kTpWorldSize; ++rank) {
                    if (rank == packet.rank) continue;
                    auto& peer = hc80_ring(packet, rank);
                    if (!hc80_wait(peer.done, peer.fault, seq)) {
                        set_tag(local.failure, epoch);
                        hc80_write(own.fault, seq);
                        break;
                    }
                }
            }
            trace.end(start, kStageHcAgReceive, layer, true);
        }
#elif defined(__DAV_VEC__)
        // The first Mix already closed every writer of the final residual.
        if (draft_ahead && !failed(local, epoch))
            draft_target_norm_ahead(draft_tail, cluster, role, trace);
#endif
        t8::release_done();
    }
    // Only non-carry H1 may still observe a late error (including Done).
    const bool fault = ffn && !packet.carry_z ? failed(local, epoch) : !outcome_ok;
    return fault ? comm::hccs::kTimeout | kHcFailedEpoch : 0;
}
} // namespace dsv41_k7::runtime
