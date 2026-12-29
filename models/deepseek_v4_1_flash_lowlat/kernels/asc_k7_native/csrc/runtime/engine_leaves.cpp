#include <pto/pto-inst.hpp>

#ifdef __CCE_AICORE__
#define DSV41_MOE_TARGET_LEAF
#include "target_dispatch.hpp"
#include "target_h1_feed.hpp"
#include "ascend_kernels/moe/mk2_tp8_s8.hpp"

#include "target_stage_bindings.hpp"
#include <dsv41_k7/engram_if.hpp>
#include "target_route_c.hpp"
#include "native_route_s8.hpp"

namespace dsv41_k7::runtime {
namespace {
struct DeferredFfnCoefficients {
    uint64_t boundary;
    int layer;
    TargetTrace& trace;

    __aicore__ void operator()(int cluster, int role) const {
        if (role == 2 && cluster < route_c::Top6Rows) {
            // The delayed leaf takes over the W13 vector workspace and
            // enters in the same mask mode as the original Route C path.
            pipe_barrier(PIPE_ALL);
            set_mask_norm();
            set_vector_mask(-1, -1);
            target_route_c_coeff(boundary, layer, trace);
        }
    }
};

}  // namespace

// Component replays share the two packet signatures. HC80 takes readiness
// from the wire tickets, so the old ready and HC boundary pointers are unused.
__aicore__ uint32_t run_target_moe_bound(uint64_t packet, int cluster, int role, TargetTrace& trace,
                                       uint64_t, uint32_t epoch, uint64_t, int layer,
                                       uint64_t onehop, uint64_t next_engram)
{
    if (!onehop) return 0;
    const auto& binding = *reinterpret_cast<__gm__ const TargetMoeBinding*>(packet);
    using namespace route_c;
    using native_route::words;
    const auto& router = *reinterpret_cast<__gm__ const moe::TargetRouterS8*>(binding.router);
    auto* args = words(binding.leaf);
    const auto plan_start = trace.begin();
    t8::HotText::remember(trace.hot.route);
#ifdef __DAV_CUBE__
    t8::fetch_text<4>();
#else
    t8::fetch_text<2>();
#endif

#ifndef DSV41_W13_PREPLAN_EARLY
#define DSV41_W13_PREPLAN_EARLY 1
#endif
#ifdef __DAV_CUBE__
    // All local Gate/Shared reads have retired. FFN uses L1 below
    // 240 KiB. Shared Down can own slab 2 until packet two is needed.
    const auto weights_start = trace.begin();
    track3::moe::hybrid_kernel::shared_pipeline::load<false,true>(args+1,cluster*160);
    trace.end(weights_start,kStageT8DownWeights,layer);
    // Only fixed addresses may be touched before the Plan acquire.
    const track3::moe::hybrid_kernel::W13Dispatch dispatch(args);
    if (cluster >= Top6Rows) wait_flag_dev(PIPE_FIX, GateFfts);

    // Each Cube consumes the projection event once. Only the five
    // activation owners receive a local notification.
    wait_flag_dev(PIPE_FIX, SharedFfts);
    if (activation_owner(cluster)) set_intra_block(PIPE_FIX, SharedLocal + LaneOffset);
    // Gate and Shared have consumed the normalized input. Run this Cube's
    // original FFN projection while the AIVs execute Top6 and compact.
    target_route_c_finish_hc(onehop, layer, cluster, trace);
    const auto projected = trace.begin();
    arrive_cube(pto::SYNC_AIC_FLAG);
    // The only dependent readers are the eight deferred coefficient
    // vectors. Queue their dependency on FIX and let MTE2 run ahead.
    wait_flag_dev(PIPE_FIX, pto::SYNC_AIC_FLAG);
    if (cluster < Top6Rows) set_intra_block(PIPE_FIX,CoeffLocal + LaneOffset);
    trace.end(projected, kStageRouteCProjectionReady, layer);
    const auto x_start = trace.begin();
    // Local FFN has finished the last reader of the dictionary range.
    wait_intra_block(PIPE_MTE2,t8::DictionaryLocal+LaneOffset);
    grouped_w13::load_x4<48,true>(args);
    trace.end(x_start,kStageT8X4Issue,layer);
    const auto down_start = trace.begin();
    track3::moe::hybrid_kernel::shared_pipeline::stage_weights();
    trace.end(down_start,kStageT8SharedDownIssue,layer);
    // No writer can set this H1 epoch until the first failure exit
    // after Plan. Never move U, ID or mask reads across the acquire.
    const bool admitted = dispatch.configured;
    const auto count_ptr = reinterpret_cast<const volatile __gm__ moe::TargetRouterS8*>(
        binding.router)->union_count;
#if DSV41_W13_PREPLAN_EARLY
    const bool preloaded = dsv41_k7::moe::hybrid::is_prefix_owner(cluster) &&
        dispatch.preload_prefix(cluster, native_route::data<int32_t>(words(router.select), 2));
#else
    constexpr bool preloaded = false;
#endif
#elif defined(__DAV_VEC__)
    // Other V0 work never blocks the seven V1 witnesses.
    trace.split_h1=true;
    h1_feed::vote(h1_feed::PrefixRead);
    h1_feed::vote(h1_feed::PrefixOther);
    h1_feed::vote(h1_feed::FullRead);
    h1_feed::vote(h1_feed::FullOther);
    // G1 static V0 specialization: role==1 ONLY - zero V1 SharedAct / RowShard / W2UB / Coeff code!
    const bool select = cluster < Top6Rows;
    if (cluster == 0) {
        const auto base = trace.hc_base;
        // Wire's base descriptor is the first ring tile on this rank.
        const auto slot = (target_hc80_step(base) & 1u) * kHc80Hops + 2 * layer + 1;
        __builtin_cce_st_dev(uint64_t{slot} * kStepRows,
                             reinterpret_cast<__gm__ uint64_t*>(args + 26), 0);
    }
    if (!select) arrive_vector(pto::SYNC_AIV_ONLY_ALL);
    const int lane = h1_feed::logical(2*cluster);
    set_mask_norm();
    set_vector_mask(-1, -1);
    const auto dictionary = trace.begin();
    track3::moe::hybrid_kernel::hybrid_front::prepare(args, lane, trace, next_engram != 0);
    trace.end(dictionary, kStageT8FrontRow, layer, lane);
    if (next_engram && comm::hc_streaming_lane(cluster, 1) < comm::kHcSidecarFirst) {
        const auto start = trace.begin();
        engram::prepare_layer_lookup(*reinterpret_cast<__gm__ const engram::LayerPacket*>(next_engram), cluster, 1);
        trace.end(start, kStageEngramLookupAhead, layer + 1);
    }
    // The H0 row ticket on MTE2 already follows the last V read of
    // RemoteOff. Bias can use low UB while X4 stores from 64 KiB.
    arrive_vector(t8::Dictionary);
    auto* logits=select ? native_route::stage_bias(router.select,cluster) : nullptr;
    // V1 handles #7. Selector stores need only local bias and Gate.
    if (select) {
        const auto start = trace.begin();
        wait_intra_block(PIPE_MTE2, GateLocal);
        trace.end(start, kStageRouteQueued, layer, 1);
        native_route::top6<true>(router.select, cluster, logits);
        trace.end(start, kStageMk2Gate, layer, 0x60);
        arrive_vector(pto::SYNC_AIV_ONLY_ALL);
    }
    wait_flag_dev(PIPE_MTE3,t8::Dictionary);
    if (cluster == 0) {
        // Count, IDs, masks and coefficients are one MTE3 publication.
        // #8/97 is issue. No scalar read of the output is needed here.
        const auto start = trace.begin();
        wait_flag_dev(PIPE_MTE2,pto::SYNC_AIV_ONLY_ALL);
        native_route::compact<true>(router.compact);
        trace.end(start, kStageMk2Gate, layer, 0x61);
    } else {
        // No other V0 reads selection data before Plan.
        wait_flag_dev(PIPE_MTE3,pto::SYNC_AIV_ONLY_ALL);
    }
#endif
    // #5 is on MTE3 after the real writers, including both Shared stores.
    // Its acquire remains on S because U determines the W13 dispatch.
    const auto wait = trace.begin();
    t8::release_to_cube<t8::Plan, t8::PlanLocal>(role);
    trace.end(wait, kStageT8Handoff, layer, 2);
    trace.end(plan_start, kStageRouteCPlanReady, layer);
#ifdef __DAV_CUBE__
    // W13Dispatch invalidated all scalar lines before loading immutable
    // roots. This separately allocated word is first read after PlanLocal.
    const uint32_t count = *reinterpret_cast<const volatile __gm__ uint32_t*>(count_ptr);
#else
    // Acquire the entire generation, including U, masks and WireRow.
    // Compact writes one word. Never issue a padded DMA from this slot.
    const uint64_t count_ptr = router.union_count;
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    const uint32_t count = *reinterpret_cast<const volatile __gm__ uint32_t*>(count_ptr);
#endif
    uint32_t executed = 0;
    const auto start = trace.begin();
#ifdef __DAV_VEC__
    // H0 faults already exited dispatch. No H1 writer precedes
    // this Plan. The actual failures below go to the H1 publisher.
    const bool admitted = track3::stripe_configured(args) &&
                          args[moe::kW2BurstLayoutArg] == moe::kW2BurstLayout &&
                          args[moe::hybrid::RecordArg] == moe::hybrid::Record;
#endif
    if (admitted && count >= kTargetTopK && count <= kStepRows * kTargetTopK) {
        trace.progress.mark(EnginePhasePoint::kMoeLeaf, count);
        trace.end(start, kStageRouteCW13Entry, layer);
        track3::moe::hybrid_kernel::HybridTrace timing{
            trace, static_cast<uint16_t>(layer), static_cast<uint16_t>(count), trace.begin()};
#ifdef __DAV_CUBE__
        dispatch.launch(args, cluster, count, preloaded);
#endif
#if defined(__DAV_VEC__)
        executed = track3::moe::hybrid_kernel::execute<1>(
            args, cluster, 1, count, timing,
            DeferredFfnCoefficients{onehop, layer, trace}
        );
#else
        executed = track3::moe::hybrid_kernel::execute(
            args, cluster, role, count, timing,
            DeferredFfnCoefficients{onehop, layer, trace}, preloaded
        );
#endif
    }
#ifdef __DAV_CUBE__
    else if (preloaded) {
        dispatch.drain_preload_abort();
    }
#endif
    if (!executed || executed != count) target_onehop_fail(onehop, epoch);
#ifdef __DAV_VEC__
    if (!executed || executed != count) h1_feed::vote(h1_feed::PrefixWire);
    wait_flag_dev(PIPE_MTE3,h1_feed::PrefixWire);
    wait_flag_dev(PIPE_MTE3,h1_feed::PrefixRead);
    wait_flag_dev(PIPE_MTE3,h1_feed::PrefixOther);
#endif
    return executed == count ? executed : 0;
}

#if defined(__DAV_VEC__)
// V1 owns the Shared activation and W2 head prefetch.
__aicore__ __attribute__((section(".text.hot.v1.route")))
uint32_t run_target_moe_bound_v1(uint64_t packet, int cluster, TargetTrace& trace,
                                 uint64_t, uint32_t epoch, int layer, uint64_t onehop, uint64_t next_engram)
{
    const auto& binding = *reinterpret_cast<__gm__ const TargetMoeBinding*>(packet);
    using namespace route_c;
    using native_route::words;
    const auto& router = *reinterpret_cast<__gm__ const moe::TargetRouterS8*>(binding.router);
    auto* args = words(binding.leaf);
    const auto plan_start = trace.begin();
    t8::HotText::remember(trace.hot.route);
    t8::fetch_text<1>();
    const bool activate = activation_owner(cluster);
    const int lane = h1_feed::logical(2*cluster+1);
    // PrefixWire depends only on V0 stores to the disjoint first three rows.
    h1_feed::vote(h1_feed::PrefixWire);
    arrive_vector(pto::SYNC_AIV_ONLY_ALL);
    set_mask_norm();
    set_vector_mask(-1, -1);
    const auto dictionary = trace.begin();
    track3::moe::hybrid_kernel::hybrid_front::prepare(args, lane, trace, next_engram != 0);
    trace.end(dictionary, kStageT8FrontRow, layer, lane);
    if (next_engram && comm::hc_streaming_lane(cluster, 2) < comm::kHcSidecarFirst) {
        const auto start = trace.begin();
        engram::prepare_layer_lookup(*reinterpret_cast<__gm__ const engram::LayerPacket*>(next_engram), cluster, 2);
        trace.end(start, kStageEngramLookupAhead, layer + 1);
    }
    arrive_vector(t8::Dictionary);
    const auto release = trace.begin();
    wait_flag_dev(PIPE_MTE3,t8::Dictionary);
    set_intra_block(PIPE_MTE3,t8::DictionaryLocal);
    trace.end(release,kStageT8X4Release,layer);
    if (activate) {
        const auto start = trace.begin();
        wait_intra_block(PIPE_MTE2, SharedLocal);
        trace.end(start,kStageRouteQueued,layer,2);
        route_shared_s8(binding.shared, args, cluster);
        trace.end(start, kStageRouteCSharedActivation, layer);
    }
    const auto wait = trace.begin();
    // V1 has no scalar plan writers. FFTS 5 is ordered after both
    // activation stores, whose UB remains private until the acquire.
    // Publish before consuming any selector IDs. Plan gates dynamic
    // expert membership, not the first six IDs proven by Top6 #14.
    arrive_vector(t8::Plan);
    const auto prefetch = trace.begin();
    // The TLOAD of token-zero IDs is the first selector reader here.
    // Its MTE2 -> S acquire precedes all six dependent weight issues.
    wait_flag_dev(PIPE_MTE2,pto::SYNC_AIV_ONLY_ALL);
    auto* first_row = native_route::data<int32_t>(words(router.select), 2);
    track3::moe::hybrid_kernel::issue_w2_head<DSV41_W13_PREPLAN_EARLY != 0>(args, cluster, first_row);
    trace.end(prefetch, kStageT8W2Prefetch, layer, kTargetTopK);
    drain_vector(t8::Plan);
    dsb(DSB_DDR);
    trace.end(wait, kStageT8Handoff, layer, 2);
    trace.end(plan_start, kStageRouteCPlanReady, layer);
    // Acquire the entire generation, including U, masks and WireRow.
    // Compact writes one word. Never issue a padded DMA from this slot.
    const uint64_t count_ptr = router.union_count;
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    const uint32_t count = *reinterpret_cast<const volatile __gm__ uint32_t*>(count_ptr);
    uint32_t executed = 0;
    const auto start = trace.begin();
    if (count >= kTargetTopK && count <= kStepRows * kTargetTopK
        && track3::stripe_configured(args) && args[moe::kW2BurstLayoutArg] == moe::kW2BurstLayout
        && args[moe::hybrid::RecordArg] == moe::hybrid::Record) {
        trace.progress.mark(EnginePhasePoint::kMoeLeaf, count);
        trace.end(start, kStageRouteCW13Entry, layer);
        track3::moe::hybrid_kernel::HybridTrace timing{
            trace, static_cast<uint16_t>(layer), static_cast<uint16_t>(count), trace.begin()};
        executed = track3::moe::hybrid_kernel::execute<2>(
            args, cluster, 2, count, timing,
            DeferredFfnCoefficients{onehop, layer, trace}
        );
    } else {
        // The speculative local DMA still owns its UB range on abort.
        // No insertion or Cube retirement ticket was issued on this path.
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        pipe_barrier(PIPE_MTE3);
    }
    if (!executed || executed != count) target_onehop_fail(onehop, epoch);
    trace.split_h1=true;
    if (!trace.wire_posted) trace.post_wire(layer,2);
    h1_feed::receive(onehop,layer,cluster,epoch,trace);
    return executed == count ? executed : 0;
}
#endif
}  // namespace dsv41_k7::runtime
#endif
