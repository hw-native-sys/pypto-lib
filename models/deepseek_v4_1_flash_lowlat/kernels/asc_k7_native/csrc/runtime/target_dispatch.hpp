#pragma once

#include <dsv41_k7/engine_run.hpp>
#include <dsv41_k7/global_contract.hpp>
#include <pto/pto-inst.hpp>
#include "target_t8.hpp"

#ifdef __CCE_AICORE__
namespace dsv41_k7::runtime {

class TargetTrace {
public:
    EngineProgress progress{};
    // All 80 boundaries refer to the same read-only per-step snapshot.
    uint32_t hc_base{};
#ifdef __DAV_VEC__
    // The external H1 fixture has no prior MoE. A production H1
    // always consumes the arrival issued by the preceding producer.
    bool wire_posted{};
    bool split_h1{};
    bool front_loaded{};
    __aicore__ inline void post_wire(int layer,int role) {
        const auto start=begin();
        ffts_cross_core_sync(PIPE_MTE3,pto::getFFTSMsg(0,t8::WirePosted));
        wire_posted=true;
        end(start,kStageWirePosted,layer,role-1);
    }
#endif
    // Lane-private UB offsets. H0 norm retains these through the next
    // dictionary encode. No other leaf runs between the two on one-hop.
    uint32_t h0_payload{}, h0_scales{};
    t8::HotText hot{};
    uint64_t prime_ffn{}; // FFN coefficient packet for the current H0, local to this dispatch.
    uint64_t prime_mla{}; // next real packet, zero at L0, L13 and L39

    __aicore__ inline void initialize(uint64_t buffer, uint32_t capacity, int lane) {
        tracer_.init(buffer, capacity, lane);
    }

    __aicore__ inline uint64_t begin() const { return DSV41_PROF_BEGIN(tracer_); }

    __aicore__ inline void end(uint64_t begin, ProfStageId stage, uint16_t layer, uint16_t aux = 0) {
#if DSV41_PROFILE_MODE == 1
        if (tracer_.idx == tracer_.cap) overflow_ = true;
#endif
        DSV41_PROF_END(tracer_, begin, stage, static_cast<uint16_t>(layer | (aux << 8)));
    }

    __aicore__ inline void span(uint64_t begin, uint64_t end, ProfStageId stage, uint16_t layer, uint16_t aux = 0) {
#if DSV41_PROFILE_MODE == 1
        if (!begin || end <= begin) return;
        if (tracer_.idx == tracer_.cap) {
            overflow_ = true;
            return;
        }
        auto *event = tracer_.base + tracer_.idx++;
        event->start_tick = begin;
        event->dur_ticks = static_cast<uint32_t>(end - begin);
        event->stage_id = stage;
        event->layer_or_meta = static_cast<uint16_t>(layer | (aux << 8));
#endif
    }

    __aicore__ inline void publish() const {
#if DSV41_PROFILE_MODE == 1
        constexpr uint32_t EventsPerCacheLine = 64 / sizeof(ProfEvent);
        for (uint32_t i = 0; i < tracer_.idx; i += EventsPerCacheLine)
            dcci(tracer_.base + i, SINGLE_CACHE_LINE);
#endif
    }

    __aicore__ inline uint32_t count() const {
#if DSV41_PROFILE_MODE == 1
        return tracer_.idx;
#else
        return 0;
#endif
    }

    __aicore__ inline bool overflow() const {
#if DSV41_PROFILE_MODE == 1
        return overflow_;
#else
        return false;
#endif
    }

private:
    CoreTracer tracer_{};
#if DSV41_PROFILE_MODE == 1
    bool overflow_ = false;
#endif
};

#if defined(__DAV_CUBE__)
__aicore__ void prime_after_w2(TargetTrace& trace, int layer, int cluster);
#endif

__aicore__ inline void join_dispatch()
{
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}

__aicore__ inline uint32_t validate_engine(const __gm__ EnginePacket &packet, const __gm__ EngineRun &run)
{
    if (packet.comm_transport != static_cast<uint32_t>(CommTransport::kHccsOneHop))
        return kBadPacket;
    if (packet.version != kAbiVersion || packet.num_layers != kTargetLayers ||
        packet.world_size != kTpWorldSize || packet.rank >= packet.world_size || !packet.layers_addr ||
        !packet.receipt_addr || !packet.draft_addr || !packet.lm_head_addr || !run.batch_receipt ||
        run.step_limit == 0 || run.step_limit > kMaxPersistentSteps || run.position_limit <= 0)
        return kBadPacket;
#if DSV41_PROFILE_MODE == 1
    if (packet.profile_flags != 1 || !packet.trace_buf_addr ||
        packet.trace_cap_per_core % (64 / sizeof(ProfEvent)) ||
        packet.trace_cap_per_core < kEngineTraceReservePerStep * run.step_limit)
        return kBadTraceCapacity;
#else
    if (packet.profile_flags != 0 || packet.trace_buf_addr || packet.trace_cap_per_core) return kBadPacket;
#endif
    return kEngineOk;
}

#include "target_stage_loop.hpp"

// Stages bind real resident entry points. Every callback retires its outputs
// as required by the next cross-lane reader. The outer join closes the tail
// state and fault visibility before all lanes decide together whether to loop.
template <typename Stages>
__aicore__ void run_target_dispatch(const __gm__ EnginePacket &packet, const __gm__ EngineRun &run,
                                    int cluster, int role, const Stages &stages)
{
    if (!run.lane_status) return;
    const int lane = physical_lane(cluster, role);
    auto &status = reinterpret_cast<__gm__ EngineLaneStatus *>(run.lane_status)[lane];
    const auto invalid = validate_engine(packet, run);
    if (invalid != 0) {
        __builtin_cce_st_dev(invalid, &status.fault, 0);
        return;
    }
    const auto *layers = reinterpret_cast<__gm__ const LayerDesc *>(packet.layers_addr);
    auto *receipts = reinterpret_cast<__gm__ StepReceipt *>(packet.receipt_addr);
    auto *batch = reinterpret_cast<__gm__ EngineBatchReceipt *>(run.batch_receipt);
    const bool owner = cluster == GlobalTopology::shared_owner_first &&
                       role == GlobalTopology::vector_role_v0;
    TargetTrace trace;
    trace.initialize(packet.trace_buf_addr, packet.trace_cap_per_core, lane);
#if DSV41_PROFILE_MODE == 1 || !defined(DSV41_ACL_BATCH_TIMING)
    const uint64_t start = owner ? get_sys_cnt() : 0;
#else
    const uint64_t start = 0;
#endif
    if (run.watchdog) trace.progress.address = reinterpret_cast<uint64_t>(&status.progress);
    trace.progress.layer = kTraceNoLayer;
    trace.progress.mark(EnginePhasePoint::kEnter);
    join_dispatch();
    uint32_t faults = 0;
    uint32_t executed = 0;
    uint32_t hc_fused_hits = 0;
    for (uint32_t step = 0; step < run.step_limit; ++step) {
        trace.progress.step = step;
        trace.progress.layer = kTraceNoLayer;
        trace.progress.mark(EnginePhasePoint::kPrepare);
        auto &receipt = receipts[step];
        const auto step_time = trace.begin();
        auto time = trace.begin();
        const auto rows = stages.prepare(step, cluster, role);
        trace.end(time, kStageOther, kTraceNoLayer);

        if (rows != kStepRows) {
            faults |= kBadPacket;
            break;
        }
        trace.hc_base = static_cast<uint32_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t*>(stages.inputs.epoch_snapshot), 0));
        uint32_t active_u_sum = 0;
        bool hc_failed = false;
#if defined(__DAV_VEC__)
        if (role == GlobalTopology::vector_role_v0)
            run_target_layers_vec<GlobalTopology::vector_role_v0>(layers, step, run, cluster, stages, trace,
                                     faults, hc_fused_hits, active_u_sum, hc_failed);
        else
            run_target_layers_vec<GlobalTopology::vector_role_v1>(layers, step, run, cluster, stages, trace,
                                     faults, hc_fused_hits, active_u_sum, hc_failed);
#else
        bool preceding_h1_ok = false;
        for (int layer_id = 0; layer_id < kTargetLayers; ++layer_id) {
            trace.progress.layer = layer_id;
            const auto &layer = layers[layer_id];
            if (layer_id == kEngramLayers[0] || layer_id == kEngramLayers[1]) {
                time = trace.begin();
                trace.progress.mark(EnginePhasePoint::kEngram);
                stages.engram(layer);
                trace.end(time, kStageEngram, layer_id);
            }
            time = trace.begin();
            trace.progress.mark(EnginePhasePoint::kAttnHc);
            stage_handoff<StageBoundary::ReuseMla>();
            stages.attention_hc(layer, layer_id, cluster, role, trace);
            trace.end(time, kStageHcAttn, layer_id);
            trace.end(time, kStageT8Dispatch, layer_id, preceding_h1_ok);
            time = trace.begin();
            trace.progress.mark(EnginePhasePoint::kAttention);
            stage_handoff<StageBoundary::SourceMla>();
            stages.template attention<GlobalTopology::cube_role>(layer, layer_id, cluster, trace, preceding_h1_ok);
            trace.end(time, kStageTargetMk1, layer_id);
#if DSV41_PROFILE_MODE == 1 && defined(DSV41_ACL_BATCH_TIMING)
            if (!step && run.diagnostic) stages.capture(run.diagnostic, layer_id, 0, cluster, role);
#endif
            time = trace.begin();
            trace.progress.mark(EnginePhasePoint::kH0);
            stage_handoff<StageBoundary::H0AndRouteC>();
            const auto h0_fault = stages.mesh0(layer, layer_id, cluster, role, trace);
            faults |= h0_fault;
            hc_fused_hits += h0_fault == 0;
            trace.end(time, kStageCommH0, layer_id);
            if (h0_fault & kHcFailedEpoch) {
                hc_failed = true;
                break;
            }
#if DSV41_PROFILE_MODE == 1 && defined(DSV41_ACL_BATCH_TIMING)
            if (!step && run.diagnostic) stages.capture(run.diagnostic, layer_id, 1, cluster, role);
#endif
            time = trace.begin();
            trace.progress.mark(EnginePhasePoint::kFfnHc);
            stage_handoff<StageBoundary::MoECompute>();
            trace.end(time, kStageHcFfn, layer_id);
            time = trace.begin();
            trace.progress.mark(EnginePhasePoint::kMoeShared);
            const uint32_t active_u = stages.template moe<GlobalTopology::cube_role>(layer, layer_id, cluster, trace);
            if (active_u == 0 || active_u > kStepRows * kTargetTopK) faults |= kBadRouteCount;
            active_u_sum += active_u;
            trace.end(time, kStageTargetMk2, layer_id, static_cast<uint16_t>(active_u));
#if DSV41_PROFILE_MODE == 1 && defined(DSV41_ACL_BATCH_TIMING)
            if (!step && run.diagnostic) stages.capture(run.diagnostic, layer_id, 2, cluster, role);
#endif
            time = trace.begin();
            trace.progress.mark(EnginePhasePoint::kH1);
            stage_handoff<StageBoundary::H1AndNextPrime>();
            const auto h1_fault = stages.mesh1(layer, layer_id, cluster, role, trace);
            preceding_h1_ok = h1_fault == 0;
            faults |= h1_fault;
            hc_fused_hits += h1_fault == 0;
            trace.end(time, kStageCommH1, layer_id);
            if (h1_fault & kHcFailedEpoch) {
                hc_failed = true;
                break;
            }
#if DSV41_PROFILE_MODE == 1 && defined(DSV41_ACL_BATCH_TIMING)
            if (!step && run.diagnostic) stages.capture(run.diagnostic, layer_id, 3, cluster, role);
#endif
        }
#endif

        if (hc_failed) {
            if (owner) __builtin_cce_st_dev(faults, &receipt.comm_fault_mask, 0);
            break;
        }
        time = trace.begin();
        trace.progress.layer = kTraceNoLayer;
        trace.progress.mark(EnginePhasePoint::kTail);
        stages.tail(receipt, step, cluster, role, trace);
        trace.end(time, kStageDraftTail, kTraceNoLayer);
        trace.end(step_time, kStageStep, kTraceNoLayer, static_cast<uint16_t>(step));
        ++executed;
        if (owner) {
            __builtin_cce_st_dev(active_u_sum, &receipt.active_u_sum, 0);
            __builtin_cce_st_dev(static_cast<uint32_t>(rows), &receipt.active_rows, 0);
            if (faults) {
                const auto existing = static_cast<uint32_t>(__builtin_cce_ld_dev(&receipt.comm_fault_mask, 0));
                __builtin_cce_st_dev(existing | faults, &receipt.comm_fault_mask, 0);
            }
        }
        trace.progress.mark(EnginePhasePoint::kStepJoin);
        join_dispatch();
        const auto state = static_cast<uint64_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint64_t *>(&receipt.live), 0));
        const auto accepted = static_cast<int32_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t *>(&receipt.accepted), 0));
        if (!static_cast<uint32_t>(state) || accepted < 1 || static_cast<int32_t>(state >> 32) >= run.position_limit)
            break;
    }
#if DSV41_PROFILE_MODE == 1
    trace.publish();
    join_dispatch();
#endif
#if DSV41_PROFILE_MODE == 1 || !defined(DSV41_ACL_BATCH_TIMING)
    const uint64_t end = owner ? get_sys_cnt() : 0;
#else
    const uint64_t end = 0;
#endif

    trace.progress.mark(EnginePhasePoint::kRetired);
    if (trace.overflow()) faults |= kTraceOverflow;
    __builtin_cce_st_dev(faults, &status.fault, 0);
    __builtin_cce_st_dev(hc_fused_hits, &status.hc_fused_hits, 0);
#if DSV41_PROFILE_MODE == 1
    __builtin_cce_st_dev(trace.count(), &status.trace_count, 0);
#endif
    __builtin_cce_st_dev(1u, &status.retired, 0);
    if (owner) {
        __builtin_cce_st_dev(start, &batch->begin_tick, 0);
        __builtin_cce_st_dev(end, &batch->end_tick, 0);
        __builtin_cce_st_dev(executed, &batch->steps, 0);
    }
}
}
#endif
