#pragma once

// G1 static subblock split: physically separate V0 (role=1) and V1 (role=2)
// 40-layer loops into disjoint hot sections so V0 never fetches V1-private
// hot code and V1 never fetches V0-private hot code, while sharing cold/common
// stages (engram, target_onehop, tail, prepare).
#if defined(__DAV_VEC__)
template <int StaticRole, typename Stages>
__aicore__ __attribute__((noinline)) void run_target_layers_vec(
    const __gm__ LayerDesc *layers, uint32_t step, const __gm__ EngineRun &run,
    int cluster, const Stages &stages, TargetTrace &trace,
    uint32_t &faults, uint32_t &hc_fused_hits, uint32_t &active_u_sum, bool &hc_failed)
{
    bool preceding_h1_ok = false;
#pragma clang loop unroll(disable)
    for (int layer_id = 0; layer_id < kTargetLayers; ++layer_id) {
        trace.progress.layer = layer_id;
        const auto &layer = layers[layer_id];
        if (layer_id == kEngramLayers[0] || layer_id == kEngramLayers[1]) {
            const auto time = trace.begin();
            trace.progress.mark(EnginePhasePoint::kEngram);
            stages.engram(layer);
            trace.end(time, kStageEngram, layer_id);
        }
        auto time = trace.begin();
        trace.progress.mark(EnginePhasePoint::kAttnHc);
        stage_handoff<StageBoundary::ReuseMla>();
        stages.attention_hc(layer, layer_id, cluster, StaticRole, trace);
        trace.end(time, kStageHcAttn, layer_id);
        trace.end(time, kStageT8Dispatch, layer_id, preceding_h1_ok);
        time = trace.begin();
        trace.progress.mark(EnginePhasePoint::kAttention);
        stage_handoff<StageBoundary::SourceMla>();
        stages.template attention<StaticRole>(layer, layer_id, cluster, trace, preceding_h1_ok);
        trace.end(time, kStageTargetMk1, layer_id);
#if DSV41_PROFILE_MODE == 1 && defined(DSV41_ACL_BATCH_TIMING)
        if (!step && run.diagnostic) stages.capture(run.diagnostic, layer_id, 0, cluster, StaticRole);
#endif
        time = trace.begin();
        trace.progress.mark(EnginePhasePoint::kH0);
        stage_handoff<StageBoundary::H0AndRouteC>();
        const auto h0_fault = stages.mesh0(layer, layer_id, cluster, StaticRole, trace);
        faults |= h0_fault;
        hc_fused_hits += h0_fault == 0;
        trace.end(time, kStageCommH0, layer_id);
        if (h0_fault & kHcFailedEpoch) {
            hc_failed = true;
            break;
        }
#if DSV41_PROFILE_MODE == 1 && defined(DSV41_ACL_BATCH_TIMING)
        if (!step && run.diagnostic) stages.capture(run.diagnostic, layer_id, 1, cluster, StaticRole);
#endif
        time = trace.begin();
        trace.progress.mark(EnginePhasePoint::kFfnHc);
        stage_handoff<StageBoundary::MoECompute>();
        trace.end(time, kStageHcFfn, layer_id);
        time = trace.begin();
        trace.progress.mark(EnginePhasePoint::kMoeShared);
        const uint32_t active_u = stages.template moe<StaticRole>(layer, layer_id, cluster, trace);
        if (active_u == 0 || active_u > kStepRows * kTargetTopK) faults |= kBadRouteCount;
        active_u_sum += active_u;
        trace.end(time, kStageTargetMk2, layer_id, static_cast<uint16_t>(active_u));
#if DSV41_PROFILE_MODE == 1 && defined(DSV41_ACL_BATCH_TIMING)
        if (!step && run.diagnostic) stages.capture(run.diagnostic, layer_id, 2, cluster, StaticRole);
#endif
        time = trace.begin();
        trace.progress.mark(EnginePhasePoint::kH1);
        stage_handoff<StageBoundary::H1AndNextPrime>();
        const auto h1_fault = stages.mesh1(layer, layer_id, cluster, StaticRole, trace);
        preceding_h1_ok = h1_fault == 0;
        faults |= h1_fault;
        hc_fused_hits += h1_fault == 0;
        trace.end(time, kStageCommH1, layer_id);
        if (h1_fault & kHcFailedEpoch) {
            hc_failed = true;
            break;
        }
#if DSV41_PROFILE_MODE == 1 && defined(DSV41_ACL_BATCH_TIMING)
        if (!step && run.diagnostic) stages.capture(run.diagnostic, layer_id, 3, cluster, StaticRole);
#endif
    }
}
#endif
