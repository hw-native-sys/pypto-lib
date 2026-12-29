#pragma once

#include <pto/pto-inst.hpp>
#include <dsv41_k7/comm_if.hpp>
#include <dsv41_k7/mla_local_contract.hpp>

#ifdef __CCE_AICORE__
#include "resident_native_target.hpp"
#include "target_stage_bindings.hpp"
#include <dsv41_k7/source_archive_schedule.hpp>
#include "target_dispatch.hpp"
#include "ascend_kernels/mla/reuse_v2/ordered.hpp"
#include "ascend_kernels/mla/source_v2_layout.hpp"
#include "ascend_kernels/mla/reuse_source_tiles.hpp"
#include "attention_b/source/output.hpp"

namespace dsv41_k7::runtime {
namespace {
static_assert(resident::TargetRows == kStepRows);
static_assert(dsv41::aux::MaxRanks == kTpWorldSize);
static_assert(dsv41::aux::source_front::HeadWidth == SourceMlaContract::Geometry::dim);
static_assert(ReuseMlaContract::Geometry::tokens == kStepRows &&
              SourceMlaContract::Geometry::producer_lanes == 8);
static_assert(kStepRows * mk1_stage_attend::GroupsPerToken == 40);
static_assert(mk1::Clusters == kNumClusters);

// Progress belongs to the optional hang watchdog in both modes. Only the
// profiled implementation owns a timer, a trace buffer or peer samples.
struct NoSourceTrace : dsv41::aux::NoSourceTrace {
    EngineProgress& progress;

    __aicore__ explicit NoSourceTrace(TargetTrace& trace, uint64_t, uint16_t) : progress(trace.progress) {}

    __aicore__ inline void prepare_progress(unsigned state) const {
        progress.mark(EnginePhasePoint::kSourcePrepare, state);
    }

    __aicore__ inline void next(dsv41::aux::SourcePhase phase, bool long_scan = false) {
        using Phase = dsv41::aux::SourcePhase;
        const auto next = phase == Phase::Projection ? EnginePhasePoint::kSourcePrepare :
                          phase == Phase::Prepare ? EnginePhasePoint::kSourceScores :
                          phase == Phase::PeerMerge ? EnginePhasePoint::kSourcePublish :
                          phase == Phase::Remap ? EnginePhasePoint::kAttention :
                          EnginePhasePoint::kSourceExchange;
        progress.mark(next, long_scan);
    }
};

#if DSV41_PROFILE_MODE == 1
struct SourcePhaseTrace : NoSourceTrace {
    TargetTrace& trace;
    uint64_t start;
    uint16_t layer;

    __aicore__ SourcePhaseTrace(TargetTrace& t, uint64_t tick, uint16_t lid)
        : NoSourceTrace(t, tick, lid), trace(t), start(tick), layer(lid) {}

    __aicore__ inline uint64_t begin_peer() const { return trace.begin(); }

    __aicore__ inline void end_peer(uint64_t tick, bool refine) const {
        trace.end(tick, refine ? kStageSourceGlobalTop : kStageSourcePeerPrefix, layer);
    }

    __aicore__ inline void end_direct_peer(uint64_t tick, bool merged) const {
        trace.end(tick, merged ? kStageSourceGlobalTop : kStageSourcePeerOffers, layer, 1);
    }

    __aicore__ inline void record_source_tail(unsigned peers) const {
        trace.end(trace.begin(), kStageSourcePrefixTail, layer, peers);
    }

    __aicore__ inline void record_source_coarse(uint64_t begin, bool compact) const {
        trace.end(begin, kStageSourceCoarse, layer, compact ? 1 : 2);
    }

    __aicore__ inline void record_source_panels(unsigned panels) const {
        trace.end(trace.begin(), kStageSourceScanPanels, layer, panels & 255u);
        trace.end(trace.begin(), kStageSourceRollingPanels, layer, panels >> 8);
    }

    __aicore__ inline void next(dsv41::aux::SourcePhase phase, bool long_scan = false) {
        NoSourceTrace::next(phase, long_scan);
        const auto stage = phase == dsv41::aux::SourcePhase::LocalTop ? kStageSourceLocalTop :
                           phase == dsv41::aux::SourcePhase::Remap ? kStageSourceRemap :
                           static_cast<ProfStageId>(kStageSourceProjection + static_cast<uint16_t>(phase));
        trace.end(start, stage, layer, long_scan ? 1 : 0);
        start = trace.begin();
    }
};
using SourceTrace = SourcePhaseTrace;
#else
using SourceTrace = NoSourceTrace;
#endif

struct HcOverlap {
    uint64_t onehop;
    uint32_t epoch;
    bool fresh;

    __aicore__ void projection() const {}

    __aicore__ uint64_t deferred_projection() const {
        return fresh ? 0 : onehop;
    }

    __aicore__ bool producer_failed() const {
        return target_onehop_failed(onehop, epoch);
    }

    __aicore__ void sidecar() const {
    }
    __aicore__ void coefficients() const {
    }
};

struct TimedSource : resident::SourceBridge {
    TargetTrace &trace;
    int layer_id;
    uint64_t producer_ready;
    uint32_t producer_epoch;
    HcOverlap hc_overlap;

    __aicore__ bool operator()(resident::WindowDuringSource window) const {
        if (!layer.source) return false;
        return run_index(window);
    }

    // Only the short-prompt compatibility path enters the generic scan.
    __aicore__ __attribute__((noinline, section(".text.unlikely.t8_source")))
    bool run_index(resident::WindowDuringSource window) const {
        trace.progress.mark(EnginePhasePoint::kSourceProjection);
        const auto start = trace.begin();
        SourceTrace phase{trace, start, static_cast<uint16_t>(layer_id)};
#if DSV41_PROFILE_MODE == 1
        window.trace = &trace;
        window.layer = static_cast<uint16_t>(layer_id);
#endif
        const bool sparse_only = resident::SourceBridge::run<true>(window, phase);
        trace.end(start, kStageSourceIdx, static_cast<uint16_t>(layer_id));
        return sparse_only;
    }
};
}

#include "source_mla_s8.hpp"

// Keep the original entry for short prompts and non-S8 calls. Their
// shape is never allowed to masquerade as a full 16K replay.
template<int Role>
__aicore__ inline void source_entry(uint64_t packet, int layer_id, int cluster, TargetTrace& trace,
                                    uint64_t ready, bool primed, uint64_t onehop, bool fresh)
{
    const auto& layer = *reinterpret_cast<const __gm__ resident::TargetLayer*>(packet);
    t8::HotText::remember(trace.hot.attention);
    t8::HotText::issue<2>(trace.hot.front);
    const auto out = source_mla::output(onehop, ready, trace.hc_base, layer_id);
    uint64_t ticks = 0;
    const TimedSource bridge{resident::SourceBridge{layer, ticks, false}, trace, layer_id, ready, out.epoch,
        {onehop, out.epoch, fresh}};
    const auto descriptor = layer.layer.base.mk1;
    const bool full = layer_id < 2 || source_mla::indexed_full(layer);
    if (full) {
        const auto t = trace.begin();
        source_mla::run<Role>({reinterpret_cast<const __gm__ int64_t*>(descriptor), primed}, out, bridge, cluster);
        trace.end(t, kStageMk1Attend, layer_id, 0xa4);
        return;
    }
    const auto t = trace.begin();
    const resident::HcMergeHook hook{};
    resident::resident_attention<true, true, Role>(descriptor, cluster, kStepRows, false,
        layer_id < 20 ? 2 : 1, hook, bridge, false, out.wire, primed);
    trace.end(t, kStageMk1Attend, layer_id, 0xaf);
}

__aicore__ void target_attention(uint64_t packet, const __gm__ TargetInputs &input, int layer_id,
                                int cluster, int role, TargetTrace &trace, uint64_t producer_ready, bool qkv_weights_ready, uint64_t,
                                uint64_t onehop, bool fresh)
{
#ifdef __DAV_VEC__
    constexpr int source_role = 1;
#else
    constexpr int source_role = 0;
#endif
    source_entry<source_role>(packet, layer_id, cluster, trace, producer_ready, qkv_weights_ready, onehop, fresh);
}

#if defined(__DAV_VEC__)
__aicore__ __attribute__((noinline, section(".text.hot.v1.attention"))) void target_attention_v1(
    uint64_t packet, const __gm__ TargetInputs &input, int layer_id,
    int cluster, TargetTrace &trace, uint64_t producer_ready,
    bool qkv_weights_ready, uint64_t onehop, bool fresh)
{
    source_entry<2>(packet, layer_id, cluster, trace, producer_ready, qkv_weights_ready, onehop, fresh);
}
#endif
}
#endif
