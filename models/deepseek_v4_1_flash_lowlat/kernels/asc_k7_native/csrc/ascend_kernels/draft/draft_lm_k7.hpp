// Copyright (c) PyPTO Contributors.
#pragma once

#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>
#include <dsv41_k7/engine_run.hpp>
#include "lm_head_k7.hpp"

// Link to the functions compiled by Track 1's check_markov_k7 and
// check_control_k7. Keeping their native type names preserves the CCE
// relocation ABI without pulling generated full-model headers into this leaf.
namespace dsv41::aux {
template <int ProposalCount>
struct MarkovPacket;
struct AcceptArgs;
struct CommitArgs;
}

namespace resident {
__aicore__ void run_markov_k7(const __gm__ dsv41::aux::MarkovPacket<7>&, bool);
__aicore__ void accept_k7(const __gm__ dsv41::aux::AcceptArgs&, int, int);
__aicore__ void commit_k7(const __gm__ dsv41::aux::CommitArgs&, int, int);
}

namespace dsv41_k7::runtime { class TargetTrace; }

namespace dsv41_k7::draft {

// Implement these once in the persistent engine that owns the actual
// rank-local packet layout, weights and peer windows.
struct EngineStages {
    uint64_t fault;
    bool target_norm_ready = false;

    __aicore__ void target_norm(uint64_t packet, int cluster, int role) const;
    __aicore__ void target_project(uint64_t select, uint64_t head, uint64_t context, int cluster, int role,
                                    runtime::TargetTrace* trace, uint64_t accept, uint64_t layers) const;
    __aicore__ void target_select(uint64_t select, uint64_t head, uint64_t context, int cluster, int role) const;
    __aicore__ void accept(uint64_t accept, uint64_t context, int cluster, int role) const;
    __aicore__ void promote_fallback(uint64_t accept, int cluster, int role) const;
    __aicore__ void prepare_context(uint64_t packet, uint64_t first_attention, uint64_t accept_packet,
                                    int mode, int cluster, int role) const;
    __aicore__ void attention(uint64_t packet, int layer, int cluster, int role
#if DSV41_PROFILE_MODE == 1
                              , uint64_t* frontiers
#endif
                              ) const;
    __aicore__ uint32_t moe(uint64_t packet, int layer, int cluster, int role
#if DSV41_PROFILE_MODE == 1
                           , runtime::TargetTrace*
#endif
                           ) const;
    __aicore__ void collective(uint64_t packet, int phase, int cluster, int role, runtime::TargetTrace*,
                               uint64_t next_head = 0) const;
    __aicore__ void draft_norm(uint64_t head, uint64_t markov, int cluster, int role) const;
    __aicore__ void draft_project(uint64_t head, uint64_t markov, int cluster, int role,
                                  uint64_t table = 0, uint64_t select_scratch = 0,
                                  bool weights_primed = false
#if DSV41_PROFILE_MODE == 1
                                  , runtime::TargetTrace* trace = nullptr
#endif
                                  ) const;
    __aicore__ void prime_markov(uint64_t markov, uint64_t table, int cluster, int role, runtime::TargetTrace*) const;
    __aicore__ bool propose(uint64_t markov, int cluster, int role, uint64_t table = 0,
                             runtime::TargetTrace* trace = nullptr, uint64_t select_scratch = 0,
                             uint64_t accept_packet = 0) const;
};

template <typename T>
__aicore__ inline __gm__ const T& bind(uint64_t address) {
    return *reinterpret_cast<__gm__ const T*>(address);
}

__aicore__ inline void join() {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}

__aicore__ inline void markov7(uint64_t packet) {
    resident::run_markov_k7(bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(packet), false);
}

__aicore__ inline bool retire_fault(uint64_t fault) {
    auto* word = reinterpret_cast<__gm__ uint32_t*>(fault);
    return static_cast<uint32_t>(__builtin_cce_ld_dev(word, 0)) != 0;
}

__aicore__ inline void join_layer_stage() {
}

struct NoTailTrace {
    __aicore__ inline runtime::TargetTrace* hc_trace() { return nullptr; }
    __aicore__ inline void next(ProfStageId) {}
    __aicore__ inline void begin_substages() {}
    __aicore__ inline void next_substage(ProfStageId, uint16_t = kTraceNoLayer, uint16_t = 0) {}
    __aicore__ inline void attention_frontiers(const uint64_t*, uint16_t) {}
};

// The engine supplies stage operations for real TP8 activation/KV and H0/H1
// windows. The order below is the causal K7 control contract. Draft projects
// seven query rows, Target verifies eight rows, and only accepted Target
// taps advance the context caches.
template <typename Stages, typename Trace = NoTailTrace>
__aicore__ inline void run_tail(const __gm__ DraftTailPacket& packet,
                                int cluster, int role, const Stages& stages, Trace trace = {},
                                bool target_norm_ready = false) {
    if (packet.version != kDraftTailAbi || packet.world != kTpWorldSize ||
        packet.rank >= packet.world || packet.target_head == 0 ||
        packet.target_select == 0 || packet.accept == 0 || packet.draft_context == 0 ||
        packet.draft_layers == 0 || packet.draft_head == 0 || packet.markov == 0 ||
        packet.commit == 0 || packet.enabled == 0 || packet.fault == 0) {
        auto* fault = reinterpret_cast<__gm__ uint32_t*>(packet.fault);
        if (fault && cluster == 0 && role == 0) __builtin_cce_st_dev(2u, fault, 0);
        return;
    }

    const auto& target_head = bind<HeadPacket>(packet.target_head);
    const auto& draft_head = bind<HeadPacket>(packet.draft_head);
    if (target_head.rows != kStepRows || draft_head.rows != kSpecDraftTokens ||
        target_head.rank != packet.rank || draft_head.rank != packet.rank ||
        target_head.weight_layout != kHeadKPanels || draft_head.weight_layout != kHeadKPanels ||
        !target_head.norm || !target_head.normalized || !target_head.weights || !target_head.logits ||
        !draft_head.norm || !draft_head.normalized || !draft_head.weights || !draft_head.logits) {
        auto* fault = reinterpret_cast<__gm__ uint32_t*>(packet.fault);
        if (fault && cluster == 0 && role == 0) __builtin_cce_st_dev(3u, fault, 0);
        return;
    }
    trace.begin_substages();
    if (!target_norm_ready) {
        stages.target_norm(packet.target_head, cluster, role);
        join();
    }
    trace.next_substage(kStageTailTargetNorm);
    stages.target_project(packet.target_select, packet.target_head, packet.draft_context, cluster, role,
                          trace.hc_trace(), packet.accept, packet.draft_layers);
    trace.next_substage(kStageTailTargetProject);
    stages.target_select(packet.target_select, packet.target_head, packet.draft_context, cluster, role);
    trace.next_substage(kStageTailTargetVocab);
    trace.next(kStageTailTargetHead);
    if (retire_fault(packet.fault)) return;

    trace.begin_substages();
    stages.accept(packet.accept, packet.draft_context, cluster, role);
    trace.next_substage(kStageTailVerifyPromote);
    if (retire_fault(packet.fault)) return;
    auto* enabled = reinterpret_cast<__gm__ int32_t*>(packet.enabled);
    dcci(enabled, SINGLE_CACHE_LINE);
    const int mode = *enabled;
    if (mode != kDraftDisabled && mode != kDraftPropose && mode != kDraftSeedContext) {
        auto* fault = reinterpret_cast<__gm__ uint32_t*>(packet.fault);
        if (fault && cluster == 0 && role == 0) __builtin_cce_st_dev(4u, fault, 0);
        return;
    }
    const auto* layers = reinterpret_cast<__gm__ const DraftLayerPacket*>(packet.draft_layers);
    if (mode != kDraftDisabled) {
        const auto first_attention = mode == kDraftPropose ? layers[0].attention : uint64_t{0};
        stages.prepare_context(packet.draft_context, first_attention, packet.accept, mode, cluster, role);
        if (retire_fault(packet.fault)) return;
        trace.next_substage(kStageTailContext);
    }
    trace.next(kStageTailAcceptContext);
    if (mode == kDraftPropose) {
        trace.begin_substages();
        for (int layer = 0; layer < kDraftLayers; ++layer) {
#if DSV41_PROFILE_MODE == 1
            uint64_t frontiers[6]{};
            stages.attention(layers[layer].attention, layer, cluster, role, frontiers);
            trace.attention_frontiers(frontiers, static_cast<uint16_t>(layer));
#else
            stages.attention(layers[layer].attention, layer, cluster, role);
#endif
            join_layer_stage();
            trace.next_substage(kStageDraftAttention, layer);
            stages.collective(layers[layer].attention_collective, 2 * layer, cluster, role, trace.hc_trace());
            join_layer_stage();
            trace.next_substage(kStageDraftH0, layer);
            if (retire_fault(packet.fault)) return;
            const auto active = stages.moe(layers[layer].moe, layer, cluster, role
#if DSV41_PROFILE_MODE == 1
                                           , trace.hc_trace()
#endif
                                           );
            join_layer_stage();
            trace.next_substage(kStageDraftMoe, layer, static_cast<uint16_t>(active));
            stages.collective(layers[layer].moe_collective, 2 * layer + 1, cluster, role, trace.hc_trace(),
                              layer + 1 == kDraftLayers ? packet.draft_head : uint64_t{0});
            join_layer_stage();
            trace.next_substage(kStageDraftH1, layer);
            if (retire_fault(packet.fault)) return;
        }
        trace.next(kStageTailDraftLayers);
        // When L2 H1 fused markov_final_norm_weight directly into draft_head.normalized
        // (TargetMesh::normalize != 0 at offset 16 of DraftCollectiveBinding), skip
        // redundant draft_norm and its AIVOnly + flag 13 handoff!
        const bool fused_head_norm =
            reinterpret_cast<const __gm__ uint64_t*>(layers[kDraftLayers - 1].moe_collective)[2] != 0;
        if (!fused_head_norm) {
            stages.draft_norm(packet.draft_head, packet.markov, cluster, role);
#ifdef __DAV_VEC__
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
            pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
            if (role == 1) set_intra_block(PIPE_S, dsv41_k7::DraftTailContract::Intra::kOperandReady);
#else
            wait_intra_block(PIPE_S, dsv41_k7::DraftTailContract::Intra::kOperandReady);
            dsb(DSB_DDR);
#endif
        }
        if (packet.markov_table) {
            stages.draft_project(packet.draft_head, packet.markov, cluster, role,
                                 packet.markov_table, packet.target_select, fused_head_norm
#if DSV41_PROFILE_MODE == 1
                                 , trace.hc_trace()
#endif
                                 );
        } else {
            stages.draft_project(packet.draft_head, packet.markov, cluster, role);
        }
        trace.next(kStageTailDraftHead);
        trace.begin_substages();
        if (!stages.propose(packet.markov, cluster, role, packet.markov_table, trace.hc_trace(),
                            packet.target_select, packet.accept)) return;
        trace.next_substage(kStageTailMarkov);
    } else {
        // Deferred promote fallback when Draft propose did not run.
        stages.promote_fallback(packet.accept, cluster, role);
    }

    trace.begin_substages();
    resident::commit_k7(bind<dsv41::aux::CommitArgs>(packet.commit), cluster, role);
    if (target_norm_ready) {
        // Persistent target_tail is immediately followed by target_dispatch's join_dispatch()
        // (full Mix). AIVOnly here retires commit_k7 for c0r1 receipt publication without
        // paying a redundant back-to-back Mix barrier!
#ifdef __DAV_VEC__
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#endif
    } else {
        join();
    }
    trace.next_substage(kStageTailCommit);
    trace.next(kStageTailMarkovCommit);
}

}  // namespace dsv41_k7::draft
