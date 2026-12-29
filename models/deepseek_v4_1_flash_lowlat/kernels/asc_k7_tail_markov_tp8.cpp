// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Draft LM projection, native Markov recurrence and receipt publication.
#define ASC_K7_TAIL_COMMON_ONLY
#define ASC_K7_MARKOV_NATIVE
#include "asc_k7_tail_front_tp8.cpp"
#undef ASC_K7_MARKOV_NATIVE
#undef ASC_K7_TAIL_COMMON_ONLY

namespace resident {
#if defined(__DAV_VEC__)
template <int Lane>
__aicore__ __attribute__((noinline)) void commit_epoch(const __gm__ dsv41::aux::CommitArgs& args) {
    dsv41::aux::commit_cycle(args, Lane, 2);
}

template <int Lane = 0>
__aicore__ inline void dispatch_commit_epoch(const __gm__ dsv41::aux::CommitArgs& args, int cluster) {
    if (cluster == Lane) {
        commit_epoch<Lane>(args);
    } else if constexpr (Lane + 1 < dsv41_k7::kSpecDraftTokens) {
        dispatch_commit_epoch<Lane + 1>(args, cluster);
    }
}
#endif

__aicore__ inline void commit_k7(const __gm__ dsv41::aux::CommitArgs& args, int cluster, int role) {
#if defined(__DAV_VEC__)
    if (role == 1) {
        dsv41::aux::commit_cycle(args, cluster, 1);
        return;
    }
    // Specialize the native epoch update so CCEC uses immediate increments.
    if (cluster < dsv41_k7::kSpecDraftTokens) {
        dispatch_commit_epoch(args, cluster);
        return;
    }
#endif
    dsv41::aux::commit_cycle(args, 0, 0);
}
} // namespace resident

namespace {
using namespace asc_k7_tail;
using namespace dsv41::aux;

__aicore__ inline void failed_receipt(__gm__ StepReceipt& receipt, __gm__ AscK7StepCarry* carry,
                                     Worker w, uint32_t extra_fault = 0) {
    if (!w.owner())
        return;
    __builtin_cce_st_dev(0u, reinterpret_cast<__gm__ uint32_t*>(&receipt.live), 0);
    __builtin_cce_st_dev(asc_k7_load(&carry->active_u_sum), &receipt.active_u_sum, 0);
    __builtin_cce_st_dev(asc_k7_load(&carry->rows), &receipt.active_rows, 0);
    __builtin_cce_st_dev(asc_k7_load(&carry->faults) | extra_fault, &receipt.comm_fault_mask, 0);
    __builtin_cce_st_dev(get_sys_cnt(), &receipt.device_end_tick, 0);
    dsb(DSB_DDR);
}

__aicore__ inline void finish_receipt(__gm__ StepReceipt& receipt, const __gm__ DraftTailPacket& packet,
                                      __gm__ AscK7StepCarry* carry, Worker w) {
    if (!w.owner())
        return;
    const uint32_t fault = packet.fault ? __builtin_cce_ld_dev(pointer<uint32_t>(packet.fault), 0) : kBadPacket;
    const uint32_t all_faults = __builtin_cce_ld_dev(&carry->faults, 0) | fault;
    if (!packet.commit || __builtin_cce_ld_dev(&carry->hc_failed, 0)) {
        __builtin_cce_st_dev(0u, reinterpret_cast<__gm__ uint32_t*>(&receipt.live), 0);
    } else {
        const auto& commit = bind<CommitArgs>(packet.commit);
        auto* state = pointer<uint32_t>(commit.state);
        auto* acceptance = pointer<uint32_t>(commit.acceptance);
        auto* pending = pointer<uint32_t>(commit.pending);
        auto* tokens = reinterpret_cast<__gm__ uint32_t*>(receipt.draft_tokens);
        __builtin_cce_st_dev(all_faults ? 0u : __builtin_cce_ld_dev(state, 0),
                             reinterpret_cast<__gm__ uint32_t*>(&receipt.live), 0);
        __builtin_cce_st_dev(__builtin_cce_ld_dev(state + 2, 0),
                             reinterpret_cast<__gm__ uint32_t*>(&receipt.position), 0);
        __builtin_cce_st_dev(__builtin_cce_ld_dev(acceptance, 0),
                             reinterpret_cast<__gm__ uint32_t*>(&receipt.accepted), 0);
        __builtin_cce_st_dev(__builtin_cce_ld_dev(acceptance + 1, 0),
                             reinterpret_cast<__gm__ uint32_t*>(&receipt.can_draft), 0);
        __builtin_cce_st_dev(__builtin_cce_ld_dev(state + 5, 0), tokens, 0);
        for (int step = 0; step < kSpecDraftTokens; ++step)
            __builtin_cce_st_dev(__builtin_cce_ld_dev(pending + step * 16, 0), tokens + 1 + step, 0);
    }
    __builtin_cce_st_dev(asc_k7_load(&carry->active_u_sum), &receipt.active_u_sum, 0);
    __builtin_cce_st_dev(asc_k7_load(&carry->rows), &receipt.active_rows, 0);
    __builtin_cce_st_dev(all_faults, &receipt.comm_fault_mask, 0);
    __builtin_cce_st_dev(get_sys_cnt(), &receipt.device_end_tick, 0);
    dsb(DSB_DDR);
}

__aicore__ inline void run_markov_tail(const __gm__ DraftTailPacket& packet, __gm__ AscK7StepCarry* carry,
                                       Worker w) {
    if (asc_k7_load(&carry->hc_failed) || capture_fault(packet, carry, w))
        return;
    const EngineStages stages{packet.fault};
    if (asc_k7_load(&carry->draft_mode) == kDraftPropose) {
        const auto* layers = pointer<const DraftLayerPacket>(packet.draft_layers);
        const auto& h1 = bind<dsv41_k7::runtime::DraftCollectiveBinding>(layers[kDraftLayers - 1].moe_collective);
        const bool fused_head_norm = h1.layout.normalize != 0;
        if (!fused_head_norm) {
            stages.draft_norm(packet.draft_head, packet.markov, w.cluster, w.role);
#if defined(__DAV_VEC__)
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
            pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
            if (w.role == 1)
                set_intra_block(PIPE_S, DraftTailContract::Intra::kOperandReady);
#else
            wait_intra_block(PIPE_S, DraftTailContract::Intra::kOperandReady);
            dsb(DSB_DDR);
#endif
        }
        stages.draft_project(packet.draft_head, packet.markov, w.cluster, w.role, packet.markov_table,
                             packet.target_select, fused_head_norm);
        const bool ok = stages.propose(packet.markov, w.cluster, w.role, packet.markov_table,
                                       nullptr, packet.target_select, packet.accept);
        dsv41_k7::draft::join();
        if (capture_fault(packet, carry, w))
            return;
        if (!ok) {
            fail(carry, w, 0x100u);
            return;
        }
    } else {
#if defined(__DAV_CUBE__)
        // Disabled-mode promotion waits on ContextProjection. TailFront
        // already retired the real projection and drained its local credit.
        if (asc_k7_load(&carry->draft_mode) == kDraftDisabled)
            set_intra_block(PIPE_S, DraftTailContract::Intra::kContextProjection);
#endif
        stages.promote_fallback(packet.accept, w.cluster, w.role);
    }

    resident::commit_k7(bind<CommitArgs>(packet.commit), w.cluster, w.role);
    dsv41_k7::draft::join();
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const auto w = asc_k7_tail::worker(args);
    if (asc_k7_tail::valid_grid(args, w)) {
        const auto handles = asc_k7_handles(args);
        auto* carry = asc_k7_carry(args);
        const auto& engine = dsv41_k7::draft::bind<EnginePacket>(handles[0]);
        const auto& run = dsv41_k7::draft::bind<EngineRun>(handles[1]);
        const auto step = asc_k7_load(&carry->step_idx);
        if (engine.receipt_addr && step < run.step_limit) {
            auto& receipt = pointer<StepReceipt>(engine.receipt_addr)[step];
            if (asc_k7_load(&carry->hc_failed)) {
                failed_receipt(receipt, carry, w);
            } else if (engine.draft_addr) {
                const auto& packet = dsv41_k7::draft::bind<DraftTailPacket>(engine.draft_addr);
                run_markov_tail(packet, carry, w);
                finish_receipt(receipt, packet, carry, w);
            } else {
                failed_receipt(receipt, carry, w, kBadPacket);
            }
        }
    }
    asc_k7_exit_fence();
}
