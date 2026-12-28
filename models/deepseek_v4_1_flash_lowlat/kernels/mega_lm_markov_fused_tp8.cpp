// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Run Draft LM Head mode 4 and greedy K=7 Markov proposal in one ordered task.

#include <cstdint>
#include <pto/pto-inst.hpp>

// Both stages read the original task frame. The aliases in the two
// included kernels are compile-time offsets, with no per-core GM table.
namespace fused_tail {
using Args = __gm__ int64_t*;

enum WaveArg {
    DRAFT_X_HC,
    DRAFT_PRE_MIX,
    FINAL_NORM,
    LM_WEIGHT,
    ANCHOR_IDS,
    MARKOV_W1,
    MARKOV_W2,
    CONF_WEIGHT,
    TEMPERATURES,
    TOP_KS,
    TOP_PS,
    SLOT_IDS,
    GENERATIONS,
    MESH_RESIDUAL,
    MESH_PARTIAL,
    MESH_HC_MIX,
    HEAD_HIDDEN,
    MARKOV_LOGITS_WINDOW,
    MARKOV_LOGITS_DONE,
    STATE_TOKENS,
    STATE_META,
    MESH_SIGNAL,
    ENGRAM_SIGNAL,
    TARGET_SIGNAL,
    MESH_WINDOW,
    WORKSPACE,
    BASE_SHARD,
    DRAFT_IDS,
    CONFIDENCES,
    COMMITTED,
    HANDLED,
    RANK,
    MESH_WIN_CTX,
    MESH_SIG_CTX,
    MARKOV_WIN_CTX,
    MARKOV_SIG_CTX,
    DIRECT_FINAL,
};

static_assert(DRAFT_X_HC == 0 && HEAD_HIDDEN == 16 && WORKSPACE == 25);
static_assert(BASE_SHARD == 26 && COMMITTED == 29 && HANDLED == 30 && MARKOV_SIG_CTX == 35 && DIRECT_FINAL == 36);

} // namespace fused_tail

#define DSPARK_FUSED_FRAME
#include "mega_markov_5step_tp8.cpp"
#include "mega_reuse_qkv_vf.hpp"
namespace lm_head_impl {
#include "mega_lm_head_project_tp8.cpp"
}
#undef DSPARK_FUSED_FRAME

#include "pure_k7_draft/draft_lm_k7.hpp"
#include "pure_k7_draft/final_wire.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int worker = get_block_idx(args);
    const auto saved = get_ctrl();
    set_atomic_none();
    if constexpr (dspark::WIDTH == 7) {
        dsv41_k7::draft::HeadPacket head;
        head.normalized = reinterpret_cast<uint64_t>(lm_head_impl::workspace_ptr(args)->norm_x);
        head.weights = reinterpret_cast<uint64_t>(tensor_data<bfloat16_t>(args, fused_tail::LM_WEIGHT));
        head.logits = 0; // K7 FIX writes directly into paired V0 UB.
        head.rows = 7;
        head.rank = static_cast<uint32_t>(args[fused_tail::RANK]);
#if defined(__DAV_CUBE__)
        const int lane = 0;
        set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
#else
        const int lane = get_sub_block_id(args);
        set_mask_norm();
        set_vector_mask(-1, -1);
        set_ctrl(sbitset0(saved, 60));
        if (args[fused_tail::DIRECT_FINAL])
            fused_tail::consume_wire(args, worker, lane, head.rank);
        else
            lm_head_impl::run_fused_mesh_head_norm<false, true>(args, worker * 2 + lane, 7);
        dsv41_k7::draft::markov_table::clear_feedback(args, worker, lane);
        mega_sync::aiv_signal<lm_head_impl::LM_AIV_X_READY>();
        if (lane == 0) {
            mega_sync::aiv_forward_to_aic<lm_head_impl::LM_AIV_X_READY, lm_head_impl::LM_LOCAL_X_READY>(true);
        } else {
            mega_sync::aiv_wait<lm_head_impl::LM_AIV_X_READY, PIPE_S>();
            dsb(DSB_DDR);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
        }
#endif
        dsv41_k7::draft::DraftHeadStages{}.draft_project(head, args, worker, lane);
    } else {
#if defined(__DAV_CUBE__)
        set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
        lm_head_impl::cube_project<true, lm_head_impl::DRAFT_ROWS, false>(args, worker, 32);
        dsb(DSB_DDR);
        set_flag(PIPE_S, PIPE_FIX, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_FIX, EVENT_ID7);
        mega_sync::aic_signal<12>();
        mega_sync::aic_forward_to_aiv<12, 10, true, false, PIPE_FIX>();
        const int rank = static_cast<int>(args[fused_tail::RANK]);
        if (worker == 31) cube<TAIL>(args, worker, rank);
        else cube<PANEL>(args, worker, rank);
#else
        const int lane = get_sub_block_id(args);
        set_mask_norm();
        set_vector_mask(-1, -1);
        set_ctrl(sbitset0(saved, 60));
        lm_head_impl::run_hc_head_norm(args, worker * 2 + lane, lm_head_impl::DRAFT_ROWS, true);
        mega_sync::aiv_signal<lm_head_impl::LM_AIV_X_READY>();
        mega_sync::aiv_forward_to_aic<lm_head_impl::LM_AIV_X_READY, lm_head_impl::LM_LOCAL_X_READY>(lane == 0);
        if (lane == 0) {
            wait_intra_block(PIPE_S, 10);
            dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
            dsb(DSB_DDR);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
        }
        propose(args, worker, lane, static_cast<int>(args[fused_tail::RANK]), 0.0f, 7);
#endif
    }
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved);
}
