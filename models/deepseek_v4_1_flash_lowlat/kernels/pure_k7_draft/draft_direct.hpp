// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// K7 Draft direct W13 and two W2 activation cohorts, adapted from mk2_tp8_s8_draft.
#pragma once

#include "draft_joint.hpp"
#include "draft_activation.hpp"
#include "draft_down.hpp"

namespace draft_ffn::direct {
#if defined(__DAV_CUBE__)
template <int Width, int Step>
__aicore__ inline void dispatch(Args args, Job job, uint32_t cmd, bool reused) {
    joint::Panel<Width, Step> panel(args, cmd & 127u, job.begin);
    panel.run(args, job.begin, reused, (cmd >> 7) & 127u);
}

__aicore__ inline void project(Args args, Job job, uint32_t cmd, bool reused) {
    if (job.width == 96)
        dispatch<96, 320>(args, job, cmd, reused);
    else if (job.width == 64)
        dispatch<64, 512>(args, job, cmd, reused);
    else
        dispatch<32, 1024>(args, job, cmd, reused);
}

__aicore__ inline void run(Args args, int owner, const DraftLaunch& program, int count, int rows) {
#pragma clang loop unroll(disable)
    for (int wave = 0; wave < 2; ++wave) {
        const Job job = panel(owner, count, wave);
        if (job.expert < 0) break;
        project(args, job, program.read(job.expert), wave != 0);
    }
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>(EVENT_ID6, EVENT_ID6);
    const down::BurstWeights weights(args, program, count);
#pragma clang loop unroll(disable)
    for (int i = 0; i < 9 && i < count; ++i)
        weights.fetch(owner, i, i);
    wait_intra_block(PIPE_MTE2, MOE_LOCAL_SHARED_INPUT + 16);
    aic_compute_shared_w2_with_prefetch(args, owner * N, [&]() __aicore__ {
#pragma clang loop unroll(disable)
        for (int i = 9; i < 12 && i < count; ++i)
            weights.fetch(owner, i, i);
    });
    shared_down();
    down::run(args, owner, count, rows, weights);
    // W2's last TEXTRACT releases every L1 bank. The final two FIX
    // transfers and vector restores need only L0C and UB from here.
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID6, EVENT_ID6);
    const int next = args.layer + 1;
    if (next < draft_group::Layers) {
        const int banks = static_cast<int>(args.raw[35]);
        const int block = get_block_idx(args);
        dsv41_k7::draft::reuse_mla::prime({args.raw, next, next % banks}, block);
    }
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>(EVENT_ID6, EVENT_ID6);
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>(EVENT_ID6, EVENT_ID6);
}
#else
__aicore__ inline void run(Args args, int owner, const DraftLaunch& program, int count, int) {
    static_assert(LutUb == hybrid_front::Tables && LutUb + 1536 <= DraftLaunch::PlanUb);
    const Job first = panel(owner, count, 0);
    const Job next = panel(owner, count, 1);
    // The second wave always belongs to cohort one. A first-wave
    // owner in cohort zero can release it before starting its next job.
    const bool early = first.expert >= 0 && first.expert < DraftW2Split;
    if (!early) mega_sync::aiv_signal<DraftW2Flag>();
    if (first.expert >= 0)
        grouped_w13::w13_vector(args, first.begin, first.width, Sink{program.read(first.expert), first.width});
    if (early) mega_sync::aiv_signal<DraftW2Flag>();
    if (next.expert >= 0) set_intra_block(PIPE_MTE3, Free);
    if (next.expert >= 0)
        grouped_w13::w13_vector(args, next.begin, next.width, Sink{program.read(next.expert), next.width});
    mega_sync::aiv_signal<DraftW2Flag + 1>();
    wait_flag_dev(PIPE_MTE3, DraftW2Flag);
    set_intra_block(PIPE_MTE3, DraftW2Intra);
    wait_flag_dev(PIPE_MTE3, DraftW2Flag + 1);
    if (count > DraftW2Split) set_intra_block(PIPE_MTE3, DraftW2Intra + 1);
}
#endif
} // namespace draft_ffn::direct
