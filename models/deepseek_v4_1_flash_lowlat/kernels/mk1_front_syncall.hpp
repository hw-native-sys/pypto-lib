// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mk1_stage_rms.hpp"
#include "mk1_stage_qnorm.hpp"
#include "mk1_stage_publish.hpp"
#include "mk1_stage_rope.hpp"
#include "mk1_qb_rope.hpp"
#include "mk1_qa_packed.hpp"

namespace mk1 {
using namespace dsv41;

constexpr int QaWidth = 1280;
constexpr int QbWidth = 4096;
constexpr int QbTile = 128;
constexpr int Rows = 6;
constexpr int Heads = 8;
constexpr int QNormReady = 10;
constexpr int Eps = 0x1e3ce508;

__aicore__ inline void prepare_front_input(const int64_t* input, int block)
{
#ifdef __DAV_VEC__
    const int64_t rms[] = {input[0], input[1], input[2], input[3], input[4], input[5],
                           input[6], Rows, 1, Eps};
    mk1_stage_rms::run({rms, 2 * block + static_cast<int>(get_subblockid()), 2 * Clusters});
#endif
}

#ifdef __DAV_CUBE__
template <int K>
using QbStage = ProjectionStage<QbTile, K, 0, ProjectionSlot>;

template <int K>
__aicore__ inline void preload(
    QbStage<K>& stage, __gm__ F* weight, __gm__ S* scale, int col, int offset, int slot)
{
    constexpr int SRows = K / Group;
    constexpr int KScale = QaWidth / Group;
    using B = GM<F, K, QbTile, Layout::NZ>;
    using BS = GM<S, SRows, QbTile, Layout::MX_B_NN>;
    stage.bind(slot);
    B w(weight + col * QaWidth + offset * 32, {K, QbTile}, {QaWidth, QbWidth});
    BS s(scale + col * KScale + (offset / Group) * 16, {SRows, QbTile}, {KScale, QbWidth});
    TLOAD<TLoadL2Hint::NotAllocKeep>(stage.weight, w);
    TLOAD(stage.weight_scale, s);
}

template <int K>
__aicore__ inline void load_q(
    QbStage<K>& stage, __gm__ F* q, __gm__ S* scale, int offset, int slot)
{
    using A = GM<F, M, K>;
    using AS = GM<S, M, K / Group, Layout::MX_A_ZZ>;
    stage.bind(slot);
    A a(q + offset, {M, K}, {M, QaWidth});
    AS s(scale + (offset / Group) * M, {M, K / Group}, {M, QaWidth / Group});
    TLOAD(stage.activation, a);
    TLOAD(stage.activation_scale, s);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}


__aicore__ inline void qb_preload(mk1::StageArgs args, int block)
{
    auto* w = mk1::data<F>(args, 13);
    auto* s = mk1::data<S>(args, 14);
    const int col = block * QbTile;
    QbStage<512> stage;
    QbStage<256> tail;
    preload(stage, w, s, col, 0, 0);
    preload(stage, w, s, col, 512, 1);
    preload(tail, w, s, col, 1024, 2);
}

__aicore__ inline void qb_compute(mk1::StageArgs args, int block, bool local_rope = true)
{
    QbStage<512> stage;
    QbStage<256> tail;
    auto* q = mk1::data<F>(args, 11);
    auto* qs = mk1::data<S>(args, 12);
    Acc<QbTile> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    load_q(stage, q, qs, 0, 0);
    load_q(stage, q, qs, 512, 1);
    load_q(tail, q, qs, 1024, 2);
    stage.compute(acc, cube, 0);
    stage.compute(acc, cube, 1);
    tail.compute(acc, cube, 2);
    cube.drain();
    if (local_rope && block % 4 == 3) {
        static_assert(QbTile == RopePanelCols);
        RopePanel panel;
        TASSIGN(panel, RopePanelUb);
        PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
        TEXTRACT<RopePanel, Acc<QbTile>, AccToVecMode::SingleModeVec0>(panel, acc, 0, 0);
        PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
        return;
    }
    auto* out = mk1::data<bfloat16_t>(args, 15) + block * QbTile;
    store_acc(acc, out, QbWidth);
}
#endif

__aicore__ inline void front(const int64_t* input, int block, bool rotate, bool prenorm_ready = false)
{
#ifdef __DAV_CUBE__
    const int64_t projection[] = {input[5], input[6], input[7], input[8], input[9], input[10],
        input[11], input[12], input[13], input[3], input[14], input[15], input[16], input[17],
        input[18], input[19]};
    const StageArgs args{projection, block, Clusters};
#endif
#ifdef __DAV_CUBE__
    if (!prenorm_ready) qa_packed<true>(args, block);
#endif
#ifdef __DAV_VEC__
    const int sub = get_subblockid();
#endif
    if (!prenorm_ready) {
        prepare_front_input(input, block);
        join();
    }

#ifdef __DAV_CUBE__
    if (prenorm_ready) qa_packed<false, true>(args, block);
    else qa_packed(args, block);
#elif defined(__DAV_VEC__)
    if (sub == 0) {
        const int64_t norm[] = {input[11], input[13], input[3], input[14], input[15], input[16], Rows, Eps};
        mk1_stage_qnorm::stage_gain({norm, block, Clusters});
    }
    if (sub == 1 && block < 2) {
        const StageArgs front_args{input, block, Clusters};
        mk1_stage_qnorm::pad_rows(mk1::data<bfloat16_t>(front_args, 14), mk1::data<F>(front_args, 15),
                                  mk1::data<uint8_t>(front_args, 16), Rows, block);
        pipe_barrier(PIPE_MTE3);
    }
#endif
    join();

#ifdef __DAV_CUBE__
    qb_preload(args, block);
#elif defined(__DAV_VEC__)
    if (sub == 0) {
        const int64_t norm[] = {input[11], input[13], input[3], input[14], input[15], input[16], Rows, Eps};
        mk1_stage_qnorm::run({norm, block, Clusters}, true);
        // Payload and E8M0 scale stores use the same MTE3 completion edge.
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, QNormReady);
    } else if (block < Rows) {
        const int64_t publish[] = {input[12], input[20], input[21], input[22], input[23], input[24], Rows};
        mk1_stage_publish::run({publish, block, Rows});
    }
#endif
#ifdef __DAV_CUBE__
    wait_intra_block(PIPE_S, QNormReady);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
#endif

#ifdef __DAV_CUBE__
    qb_compute(args, block, !rotate);
    if (!rotate && block % 4 == 3) set_intra_block(PIPE_S, LocalRopeReady);
#elif defined(__DAV_VEC__)
    if (!rotate && block % 4 == 3 && sub == 0) qb_rotate_tail({input, block, Clusters});
#endif
    if (rotate) {
        join();
#ifdef __DAV_VEC__
        const int64_t rope[] = {input[19], input[21], input[22], input[25], Heads, Rows, 0};
        mk1_stage_rope::run({rope, 2 * block + sub, 2 * Clusters});
#endif
    }
}
}
