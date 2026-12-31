// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Assemble both N64 halves in a single L0B bank and keep the
// query resident across the second QK on the eight window owners. One FIX
// delivers all 128 logits to the lane that owns this normalization domain.
using namespace gather;
constexpr int QK_WIDTH = 128;
constexpr int QK_CHUNKS = DIM / QK_WIDTH;
constexpr int QK_ACC_BASE = split_attention::QK_ACC_BASE;
constexpr int QueryBase = split_attention::QUERY_L0A;
constexpr int RightBytes = QK_WIDTH * TILE_KEYS * sizeof(BF);
constexpr int EV_L0B_BASE = 4;
using QKLeft = Left<VEC_HEADS, QK_WIDTH>;
using QKRight = Right<QK_WIDTH, TILE_KEYS>;
using QKAcc = gather::Acc<VEC_HEADS, TILE_KEYS>;
using Score = Vec<float, VEC_HEADS, TILE_KEYS>;
static_assert(2 * RightBytes == 65536 && QK_CHUNKS == 4);
template<int Offset, int Width, int Event>
__aicore__ inline void admit_query(__gm__ BF *q) {
    static_assert(Offset + Width <= DIM && Offset % QK_WIDTH == 0);
    using Live = Tile<TileType::Mat, BF, VEC_HEADS, Width, BLayout::ColMajor,
                      LOCAL_H, Width, SLayout::RowMajor, 512, PadValue::Zero>;
    Live part;
    TASSIGN(part, GATHER_Q_WIDE + Offset * VEC_HEADS * sizeof(BF));
    ND<BF, LOCAL_H, Width, DIM> src(q + Offset);
    TLOAD(part, src);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Event));
}

template<int Offset, int Width, int Event>
__aicore__ inline void extract_query() {
    constexpr int offset = Offset * VEC_HEADS * sizeof(BF);
    gather::Mat<VEC_HEADS, Width> q;
    Left<VEC_HEADS, Width> resident;
    TASSIGN(q, GATHER_Q_WIDE + offset);
    TASSIGN(resident, QueryBase + offset);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Event));
    TEXTRACT(resident, q, 0, 0);
}

template <typename DstTile, typename SrcTile>
__tf__ PTO_INTERNAL void extract_qk_right_half(DstTile &dst, SrcTile &src, int half, int chunk) {
    auto *out = (__cb__ BF *)__cce_get_tile_ptr(dst.data()) + half * 1024;
    auto *in = (__cbuf__ BF *)__cce_get_tile_ptr(src.data());
    pto_load_cbuf_to_cb<false>(out, in, 0, chunk * 8, 4, 8, 4, 8);
}

template <bool Resident> __aicore__ inline void compute_qk() {
    set_ctrl(sbitset0(get_ctrl(), 51));
    KVTranspose lo, hi;
    TASSIGN(lo, Resident ? split_attention::SA_WIN_KV_LO : GATHER_KV_LO);
    TASSIGN(hi, Resident ? split_attention::SA_WIN_KV_HI : GATHER_KV_HI);
    if constexpr (Resident) {
        wait_intra_block(PIPE_MTE1, WindowInserted);
        wait_intra_block(PIPE_MTE1, WindowV1 + 16);
    }
    QKAcc acc;
    TASSIGN(acc, QK_ACC_BASE + (Resident ? 8192 : 0));
    if constexpr (!Resident) {
        // The local QB MMAD returns both banks. Prime both key tiles
        // while AllQueries is protecting the query DMA on the other pipe.
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            QKRight b;
            TASSIGN(b, i * RightBytes);
            extract_qk_right_half(b, lo, 0, i);
            extract_qk_right_half(b, hi, 1, i);
        }
    }
#pragma unroll
    for (int chunk = 0; chunk < QK_CHUNKS; ++chunk) {
        const auto slot = static_cast<event_t>(EV_L0B_BASE + 2 * (chunk & 1));
        QKLeft a;
        QKRight b;
        TASSIGN(a, QueryBase + chunk * VEC_HEADS * QK_WIDTH * sizeof(BF));
        TASSIGN(b, (chunk & 1) * RightBytes);
        if (Resident || chunk >= 2) wait_flag(PIPE_M, PIPE_MTE1, slot);
        if (Resident || chunk >= 2) {
            extract_qk_right_half(b, lo, 0, chunk);
            extract_qk_right_half(b, hi, 1, chunk);
        }
        if constexpr (!Resident) {
            if (chunk == 0) extract_query<0, 384, 0>();
            if (chunk == 3) extract_query<384, 128, 1>();
        }
        set_flag(PIPE_MTE1, PIPE_M, slot);
        wait_flag(PIPE_MTE1, PIPE_M, slot);
        if (chunk == 0)
            TMATMUL<AccPhase::Partial>(acc, a, b);
        else if (chunk + 1 == QK_CHUNKS)
            TMATMUL_ACC<AccPhase::Final>(acc, a, b);
        else
            TMATMUL_ACC<AccPhase::Partial>(acc, a, b);
        set_flag(PIPE_M, PIPE_MTE1, slot);
    }
    Score score;
    TASSIGN(score, SCORE_UB);
    // Both lanes use the same UB offset. TMOV sets the destination sub-block
    // and retires the final MMAD unit flag before signaling that same lane.
    constexpr auto mode = Resident ? AccToVecMode::SingleModeVec1 : AccToVecMode::SingleModeVec0;
    TMOV<STPhase::Final, Score, QKAcc, mode>(score, acc);
    set_intra_block(PIPE_FIX, Resident ? WindowScore + mega_sync::AIV1_OFFSET : ScoreReady);
}
