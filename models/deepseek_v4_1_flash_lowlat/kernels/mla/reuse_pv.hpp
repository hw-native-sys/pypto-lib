// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// P stays in L1. A 32 KiB V bank contains both K64 halves for N128.
// Preserve the BF16(P) boundary across K128, with a single eight-head FIX.
template<bool Window>
__aicore__ inline void project_values(__gm__ float* target) {
    using namespace gather;
    constexpr int Width = DIM / 4;
    constexpr int HalfBytes = KEY_HALF * Width * sizeof(BF);
    static_assert(2 * HalfBytes == RightBytes);
    KVTile lo, hi;
    TASSIGN(lo, Window ? split_attention::SA_WIN_KV_LO : GATHER_KV_LO);
    TASSIGN(hi, Window ? split_attention::SA_WIN_KV_HI : GATHER_KV_HI);
    gather::Mat<VEC_HEADS, TILE_KEYS> prob;
    Left<VEC_HEADS, TILE_KEYS> p;
    TASSIGN(prob, Window ? split_attention::SA_WIN_P_L1 : split_attention::SA_P_L1);
    TASSIGN(p, Window ? 4096 : 0);
    constexpr int AccBase = Window ? 32768 : 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int bank = (n & 1) * RightBytes;
        const auto slot = static_cast<event_t>(EV_L0B_BASE + 2 * (n & 1));
        Right<KEY_HALF, Width> first, second;
        TASSIGN(first, bank);
        TASSIGN(second, bank + HalfBytes);
        wait_flag(PIPE_M, PIPE_MTE1, slot);
        TEXTRACT(first, lo, 0, n * Width);
        TEXTRACT(second, hi, 0, n * Width);
        if (n == 0) {
            wait_intra_block(PIPE_MTE1, Window ? WindowProb + 16 : ProbReady);
            TEXTRACT(p, prob, 0, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, slot);
        wait_flag(PIPE_MTE1, PIPE_M, slot);
        Right<TILE_KEYS, Width> v;
        gather::Acc<VEC_HEADS, Width> body;
        TASSIGN(v, bank);
        TASSIGN(body, AccBase + n * VEC_HEADS * Width * sizeof(float));
        TMATMUL(body, p, v);
        set_flag(PIPE_M, PIPE_MTE1, slot);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    using Live = Tile<TileType::Acc, float, VEC_HEADS, DIM, BLayout::ColMajor, LOCAL_H, DIM, SLayout::RowMajor, 1024>;
    Live live;
    TASSIGN(live, AccBase);
    ND<float, LOCAL_H, DIM> gm(target);
    TSTORE(gm, live);
}
