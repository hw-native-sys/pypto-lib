// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "mxfp8_projection_m16.hpp"

namespace dsv41 {
#ifdef __DAV_CUBE__
constexpr int Chunk = 128;

constexpr int VocabL1Slots = 4;
constexpr int VocabL0SlotBytes = 32768;

template <int NT, int Width>
struct VocabPanelPipeline {
    static constexpr int Steps = Width / Chunk;
    static constexpr int Slots = Steps < VocabL1Slots ? Steps : VocabL1Slots;
    static constexpr int ActivationBytes = M * Chunk * sizeof(bfloat16_t);
    static constexpr int SlotBytes = (M + NT) * Chunk * sizeof(bfloat16_t);
    using AM = MatNZ<bfloat16_t, M, Chunk>;
    using BM = Tile<TileType::Mat, bfloat16_t, Chunk, NT, BLayout::RowMajor, Chunk, NT, SLayout::ColMajor>;

    __aicore__ static inline void prefetch(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int step, int slot)
    {
        AM a;
        BM b;
        TASSIGN(a, slot * SlotBytes);
        TASSIGN(b, slot * SlotBytes + ActivationBytes);
        using X = GM<bfloat16_t, M, Chunk>;
        using W = GM<bfloat16_t, Chunk, NT, Layout::DN>;
        const int offset = step * Chunk;
        X ga(x + offset, typename X::Shape(M, Chunk), typename X::Stride(M, Width));
        W gw(weight + offset, typename W::Shape(Chunk, NT), typename W::Stride(Width, NT));
        TLOAD(a, ga);
        TLOAD<TLoadL2Hint::NotAllocKeep>(b, gw);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ static inline void run(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, Acc<NT>& acc)
    {
        static_assert(Chunk * NT * sizeof(bfloat16_t) <= VocabL0SlotBytes);
        AM am;
        BM bm;
        TileLeft<bfloat16_t, M, Chunk> a;
        TileRight<bfloat16_t, Chunk, NT> b;
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        for (int slot = 0; slot < Slots; ++slot) prefetch(x, weight, slot, slot);
        for (int step = 0; step < Steps; ++step) {
            const int slot = step % Slots;
            const int l0 = step % 2;
            const auto l1_event = static_cast<event_t>(slot);
            const auto l0_event = static_cast<event_t>(l0);
            TASSIGN(am, slot * SlotBytes);
            TASSIGN(bm, slot * SlotBytes + ActivationBytes);
            TASSIGN(a, l0 * VocabL0SlotBytes);
            TASSIGN(b, l0 * VocabL0SlotBytes);
            wait_flag(PIPE_MTE2, PIPE_MTE1, l1_event);
            wait_flag(PIPE_M, PIPE_MTE1, l0_event);
            TMOV(a, am);
            TMOV(b, bm);
            set_flag(PIPE_MTE1, PIPE_M, l0_event);
            wait_flag(PIPE_MTE1, PIPE_M, l0_event);
            if (step == 0) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                TMATMUL(acc, a, b);
            } else {
                TMATMUL_ACC(acc, acc, a, b);
            }
            set_flag(PIPE_M, PIPE_MTE1, l0_event);
            if (step + Slots < Steps) {
                set_flag(PIPE_MTE1, PIPE_MTE2, l1_event);
                wait_flag(PIPE_MTE1, PIPE_MTE2, l1_event);
                prefetch(x, weight, step + Slots, slot);
            }
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        // Retire the L1 reads before the first prefetch for the next vocabulary tile.
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
};

template <int NT, int Width>
__aicore__ inline void project(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, Acc<NT>& acc)
{
    VocabPanelPipeline<NT, Width>::run(x, weight, acc);
}

#endif
}  // namespace dsv41
