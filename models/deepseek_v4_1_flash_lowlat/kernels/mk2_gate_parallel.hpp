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

namespace dsv41::mk2::gate_parallel {

constexpr int K = 5120;
constexpr int Splits = 4;
constexpr int SplitK = K / Splits;
constexpr int TileK = 128;
constexpr int Stages = 2;
constexpr int L0Bytes = 32768;

template <int N, bool LoadWeight = true, bool LoadActivation = true>
__aicore__ inline void prefetch(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int offset, int slot)
{
    constexpr int ABytes = M * TileK * sizeof(bfloat16_t);
    constexpr int SlotBytes = (M + N) * TileK * sizeof(bfloat16_t);
    MatNZ<bfloat16_t, M, TileK> a;
    Tile<TileType::Mat, bfloat16_t, TileK, N, BLayout::RowMajor, TileK, N, SLayout::ColMajor> b;
    TASSIGN(a, slot * SlotBytes);
    TASSIGN(b, slot * SlotBytes + ABytes);
    GM<bfloat16_t, M, TileK> gx(x + offset, {M, TileK}, {M, K});
    GM<bfloat16_t, TileK, N, Layout::DN> gw(weight + offset, {TileK, N}, {K, N});
    if constexpr (LoadActivation) TLOAD(a, gx);
    if constexpr (LoadWeight) TLOAD<TLoadL2Hint::NotAllocKeep>(b, gw);
    if constexpr (LoadActivation) set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int N, int Panels, bool WeightsReady = false>
__aicore__ inline void score_panel(__gm__ bfloat16_t* x, __gm__ bfloat16_t* w, __gm__ float* out, int begin)
{
    static_assert(TileK * N * sizeof(bfloat16_t) <= L0Bytes);
    constexpr int ABytes = M * TileK * sizeof(bfloat16_t);
    constexpr int SlotBytes = (M + N) * TileK * sizeof(bfloat16_t);
    constexpr int Steps = SplitK / TileK;
    Acc<N> acc;
    TASSIGN(acc, 0);
    for (int slot = 0; slot < Stages; ++slot) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(slot));
        prefetch<N, !WeightsReady>(x, w, begin + slot * TileK, slot);
    }
    for (int step = 0; step < Steps; ++step) {
        const int slot = step % Stages;
        const auto event = static_cast<event_t>(slot);
        MatNZ<bfloat16_t, M, TileK> am;
        Tile<TileType::Mat, bfloat16_t, TileK, N, BLayout::RowMajor, TileK, N, SLayout::ColMajor> bm;
        TileLeft<bfloat16_t, M, TileK> a;
        TileRight<bfloat16_t, TileK, N> b;
        TASSIGN(am, slot * SlotBytes);
        TASSIGN(bm, slot * SlotBytes + ABytes);
        TASSIGN(a, slot * L0Bytes);
        TASSIGN(b, slot * L0Bytes);
        wait_flag(PIPE_MTE2, PIPE_MTE1, event);
        wait_flag(PIPE_M, PIPE_MTE1, event);
        TEXTRACT(a, am, 0, 0);
        TEXTRACT(b, bm, 0, 0);
        set_flag(PIPE_MTE1, PIPE_M, event);
        if (step + Stages < Steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, event);
            wait_flag(PIPE_MTE1, PIPE_MTE2, event);
            prefetch<N>(x, w, begin + (step + Stages) * TileK, slot);
        }
        wait_flag(PIPE_MTE1, PIPE_M, event);
        if (step == 0) {
            TMATMUL(acc, a, b);
        } else {
            TMATMUL_ACC(acc, acc, a, b);
        }
        set_flag(PIPE_M, PIPE_MTE1, event);
    }
    for (int slot = 0; slot < Stages; ++slot) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(slot));
    }
    store_acc<float, N>(acc, out, Panels * N);
}

}  // namespace dsv41::mk2::gate_parallel
