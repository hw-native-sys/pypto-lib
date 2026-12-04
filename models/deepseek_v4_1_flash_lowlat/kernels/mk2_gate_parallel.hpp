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
constexpr int TileK = 256;
constexpr int Stages = SplitK / TileK;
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
    constexpr int CubeK = 128;
    constexpr int CubeSlots = 2;
    constexpr int ABytes = M * TileK * sizeof(bfloat16_t);
    constexpr int SlotBytes = (M + N) * TileK * sizeof(bfloat16_t);
    static_assert(CubeK * N * sizeof(bfloat16_t) <= L0Bytes);
    static_assert(Stages * SlotBytes <= 512 * 1024);
    Acc<N> acc;
    TASSIGN(acc, 0);
    for (int bank = 0; bank < CubeSlots; ++bank)
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(bank));
    for (int slot = 0; slot < Stages; ++slot)
        prefetch<N, !WeightsReady>(x, w, begin + slot * TileK, slot);
    for (int slot = 0; slot < Stages; ++slot) {
        MatNZ<bfloat16_t, M, TileK> am;
        Tile<TileType::Mat, bfloat16_t, TileK, N, BLayout::RowMajor, TileK, N, SLayout::ColMajor> bm;
        TASSIGN(am, slot * SlotBytes);
        TASSIGN(bm, slot * SlotBytes + ABytes);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        for (int k = 0; k < TileK; k += CubeK) {
            const int bank = (k / CubeK) % CubeSlots;
            const auto event = static_cast<event_t>(bank);
            TileLeft<bfloat16_t, M, CubeK> a;
            TileRight<bfloat16_t, CubeK, N> b;
            TASSIGN(a, bank * L0Bytes);
            TASSIGN(b, bank * L0Bytes);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(a, am, 0, k);
            TEXTRACT(b, bm, k, 0);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            if (slot == 0 && k == 0) TMATMUL(acc, a, b);
            else TMATMUL_ACC(acc, acc, a, b);
            set_flag(PIPE_M, PIPE_MTE1, event);
        }
    }
    for (int bank = 0; bank < CubeSlots; ++bank)
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(bank));
    store_acc<float, N>(acc, out, Panels * N);
}

}  // namespace dsv41::mk2::gate_parallel
