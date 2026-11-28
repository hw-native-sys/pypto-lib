// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

namespace {
constexpr int K = 5120;
constexpr int Splits = 4;
constexpr int SplitK = K / Splits;
constexpr int TileK = 256;
constexpr int Stages = 2;
constexpr int L0Bytes = 32768;

template <int N>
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
    TLOAD(a, gx);
    TLOAD<TLoadL2Hint::NotAllocKeep>(b, gw);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int N, int Panels>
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
        prefetch<N>(x, w, begin + slot * TileK, slot);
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

template <int N, int Panels>
__aicore__ inline void score(__gm__ int64_t* args)
{
    auto* x = data<bfloat16_t>(args, 0);
    auto* w = data<bfloat16_t>(args, 1);
    auto* out = data<float>(args, 2);
    for (int item = get_block_idx(args); item < Splits * Panels; item += get_block_num(args)) {
        const int col = item % Panels * N;
        const int split = item / Panels;
        score_panel<N, Panels>(x, w + col * K, out + split * M * Panels * N + col, split * SplitK);
    }
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    if (args[3] == 384) {
        if (get_block_num(args) == 24) score<64, 6>(args);
        else score<48, 8>(args);
    } else {
        score<16, 8>(args);
    }
}
