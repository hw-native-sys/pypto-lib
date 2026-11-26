// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "bf16_vocab.hpp"

using namespace dsv41;

namespace {
constexpr int D = 5120;
constexpr int VocabTile = 128;
constexpr int PairStride = 16;
constexpr int LogitsReady = 0;
constexpr int LogitsFree = 1;

#ifdef __DAV_CUBE__
template <int NT>
__aicore__ inline void cube(__gm__ int64_t* args, int col)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    auto* hidden = data<bfloat16_t>(args, 0);
    auto* weight = data<bfloat16_t>(args, 1) + col * D;
    project<NT, D>(hidden, weight, acc);
    if (args[9] == 2) {
        int rows = args[8];
        TileAcc<float, M, NT, DYNAMIC, NT> prefix(rows);
        TASSIGN(prefix, 0);
        using Shape = TileShape2D<float, DYNAMIC, NT>;
        using RowStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        GlobalTensor<float, Shape, RowStride> dst(data<float>(args, 2) + col, Shape(rows, NT),
                                                  RowStride(1, 1, 1, args[7], 1));
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TSTORE(dst, prefix);
        pipe_barrier(PIPE_ALL);
        return;
    }
    using Lane = Tile<TileType::Vec, float, M, NT / 2>;
    Lane local;
    TASSIGN(local, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TINSERT<Lane, Acc<NT>, AccToVecMode::DualModeSplitN>(local, acc, 0, 0);
    set_intra_block(PIPE_FIX, LogitsReady);
    set_intra_block(PIPE_FIX, LogitsReady + LaneEventOffset);
    if (args[9]) store_acc<float, NT>(acc, data<float>(args, 2) + col, args[7]);
    wait_intra_block(PIPE_FIX, LogitsFree);
    wait_intra_block(PIPE_FIX, LogitsFree + LaneEventOffset);
    pipe_barrier(PIPE_ALL);
}
#endif

#ifdef __DAV_VEC__
template <int NT>
__aicore__ inline void vector(__gm__ int64_t* args, int col, int task)
{
    constexpr int Half = NT / 2;
    using Lane = Tile<TileType::Vec, float, M, Half>;
    Lane logits;
    Tile<TileType::Vec, float, M, PairStride> scores;
    Tile<TileType::Vec, int32_t, M, PairStride> ids;
    TASSIGN(logits, 0);
    TASSIGN(scores, 4096);
    TASSIGN(ids, 5120);
    wait_intra_block(PIPE_S, LogitsReady);
    int lane = get_subblockid();
    int rows = args[8];
    int base = args[6] + col + lane * Half;
    TEXPANDS(scores, 0.0f);
    TEXPANDS(ids, static_cast<int32_t>(0));
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    for (int row = 0; row < rows; ++row) {
        int token = 0;
        float best = logits.GetValue(row * Half);
        for (int c = 1; c < Half; ++c) {
            float value = logits.GetValue(row * Half + c);
            if (value > best) {
                best = value;
                token = c;
            }
        }
        scores.SetValue(row * PairStride, best);
        ids.SetValue(row * PairStride, base + token);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    int dst = (task * 2 + lane) * M * PairStride;
    GM<float, M, PairStride> gs(data<float>(args, 3) + dst,
                               typename GM<float, M, PairStride>::Shape(M, PairStride),
                               typename GM<float, M, PairStride>::Stride(M, PairStride));
    GM<int32_t, M, PairStride> ti(data<int32_t>(args, 4) + dst,
                                 typename GM<int32_t, M, PairStride>::Shape(M, PairStride),
                                 typename GM<int32_t, M, PairStride>::Stride(M, PairStride));
    TSTORE(gs, scores);
    TSTORE(ti, ids);
    set_intra_block(PIPE_MTE3, LogitsFree);
    pipe_barrier(PIPE_ALL);
}
#endif
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    if (args[9] == 2) {
#ifdef __DAV_VEC__
        return;
#else
        auto* active = data<int32_t>(args, 5);
        dcci(active, SINGLE_CACHE_LINE);
        if (*active != args[8]) return;
#endif
    }
    int size = args[7];
    int tasks = (size + VocabTile - 1) / VocabTile;
    for (int task = get_block_idx(args); task < tasks; task += get_block_num(args)) {
        int col = task * VocabTile;
        int width = size - col;
#ifdef __DAV_CUBE__
        if (width == 32) cube<32>(args, col);
        else if (width == 64) cube<64>(args, col);
        else cube<VocabTile>(args, col);
#elif defined(__DAV_VEC__)
        if (width == 32) vector<32>(args, col, task);
        else if (width == 64) vector<64>(args, col, task);
        else vector<VocabTile>(args, col, task);
#endif
    }
}
