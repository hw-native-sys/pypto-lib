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
constexpr int Rank = 256;
constexpr int VocabTile = 128;
constexpr int Stride = 16;
constexpr int Ready = 0;
constexpr int Free = 1;

template <int NT>
__aicore__ inline void score(__gm__ int64_t* args, int col, int task)
{
    constexpr int Half = NT / 2;
    using Lane = Tile<TileType::Vec, float, M, Half>;
    Lane bias;
    TASSIGN(bias, 0);
#ifdef __DAV_CUBE__
    Acc<NT> acc;
    TASSIGN(acc, 0);
    project<NT, Rank>(data<bfloat16_t>(args, 0), data<bfloat16_t>(args, 1) + col * Rank, acc);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TINSERT<Lane, Acc<NT>, AccToVecMode::DualModeSplitN>(bias, acc, 0, 0);
    set_intra_block(PIPE_FIX, Ready);
    set_intra_block(PIPE_FIX, Ready + LaneEventOffset);
    wait_intra_block(PIPE_FIX, Free);
    wait_intra_block(PIPE_FIX, Free + LaneEventOffset);
#elif defined(__DAV_VEC__)
    int lane = get_subblockid();
    int begin = col + lane * Half;
    using Base = Tile<TileType::Vec, float, 1, Half>;
    Base base;
    TASSIGN(base, 8192);
    GM<float, 1, Half> values(data<float>(args, 2) + args[8] * args[7] + begin);
    TLOAD(base, values);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_intra_block(PIPE_S, Ready);
    int best_id = 0;
    float maximum = bias.GetValue(0) + base.GetValue(0);
    for (int i = 1; i < Half; ++i) {
        float next = bias.GetValue(i) + base.GetValue(i);
        if (next > maximum) {
            maximum = next;
            best_id = i;
        }
    }
    Tile<TileType::Vec, float, 1, Stride> scores;
    Tile<TileType::Vec, int32_t, 1, Stride> ids;
    TASSIGN(scores, 8448);
    TASSIGN(ids, 8512);
    scores.SetValue(0, maximum);
    ids.SetValue(0, static_cast<int32_t>(args[6]) + begin + best_id);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    int row = task * 2 + lane;
    GM<float, 1, Stride> gs(data<float>(args, 3) + row * Stride);
    GM<int32_t, 1, Stride> gi(data<int32_t>(args, 4) + row * Stride);
    TSTORE(gs, scores);
    TSTORE(gi, ids);
    set_intra_block(PIPE_MTE3, Free);
#endif
    pipe_barrier(PIPE_ALL);
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    auto* enabled = data<int32_t>(args, 5);
    dcci(enabled, SINGLE_CACHE_LINE);
    if (*enabled == 0) return;
    int vocab = args[7];
    for (int task = get_block_idx(args); task < (vocab + VocabTile - 1) / VocabTile; task += get_block_num(args)) {
        int col = task * VocabTile;
        int remaining = vocab - col;
        if (remaining == 32) score<32>(args, col, task);
        else if (remaining == 64) score<64>(args, col, task);
        else score<VocabTile>(args, col, task);
    }
}
