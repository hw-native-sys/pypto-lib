// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "vocab_argmax.hpp"

using namespace dsv41;

namespace {
constexpr int Rank = 256;
constexpr int VocabTile = 128;
constexpr int Ready = 0;
constexpr int Free = 1;

template <int NT>
__aicore__ inline void score(__gm__ int64_t* args, int col
#ifdef __DAV_VEC__
                                , WorkerWinners<1>& winners, bool first
#endif
)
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
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_intra_block(PIPE_S, Ready);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    winners.update<Half, true>((__ubuf__ float*)bias.data(), (__ubuf__ float*)base.data(),
                               static_cast<int32_t>(args[6]) + begin, 1, first);
    set_intra_block(PIPE_S, Free);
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
    int block = get_block_idx(args);
#ifdef __DAV_VEC__
    WorkerWinners<1> winners;
#endif
    for (int task = block; task < (vocab + VocabTile - 1) / VocabTile; task += get_block_num(args)) {
        int col = task * VocabTile;
        int remaining = vocab - col;
#ifdef __DAV_VEC__
        if (remaining == 32) score<32>(args, col, winners, task == block);
        else if (remaining == 64) score<64>(args, col, winners, task == block);
        else score<VocabTile>(args, col, winners, task == block);
#else
        if (remaining == 32) score<32>(args, col);
        else if (remaining == 64) score<64>(args, col);
        else score<VocabTile>(args, col);
#endif
    }
#ifdef __DAV_VEC__
    winners.publish(data<float>(args, 3), data<int32_t>(args, 4), block * 2 + get_subblockid(), 2 * get_block_num(args), 1);
#endif
}
