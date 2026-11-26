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
constexpr int D = 5120;
constexpr int VocabTile = 128;
constexpr int KChunk = 128;
constexpr int PairStride = 16;
constexpr int LogitsReady = 0;
constexpr int LogitsFree = 1;

#ifdef __DAV_CUBE__
template <int NT>
__aicore__ inline void project(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, Acc<NT>& acc)
{
    MatNZ<bfloat16_t, M, KChunk> am;
    using BMat = Tile<TileType::Mat, bfloat16_t, KChunk, NT, BLayout::RowMajor, KChunk, NT,
                      SLayout::ColMajor>;
    BMat bm;
    TileLeft<bfloat16_t, M, KChunk> a;
    TileRight<bfloat16_t, KChunk, NT> b;
    TASSIGN(am, 0);
    TASSIGN(bm, M * KChunk * sizeof(bfloat16_t));
    TASSIGN(a, 0);
    TASSIGN(b, 0);
    using X = GM<bfloat16_t, M, KChunk>;
    using W = GM<bfloat16_t, KChunk, NT, Layout::DN>;
    for (int offset = 0; offset < D; offset += KChunk) {
        X ga(x + offset, typename X::Shape(M, KChunk), typename X::Stride(M, D));
        W gw(weight + offset, typename W::Shape(KChunk, NT), typename W::Stride(D, NT));
        TLOAD(am, ga);
        TLOAD<TLoadL2Hint::NotAllocKeep>(bm, gw);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        TMOV(a, am);
        TMOV(b, bm);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (offset == 0) TMATMUL(acc, a, b);
        else TMATMUL_ACC(acc, acc, a, b);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
}

template <int NT>
__aicore__ inline void cube(__gm__ int64_t* args, int col)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    auto* hidden = data<bfloat16_t>(args, 0);
    auto* weight = data<bfloat16_t>(args, 1) + col * D;
    project<NT>(hidden, weight, acc);
    using Lane = Tile<TileType::Vec, float, M, NT / 2>;
    Lane local;
    TASSIGN(local, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TINSERT<Lane, Acc<NT>, AccToVecMode::DualModeSplitN>(local, acc, 0, 0);
    set_intra_block(PIPE_FIX, LogitsReady);
    set_intra_block(PIPE_FIX, LogitsReady + LaneEventOffset);
    if (args[8]) store_acc<float, NT>(acc, data<float>(args, 2) + col, args[6]);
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
    int rows = args[7];
    int base = args[5] + col + lane * Half;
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
    int size = args[6];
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
