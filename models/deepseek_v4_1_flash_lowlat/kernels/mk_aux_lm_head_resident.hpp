// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_vocab.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#if defined(__DAV_VEC__)
namespace dsv41::aux::lm_rms {
#define kernel_entry mk_aux_lm_rms
#include "hc_collapse_rms_quant.cpp"
#undef kernel_entry
}
#endif
namespace dsv41::aux::lm_projection {
#define kernel_entry mk_aux_lm_projection
#include "lm_vocab.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux::lm_projection {

#ifdef __DAV_CUBE__
template <int NT>
struct StreamedVocab {
    static constexpr int TransferK = 512;
    static constexpr int Slots = 2;
    static constexpr int Steps = D / TransferK;
    static constexpr int ActivationPanelBytes = M * TransferK * sizeof(bfloat16_t);
    static constexpr int ActivationBytes = M * D * sizeof(bfloat16_t);
    static constexpr int WeightPanelBytes = TransferK * NT * sizeof(bfloat16_t);
    static_assert(ActivationBytes + Slots * WeightPanelBytes <= 512 * 1024);
    using Activation = MatNZ<bfloat16_t, M, TransferK>;
    using Weight = Tile<TileType::Mat, bfloat16_t, TransferK, NT, BLayout::RowMajor,
                        TransferK, NT, SLayout::ColMajor>;

    __aicore__ static void load_weights(__gm__ bfloat16_t* weight, int step, int slot)
    {
        Weight panel;
        TASSIGN(panel, ActivationBytes + slot * WeightPanelBytes);
        using GmWeight = GM<bfloat16_t, TransferK, NT, Layout::DN>;
        GmWeight source(weight + step * TransferK, {TransferK, NT}, {D, NT});
        TLOAD<TLoadL2Hint::NotAllocKeep>(panel, source);
    }

    __aicore__ static void prefetch(__gm__ bfloat16_t* hidden, __gm__ bfloat16_t* weight,
                                     int step, int slot, bool first, bool weights_ready)
    {
        if (first) {
            Activation panel;
            TASSIGN(panel, step * ActivationPanelBytes);
            GM<bfloat16_t, M, TransferK> source(hidden + step * TransferK, {M, TransferK}, {M, D});
            TLOAD(panel, source);
        }
        if (!weights_ready) load_weights(weight, step, slot);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ static void run(__gm__ bfloat16_t* hidden, __gm__ bfloat16_t* weight, Acc<NT>& acc,
                                 bool first, bool primed)
    {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        for (int slot = 0; slot < Slots; ++slot) prefetch(hidden, weight, slot, slot, first, primed);
        for (int step = 0; step < Steps; ++step) {
            const int slot = step % Slots;
            const auto ready = static_cast<event_t>(slot);
            Activation activation;
            Weight panel;
            TASSIGN(activation, step * ActivationPanelBytes);
            TASSIGN(panel, ActivationBytes + slot * WeightPanelBytes);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
#pragma unroll
            for (int inner = 0; inner < TransferK / Chunk; ++inner) {
                const int l0 = (step * (TransferK / Chunk) + inner) % 2;
                const auto use = static_cast<event_t>(l0);
                TileLeft<bfloat16_t, M, Chunk> a;
                TileRight<bfloat16_t, Chunk, NT> b;
                TASSIGN(a, l0 * VocabL0SlotBytes);
                TASSIGN(b, l0 * VocabL0SlotBytes);
                wait_flag(PIPE_M, PIPE_MTE1, use);
                if constexpr (TransferK == Chunk) {
                    TMOV(a, activation);
                    TMOV(b, panel);
                } else {
                    TEXTRACT(a, activation, 0, inner * Chunk);
                    TEXTRACT(b, panel, inner * Chunk, 0);
                }
                set_flag(PIPE_MTE1, PIPE_M, use);
                wait_flag(PIPE_MTE1, PIPE_M, use);
                if (step == 0 && inner == 0) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                    TMATMUL(acc, a, b);
                } else {
                    TMATMUL_ACC(acc, acc, a, b);
                }
                set_flag(PIPE_M, PIPE_MTE1, use);
            }
            if (step + Slots < Steps) {
                set_flag(PIPE_MTE1, PIPE_MTE2, ready);
                wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
                prefetch(hidden, weight, step + Slots, slot, first, false);
            }
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
};

template <int NT>
__aicore__ inline void prime_first_tile(__gm__ bfloat16_t* weight)
{
    for (int slot = 0; slot < StreamedVocab<NT>::Slots; ++slot)
        StreamedVocab<NT>::load_weights(weight, slot, slot);
}

__aicore__ inline void prime(__gm__ int64_t* args)
{
    const int col = get_block_idx() * VocabTile;
    const int width = args[7] - col;
    if (width <= 0) return;
    auto* weight = data<bfloat16_t>(args, 1) + col * D;
    if (width == 32) prime_first_tile<32>(weight);
    else if (width == 64) prime_first_tile<64>(weight);
    else prime_first_tile<VocabTile>(weight);
}

template <int NT>
__aicore__ inline void streamed_cube(__gm__ int64_t* args, int col, int tile, bool primed)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    auto* hidden = data<bfloat16_t>(args, 0);
    auto* weight = data<bfloat16_t>(args, 1) + col * D;
    StreamedVocab<NT>::run(hidden, weight, acc, tile == 0, primed && tile == 0);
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
        return;
    }
    using Lane = Tile<TileType::Vec, float, M, NT / 2>;
    Lane local;
    const int slot = tile % 2;
    const int ready = LogitsReady + 2 * slot;
    const int free = LogitsFree + 2 * slot;
    TASSIGN(local, slot * LogitsSlotBytes);
    if (tile >= 2) {
        wait_intra_block(PIPE_FIX, free);
        wait_intra_block(PIPE_FIX, free + LaneEventOffset);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TINSERT<Lane, Acc<NT>, AccToVecMode::DualModeSplitN>(local, acc, 0, 0);
    set_intra_block(PIPE_FIX, ready);
    set_intra_block(PIPE_FIX, ready + LaneEventOffset);
    if (args[9]) {
        using Global = GM<float, M, NT>;
        Global dst(data<float>(args, 2) + col, typename Global::Shape(M, NT), typename Global::Stride(M, args[7]));
        TSTORE(dst, acc);
    }
}
#endif

__aicore__ inline void run_streamed(__gm__ int64_t* args, bool primed)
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
    int block = get_block_idx();
#ifdef __DAV_VEC__
    WorkerWinners<M> winners;
#endif
    int tile = 0;
    for (int task = block; task < tasks; task += get_block_num(), ++tile) {
        int col = task * VocabTile;
        int width = size - col;
#ifdef __DAV_CUBE__
        if (width == 32) streamed_cube<32>(args, col, tile, primed);
        else if (width == 64) streamed_cube<64>(args, col, tile, primed);
        else streamed_cube<VocabTile>(args, col, tile, primed);
#elif defined(__DAV_VEC__)
        if (width == 32) vector<32>(args, col, winners, tile);
        else if (width == 64) vector<64>(args, col, winners, tile);
        else vector<VocabTile>(args, col, winners, tile);
#endif
    }
#ifdef __DAV_CUBE__
    if (args[9] != 2) {
        for (int slot = 0; slot < 2 && slot < tile; ++slot) {
            const int free = LogitsFree + 2 * slot;
            wait_intra_block(PIPE_FIX, free);
            wait_intra_block(PIPE_FIX, free + LaneEventOffset);
        }
    }
    pipe_barrier(PIPE_ALL);
#elif defined(__DAV_VEC__)
    winners.publish(data<float>(args, 3), data<int32_t>(args, 4), block * 2 + get_subblockid(), 2 * get_block_num(), args[8]);
#endif
}

}  // namespace dsv41::aux::lm_projection

namespace dsv41::aux {

struct LmHeadArgs {
    Mesh mesh;
    VocabJoin select;
    uint64_t norm;
    uint64_t projection;
    uint64_t receipt;
    uint32_t rows;
    uint32_t emit_draft_logits;
};
static_assert(sizeof(LmHeadArgs) == 128);

// Target projection packet uses full=0. Draft callers set full=2 and bind
// the logits directly to the following Markov invocation.
__aicore__ inline void run_lm_head(const __gm__ LmHeadArgs& args)
{
    const auto start = get_sys_cnt();
#if defined(__DAV_CUBE__)
    lm_projection::prime(pointer<int64_t>(args.projection));
#endif
#if defined(__DAV_VEC__)
    if (role() == 1 && get_block_idx() < M) lm_rms::mk_aux_lm_rms(pointer<int64_t>(args.norm));
#endif
    join();
    lm_projection::run_streamed(pointer<int64_t>(args.projection), true);
    if (args.emit_draft_logits == 0) wait_vocab_workers();
    else join();
    if (args.emit_draft_logits == 0)
        vocab_join(args.select, args.mesh, args.rows, args.mesh.phase);
    finish(args.receipt, args.mesh.epoch, start);
}

}  // namespace dsv41::aux
