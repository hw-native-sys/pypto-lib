// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include "vocab_argmax.hpp"

using namespace dsv41;

namespace {
constexpr int D = 5120;
constexpr int VocabTile = 128;
constexpr int LogitsReady = 0;
constexpr int LogitsFree = 1;
constexpr int LogitsSlotBytes = M * (VocabTile / 2) * sizeof(float);

#ifdef __DAV_CUBE__
template <int NT>
struct VocabResident {
    using Pipeline = VocabPanelPipeline<NT, D>;
    using Activation = typename Pipeline::AM;
    using Weight = typename Pipeline::BM;
    static constexpr int ActivationPanelBytes = M * Chunk * sizeof(bfloat16_t);
    static constexpr int ActivationBytes = M * D * sizeof(bfloat16_t);
    static constexpr int WeightPanelBytes = Chunk * NT * sizeof(bfloat16_t);
    static constexpr int Slots = Pipeline::Slots;
    static constexpr int Steps = Pipeline::Steps;

    __aicore__ static void prefetch(__gm__ bfloat16_t* hidden, __gm__ bfloat16_t* weight, int step, int slot,
                                    bool first_tile)
    {
        if (first_tile) {
            Activation a;
            TASSIGN(a, step * ActivationPanelBytes);
            using A = GM<bfloat16_t, M, Chunk>;
            A input(hidden + step * Chunk, typename A::Shape(M, Chunk), typename A::Stride(M, D));
            TLOAD(a, input);
        }
        Weight b;
        TASSIGN(b, ActivationBytes + slot * WeightPanelBytes);
        using B = GM<bfloat16_t, Chunk, NT, Layout::DN>;
        B input(weight + step * Chunk, typename B::Shape(Chunk, NT), typename B::Stride(D, NT));
        TLOAD<TLoadL2Hint::NotAllocKeep>(b, input);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    }

    __aicore__ static void run(__gm__ bfloat16_t* hidden, __gm__ bfloat16_t* weight, Acc<NT>& acc, bool first_tile)
    {
        static_assert(ActivationBytes + Slots * WeightPanelBytes <= 512 * 1024);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        for (int slot = 0; slot < Slots; ++slot) prefetch(hidden, weight, slot, slot, first_tile);
        for (int step = 0; step < Steps; ++step) {
            const int slot = step % Slots;
            const int l0 = step % 2;
            const auto l1_event = static_cast<event_t>(slot);
            const auto l0_event = static_cast<event_t>(l0);
            Activation am;
            Weight bm;
            TileLeft<bfloat16_t, M, Chunk> a;
            TileRight<bfloat16_t, Chunk, NT> b;
            TASSIGN(am, step * ActivationPanelBytes);
            TASSIGN(bm, ActivationBytes + slot * WeightPanelBytes);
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
                prefetch(hidden, weight, step + Slots, slot, first_tile);
            }
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
};

template <int NT>
__aicore__ inline void cube(__gm__ int64_t* args, int col, int tile)
{
    Acc<NT> acc;
    TASSIGN(acc, 0);
    auto* hidden = data<bfloat16_t>(args, 0);
    auto* weight = data<bfloat16_t>(args, 1) + col * D;
    VocabResident<NT>::run(hidden, weight, acc, tile == 0);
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

#ifdef __DAV_VEC__
template <int NT>
__aicore__ inline void vector(__gm__ int64_t* args, int col, WorkerWinners<M>& winners, int tile)
{
    constexpr int Half = NT / 2;
    using Lane = Tile<TileType::Vec, float, M, Half>;
    Lane logits;
    const int slot = tile % 2;
    TASSIGN(logits, slot * LogitsSlotBytes);
    wait_intra_block(PIPE_S, LogitsReady + 2 * slot);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    int base = args[6] + col + get_subblockid() * Half;
    winners.update<Half, false>((__ubuf__ float*)logits.data(), nullptr, base, args[8], tile == 0);
    set_intra_block(PIPE_S, LogitsFree + 2 * slot);
}
#endif
}  // namespace

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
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
    int block = get_block_idx(args);
#ifdef __DAV_VEC__
    WorkerWinners<M> winners;
#endif
    int tile = 0;
    for (int task = block; task < tasks; task += get_block_num(args), ++tile) {
        int col = task * VocabTile;
        int width = size - col;
#ifdef __DAV_CUBE__
        if (width == 32) cube<32>(args, col, tile);
        else if (width == 64) cube<64>(args, col, tile);
        else cube<VocabTile>(args, col, tile);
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
    winners.publish(data<float>(args, 3), data<int32_t>(args, 4), block * 2 + get_subblockid(), 2 * get_block_num(args), args[8]);
#endif
}
