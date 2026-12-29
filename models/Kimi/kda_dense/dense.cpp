// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "barrier.hpp"
#include "shared.hpp"
#ifdef __DAV_VEC__
#include "send.hpp"
#endif

namespace {
using namespace kimi_moe;
constexpr int Inner = 33792 / TP;
constexpr int PanelWidth = 128;
constexpr int Pairs = Inner / PanelWidth;
static_assert(Ranks == 2 && Width == 7168 && Inner == 4224);
static_assert(Inner % PanelWidth == 0 && 2 * GateRows >= 256);

// A Cube and its AIV1 walk the same Gate/Up pairs. FIX delivers both
// 128-column panels directly to UB. AIV0 is free for peer writes.
template <bool Tall, bool MX>
__aicore__ inline void gate(Data x, Data xs, Data weight, Data ws, Data hidden, Data scales,
                            bool quantized, int rows) {
#ifdef __DAV_CUBE__
    using Projection = Project<Width, 2 * Inner, Tall, MX, true>;
    Projection::run(x, xs, weight, ws, nullptr, rows);
#else
    constexpr int M = Tall ? 256 : 128;
    int core = get_block_idx(), cores = get_block_num();
    if (get_subblockid() == 0)
        return;
    set_intra_block(PIPE_S, 0);
    set_intra_block(PIPE_S, 1);
    int tasks = ((rows + M - 1) / M) * Pairs;
    for (int job = core; job < tasks; job += cores) {
        int first = job / Pairs * M;
        int col = job % Pairs;
        int m = rows - first < M ? rows - first : M;
        int index = first * Inner + col * PanelWidth;
        if (quantized)
            activate_pair<Inner, true>(hidden + index, scales + index / 32, m);
        else
            activate_pair<Inner, true, false>(hidden + index * 2, nullptr, m);
    }
#endif
}

template <bool MX>
__aicore__ inline void project_gate(Data x, Data xs, Data weight, Data ws, Data hidden, Data scales,
                                    bool quantized, int rows) {
    if (rows >= 192)
        gate<true, MX>(x, xs, weight, ws, hidden, scales, quantized, rows);
    else
        gate<false, MX>(x, xs, weight, ws, hidden, scales, quantized, rows);
}

#ifdef __DAV_CUBE__
__aicore__ inline void project_down(Data hidden, Data scales, Data weight, Data ws, Feature out, int rows) {
    if (ws)
        dense<Inner, Width, true, true>(hidden, scales, weight, ws, out, rows);
    else
        dense<Inner, Width, false, true>(hidden, nullptr, weight, nullptr, out, rows);
}
#endif

#ifdef __DAV_VEC__
// The TP channels own disjoint byte ranges of every peer slice. AIV1
// retains its UB and flags for SiTU while AIV0 waits for completion.
struct Transport {
    __gm__ uint64_t *ctx;
    __gm__ uint64_t *links;
    Data incoming;
    int rank, channels;

    __aicore__ inline void send(Data source, int bytes, uint64_t cuts, bool gather) {
        if (get_subblockid() == 0 && get_block_idx() < channels) {
            kimi_pair::Sender sender;
            if (sender.start(links, ctx, source, rank, TP, bytes, int(cuts), int(cuts >> 32), 0, gather, false))
                sender.finish();
        }
    }
};

// The compact receive buffer starts with the peer's physical slot,
// followed by logical slots 2..7. Restore TP order and separate MX
// data and scale planes. The local slot comes straight from input.
template <bool MX>
__aicore__ inline void gather(Transport &tp, Feature x, Feature out, Data target, int rows, uint64_t cuts) {
    constexpr int Block = 16384, Depth = 4;
    constexpr int Stride = MX ? Width + Width / 32 : Width * 2;
    int lane = 2 * get_block_idx() + get_subblockid(), workers = 2 * get_block_num();
    Data input = MX ? (Data)out : (Data)x;
    if constexpr (MX) {
        pack_input(x, input, rows, lane, workers);
        converge();
    }
    tp.send(input, rows * Stride, cuts, true);
    converge();
    int size = rows * Width * (MX ? 1 : 2);
    int chunks = (size + Block - 1) / Block;
    int tails = MX ? (rows * (Width / 32) + Block - 1) / Block : 0;
    int count = TP * (chunks + tails);
    for (int job = lane; job < count; job += workers) {
        int bank = (job / workers) & (Depth - 1);
        auto ev = static_cast<event_t>(bank);
        auto tile = reinterpret_cast<Buffer>(bank * Block);
        int slot = job % TP;
        int peer = slot < 2 ? 0 : slot - 1;
        auto src = slot == tp.rank ? input : tp.incoming + peer * rows * Stride;
        bool scale = job >= TP * chunks;
        int span = scale ? rows * (Width / 32) : size;
        int start = (job / TP - (scale ? chunks : 0)) * Block;
        int n = span - start > Block ? Block : span - start;
        if (job >= workers * Depth)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows(tile, src + (scale ? size : 0) + start, 1, n, 0);
        sync<PIPE_MTE2, PIPE_MTE3>(bank);
        write_rows(target + (scale ? TP * size : 0) + slot * span + start, tile, 1, n, 0);
        if (job + workers * Depth < count)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void reduce(Transport &tp, Feature partial, Feature out, int rows) {
    constexpr int Part = Width / 4, Depth = 4;
    static_assert(Depth * (TP + 1) * Part * 2 <= 192 * 1024);
    int lane = 2 * get_block_idx() + get_subblockid(), workers = 2 * get_block_num();
    int count = rows * (Width / Part);
    auto own = partial + tp.rank * rows * Width;
    for (int job = lane; job < count; job += workers) {
        int bank = (job / workers) & (Depth - 1);
        auto ev = static_cast<event_t>(bank);
        auto tile = reinterpret_cast<__ubuf__ BF *>(bank * (TP + 1) * Part * 2);
        if (job >= workers * Depth)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows((Buffer)tile, (Data)(own + job * Part), 1, Part * 2, 0);
        read_rows((Buffer)(tile + Part), tp.incoming + job * Part * 2, TP - 1, Part * 2, rows * Width * 2);
        sync<PIPE_MTE2, PIPE_V>(bank);
        sum_shared<Part>(tile, tile + TP * Part);
        sync<PIPE_V, PIPE_MTE3>(bank);
        write_rows((Data)(out + job * Part), (Buffer)(tile + TP * Part), 1, Part * 2, 0);
        if (job + workers * Depth < count)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_first_dense(
    __gm__ uint64_t *ctx, __gm__ uint64_t *links, __gm__ uint8_t *incoming, __gm__ bfloat16_t *x,
    __gm__ uint8_t *wg, __gm__ uint8_t *gs, __gm__ uint8_t *wd, __gm__ uint8_t *ds, __gm__ uint8_t *hidden,
    __gm__ bfloat16_t *scratch, __gm__ bfloat16_t *y, int rank, int length, int limit, int channels,
    uint64_t gather_cuts, uint64_t return_cuts, uint64_t last_gather, uint64_t last_return) {
    using namespace kimi_moe;
#ifdef __DAV_VEC__
    Transport tp{ctx, links, incoming, rank, channels};
    if (gs)
        gather<true>(tp, x, y, (Data)scratch, limit, gather_cuts);
    else
        gather<false>(tp, x, y, (Data)scratch, limit, gather_cuts);
#endif
    barrier();
    int stride = TP * limit * Width;
    int side = 0;
    for (int start = 0; start < length; start += limit, side ^= 1) {
        int rows = length - start < limit ? length - start : limit;
        int all = TP * rows;
        auto current = scratch + side * stride;
        auto input = (Data)current;
        auto xs = input + all * Width;
        auto scales = hidden + all * Inner;
#ifdef __DAV_VEC__
        // The previous Down result is disjoint from the current Gate input.
        auto previous = scratch + (side ^ 1) * stride;
        if (start)
            tp.send((Data)previous, limit * Width * 2, return_cuts, false);
#endif
        if (gs)
            project_gate<true>(input, xs, wg, gs, hidden, scales, ds != nullptr, all);
        else
            project_gate<false>(input, xs, wg, gs, hidden, scales, ds != nullptr, all);
        barrier();
#ifdef __DAV_CUBE__
        project_down(hidden, scales, wd, ds, current, all);
#else
        // Retire the prior reduction before reusing the registered window
        // for the next gather. Both transfers overlap the current GEMMs.
        if (start) {
            reduce(tp, previous, y + (start - limit) * Width, limit);
            converge();
        }
        int next = start + rows;
        if (next < length) {
            int size = length - next < limit ? length - next : limit;
            auto cuts = size == limit ? gather_cuts : last_gather;
            if (gs)
                gather<true>(tp, x + next * Width, y + next * Width, (Data)previous, size, cuts);
            else
                gather<false>(tp, x + next * Width, y + next * Width, (Data)previous, size, cuts);
        }
#endif
        barrier();
#ifdef __DAV_VEC__
        if (start + rows == length) {
            tp.send((Data)current, rows * Width * 2, last_return, false);
            converge();
            reduce(tp, current, y + start * Width, rows);
        }
#endif
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_first_dense(void *stream, uint64_t *ctx, uint64_t *links, uint8_t *incoming, bfloat16_t *x,
                                uint8_t *wg, uint8_t *gs, uint8_t *wd, uint8_t *ds, uint8_t *hidden,
                                bfloat16_t *scratch, bfloat16_t *y, int rank, int rows, int limit, int cores,
                                int channels, uint64_t gather_cuts, uint64_t return_cuts, uint64_t last_gather,
                                uint64_t last_return) {
    kimi_first_dense<<<cores, nullptr, stream>>>(ctx, links, incoming, x, wg, gs, wd, ds, hidden, scratch, y,
        rank, rows, limit, channels, gather_cuts, return_cuts, last_gather, last_return);
}
