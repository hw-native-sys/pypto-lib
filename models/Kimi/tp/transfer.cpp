// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "send.hpp"

namespace {
using namespace kimi_pair;
constexpr int MaxTile = 8192;

// AR and two-rank RS need one FP32 addition. Keep the rank order for larger groups.
template <bool Pair>
__aicore__ inline void sum_rows(__ubuf__ BF *tiles, __ubuf__ BF *output, uint16_t width, uint16_t peers) {
    uint16_t runs = width / 64;
    __VEC_SCOPE__ {
        auto mask = pset_b32(PAT_ALL);
        for (uint16_t j = 0; j < runs; ++j) {
            vector_bf16 raw, packed;
            vector_f32 acc, partial;
            vlds(raw, tiles, j * 64, UNPK_B16);
            vcvt(acc, raw, mask, PART_EVEN);
            for (uint16_t k = 1; k < static_cast<uint16_t>(Pair ? 2 : peers); ++k) {
                vlds(raw, tiles, k * width + j * 64, UNPK_B16);
                vcvt(partial, raw, mask, PART_EVEN);
                vadd(acc, acc, partial, mask, MODE_ZEROING);
            }
            vcvt(packed, acc, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(packed, output, j * 64, PK_B32, mask);
        }
    }
}

enum Mode { Gather, Scatter, Transpose, Exchange, AllReduce };

// A mapped sender and receiver must keep the same block-to-tile mapping.
// Only the separate receive kernel may retile the completed transfer.
template <Mode Op, bool Pipeline = false>
__aicore__ inline void receive(Bytes x, Bytes y, Bytes received, int rank, int group, int bytes, int tile) {
    constexpr int Slots = Pipeline ? 4 : 1;
    constexpr int SlotBytes = 248 * 1024 / Slots;
    if constexpr (Pipeline) {
        static_assert(Op == Scatter || Op == AllReduce);
        // One input per rank and one output. Round down to a full BF16 vector.
        constexpr int TP16 = SlotBytes / (17 * Line) * Line;
        constexpr int TP8 = SlotBytes / (9 * Line) * Line;
        static_assert(3 * MaxTile <= SlotBytes);
        int limit = group == 16 ? TP16 : (group == 8 ? TP8 : MaxTile);
        if (tile > limit)
            tile = limit;
    }
    const int id = get_block_idx();
    const int step = get_block_num() * tile;
    int iteration = 0;
    for (int base = id * tile; base < bytes; base += step, ++iteration) {
        int slot = iteration % Slots;
        auto ev = static_cast<event_t>(slot);
        auto tmp = reinterpret_cast<Buffer>(slot * SlotBytes);
        const int n = bytes - base < tile ? bytes - base : tile;
        // The last writer releases a slot only if this worker will reuse it.
        if constexpr (Pipeline) {
            if (iteration >= Slots)
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        } else if (base >= step)
            order<PIPE_MTE3, PIPE_MTE2>();
        if constexpr (Op == Scatter || Op == AllReduce) {
            read_rows(tmp, x + (Op == AllReduce ? 0 : rank * bytes) + base, 1, n, n);
            read_rows(tmp + n, received + base, group - 1, n, bytes);
            order<PIPE_MTE2, PIPE_V>();
            auto input = reinterpret_cast<__ubuf__ BF *>(tmp);
            auto reduced = tmp + (Pipeline ? group * tile : 16 * MaxTile);
            auto output = reinterpret_cast<__ubuf__ BF *>(reduced);
            if (group == 2)
                sum_rows<true>(input, output, n / 2, 2);
            else
                sum_rows<false>(input, output, n / 2, group);
            order<PIPE_V, PIPE_MTE3>();
            write_rows(y + base, reduced, 1, n, n);
            if constexpr (Pipeline) {
                if (base + Slots * step < bytes)
                    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
        } else {
            read_rows(tmp, received + base, group - 1, n, bytes);
            if constexpr (Op == Transpose || Op == Gather)
                read_rows(tmp + (group - 1) * n, x + (Op == Gather ? 0 : rank * bytes) + base, 1, n, n);
            order<PIPE_MTE2, PIPE_MTE3>();
            if constexpr (Op == Exchange) {
                write_rows(y + base, tmp, 1, n, n);
            } else {
                write_rows(y + (1 - rank) * bytes + base, tmp, 1, n, n);
                if (group > 2)
                    write_rows(y + 2 * bytes + base, tmp + n, group - 2, n, bytes);
                write_rows(y + rank * bytes + base, tmp + (group - 1) * n, 1, n, n);
            }
        }
    }
}
template <Mode Op>
__aicore__ inline void transfer(Bytes x, Bytes y, __gm__ uint64_t *ctx, int rank, int group, int bytes,
                                int tile) {
    const int id = get_block_idx();
    const int step = get_block_num() * tile;
    Window window;
    if (!window.acquire(ctx, rank, id))
        return;
    auto tmp = reinterpret_cast<Buffer>(0);
    // Logical slots 0 and 1 have physical owners. Slots 2..group-1
    // stand for additional remote streams carried by the same peer.
    for (int base = id * tile; base < bytes; base += step) {
        const int n = bytes - base < tile ? bytes - base : tile;
        if (base >= step)
            order<PIPE_MTE3, PIPE_MTE2>();
        if constexpr (Op == Gather || Op == Exchange || Op == AllReduce) {
            read_rows(tmp, x + base, 1, n, n);
            order<PIPE_MTE2, PIPE_MTE3>();
            for (int j = 0; j < group - 1; ++j)
                write_rows(window.peer + j * bytes + base, tmp, 1, n, n);
        } else {
            read_rows(tmp, x + (1 - rank) * bytes + base, 1, n, n);
            if (group > 2)
                read_rows(tmp + n, x + 2 * bytes + base, group - 2, n, bytes);
            order<PIPE_MTE2, PIPE_MTE3>();
            write_rows(window.peer + base, tmp, group - 1, n, bytes);
        }
    }
    if (!window.publish())
        return;
    receive<Op>(x, y, window.self, rank, group, bytes, tile);
}
} // namespace

extern "C" __global__ __vector__ void kimi_tp(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint64_t *ctx,
                                              int rank, int op, int group, int bytes, int tile) {
    if (op == Gather)
        transfer<Gather>(x, y, ctx, rank, group, bytes, tile);
    else if (op == Scatter)
        transfer<Scatter>(x, y, ctx, rank, group, bytes, tile);
    else if (op == Transpose)
        transfer<Transpose>(x, y, ctx, rank, group, bytes, tile);
    else if (op == AllReduce)
        transfer<AllReduce>(x, y, ctx, rank, group, bytes, tile);
    else
        transfer<Exchange>(x, y, ctx, rank, group, bytes, tile);
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_tp(void *stream, uint8_t *x, uint8_t *y, uint64_t *ctx, int rank, int op, int group,
                       int bytes, int tile, int workers) {
    kimi_tp<<<workers, nullptr, stream>>>(x, y, ctx, rank, op, group, bytes, tile);
}

extern "C" __global__ __vector__ void kimi_receive(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                   __gm__ uint8_t *incoming, int rank, int op, int group,
                                                   int bytes, int tile) {
    if (op == Scatter)
        receive<Scatter, true>(x, y, incoming, rank, group, bytes, tile);
    else if (op == AllReduce)
        receive<AllReduce, true>(x, y, incoming, rank, group, bytes, tile);
    else if (op == Gather)
        receive<Gather>(x, y, incoming, rank, group, bytes, tile);
    else
        receive<Transpose>(x, y, incoming, rank, group, bytes, tile);
    pipe_barrier(PIPE_ALL);
}

// One Vector worker per UB_CTP channel. Each worker owns a disjoint
// subrange of every peer block, including the last unaligned tail.
extern "C" __global__ __vector__ void kimi_send(__gm__ uint64_t *links, __gm__ uint64_t *ctx, __gm__ uint8_t *x,
                                                int rank, int op, int group, int bytes, int split0,
                                                int split1) {
    using namespace kimi_pair;
    Sender sender;
    if (sender.start(links, ctx, x, rank, group, bytes, split0, split1, 0, op == Gather || op == AllReduce,
                     false))
        sender.finish();
    pipe_barrier(PIPE_ALL);
}

extern "C" void send_blocks(void *stream, uint64_t *links, uint64_t *ctx, uint8_t *x, int rank, int op,
                            int group, int bytes, int split0, int split1, int channels) {
    kimi_send<<<channels, nullptr, stream>>>(links, ctx, x, rank, op, group, bytes, split0, split1);
}

extern "C" void receive_blocks(void *stream, uint8_t *x, uint8_t *y, uint8_t *incoming, int rank, int op,
                               int group, int bytes, int tile, int workers) {
    kimi_receive<<<workers, nullptr, stream>>>(x, y, incoming, rank, op, group, bytes, tile);
}
