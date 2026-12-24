// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "window.hpp"

namespace k31 {
#ifdef __DAV_VEC__
using namespace kimi_pair;
constexpr int Experts = 28;
constexpr int Top = 16;
constexpr int Hidden = 3584;
constexpr int Scale = Hidden / 32;
constexpr int Packet = (Hidden + Scale + 31) & ~31;
constexpr int Slots = 400 * Top;
constexpr int IndexBytes = Slots * sizeof(int);
constexpr int Meta = 2 * IndexBytes;
constexpr int Histogram = 64;
constexpr int Counts = Meta + 64 * Histogram * 4;
constexpr int Prefix = Counts + 256;
constexpr int Positions = Prefix + 256;
constexpr int Transfer = Positions + 512;
static_assert(Transfer + 2 * Packet < 192 * 1024);

__aicore__ inline void converge() {
    pipe_barrier(PIPE_ALL);
    ffts_cross_core_sync(PIPE_MTE3, (12u << 8) | 1u);
    wait_flag_dev(PIPE_S, 12);
}

__aicore__ inline void dispatch(__gm__ uint64_t *ctx, Bytes x, Bytes scale, __gm__ int *ids, int rank, int slots) {
    Window window;
    int id = (get_block_idx() * 2 + get_subblockid());
    int workers = (get_block_num() * 2);
    if (!window.acquire(ctx, rank, id))
        return;
    // Send one descriptor per top-k position. Remote payloads preserve
    // their slot numbers, even if two experts have the same owner.
    if (id == 0) {
        auto meta = reinterpret_cast<Buffer>(Transfer);
        read_rows(meta, (Bytes)ids, 1, slots * 4, slots * 4);
        order<PIPE_MTE2, PIPE_MTE3>();
        write_rows(window.peer, meta, 1, slots * 4, slots * 4);
    }
    int sent = 0;
    for (int i = id; i < slots; i += workers) {
        int expert = ld_dev((Words)(ids + i), 0);
        if (expert / Experts == rank)
            continue;
        int token = i / Top;
        auto ev = static_cast<event_t>(sent & 1);
        auto packet = reinterpret_cast<Buffer>((sent & 1) * Packet);
        if (sent >= 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows(packet, x + token * Hidden, 1, Hidden, Hidden);
        read_rows(packet + Hidden, scale + token * Scale, 1, Scale, Scale);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        write_rows(window.peer + IndexBytes + i * Packet, packet, 1, Hidden + Scale, Hidden + Scale);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        ++sent;
    }
    if (sent)
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (sent > 1)
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    window.publish();
}

// Sum private histograms vertically. An input stripe needs the prefix of
// the stripes before it as well as the total number of rows per expert.
__aicore__ inline void prefix(__ubuf__ int *hist, __ubuf__ int *total, __ubuf__ int *carry,
                              uint16_t first, uint16_t count) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 sum, x;
        vbr(sum, (int32_t)0);
        for (uint16_t i = 0; i < first; ++i) {
            vlds(x, hist, i * Histogram, NORM);
            vadd(sum, sum, x, all, MODE_ZEROING);
        }
        vsts(sum, carry, 0, NORM_B32, all);
        for (uint16_t i = first; i < count; ++i) {
            vlds(x, hist, i * Histogram, NORM);
            vadd(sum, sum, x, all, MODE_ZEROING);
        }
        vsts(sum, total, 0, NORM_B32, all);
    }
}

__aicore__ inline void reorder(__gm__ uint64_t *ctx, Bytes x, Bytes scale, __gm__ int *ids, Bytes expanded,
                               Bytes factors, __gm__ int *origin, __gm__ int *scratch, __gm__ int64_t *counts,
                               int rank, int slots) {
    auto local = reinterpret_cast<Bytes>(ctx[2 + rank]) + Header;
    int id = (get_block_idx() * 2 + get_subblockid());
    int workers = (get_block_num() * 2);
    int begin = id * (slots / 4) / workers * 8;
    int end = (id + 1) * (slots / 4) / workers * 8;
    auto mapped = reinterpret_cast<__ubuf__ int *>(0);
    auto histogram = reinterpret_cast<__ubuf__ int *>(Meta);
    auto totals = reinterpret_cast<__ubuf__ int *>(Counts);
    auto prev = reinterpret_cast<__ubuf__ int *>(Prefix);
    auto positions = reinterpret_cast<__ubuf__ int *>(Positions);
    int split = end < slots ? end : slots;
    int remote = begin > slots ? begin : slots;
    if (begin < split)
        read_rows((Buffer)mapped, (Bytes)(ids + begin), 1, (split - begin) * 4, 0);
    if (end > remote) {
        int offset = remote - begin;
        read_rows((Buffer)(mapped + offset), local + (remote - slots) * 4, 1, (end - remote) * 4, 0);
    }
    for (int i = 0; i < Histogram; ++i)
        histogram[i] = 0;
    order<PIPE_MTE2, PIPE_S>();
    for (int i = begin; i < end; ++i) {
        int expert = mapped[i - begin];
        int owner = expert / Experts;
        bool use = i < slots ? owner == rank : owner != 1 - rank;
        int active = use && expert >= 0 && expert < Experts * 32 ? expert % Experts : -1;
        mapped[i - begin] = active;
        if (active >= 0)
            ++histogram[active];
        if (expert < 0 || expert >= Experts * 32)
            ++histogram[Experts];
    }
    order<PIPE_S, PIPE_MTE3>();
    write_rows((Bytes)(scratch + id * Histogram), (Buffer)histogram, 1, Histogram * 4, 0);
    converge();
    order<PIPE_S, PIPE_MTE2>();
    read_rows((Buffer)histogram, (Bytes)scratch, 1, workers * Histogram * 4, 0);
    order<PIPE_MTE2, PIPE_V>();
    prefix(histogram, totals, prev, id, workers);
    order<PIPE_V, PIPE_S>();
    int cursor = 0;
    for (int expert = 0; expert < Experts; ++expert) {
        positions[expert] = cursor + prev[expert];
        cursor += totals[expert];
        if (id == 0)
            st_dev((uint64_t)totals[expert], (__gm__ uint64_t *)(counts + expert), 0);
    }
    if (id == 0) {
        st_dev((uint32_t)cursor, (Words)(origin + slots * 2), 0);
        if (totals[Experts])
            st_dev(3u, (Words)(local - Header + 3 * Line), 0);
    }
    // The sorted row owns a unique return slot. No fetch-add, no static
    // capacity assigned to individual experts and no dropped routes.
    int copied = 0;
    for (int i = begin; i < end; ++i) {
        int expert = mapped[i - begin];
        if (expert < 0)
            continue;
        int row = positions[expert]++;
        st_dev((uint32_t)i, (Words)(origin + row), 0);
        auto ev = static_cast<event_t>(copied & 1);
        auto packet = reinterpret_cast<Buffer>(Transfer + (copied & 1) * Packet);
        if (copied >= 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if (i < slots) {
            read_rows(packet, x + i / Top * Hidden, 1, Hidden, 0);
            read_rows(packet + Hidden, scale + i / Top * Scale, 1, Scale, 0);
        } else {
            read_rows(packet, local + IndexBytes + (i - slots) * Packet, 1, Hidden + Scale, 0);
        }
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        write_rows(expanded + row * Hidden, packet, 1, Hidden, 0);
        write_rows(factors + row * Scale, packet + Hidden, 1, Scale, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        ++copied;
    }
    if (copied)
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (copied > 1)
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    dsb(DSB_DDR);
}
__aicore__ inline void send_back(__gm__ uint64_t *ctx, Bytes x, __gm__ int *origin, int rank, int slots) {
    Window window;
    int id = (get_block_idx() * 2 + get_subblockid());
    if (!window.acquire(ctx, rank, id))
        return;
    int active = ld_dev((Words)(origin + slots * 2), 0);
    constexpr int Width = Hidden * 2;
    int step = (get_block_num() * 2);
    for (int row = id; row < active && row < 2 * slots; row += step) {
        int slot = ld_dev((Words)(origin + row), 0);
        auto dest = slot < slots ? window.self : window.peer;
        if (slot >= slots)
            slot -= slots;
        auto ev = static_cast<event_t>((row / step) & 1);
        auto tile = reinterpret_cast<Buffer>(((row / step) & 1) * Width);
        if (row >= 2 * step)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows(tile, x + row * Width, 1, Width, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        if (slot >= 0 && slot < slots)
            write_rows(dest + slot * Width, tile, 1, Width, 0);
        if (row + 2 * step < active)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    window.publish();
}

constexpr int Slice = 512;

__aicore__ inline void weighted(__ubuf__ BF *parts, __ubuf__ float *weights, __ubuf__ BF *output) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 sums[Slice / 64];
#pragma unroll
        for (uint16_t j = 0; j < static_cast<uint16_t>(Slice / 64); ++j)
            vbr(sums[j], 0.f);
        for (uint16_t r = 0; r < static_cast<uint16_t>(Top); ++r) {
            vector_f32 weight;
            vlds(weight, weights, r, BRC_B32);
#pragma unroll
            for (uint16_t j = 0; j < static_cast<uint16_t>(Slice / 64); ++j) {
                vector_bf16 y;
                vector_f32 val;
                vlds(y, parts, r * Slice + j * 64, UNPK_B16);
                vcvt(val, y, all, PART_EVEN);
                vmula(sums[j], val, weight, all);
            }
        }
#pragma unroll
        for (uint16_t j = 0; j < static_cast<uint16_t>(Slice / 64); ++j) {
            vector_bf16 packed;
            vcvt(packed, sums[j], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(packed, output, j * 64, PK_B32, all);
        }
    }
}

__aicore__ inline void fold(__gm__ uint64_t *ctx, __gm__ float *prob, __gm__ BF *out, int rank, int tokens) {
    auto parts = reinterpret_cast<Bytes>(ctx[2 + rank]) + Header;
    constexpr int Groups = Hidden / Slice;
    int step = (get_block_num() * 2);
    int tasks = tokens * Groups;
    for (int job = (get_block_idx() * 2 + get_subblockid()); job < tasks; job += step) {
        int token = job / Groups;
        int column = (job % Groups) * Slice;
        int pos = token * Hidden + column;
        int side = (job / step) & 1;
        auto ev = static_cast<event_t>(side);
        auto tile = reinterpret_cast<__ubuf__ BF *>(side * 32768);
        auto result = tile + Top * Slice;
        auto weights = reinterpret_cast<__ubuf__ float *>(result + Slice);
        if (job >= 2 * step)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows((Buffer)tile, parts + (token * Top * Hidden + column) * 2, Top, Slice * 2, Hidden * 2);
        read_rows((Buffer)weights, (Bytes)(prob + token * Top), 1, Top * 4, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        weighted(tile, weights, result);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        write_rows((Bytes)(out + pos), (Buffer)result, 1, Slice * 2, 0);
        if (job + 2 * step < tasks)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}
#endif
}  // namespace k31
