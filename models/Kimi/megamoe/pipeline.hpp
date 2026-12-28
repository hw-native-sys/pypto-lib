// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "shared.hpp"

namespace kimi_moe {
// GMM1 and GMM2 have independent Cubes, each paired with an AIV0 weight producer.
// GMM1 hands its Gate/Up pair to AIV1 through UB. GMM2 AIV1s own both exchanges.
constexpr int PipelineRows = Flash ? 224 : Ranks == 2 ? 64 : Ranks == 4 ? 128 : 144;
constexpr int DownWorkers = 11;
constexpr int TileCols = 128;
constexpr int RowsPerTile = Panel<TileCols>::TileM;
constexpr int GatePanels = FFN / TileCols;
constexpr int DownPanels = Latent / TileCols;

// Allow extra tiles for the longer TP read and EP return phases.
constexpr int RingSlots = Flash || Ranks == 4 ? 16 : 8;
constexpr int RingRows = RowsPerTile * RingSlots;
constexpr int RingElements = RingRows * (Latent + FFN / 2 + FFN / 64);
// Each expert can contribute at most one partially occupied M tile.
constexpr int MaxTiles = (Ranks * Slots + RowsPerTile - 1) / RowsPerTile + Experts - 1;
constexpr int OutputReady = GatePanels + DownPanels;
// The pipeline uses at least two Cube pairs. Reuse the now retired route histograms.
constexpr int ProgressLines = Flash ? 16 : 8;
constexpr int WordsPerLine = kimi_pair::Line / sizeof(uint32_t);
constexpr int ProgressWords = ProgressLines * WordsPerLine;
static_assert(MaxTiles <= (WordsPerLine - 2) * ProgressLines);
static_assert(ProgressWords <= 4 * Histogram);
static_assert(RingElements >= LocalRows * (Latent + Width));
// The one-tile FIX lag cannot hold up the next input or output slot.
static_assert(RingSlots >= 2 && DownPanels >= (Flash ? 13 : DownWorkers));

// Each M tile has a fresh counter. The activation panels retire before
// the down panels, then each sender releases its share of the output.
using Progress = __gm__ uint32_t *;

#ifdef __DAV_VEC__
__aicore__ inline void reset_progress(__gm__ int *hist, int lane, int workers) {
    for (int i = lane; i < ProgressWords; i += workers)
        st_dev(0u, (Progress)(hist + i), 0);
    dsb(DSB_DDR);
}
#endif

// Put adjacent tile counters on separate lines. The last two words hold the TP acknowledgments.
__aicore__ inline int progress_index(int tile) {
    return (tile % ProgressLines) * WordsPerLine + tile / ProgressLines;
}

__aicore__ inline void wait_ready(Progress ptr, int expected) {
    uint64_t start = get_sys_cnt();
    while (ld_dev(ptr, 0) < (uint32_t)expected) {
        if (get_sys_cnt() - start > 500000000ULL)
            trap();
    }
    dsb(DSB_DDR);
}

#ifdef __DAV_VEC__
// Two subblocks of rows, each with one 128-column Gate and Up panel.
template <bool Split> __aicore__ inline void activate_pair(Data dst, Data scale, int rows) {
    constexpr int Region = GateRows * TileCols;
    constexpr int Bytes = Region * 4;
    static_assert(2 * (Bytes + Region + Region / 32) <= 192 * 1024);
    for (int off = 0; off < rows; off += GateRows) {
        int bank = off / GateRows;
        int size = rows - off < GateRows ? rows - off : GateRows;
        auto gate = reinterpret_cast<__ubuf__ BF *>(bank * Bytes);
        auto output = reinterpret_cast<Buffer>(2 * Bytes + bank * (Region + Region / 32));
        auto factors = reinterpret_cast<__ubuf__ uint16_t *>(output + Region);
        wait_intra_block(PIPE_V, bank);
        kimi_activation::activate<Split, Region, 0>(gate, size);
        pack<TileCols, true>(gate, output, factors, size);
        sync<PIPE_V, PIPE_MTE3>(bank);
        write_rows(dst + off * FFN, output, size, TileCols, FFN);
        write_rows(scale + off * (FFN / 32), (Buffer)factors, size, TileCols / 32, FFN / 32);
        set_intra_block(PIPE_MTE3, bank);
    }
}

__aicore__ inline void send_tiles(__gm__ uint64_t *ctx, Feature y, __gm__ int *origin, __gm__ int64_t *counts,
                                  Progress ready, int rank, int slots, int lane, int workers) {
    constexpr bool Stream = Flash || Ranks != 8;
    int row = 0, tile = 0, issued = 0;
    for (int expert = 0; expert < Experts; ++expert) {
        int rows = ld_dev((__gm__ uint64_t *)(counts + expert), 0);
        for (int first = 0; first < rows; first += RowsPerTile, ++tile) {
            int m = rows - first < RowsPerTile ? rows - first : RowsPerTile;
            auto data = reinterpret_cast<Data>(y + (tile % RingSlots) * RowsPerTile * Latent);
            wait_ready(ready + progress_index(tile), OutputReady);
            order<PIPE_S, PIPE_MTE2>();
            issued = return_range<Ranks == 8, Stream>(ctx, data, origin + row, rank, slots, m, lane, workers, issued);
            atomicAdd(ready + progress_index(tile), 1u);
            row += m;
        }
    }
    if constexpr (Stream) {
        for (int i = 0; i < ReturnDepth && i < issued; ++i)
            wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(i));
        pipe_barrier(PIPE_ALL);
    }
}
#endif

template <bool First>
__aicore__ inline void expert_tiles(Data x, Data xs, Data w, Data ws, Data q, Data qs, Feature y,
                                    __gm__ int64_t *counts, Progress ready, int core, int cores, int split) {
    constexpr int K = First ? Latent : FFN;
    constexpr int Panels = First ? GatePanels : DownPanels;
    int sequence = 0, row = 0, job = core, tile = 0;
#ifdef __DAV_VEC__
    bool weight = get_subblockid() == 0;
    if (weight) {
        init_table(reinterpret_cast<Local>(Lut));
        pipe_barrier(PIPE_ALL);
    } else if constexpr (First) {
        set_intra_block(PIPE_S, 0);
        set_intra_block(PIPE_S, 1);
    }
#else
    int previous = -1;
    set_loop3_para(1);
#endif
    for (int expert = 0; expert < Experts; ++expert) {
        int rows = ld_dev((__gm__ uint64_t *)(counts + expert), 0);
        for (int first = 0; first < rows; first += RowsPerTile, ++tile) {
            int m = rows - first > RowsPerTile ? RowsPerTile : rows - first;
            int ring = tile % RingSlots * RowsPerTile;
#ifdef __DAV_VEC__
            if constexpr (First) {
                if (!weight && job < Panels && tile >= RingSlots) {
                    // The old down projection must have retired all reads of this activation.
                    wait_ready(ready + progress_index(tile - RingSlots), OutputReady);
                    order<PIPE_S, PIPE_MTE3>();
                }
            }
#else
            if constexpr (!First) {
                if (job < Panels) {
                    wait_ready(ready + progress_index(tile), GatePanels);
                    sync<PIPE_S, PIPE_MTE2>(6);
                    // Every sender must have read the old BF16 result before FIX can replace it.
                    if (tile >= RingSlots)
                        wait_ready(ready + progress_index(tile - RingSlots), OutputReady + cores);
                }
            }
#endif
            for (; job < Panels; job += cores) {
                int col = job;
                int panel = expert * (First ? 2 * Panels : Panels) + col;
                uint8_t hint = first + RowsPerTile < rows ? 1 : (first ? 0 : 4);
#ifdef __DAV_VEC__
                if (weight) {
                    stream_panel<K, true, TileCols>(w, 0, panel, sequence, hint);
                    if constexpr (First)
                        stream_panel<K, true, TileCols>(w, 0, panel + Panels, sequence + 1, hint);
                } else if constexpr (First) {
                    auto data = q + ring * FFN + col * TileCols;
                    auto factors = qs + ring * (FFN / 32) + col * (TileCols / 32);
                    if (split)
                        activate_pair<true>(data, factors, m);
                    else
                        activate_pair<false>(data, factors, m);
                    order<PIPE_MTE3, PIPE_S>();
                    atomicAdd(ready + progress_index(tile), 1u);
                }
#else
                int base = First ? row : ring;
                auto input = x + base * K;
                auto scales = xs + base * (K / 32);
                if constexpr (First) {
                    compute<K, 2 * FFN, true, TileCols, true>(input, scales, ws, y, m, 0, panel, sequence, hint);
                    compute<K, 2 * FFN, true, TileCols, true>(input, scales, ws, y, m, 1, panel + Panels,
                                                              sequence + 1, hint);
                } else {
                    compute<K, Latent, true>(input, scales, ws, y + base * Latent, m, col, panel, sequence, hint);
                    // Publish the previous FIX with the current tile in flight.
                    if (previous >= 0) {
                        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID6);
                        atomicAdd(ready + progress_index(previous), 1u);
                    }
                    set_flag(PIPE_FIX, PIPE_S, EVENT_ID6);
                    previous = tile;
                }
#endif
                sequence += First ? 2 : 1;
            }
            job -= Panels;
            row += m;
        }
    }
#ifdef __DAV_CUBE__
    if constexpr (First) {
        wait_intra_block(PIPE_FIX, 16);
        wait_intra_block(PIPE_FIX, 17);
    } else if (previous >= 0) {
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID6);
        atomicAdd(ready + progress_index(previous), 1u);
    }
#else
    if (!weight)
        return;
#endif
    drain(sequence);
}

template <bool Shared = true>
__aicore__ inline void pipeline_experts(__gm__ uint64_t *ctx, Data x, Data xs, Data gate, Data gs, Data down,
                                        Data ds, Feature scratch, Feature out, __gm__ int *origin,
                                        __gm__ int64_t *counts, Progress ready, int rank, int tokens, int head,
                                        int split, int core, int cores, int next) {
    // More Flash rows need additional Down pairs to drain the EP returns.
    int down_workers = Flash ? (tokens < 304 ? 11 : tokens < 416 ? 12 : 13) : DownWorkers;
    int senders = partition(cores, down_workers);
    int producers = cores - senders;
    auto q = reinterpret_cast<Data>(scratch + RingRows * Latent);
    auto qs = q + RingRows * FFN;
    if (core < producers) {
        expert_tiles<true>(x, xs, gate, gs, q, qs, scratch, counts, ready, core, producers, split);
#ifdef __DAV_VEC__
        // The next input is packed already. Reuse the retired EP dispatch area until the next gather.
        if (Shared && Ranks == 8 && next == LocalRows) {
            auto packet = reinterpret_cast<Data>(out + tokens * Width);
            int lane = 2 * core + get_subblockid();
            exchange<false, true>(ctx, packet, rank, next, lane, 2 * producers, 0, head, head);
        }
#endif
    } else {
        int id = core - producers;
#ifdef __DAV_VEC__
        if (get_subblockid() == 1) {
            if constexpr (Shared) {
                pull_reduce(ctx, out, rank, tokens, id, senders, head);
                // Release the TP window locally, then acknowledge all remote readers.
                auto done = ready + ProgressWords - 2;
                dsb(DSB_DDR);
                atomicAdd(done, 1u);
                wait_ready(done, senders);
                peers(ctx, rank, Stage::Acquire, id, senders);
                atomicAdd(done + 1, 1u);
                wait_ready(done + 1, senders);
            }
            send_tiles(ctx, scratch, origin, counts, ready, rank, tokens * Top, id, senders);
            return;
        }
#endif
        expert_tiles<false>(q, qs, down, ds, q, qs, scratch, counts, ready, id, senders, split);
    }
}
} // namespace kimi_moe
