// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "dense.hpp"
#include "quant.hpp"
#include "routing.hpp"

namespace kimi_moe {
constexpr int Latent = Hidden;
constexpr int Ranks = World;
constexpr int TP = 8;
constexpr int ReturnThreshold = Flash ? 152 : Ranks == 2 ? 32 : Ranks == 4 ? 64 : 112;
using Feature = __gm__ BF *;

// The return slab is live first as the TP gather, then the TP scatter,
// then the EP return area. Each handoff has private arrival and done words.
__aicore__ inline Data shared_window(__gm__ uint64_t *ctx, int peer, int t) {
    return reinterpret_cast<Data>(ctx[2 + peer]) + kimi_pair::Header + return_offset(t);
}

// AIV1 consumes the same wave readiness flags that Cube issues.
constexpr bool ShortTail = !Flash && Ranks == 8;
__aicore__ inline int wave_end(int first) {
    return first + (ShortTail && first >= 24 ? 2 : ExpertsPerWave);
}

__aicore__ inline int wave_flag(int first) {
    return ShortTail && first == 26 ? 7 : first / ExpertsPerWave;
}

// Scale the tuned 32-Cube assignment to the actual mixed grid.
// Keep at least one worker available for the complementary work.
__aicore__ inline int partition(int cores, int nominal) {
    int count = (cores * nominal + 31) / 32;
    return count < cores ? count : cores - 1;
}

#ifdef __DAV_VEC__
__aicore__ inline void return_experts(__gm__ uint64_t *ctx, Feature data, __gm__ int *origin,
                                      __gm__ int64_t *counts, int rank, int slots, int core, int cores,
                                      bool concurrent) {
    if (!concurrent) {
        int live = ld_dev((Words)(origin + Ranks * slots), 0);
        return_range(ctx, (Data)data, origin, rank, slots, live, 2 * core + get_subblockid(), 2 * cores);
    } else if (get_subblockid() == 1) {
        int first = 0;
        for (int e = 0; e < Experts; e = wave_end(e)) {
            int size = 0;
            for (int i = e; i < wave_end(e); ++i)
                size += ld_dev((__gm__ uint64_t *)(counts + i), 0);
            wait_intra_block(PIPE_S, wave_flag(e));
            order<PIPE_S, PIPE_MTE2>();
            return_range<Ranks == 8>(ctx, (Data)(data + first * Latent), origin + first,
                                    rank, slots, size, core, cores);
            first += size;
        }
    }
}

// Two subblocks of rows, each with one 128-column Gate and Up panel.
template <int Channels, bool Split, bool MX = true>
__aicore__ inline void activate_pair(Data dst, Data scale, int rows, int width = 128) {
    constexpr int TileCols = 128;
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
        // The valid data is contiguous within each fixed UB slot.
        int pairs = size * width / TileCols;
        kimi_activation::activate<Split, Region, 0>(gate, pairs);
        if constexpr (MX)
            pack<TileCols, true>(gate, output, factors, pairs);
        sync<PIPE_V, PIPE_MTE3>(bank);
        if constexpr (MX) {
            write_rows(dst + off * Channels, output, size, width, Channels);
            write_rows(scale + off * (Channels / 32), (Buffer)factors, size, width / 32, Channels / 32);
        } else {
            write_rows(dst + off * Channels * 2, (Buffer)gate, size, width * 2, Channels * 2);
        }
        set_intra_block(PIPE_MTE3, bank);
    }
}

__aicore__ inline void pack_input(Feature x, Data q, int rows, int lane, int workers) {
    constexpr int Channels = 1024;
    // Four Flash rows contain exactly seventeen full channel tiles.
    int count = Flash ? rows * Width / Channels : rows * (Width / Channels);
    for (int job = lane; job < count; job += workers) {
        int side = (job / workers) & 1;
        auto event = static_cast<event_t>(side);
        auto src = reinterpret_cast<__ubuf__ BF *>(side * 16384);
        auto data = reinterpret_cast<Buffer>(src + Channels);
        auto codes = reinterpret_cast<__ubuf__ uint16_t *>(data + Channels);
        if (job >= 2 * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, event);
        read_rows((Buffer)src, (Bytes)(x + job * Channels), 1, Channels * 2, 0);
        set_flag(PIPE_MTE2, PIPE_V, event);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        pack<Channels>(src, data, codes);
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        write_rows(q + job * Channels, data, 1, Channels, 0);
        write_rows(q + rows * Width + job * (Channels / 32), (Buffer)codes, 1, Channels / 32, 0);
        if (job + 2 * workers < count)
            set_flag(PIPE_MTE3, PIPE_MTE2, event);
    }
}

// Slot 0 is local. Each other virtual TP8 slot visits a physical peer
// cyclically. Scatter reverses that permutation without mixing tokens.
template <bool Scatter, bool Early = false, bool MX = true>
__aicore__ inline void exchange(__gm__ uint64_t *ctx, Data x, int rank, int rows, int lane, int workers,
                                int begin, int span, int first) {
    static_assert(!Early || !Scatter);
    constexpr int BytesPerRow = Scatter || !MX ? Width * 2 : Width;
    constexpr int ScaleBytes = Width / 32;
    int scale_base = TP * (Early ? first : rows) * Width;
    constexpr int Depth = 4;
    static_assert(Depth * 16384 <= 192 * 1024);
    for (int job = lane; job < TP * span; job += workers) {
        int token = begin + job / TP;
        int slot = job % TP;
        int step = slot == 0 ? 0 : 1 + (slot - 1) % (Ranks - 1);
        int peer = (rank + (Scatter ? Ranks - step : step)) % Ranks;
        int index = slot * rows + token;
        // Shared GEMMs see all ranks of the first slice, followed by
        // all ranks of the second. Restore slot-major order on return.
        int packed = token < first ? slot * first + token
                                   : TP * first + slot * (rows - first) + token - first;
        auto dest = Early ? payload(ctx, peer) : shared_window(ctx, peer, rows);
        int bank = (job / workers) & (Depth - 1);
        auto ev = static_cast<event_t>(bank);
        auto tile = reinterpret_cast<Buffer>(bank * 16384);
        if (job >= Depth * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows(tile, x + (Scatter ? packed : token) * BytesPerRow, 1, BytesPerRow, 0);
        if constexpr (!Scatter && MX)
            read_rows(tile + Width, x + rows * Width + token * ScaleBytes, 1, ScaleBytes, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        write_rows(dest + (Scatter ? index : packed) * BytesPerRow, tile, 1, BytesPerRow, 0);
        if constexpr (!Scatter && MX)
            write_rows(dest + scale_base + packed * ScaleBytes, tile + Width, 1, ScaleBytes, 0);
        if (job + Depth * workers < TP * span)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}

template <int Part>
__aicore__ inline void sum_shared(__ubuf__ BF *x, __ubuf__ BF *out) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 acc[Part / 64];
#pragma unroll
        for (uint16_t k = 0; k < static_cast<uint16_t>(Part / 64); ++k)
            vbr(acc[k], 0.f);
        for (uint16_t j = 0; j < static_cast<uint16_t>(TP); ++j) {
#pragma unroll
            for (uint16_t k = 0; k < static_cast<uint16_t>(Part / 64); ++k) {
                vector_bf16 a;
                vector_f32 x0;
                vlds(a, x, j * Part + 64 * k, UNPK_B16);
                vcvt(x0, a, all, PART_EVEN);
                vadd(acc[k], acc[k], x0, all, MODE_ZEROING);
            }
        }
#pragma unroll
        for (uint16_t k = 0; k < static_cast<uint16_t>(Part / 64); ++k) {
            vector_bf16 y;
            vcvt(y, acc[k], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(y, out, 64 * k, PK_B32, all);
        }
    }
}

// Each worker owns disjoint output channels. Rotate request order
// across peers, then reduce slots 0..7 in the same FP32 order as the
// short-input return path. The buffer occupies 128 KiB below the LUT.
__aicore__ inline void pull_reduce(__gm__ uint64_t *ctx, Feature out, int rank, int rows,
                                    int lane, int workers, int first) {
    constexpr int Part = Width / 4;
    constexpr int Depth = 4;
    static_assert(Depth * 32768 <= Lut);
    static_assert(Width % Part == 0 && (TP + 1) * Part * 2 <= 32768);
    int count = rows * (Width / Part);
    for (int job = lane; job < count; job += workers) {
        int side = (job / workers) & (Depth - 1);
        auto ev = static_cast<event_t>(side);
        auto tile = reinterpret_cast<__ubuf__ BF *>(side * 32768);
        if (job >= Depth * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        int token = job / (Width / Part);
        int col = job % (Width / Part) * Part;
        for (int j = 0; j < TP; ++j) {
            int slot = (lane + j) & (TP - 1);
            int step = slot == 0 ? 0 : 1 + (slot - 1) % (Ranks - 1);
            auto base = shared_window(ctx, (rank + step) % Ranks, rows);
            int row = token < first ? slot * first + token
                                    : TP * first + slot * (rows - first) + token - first;
            read_rows((Buffer)(tile + slot * Part), base + (row * Width + col) * 2, 1, Part * 2, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        sum_shared<Part>(tile, tile + TP * Part);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        write_rows((Bytes)(out + job * Part), (Buffer)(tile + TP * Part), 1, Part * 2, 0);
        if (job + Depth * workers < count)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void reduce_shared(Data partial, Feature out, int rows, int lane, int workers) {
    constexpr int Part = Flash ? Width / 4 : Width / 8;
    static_assert(Width % Part == 0 && (TP + 1) * Part * 2 <= 32768);
    int count = rows * (Width / Part);
    for (int job = lane; job < count; job += workers) {
        int side = (job / workers) & 1;
        auto ev = static_cast<event_t>(side);
        auto tile = reinterpret_cast<__ubuf__ BF *>(side * 32768);
        if (job >= 2 * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows((Buffer)tile, partial + job * Part * 2, TP, Part * 2, rows * Width * 2);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        sum_shared<Part>(tile, tile + TP * Part);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        write_rows((Bytes)(out + job * Part), (Buffer)(tile + TP * Part), 1, Part * 2, 0);
        if (job + 2 * workers < count)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}

// Four independent FP32 partials have a fixed final reduction tree.
// Preserve the BF16 normalization boundary before the MX round.
template <typename Gamma>
__aicore__ inline void rms(__ubuf__ BF *x, __ubuf__ Gamma *gamma, __ubuf__ BF *out, float eps) {
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        vector_f32 squares[4], sum, inv, one;
#pragma unroll
        for (uint16_t j = 0; j < static_cast<uint16_t>(4); ++j)
            vbr(squares[j], 0.f);
        for (uint16_t i = 0; i < static_cast<uint16_t>(Latent / 256); ++i) {
#pragma unroll
            for (uint16_t j = 0; j < static_cast<uint16_t>(4); ++j) {
                vector_bf16 data;
                vector_f32 value;
                vlds(data, x, 256 * i + 64 * j, UNPK_B16);
                vcvt(value, data, all, PART_EVEN);
                vmula(squares[j], value, value, all);
            }
        }
        vadd(squares[0], squares[0], squares[1], all, MODE_ZEROING);
        vadd(squares[2], squares[2], squares[3], all, MODE_ZEROING);
        vadd(squares[0], squares[0], squares[2], all, MODE_ZEROING);
        vcadd(sum, squares[0], all, MODE_ZEROING);
        vdup(inv, sum, all, POS_LOWEST, MODE_ZEROING);
        vmuls(inv, inv, 1.f / Latent, all, MODE_ZEROING);
        vadds(inv, inv, eps, all, MODE_ZEROING);
        vsqrt(inv, inv, all, MODE_ZEROING);
        vbr(one, 1.f);
        vdiv(inv, one, inv, all, MODE_ZEROING);
#pragma unroll 4
        for (uint16_t j = 0; j < static_cast<uint16_t>(Latent / 64); ++j) {
            vector_bf16 a, b, c;
            vector_f32 v, w;
            vlds(a, x, j * 64, UNPK_B16);
            vcvt(v, a, all, PART_EVEN);
            if constexpr (sizeof(Gamma) == 4) {
                vlds(w, gamma, j * 64, NORM);
            } else {
                vlds(b, gamma, j * 64, UNPK_B16);
                vcvt(w, b, all, PART_EVEN);
            }
            vmul(v, v, inv, all, MODE_ZEROING);
            vmul(v, v, w, all, MODE_ZEROING);
            vcvt(c, v, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(c, out, j * 64, PK_B32, all);
        }
    }
}

__aicore__ inline void add(__ubuf__ BF *x, __ubuf__ BF *y) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
#pragma unroll 4
        for (uint16_t j = 0; j < static_cast<uint16_t>(16); ++j) {
            vector_bf16 a, b, c;
            vector_f32 u, v;
            vlds(a, x, j * 64, UNPK_B16);
            vlds(b, y, j * 64, UNPK_B16);
            vcvt(u, a, all, PART_EVEN);
            vcvt(v, b, all, PART_EVEN);
            vadd(u, u, v, all, MODE_ZEROING);
            vcvt(c, u, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(c, y, j * 64, PK_B32, all);
        }
    }
}

__aicore__ inline void merge(Feature x, Feature out, int rows, int lane, int workers) {
    constexpr int Part = 1024;
    int count = Flash ? rows * Width / Part : rows * (Width / Part);
    for (int job = lane; job < count; job += workers) {
        int side = (job / workers) & 1;
        auto ev = static_cast<event_t>(side);
        auto tile = reinterpret_cast<__ubuf__ BF *>(side * 8192);
        if (job >= 2 * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows((Buffer)tile, (Bytes)(x + job * Part), 1, Part * 2, 0);
        read_rows((Buffer)(tile + Part), (Bytes)(out + job * Part), 1, Part * 2, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        add(tile, tile + Part);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        write_rows((Bytes)(out + job * Part), (Buffer)(tile + Part), 1, Part * 2, 0);
        if (job + 2 * workers < count)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}

// Read both halves in one contiguous transfer. Reuse the retired
// Top-16 scratch for the normalized row and its compact MX packet.
template <bool MX = true, typename Gamma>
__aicore__ inline void fold_norm(__gm__ uint64_t *ctx, __gm__ float *prob, __gm__ Gamma *gamma, Data dst,
                                  int rank, int rows, float eps, int lane, int workers) {
    constexpr int Half = Latent / 2;
    constexpr int Bank = ((Top + 1) * Latent * 2 + Top * 4 + 1023) & ~1023;
    static_assert(2 * Bank + Latent * sizeof(Gamma) <= 248 * 1024);
    auto g = reinterpret_cast<__ubuf__ Gamma *>(2 * Bank);
    auto parts = shared_window(ctx, rank, rows);
    if (lane < rows)
        read_rows((Buffer)g, (Bytes)gamma, 1, Latent * sizeof(Gamma), 0);
    for (int r = lane; r < rows; r += workers) {
        auto tile = reinterpret_cast<__ubuf__ BF *>(((r / workers) & 1) * Bank);
        auto result = tile + Top * Latent;
        auto weights = reinterpret_cast<__ubuf__ float *>(result + Latent);
        auto data = reinterpret_cast<Buffer>(tile + Latent);
        auto codes = reinterpret_cast<__ubuf__ uint16_t *>(data + Latent);
        auto ev = static_cast<event_t>((r / workers) & 1);
        if (r >= 2 * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows((Buffer)tile, parts + r * Top * Latent * 2, 1, Top * Latent * 2, 0);
        read_rows((Buffer)weights, (Bytes)(prob + r * Top), 1, Top * 4, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        weighted<Half, Latent>(tile, weights, result);
        weighted<Half, Latent>(tile + Half, weights, result + Half);
        rms(result, g, tile, eps);
        if constexpr (MX)
            pack<Latent, true>(tile, data, codes);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if constexpr (MX) {
            write_rows(dst + r * Latent, data, 1, Latent, 0);
            write_rows(dst + rows * Latent + r * (Latent / 32), (Buffer)codes, 1, Latent / 32, 0);
        } else {
            write_rows(dst + r * Latent * 2, (Buffer)tile, 1, Latent * 2, 0);
        }
        if (r + 2 * workers < rows)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}
#endif
} // namespace kimi_moe
