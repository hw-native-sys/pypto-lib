// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <cstdint>
#include "shape.hpp"

namespace kimi_moe {
using Data = __gm__ uint8_t *;
using Local = __ubuf__ uint8_t *;
using L1 = __cbuf__ uint8_t *;
using BF = bfloat16_t;
// Each wave has enough columns to cover all Cube cores.
// The final group can contain experts with no live rows.
constexpr int ExpertsPerWave = Flash ? 9 : 4;
static_assert(Experts % ExpertsPerWave == 0);

constexpr int TileK = 256;
constexpr int Banks = 4;

// Flash invalidates the count table once per core after reorder.
__aicore__ inline int expert_rows(__gm__ int64_t *counts, int expert) {
    if constexpr (Flash)
        return counts[expert];
    return ld_dev((__gm__ uint64_t *)(counts + expert), 0);
}

// Each core cycles over four B and four A pages. The short-input path
// expands adjacent 128-column weight panels in parallel and reads A once.
// For tall groups use the extra L1 space for M, including the frequent
// 257..272-row case. Each projection uses the same packed checkpoint.
template <int TileN>
struct Panel {
    static_assert(TileN == 128 || TileN == 256);
    static constexpr int TileM = TileN == 256 ? 128 : Flash ? 272 : 288;
    static constexpr int WeightBytes = TileN * TileK;
    static constexpr int L1Input = Banks * WeightBytes;
    static constexpr int L1Scales = L1Input + Banks * TileM * TileK;
    static constexpr int ScalePitch = 32768;
    static constexpr int ScalePage = ScalePitch + TileN * 128;
    static_assert(L1Scales + 2 * ScalePage <= 512 * 1024);
    static_assert(TileM * Hidden / 32 <= ScalePitch);
    static_assert(TileN * Hidden / 32 <= ScalePage - ScalePitch);
};

template <pipe_t A, pipe_t B> __aicore__ inline void sync(int flag) {
    auto tag = static_cast<event_t>(flag);
    set_flag(A, B, tag);
    wait_flag(A, B, tag);
}

// One UB stage holds the same rows of Gate and Up for a single 128-column pair.
constexpr int GateRows = ((Panel<128>::TileM + 31) / 32) * 16;

#ifdef __DAV_CUBE__
__aicore__ inline void store_gate(__cc__ float *c, int col, int m, int aligned, int width = 128) {
    // FIX writes Gate then Up into the same AIV1 stage. Publish only complete pairs.
    // Keep a fixed UB slot pitch even for a partial panel.
    constexpr int TileN = 128;
    constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
    for (int off = 0; off < m; off += GateRows) {
        int bank = off / GateRows;
        int size = m - off > GateRows ? GateRows : m - off;
        auto dst = reinterpret_cast<__ubuf__ BF *>((2 * bank + col) * GateRows * TileN * 2);
        if (!col)
            wait_intra_block(PIPE_FIX, 16 + bank);
        copy_matrix_cc_to_ub(dst, c + off * 16, 0, width, size, width, aligned, 0, true, 0, 0,
                             mode, 0, false, true, 0, 0, false, false, 0, false, false, false, false, false, false);
        if (col)
            set_intra_block(PIPE_FIX, 16 + bank);
    }
}
#endif

#ifdef __DAV_VEC__
// Build the two E2M1-to-E4M3 lookup tables once per grouped GEMM.
// With both workers available each expands half of every panel.
// During overlap, AIV0 expands the full panel and AIV1 handles its output.
__aicore__ inline void init_table(Local table) {
    __VEC_SCOPE__ {
        auto all = pset_b8(PAT_ALL);
        vector_u8 index, mag, lut, sign, high, bits, zero;
        vector_bool is_half, is_zero;
        vci((vector_s8 &)index, (int8_t)0, INC_ORDER);
        vshls(mag, index, (uint16_t)2, all, MODE_ZEROING);
        vdup(bits, (uint8_t)28, all, MODE_ZEROING);
        vand(mag, mag, bits, all, MODE_ZEROING);
        vadds(lut, mag, (uint8_t)48, all, MODE_ZEROING);
        vcmps_eq(is_half, mag, (uint8_t)4, all);
        vcmps_eq(is_zero, mag, (uint8_t)0, all);
        vdup(bits, (uint8_t)48, all, MODE_ZEROING);
        vdup(zero, (uint8_t)0, all, MODE_ZEROING);
        vsel(lut, bits, lut, is_half);
        vsel(lut, zero, lut, is_zero);
        vshls(sign, index, (uint16_t)4, all, MODE_ZEROING);
        vdup(bits, (uint8_t)128, all, MODE_ZEROING);
        vand(sign, sign, bits, all, MODE_ZEROING);
        vor(lut, lut, sign, all, MODE_ZEROING);
        vshrs(index, index, (uint16_t)4, all, MODE_ZEROING);
        vselr(high, lut, index);
        vsts(lut, table, 0, NORM_B8, all);
        vsts(high, table, 256, NORM_B8, all);
    }
}

constexpr int Lut = 176 * 1024;
template <int K, bool Concurrent, int TileN>
__aicore__ inline void expand(Local raw, Local result) {
    constexpr uint16_t Steps = Panel<TileN>::WeightBytes / (Concurrent ? 512 : 1024);
    auto table = reinterpret_cast<Local>(Lut);
    __VEC_SCOPE__ {
        auto all = pset_b8(PAT_ALL);
        vector_u8 lut, high;
        vlds(lut, table, 0, NORM);
        vlds(high, table, 256, NORM);
        for (uint16_t i = 0; i < static_cast<uint16_t>(Steps / 4); ++i) {
            {
                vector_u8 value, lo, hi;
                vlds(value, raw, (i * 4 + 0) * 256, NORM);
                vselr(lo, lut, value);
                vselr(hi, high, value);
                vsts(lo, hi, result, (i * 4 + 0) * 512, INTLV_B8, all);
            }
            {
                vector_u8 value, lo, hi;
                vlds(value, raw, (i * 4 + 1) * 256, NORM);
                vselr(lo, lut, value);
                vselr(hi, high, value);
                vsts(lo, hi, result, (i * 4 + 1) * 512, INTLV_B8, all);
            }
            {
                vector_u8 value, lo, hi;
                vlds(value, raw, (i * 4 + 2) * 256, NORM);
                vselr(lo, lut, value);
                vselr(hi, high, value);
                vsts(lo, hi, result, (i * 4 + 2) * 512, INTLV_B8, all);
            }
            {
                vector_u8 value, lo, hi;
                vlds(value, raw, (i * 4 + 3) * 256, NORM);
                vselr(lo, lut, value);
                vselr(hi, high, value);
                vsts(lo, hi, result, (i * 4 + 3) * 512, INTLV_B8, all);
            }
        }
    }
}

template <int K, bool Concurrent, int TileN>
__aicore__ inline void stream_panel(Data packed, int lane, int panel, int sequence, uint8_t hint) {
    constexpr int Producers = Concurrent ? 1 : 2;
    static_assert(TileN == 128 || !Concurrent);
    constexpr int Piece = Panel<TileN>::WeightBytes / (Producers * 2);
    static_assert((Banks + 4) * Piece <= Lut);
    constexpr int Depth = K / TileK;
    int phase = sequence * Depth;
    for (int i = 0; i < Depth + 2; ++i) {
        if (i < Depth) {
            int bank = (phase + i) % Banks;
            auto ev = static_cast<event_t>(bank);
            auto raw = reinterpret_cast<Local>(bank * Piece);
            if (phase + i >= Banks)
                wait_flag(PIPE_V, PIPE_MTE2, ev);
            int offset = TileN == 256 ? ((panel * 2 + lane) * Depth + i) * Piece
                                      : ((panel * Depth + i) * Producers + lane) * Piece;
            copy_gm_to_ubuf_align_v2(raw, packed + offset, 0, 1, Piece, 0, 0, false, hint, Piece, Piece);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
        if (i >= 2) {
            int k = phase + i - 2;
            int bank = k % Banks;
            auto ev = static_cast<event_t>(bank);
            auto raw = reinterpret_cast<Local>(bank * Piece);
            auto dst = reinterpret_cast<Local>(Banks * Piece + (k & 1) * Piece * 2);
            auto side = static_cast<event_t>(k & 1);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (k >= 2)
                wait_flag(PIPE_MTE3, PIPE_V, side);
            expand<K, Concurrent, TileN>(raw, dst);
            set_flag(PIPE_V, PIPE_MTE2, ev);
            sync<PIPE_V, PIPE_MTE3>(k & 1);
            if (k >= Banks)
                wait_intra_block(PIPE_MTE3, bank);
            if constexpr (TileN == 256) {
                // Interleave the two 128-column contributions along N at
                // the 32-element K granularity used by the L0B loader.
                auto l1 = reinterpret_cast<L1>(bank * Panel<TileN>::WeightBytes + lane * 4096);
                copy_ubuf_to_cbuf(l1, dst, 0, 8, 128, 0, 128);
            } else {
                auto l1 = reinterpret_cast<L1>((bank * Producers + lane) * Piece * 2);
                copy_ubuf_to_cbuf(l1, dst, 0, 1, Piece * 2 / 32, 0, 0);
            }
            set_intra_block(PIPE_MTE3, bank);
            set_flag(PIPE_MTE3, PIPE_V, side);
        }
    }
}
#else
template <int K, int N, bool Concurrent, int TileN = 128, bool Epilogue = false>
__aicore__ inline void compute(Data x, Data x_scale, Data w_scale, __gm__ BF *y, int m, int col,
                               int panel, int sequence, uint8_t hint) {
    constexpr int Depth = K / TileK;
    using Layout = Panel<TileN>;
    constexpr int TileM = Layout::TileM;
    constexpr int Pairs = K / 64;
    int aligned = ((m + 15) / 16) * 16;
    // Preserve the physical 16-row stride in L0. Both the multiply and
    // the store use the logical row count. The wider M tile reuses B.
    bool extended = TileN == 128 && aligned > 256;
    int passes = TileN == 256 ? 2 : aligned <= 128 ? 1 : extended ? 4 : 2;
    int stride = TileK / passes;
    int side = sequence & 1;
    auto phase = static_cast<event_t>(4 + side);
    auto input_sf = reinterpret_cast<L1>(Layout::L1Scales + side * Layout::ScalePage);
    auto weight_sf = input_sf + Layout::ScalePitch;
    // M above 256 needs both halves of L0C. Serialize FIX only
    // at those panels, retaining the usual double buffer elsewhere.
    constexpr int AccRows = TileN == 256 ? TileM : 256;
    auto c = reinterpret_cast<__cc__ float *>(extended ? 0 : side * AccRows * TileN * 4);
    if (sequence >= 2)
        wait_flag(PIPE_MTE1, PIPE_MTE2, phase);
    set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)input_sf, (__gm__ uint16_t *)x_scale, 0,
                                K / 32, 0, Pairs, m, 0, false);
    constexpr int Payload = TileN * K / 32;
    copy_gm_to_cbuf_align_v2(weight_sf, w_scale + panel * Payload, 0, 1, Payload, 0, 0, false, hint, Payload, Payload);
    if (sequence >= 2)
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(side));
    if (extended)
        sync<PIPE_FIX, PIPE_M>(6);
    for (int i = 0; i < Depth; ++i) {
        int k = sequence * Depth + i;
        int bank = k % Banks;
        auto ev = static_cast<event_t>(bank);
        auto a1 = reinterpret_cast<L1>(Layout::L1Input + bank * TileM * TileK);
        auto b1 = reinterpret_cast<__cbuf__ int8_t *>(bank * Layout::WeightBytes);
        if (k >= Banks)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        set_mte2_nz_para((uint64_t(aligned) << 32) | (1ULL << 16) | 1);
        copy_gm_to_cbuf_multi_nd2nz(a1, x + i * TileK, 0, K, 0, m, TileK, 0, false);
        sync<PIPE_MTE2, PIPE_MTE1>(bank);
        // The two Vector workers stream a single full weight page, regardless
        // of how many L0A passes are needed for this M. Release it only after
        // the last sub-tile has been transferred to L0B.
        for (int piece = 0; piece < passes; ++piece) {
            int idx = i * passes + piece;
            auto ab = static_cast<event_t>(idx & 1);
            int offset = (idx & 1) * 32768;
            auto a = reinterpret_cast<__ca__ int8_t *>(offset);
            auto b = reinterpret_cast<__cb__ int8_t *>(offset);
            int start = piece * stride;
            int pair = i * (TileK / 64) + start / 64;
            if (sequence || idx >= 2)
                wait_flag(PIPE_M, PIPE_MTE1, ab);
            load_cbuf_to_ca(a, (__cbuf__ int8_t *)a1 + start * aligned, 0, 0, aligned / 16, stride / 32,
                            aligned / 16, aligned / 16, false);
            load_cbuf_to_ca_mx(offset / 16, (__cbuf__ void *)input_sf, 0, pair, aligned / 16, stride / 64, Pairs, stride / 64);
            load_cbuf_to_cb_mx(offset / 16, (__cbuf__ void *)weight_sf, 0, pair, TileN / 16, stride / 64, Pairs, stride / 64);
            if (!piece) {
                wait_intra_block(PIPE_MTE1, bank);
                if constexpr (!Concurrent)
                    wait_intra_block(PIPE_MTE1, bank + 16);
            }
            load_cbuf_to_cb(b, b1 + start * TileN, 0, 0, TileN / 16, stride / 32, TileN / 16, TileN / 16, false);
            if (piece + 1 == passes) {
                set_intra_block(PIPE_MTE1, bank);
                if constexpr (!Concurrent)
                    set_intra_block(PIPE_MTE1, bank + 16);
                set_flag(PIPE_MTE1, PIPE_MTE2, ev);
            }
            sync<PIPE_MTE1, PIPE_M>(idx & 1);
            mad_mx(c, (__ca__ float8_e4m3_t *)a, (__cb__ float8_e4m3_t *)b, m, stride, TileN, 0, true, false, idx == 0);
            set_flag(PIPE_M, PIPE_MTE1, ab);
        }
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, phase);
    sync<PIPE_M, PIPE_FIX>(side);
    constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
    if constexpr (Epilogue) {
        static_assert(TileN == 128 && TileM <= 2 * GateRows);
        store_gate(c, col, m, aligned);
    } else {
        uint64_t shape = (uint64_t(N) << 32) | (uint64_t(m) << 16) | (uint64_t(TileN) << 4);
        uint64_t control = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | aligned;
        copy_matrix_cc_to_gm(y + col * TileN, c, shape, control);
    }
    if (extended)
        sync<PIPE_FIX, PIPE_M>(6);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(side));
}
#endif

__aicore__ inline void drain(int issued) {
    if (issued == 0)
        return;
    for (int i = 0; i < Banks; ++i) {
        auto ev = static_cast<event_t>(i);
#ifdef __DAV_VEC__
        wait_flag(PIPE_V, PIPE_MTE2, ev);
        wait_intra_block(PIPE_MTE3, i);
        if (i < 2)
            wait_flag(PIPE_MTE3, PIPE_V, ev);
#else
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        if (i < 2)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        if (i < 2 && i < issued) {
            wait_flag(PIPE_FIX, PIPE_M, ev);
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(i + 4));
        }
#endif
    }
    pipe_barrier(PIPE_ALL);
}

#ifdef __DAV_CUBE__
__aicore__ inline void publish_wave(int wave) {
    wait_flag_dev(PIPE_S, 2);
    set_intra_block(PIPE_S, 16 + wave);
}
#endif

template <int K, int N, bool Concurrent, int TileN = 128, bool ShortTail = false>
__aicore__ inline void grouped(Data x, Data xs, Data w, Data ws, __gm__ BF *y, __gm__ int64_t *counts,
                               int num_experts, int core, int cores, int deferred = 0, int waves = 0) {
    constexpr int TileM = Panel<TileN>::TileM;
    constexpr int Groups = N / TileN;
    int sequence = 0, row = 0;
    // Only the first active pairs work on the initial waves. Deferred
    // pairs take the last columns of the first full-grid wave.
    int active = cores - deferred;
    int job = core < active ? core : waves * active + core;
#ifdef __DAV_VEC__
    if constexpr (Concurrent) {
        if (get_subblockid() != 0)
            return;
    }
#endif
#ifdef __DAV_CUBE__
    // A four-expert GMM2 wave normally contains 112 column tiles.
    // Issue the next tile on a free core while the prior FIX fence
    // drains. The activation phase has already retired every row.
    constexpr bool Advance = Concurrent && K == 3072 && KIMI_EP_SIZE == 8;
    set_loop3_para(1);
#else
    // Every GMM2 producer also served GMM1. The 512-byte table is
    // above the SiTU scratch buffers and stays live across both calls.
    if constexpr (K == Hidden && N == 2 * FFN) {
        init_table(reinterpret_cast<Local>(Lut));
        pipe_barrier(PIPE_ALL);
    }
#endif
    for (int expert = 0; expert < num_experts; ++expert) {
        int rows = expert_rows(counts, expert);
        int tasks = ((rows + TileM - 1) / TileM) * Groups;
#ifdef __DAV_CUBE__
        bool pending = Advance && (expert % (2 * ExpertsPerWave) == ExpertsPerWave);
        // An empty expert, or one without a tile on this core, must
        // still release the previous group to its Vector consumer.
        if (pending && job >= tasks)
            publish_wave(expert / ExpertsPerWave - 1);
#endif
        while (job < tasks) {
            int first = job / Groups * TileM;
            int col = job % Groups;
            int panel = expert * Groups + col;
            // 1 = keep until the other M blocks, 0 = normal on last use,
            // 4 = no allocation for a single-pass expert.
            uint8_t hint = first + TileM < rows ? 1 : (first ? 0 : 4);
#ifdef __DAV_VEC__
            stream_panel<K, Concurrent, TileN>(w, Concurrent ? 0 : get_subblockid(), panel, sequence, hint);
#else
            int m = rows - first < TileM ? rows - first : TileM;
            compute<K, N, Concurrent, TileN>(x + (row + first) * K, xs + (row + first) * (K / 32), ws,
                                             y + (row + first) * N, m, col, panel, sequence, hint);
            if (pending && job < cores)
                publish_wave(expert / ExpertsPerWave - 1);
#endif
            job += core < active && sequence < waves ? active : cores;
            ++sequence;
        }
        job -= tasks;
        row += rows;
#ifdef __DAV_CUBE__
        if constexpr (Concurrent) {
            if (ShortTail && expert + 1 == 26) {
                // Two signals for experts 24..25 and 26..27 leave V1
                // less activation and return traffic after the last FIX.
                ffts_cross_core_sync(PIPE_FIX, (2u << 8) | 1u);
                publish_wave(6);
            } else if ((expert + 1) % ExpertsPerWave == 0 || expert + 1 == num_experts) {
                ffts_cross_core_sync(PIPE_FIX, (2u << 8) | 1u);
                if (!Advance || (expert + 1) % (2 * ExpertsPerWave) == 0 || expert + 1 == num_experts)
                    publish_wave(ShortTail && expert + 1 == num_experts ? 7 : expert / ExpertsPerWave);
            }
        }
#endif
    }
    drain(sequence);
}
}  // namespace kimi_moe
