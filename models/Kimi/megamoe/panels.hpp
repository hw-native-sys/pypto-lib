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

namespace k31 {
using Data = __gm__ uint8_t *;
using Local = __ubuf__ uint8_t *;
using L1 = __cbuf__ uint8_t *;
using BF = bfloat16_t;
constexpr int TileM = 128;
constexpr int TileN = 128;
constexpr int TileK = 256;
constexpr int Banks = 4;
constexpr int WeightBytes = TileN * TileK;
constexpr int L1Input = Banks * WeightBytes;
constexpr int L1Scales = L1Input + Banks * TileM * TileK;
constexpr int ScalePitch = 16384;
static_assert(L1Scales + ScalePitch * 4 <= 512 * 1024);

template <pipe_t A, pipe_t B> __aicore__ inline void sync(int flag) {
    auto tag = static_cast<event_t>(flag);
    set_flag(A, B, tag);
    wait_flag(A, B, tag);
}

#ifdef __DAV_VEC__
// As in the V4.1 low-latency FFN, each Vector expands one half of the
// same Cube panel from E2M1 nibbles into E4M3 bytes. The original
// exponent codes are preserved, with no scale bias on this path.
__aicore__ inline void expand(Local raw, Local result) {
    constexpr uint16_t Steps = WeightBytes / 1024;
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
        for (uint16_t i = 0; i < Steps; ++i) {
            vector_u8 value, lo, hi;
            vlds(value, raw, i * 256, NORM);
            vselr(lo, lut, value);
            vselr(hi, high, value);
            vsts(lo, hi, result, i * 512, INTLV_B8, all);
        }
    }
}

template <int K>
__aicore__ inline void stream_panel(Data packed, int lane, int panel, int sequence) {
    constexpr int Piece = WeightBytes / 4;
    constexpr int Depth = K / TileK;
    int phase = sequence * Depth;
    for (int i = 0; i < Depth + 2; ++i) {
        if (i < Depth) {
            int bank = (phase + i) % Banks;
            auto ev = static_cast<event_t>(bank);
            auto raw = reinterpret_cast<Local>(bank * Piece);
            if (phase + i >= Banks)
                wait_flag(PIPE_V, PIPE_MTE2, ev);
            int offset = ((panel * Depth + i) * 2 + lane) * Piece;
            copy_gm_to_ubuf_align_v2(raw, packed + offset, 0, 1, Piece, 0, 0, false, 0, Piece, Piece);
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
            expand(raw, dst);
            set_flag(PIPE_V, PIPE_MTE2, ev);
            sync<PIPE_V, PIPE_MTE3>(k & 1);
            if (k >= Banks)
                wait_intra_block(PIPE_MTE3, bank);
            auto l1 = reinterpret_cast<L1>((bank * 2 + lane) * Piece * 2);
            copy_ubuf_to_cbuf(l1, dst, 0, 1, Piece * 2 / 32, 0, 0);
            set_intra_block(PIPE_MTE3, bank);
            set_flag(PIPE_MTE3, PIPE_V, side);
        }
    }
}
#else
template <int K, int N>
__aicore__ inline void compute(Data x, Data x_scale, Data w_scale, __gm__ BF *y, int m, int col,
                               int panel, int sequence) {
    constexpr int Depth = K / TileK;
    constexpr int Pairs = K / 64;
    int aligned = ((m + 15) / 16) * 16;
    int side = sequence & 1;
    auto phase = static_cast<event_t>(4 + side);
    auto input_sf = reinterpret_cast<L1>(L1Scales + side * ScalePitch * 2);
    auto weight_sf = input_sf + ScalePitch;
    auto c = reinterpret_cast<__cc__ float *>(side * TileM * TileN * 4);
    if (sequence >= 2)
        wait_flag(PIPE_MTE1, PIPE_MTE2, phase);
    set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)input_sf, (__gm__ uint16_t *)x_scale, 0,
                                K / 32, 0, Pairs, m, 0, false);
    constexpr int Payload = TileN * K / 32;
    copy_gm_to_cbuf_align_v2(weight_sf, w_scale + panel * Payload, 0, 1, Payload, 0, 0, false, 0, Payload, Payload);
    if (sequence >= 2)
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(side));
    for (int i = 0; i < Depth; ++i) {
        int k = sequence * Depth + i;
        int bank = k % Banks;
        auto ev = static_cast<event_t>(bank);
        auto ab = static_cast<event_t>(k & 1);
        int offset = (k & 1) * 32768;
        auto a = reinterpret_cast<__ca__ int8_t *>(offset);
        auto b = reinterpret_cast<__cb__ int8_t *>(offset);
        auto a1 = reinterpret_cast<L1>(L1Input + bank * TileM * TileK);
        auto b1 = reinterpret_cast<__cbuf__ int8_t *>(bank * WeightBytes);
        if (k >= Banks)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        set_mte2_nz_para((uint64_t(aligned) << 32) | (1ULL << 16) | 1);
        copy_gm_to_cbuf_multi_nd2nz(a1, x + i * TileK, 0, K, 0, m, TileK, 0, false);
        sync<PIPE_MTE2, PIPE_MTE1>(bank);
        if (k >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, ab);
        load_cbuf_to_ca(a, (__cbuf__ int8_t *)a1, 0, 0, aligned / 16, TileK / 32, aligned / 16, aligned / 16, false);
        load_cbuf_to_ca_mx(offset / 16, (__cbuf__ void *)input_sf, 0, i * 4, aligned / 16, 4, Pairs, 4);
        load_cbuf_to_cb_mx(offset / 16, (__cbuf__ void *)weight_sf, 0, i * 4, TileN / 16, 4, Pairs, 4);
        wait_intra_block(PIPE_MTE1, bank);
        wait_intra_block(PIPE_MTE1, bank + 16);
        load_cbuf_to_cb(b, b1, 0, 0, TileN / 16, TileK / 32, TileN / 16, TileN / 16, false);
        set_intra_block(PIPE_MTE1, bank);
        set_intra_block(PIPE_MTE1, bank + 16);
        set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        sync<PIPE_MTE1, PIPE_M>(k & 1);
        mad_mx(c, (__ca__ float8_e4m3_t *)a, (__cb__ float8_e4m3_t *)b, aligned, TileK, TileN, 0, false, false,
               i == 0);
        set_flag(PIPE_M, PIPE_MTE1, ab);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, phase);
    sync<PIPE_M, PIPE_FIX>(side);
    constexpr uint64_t mode = uint64_t(QuantMode_t::F322BF16);
    uint64_t shape = (uint64_t(N) << 32) | (uint64_t(m) << 16) | (uint64_t(TileN) << 4);
    uint64_t control = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | aligned;
    copy_matrix_cc_to_gm(y + col * TileN, c, shape, control);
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

template <int K, int N>
__aicore__ inline void grouped(Data x, Data xs, Data w, Data ws, __gm__ BF *y, __gm__ int64_t *counts,
                               int num_experts, int core, int cores) {
    constexpr int Groups = N / TileN;
    int sequence = 0, row = 0;
    int job = core;
#ifdef __DAV_CUBE__
    set_loop3_para(1);
#endif
    for (int expert = 0; expert < num_experts; ++expert) {
        int rows = ld_dev((__gm__ uint64_t *)(counts + expert), 0);
        int tasks = ((rows + TileM - 1) / TileM) * Groups;
        for (; job < tasks; job += cores) {
            int first = job / Groups * TileM;
            int col = job % Groups;
            int panel = expert * Groups + col;
#ifdef __DAV_VEC__
            stream_panel<K>(w, get_subblockid(), panel, sequence);
#else
            int m = rows - first < TileM ? rows - first : TileM;
            compute<K, N>(x + (row + first) * K, xs + (row + first) * (K / 32), ws,
                          y + (row + first) * N, m, col, panel, sequence);
#endif
            ++sequence;
        }
        job -= tasks;
        row += rows;
    }
    drain(sequence);
}
}  // namespace k31
