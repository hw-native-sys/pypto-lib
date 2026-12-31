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
constexpr int Routes = Experts * ExpertGroups;

// Keep the router reduction order independent of the expert row tile.
// Partial products span K in consecutive groups of 128 channels.
__aicore__ inline int score_depth(int tokens) {
    if (tokens <= 16)
        return Width / 128;
    if constexpr (Flash)
        return tokens <= 256 ? 5 : 7;
    return tokens <= 256 ? 7 : tokens <= 512 ? 14 : tokens <= 1024 ? 28 : Width / 128;
}

__aicore__ inline int score_parts(int tokens) {
    int span = score_depth(tokens);
    return (Width / 128 + span - 1) / span;
}

#ifdef __DAV_CUBE__
// Both operands are BF16 rows. A Cube owns an entire partial score
// tile. Write the K slices next to one another in each output row.
__aicore__ inline void logits(Feature x, Feature w, __gm__ float *out, int rows, int tokens, int group = 0) {
    constexpr int M = 128, Page = 32768;
    int K = tokens <= 16 ? 256 : 128;
    int Depth = Width / K;
    int blocks = (rows + M - 1) / M;
    int span = tokens <= 16 ? Depth : score_depth(tokens), parts = score_parts(tokens);
    int work = blocks * parts;
    int n = Flash ? (work == 1 ? 32 : work <= 3 ? 64 : 96)
                  : (work == 1 ? 32 : work == 2 ? 64 : 112);
    int step = 0;
    int groups = Routes / n;
    int core = get_block_idx(), cores = group ? group : get_block_num();
    int sequence = 0;
    set_loop3_para(1);
    for (int job = core; job < groups * work; job += cores, ++sequence) {
        int part = job / groups % parts;
        int first = job / groups / parts * M;
        int start = part * span;
        int end = start + span > Depth ? Depth : start + span;
        int col = job % groups * n;
        int m = rows - first < M ? rows - first : M;
        int pitch = (m + 15) & ~15;
        auto c = reinterpret_cast<__cc__ float *>((sequence & 1) * M * 128 * 4);
        auto side = static_cast<event_t>(sequence & 1);
        if (sequence >= 2)
            wait_flag(PIPE_FIX, PIPE_M, side);
        for (int i = start; i < end; ++i, ++step) {
            int bank = step & 3;
            int offset = (step & 1) * Page;
            auto a1 = reinterpret_cast<__cbuf__ uint16_t *>(bank * Page);
            auto b1 = reinterpret_cast<__cbuf__ uint16_t *>((4 + bank) * Page);
            auto a = reinterpret_cast<__ca__ BF *>(offset);
            auto b = reinterpret_cast<__cb__ BF *>(offset);
            auto ev = static_cast<event_t>(bank);
            auto ab = static_cast<event_t>(step & 1);
            if (step >= 4)
                wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            set_mte2_nz_para((uint64_t(pitch) << 32) | (1ULL << 16) | 1);
            copy_gm_to_cbuf_multi_nd2nz(a1, (__gm__ uint16_t *)(x + first * Width + i * K),
                                         0, 2 * Width, 0, m, K, 0, false);
            set_mte2_nz_para((uint64_t(n) << 32) | (1ULL << 16) | 1);
            copy_gm_to_cbuf_multi_nd2nz(b1, (__gm__ uint16_t *)(w + col * Width + i * K),
                                         0, 2 * Width, 0, n, K, 0, false);
            sync<PIPE_MTE2, PIPE_MTE1>(bank);
            if (step >= 2)
                wait_flag(PIPE_M, PIPE_MTE1, ab);
            load_cbuf_to_ca(a, (__cbuf__ BF *)a1, 0, 0, pitch / 16, K / 16, pitch / 16, pitch / 16, false);
            load_cbuf_to_cb(b, (__cbuf__ BF *)b1, 0, 0, n / 16, K / 16, n / 16, n / 16, false);
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
            sync<PIPE_MTE1, PIPE_M>(step & 1);
            mad(c, a, b, m, K, n, 0, true, false, i == start);
            set_flag(PIPE_M, PIPE_MTE1, ab);
        }
        sync<PIPE_M, PIPE_FIX>(sequence & 1);
        uint64_t shape = (uint64_t(Routes * parts) << 32) | (uint64_t(m) << 16) | (uint64_t(n) << 4);
        copy_matrix_cc_to_gm(out + (first * parts + part) * Routes + col, c, shape, (1ULL << 43) | pitch);
        set_flag(PIPE_FIX, PIPE_M, side);
    }
    if (sequence) {
        for (int i = 0; i < 4; ++i) {
            auto ev = static_cast<event_t>(i);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
            if (i < 2)
                wait_flag(PIPE_M, PIPE_MTE1, ev);
            if (i < 2 && i < sequence)
                wait_flag(PIPE_FIX, PIPE_M, ev);
        }
    }
    pipe_barrier(PIPE_ALL);
}
#endif
#ifdef __DAV_VEC__
using Floats = __ubuf__ float *;
using Indices = __ubuf__ uint32_t *;

__aicore__ inline void score(Floats values, Floats bias, Floats key, Indices index, uint16_t parts) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one;
        vector_s32 id;
        vci(id, 0, INC_ORDER);
        vbr(one, 1.f);
        for (uint16_t i = 0; i < (uint16_t)(Routes / 64); ++i) {
            vector_f32 x, b, den, p, z;
            vlds(x, values, i * 64, NORM);
            for (uint16_t k = 1; k < parts; ++k) {
                vector_f32 partial;
                vlds(partial, values, k * Routes + i * 64, NORM);
                vadd(x, x, partial, all, MODE_ZEROING);
            }
            vlds(b, bias, i * 64, NORM);
            vmuls(den, x, -1.f, all, MODE_ZEROING);
            vexp(den, den, all, MODE_ZEROING);
            vadds(den, den, 1.f, all, MODE_ZEROING);
            vdiv(p, one, den, all, MODE_ZEROING);
            vadd(z, p, b, all, MODE_ZEROING);
            vsts(p, values, i * 64, NORM_B32, all);
            vsts(z, key, i * 64, NORM_B32, all);
            vsts((vector_u32 &)id, index, i * 64, NORM_B32, all);
            vadds(id, id, 64, all, MODE_ZEROING);
        }
    }
}

template <int Lists, int Length, int Step>
__aicore__ inline void merge_keys(Floats dst, Floats first) {
    constexpr uint64_t lengths = (Length * 0x0001000100010001ULL) & (~0ULL >> (16 * (4 - Lists)));
    constexpr uint64_t valid = (1ULL << Lists) - 1;
    __ubuf__ float *part[4] = {first, first + Step, first + 2 * Step, first + 3 * Step};
    vmrgsort4(dst, part, lengths, (valid << 8) | 1);
}

__aicore__ inline void rank_experts(Floats sorted, Floats tmp, Floats front, Floats ranked) {
    constexpr int Groups = Routes / 128;
    static_assert(Routes == 576 || Routes == 896);
#pragma unroll
    for (int i = 0; i < Groups; ++i)
        merge_keys<4, 32, 64>(tmp + i * 256, sorted + i * 256);
    if constexpr (Routes == 576)
        merge_keys<2, 32, 64>(tmp + 1024, sorted + 1024);
    pipe_barrier(PIPE_ALL);
    // A list contributes at most sixteen items to the final set.
    merge_keys<4, 16, 256>(front, tmp);
    if constexpr (Routes == 896) {
        merge_keys<3, 16, 256>(front + 128, tmp + 1024);
        merge_keys<2, 16, 128>(ranked, front);
    } else {
        // The last 64 candidates form a fifth list alongside four full ones.
        __ubuf__ float *part[2] = {front, tmp + 1024};
        vmrgsort4(ranked, part, 0x100010ULL, 0x301ULL);
    }
}

__aicore__ inline void normalize(Floats values, Floats ranked, Indices ids, Floats result,
                                  float scale, int first) {
    __VEC_SCOPE__ {
        auto live = pset_b32(PAT_VL16);
        vector_u32 bits, idx;
        vector_f32 p, denominator, total, q, negative, err;
        vlds(bits, idx, (Indices)ranked, 0, DINTLV_B32);
        vgather2(p, values, idx, live);
        vcadd(total, p, live, MODE_ZEROING);
        vadds(total, total, 1.e-20f, live, MODE_ZEROING);
        vdup(denominator, total, live, POS_LOWEST, MODE_ZEROING);
        vdiv(q, p, denominator, live, MODE_ZEROING);
        // Correct the quotient by its FP32 fused residual. Keep the
        // ordinary vector divide for the sigmoid above.
        vmuls(negative, denominator, -1.f, live, MODE_ZEROING);
        vmula(p, q, negative, live);
        vdiv(err, p, denominator, live, MODE_ZEROING);
        vadd(q, q, err, live, MODE_ZEROING);
        if constexpr (Flash) {
            vmuls(q, q, scale, live, MODE_ZEROING);
            if (first >= 0)
                vci((vector_s32 &)idx, first, INC_ORDER);
        }
        vsts(idx, ids, 0, NORM_B32, live);
        vsts(q, result, 0, NORM_B32, live);
    }
}

__aicore__ inline void select_routes(__gm__ float *scores, __gm__ float *correction, __gm__ int *ids,
                                     __gm__ float *prob, int rows, int lane, int workers, int parts,
                                     float scale = 1.f, int rank = -1) {
    // Double buffer the partial logits, keys, sort lists and output.
    // Each bank fits eight complete K slices and the sort workspace.
    static_assert(8 * Routes <= 8192 && 8192 + 6720 + Top <= 16384);
    auto bias = reinterpret_cast<Floats>(0);
    if (lane < rows)
        read_rows((Buffer)bias, (Bytes)correction, 1, Routes * 4, 0);
    for (int r = lane; r < rows; r += workers) {
        int side = (r / workers) & 1;
        auto ev = static_cast<event_t>(side);
        auto values = reinterpret_cast<Floats>(4096 + side * 65536);
        auto keys = values + 8192;
        auto index = reinterpret_cast<Indices>(keys + 1024);
        auto sorted = keys + 2048;
        auto tmp = keys + 4096;
        auto front = keys + 6144;
        auto ranked = keys + 6400;
        auto order = reinterpret_cast<Indices>(keys + 6656);
        auto result = keys + 6720;
        if (r >= 2 * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        read_rows((Buffer)values, (Bytes)(scores + r * Routes * parts), 1, Routes * parts * 4, 0);
        sync<PIPE_MTE2, PIPE_V>(side);
        score(values, bias, keys, index, parts);
        vbitsort(sorted, keys, index, Routes / 32);
        rank_experts(sorted, tmp, front, ranked);
        // Optional Flash load balancing preserves the selected probabilities.
        int first = rank < 0 ? -1 : ((r * Ranks + rank) * Top) % Routes;
        normalize(values, ranked, order, result, scale, first);
        sync<PIPE_V, PIPE_MTE3>(side);
        write_rows((Bytes)(ids + r * Top), (Buffer)order, 1, Top * 4, 0);
        write_rows((Bytes)(prob + r * Top), (Buffer)result, 1, Top * 4, 0);
        if (r + 2 * workers < rows)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace kimi_moe
