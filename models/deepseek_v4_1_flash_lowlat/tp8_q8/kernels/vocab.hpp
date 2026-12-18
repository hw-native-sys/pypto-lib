// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// BF16 16 x 5120 by 5120 x 16160 NZ. One contiguous vocabulary
// segment per cube. Hold all selected rows in L1 and stripe each K
// pair over four independent output tiles before advancing K.
#include "core.hpp"
namespace fast::vocab {
constexpr int K = 5120, Shard = 16160, Columns = 512, Last = Shard - 31 * Columns;
constexpr int TileN = 128, TileK = 256, Panel = TileN * TileK * 2;
constexpr int Pages = 5, B = 16 * K * 2;
static_assert(Last == 288 && B + Pages * Panel <= 512 * 1024);
#ifdef __DAV_CUBE__
template <int Tiles> __aicore__ inline void blocks(bytes weight) {
    constexpr int Count = K / TileK * Tiles;
    static_assert(Tiles == 2 || Tiles == 4);
    // Five independently fenced 64 KiB panels. Each 16-column NZ
    // strip is contiguous for two 128-wide K contributions.
    for (int t = 0; t < Count + Pages - 1; ++t) {
        if (t < Count) {
            const int page = t % Pages, n = t % Tiles, k = t / Tiles;
            if (t >= Pages)
                take<PIPE_MTE1, PIPE_MTE2>(page);
            auto src = weight + n * (K * TileN * 2) + k * (TileK * 32);
            copy_gm_to_cbuf_align_v2((block)(uint64_t)(B + page * Panel), src, 0, 8, 8192, 0, 0, false, 6,
                                     K * 32, 8192);
            signal<PIPE_MTE2, PIPE_MTE1>(page);
        }
        if (t >= Pages - 1) {
            const int i = t - Pages + 1, page = i % Pages, n = i % Tiles, k = i / Tiles;
            if (i)
                take<PIPE_M, PIPE_MTE1>(0);
            if (i % (4 * Tiles) == 0) {
                auto a = (__ca__ uint16_t *)(uint64_t)((k & 4) * 8192);
                auto x = (__cbuf__ uint16_t *)(uint64_t)(k * 8192);
                load_cbuf_to_ca(a, x, 0, 0, 1, 64, 1, 1, false);
            }
            take<PIPE_MTE2, PIPE_MTE1>(page);
            auto w = (__cbuf__ uint16_t *)(uint64_t)(B + page * Panel);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (p && i)
                    take<PIPE_M, PIPE_MTE1>(1);
                auto b = (__cb__ uint16_t *)(uint64_t)(p * 32768);
                load_cbuf_to_cb(b, w, p * 8, 0, 8, 8, 16, 8, true);
                if (p && i + Pages < Count)
                    signal<PIPE_MTE1, PIPE_MTE2>(page);
                order<PIPE_MTE1, PIPE_M>(p);
                auto a = (__ca__ bfloat16_t *)(uint64_t)((k & 7) * 8192 + p * 4096);
                auto c = (__cc__ float *)(uint64_t)(n * 16 * TileN * 4);
                mad(c, a, (__cb__ bfloat16_t *)b, 16, 128, TileN, 0, false, false, k == 0 && !p);
                if (i + 1 < Count)
                    signal<PIPE_M, PIPE_MTE1>(p);
            }
        }
    }
}
__aicore__ inline void last32(bytes w) {
    // The original 32-column tail uses 20 K=256 contributions.
    pipe_barrier(PIPE_ALL);
    to_l1(B, w, 32 * K * 2, 6);
    order<PIPE_MTE2, PIPE_MTE1>();
    for (int k = 0; k < K / TileK; ++k) {
        const int p = k & 1;
        auto a = (__ca__ uint16_t *)(uint64_t)(p * 8192);
        auto b = (__cb__ uint16_t *)(uint64_t)(p * 16384);
        if (k >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        load_cbuf_to_ca(a, (__cbuf__ uint16_t *)0, 0, k * 16, 1, 16, 1, 1, false);
        load_cbuf_to_cb(b, (__cbuf__ uint16_t *)B, k * 16, 0, 16, 2, K / 16, 2, true);
        order<PIPE_MTE1, PIPE_M>(p);
        mad((__cc__ float *)(16 * 256 * 4), (__ca__ bfloat16_t *)a, (__cb__ bfloat16_t *)b, 16, 256, 32, 0,
            false, false, !k);
        if (k + 2 < K / TileK)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
}
__aicore__ inline void project(bytes x, bytes w, int tile) {
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)0, (__gm__ uint16_t *)x, 0, K * 2, 0, 16, K, 0, false);
    order<PIPE_MTE2, PIPE_MTE1>();
    auto local = w + tile * (Columns * K * 2);
    if (tile != 31)
        blocks<4>(local);
    else {
        blocks<2>(local);
        last32(local + 256 * K * 2);
    }
    order<PIPE_M, PIPE_FIX>();
}
__aicore__ inline void store(__gm__ bfloat16_t *y, int tile) {
    const uint64_t width = tile == 31 ? Last : Columns;
    const uint64_t shape = (uint64_t(Shard) << 32) | (16ULL << 16) | (width << 4);
    constexpr uint64_t mode = (uint64_t)QuantMode_t::F322BF16;
    constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | 16;
    copy_matrix_cc_to_gm(y + tile * Columns, (__cc__ float *)0, shape, ctrl);
}
#endif
} // namespace fast::vocab

// Keep one rank-local Markov matrix in L1 until all seven draws finish.
namespace fast::next {
constexpr int W = 16160, K = 256, Part = 512, Last = W - 31 * Part, Tokens = 7;
static_assert(Last == 288 && Last % 16 == 0);
constexpr int A = Part * K * 2;
constexpr int RankArg = 9;
#ifdef __DAV_CUBE__
template <int Offset> __aicore__ inline void run(args_t args, int tile) {
    int rank = (int)args[Offset];
    int n = tile == 31 ? Last : Part;
    SetLoop3Para();
    set_mte2_nz_para((uint64_t(Part) << 32) | (1ULL << 16) | 1);
    auto matrix = arg<uint16_t>(args, 3) + (rank * W + tile * Part) * K;
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)0, matrix, 0, K * 2, 0, n, K, 0, false);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    auto anchor = arg<int64_t>(args, 1);
    dcci((__gm__ void *)anchor, cache_line_t::SINGLE_CACHE_LINE);
    int token = (int)*(volatile __gm__ int64_t *)anchor;
    for (int t = 0; t < Tokens; ++t) {
        if (!t) {
            const int valid = (unsigned)token < 129280 ? token : 0;
            auto in = arg<uint16_t>(args, 2) + K * valid;
            copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)A, in, 0, 0, 0, 16, K, 0, false);
            order<PIPE_MTE2, PIPE_MTE1>();
        } else
            wait_intra_block(PIPE_MTE1, 16 + 5);
        load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)A, 0, 0, 1, K / 16, 1, 1, false);
        // The entire vocabulary shard stays in L1 for all seven
        // iterations. Split independent columns, never the K reduction.
        constexpr int Panel = 64;
        for (int c = 0; c < n; c += Panel) {
            const int slot = (c / Panel) & 1;
            const int width = n - c < Panel ? n - c : Panel;
            auto b = (__cb__ uint16_t *)(uint64_t)(slot * Panel * K * 2);
            if (c >= 2 * Panel)
                take<PIPE_M, PIPE_MTE1>(slot);
            load_cbuf_to_cb(b, (__cbuf__ uint16_t *)0, c / 16, 0, width / 16, K / 16, Part / 16, width / 16,
                            false);
            order<PIPE_MTE1, PIPE_M>(slot);
            mad((__cc__ float *)(uint64_t)(16 * c * 4), (__ca__ bfloat16_t *)0, (__cb__ bfloat16_t *)b, 16, K,
                width, 0, false, false, true);
            if (c + 2 * Panel < n)
                signal<PIPE_M, PIPE_MTE1>(slot);
        }
        order<PIPE_M, PIPE_FIX>();
        give_result<Part, 1, 0>(0, 0);
        set_intra_block(PIPE_FIX, 2);
    }
    wait_intra_block(PIPE_S, 16 + 6);
}
#endif
} // namespace fast::next
namespace fast::proposals {
#ifdef __DAV_VEC__
constexpr int Hidden = 5120, K = 256, V = 129280, W = V / 8;
constexpr int Weight = 16384, Into = Weight + (Hidden + K) * 4;
__aicore__ inline void zero_row(__ubuf__ float *out) {
    __VEC_SCOPE__ {
        auto alle = pset_b32(PAT_ALL);
        vector_f32 zero;
        vbr(zero, 0.f);
        for (uint16_t i = 0; i < (W + 63) / 64; i++)
            vsts(zero, out, 64 * i, NORM_B32, alle);
    }
}
__aicore__ inline void confidence(__ubuf__ bfloat16_t *row0, __ubuf__ float *weight, __ubuf__ float *out) {
    __VEC_SCOPE__ {
        auto mask = pset_b32(PAT_ALL);
        vector_f32 sum, fp, w, term, total, one;
        vbr(sum, 0.f);
        for (uint16_t i = 0; i < 84; i++) {
            vector_bf16 frag;
            vlds(frag, row0, i * 64, UNPK_B16);
            vcvt(fp, frag, mask, PART_EVEN);
            vlds(w, weight, i * 64, NORM);
            vmul(term, fp, w, mask, MODE_ZEROING);
            vadd(sum, sum, term, mask, MODE_ZEROING);
        }
        vcadd(total, sum, mask, MODE_ZEROING);
        vmuls(total, total, -1.f, mask, MODE_ZEROING);
        vexp(total, total, mask, MODE_ZEROING);
        vadds(total, total, 1.f, mask, MODE_ZEROING);
        vbr(one, 1.f);
        vdiv(total, one, total, mask, MODE_ZEROING);
        vsts(total, out, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}
#endif
} // namespace fast::proposals
