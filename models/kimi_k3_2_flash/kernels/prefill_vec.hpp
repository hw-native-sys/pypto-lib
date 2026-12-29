// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "prefill_scan.hpp"

namespace prompt {
// Only the final partial panel needs staging. All other MX payloads
// and exponent rows go directly to Cube in the caller's layout.
template <int Rows>
__aicore__ inline void pad_panel(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs,
                                 __gm__ uint8_t *pad, __gm__ uint8_t *scales,
                                 __gm__ BF *latent, int count) {
    auto data = ub<uint8_t>(0);
    auto codes = ub<uint8_t>(Hidden);
    for (int i = 2 * grid.id + grid.lane; i < Rows; i += grid.workers * 2) {
        if (i < count) {
            load(data, x + i * Hidden, 1, Hidden, Hidden);
            load(codes, xs + i * (Hidden / 32), 1, Hidden / 32, Hidden / 32);
            sync<PIPE_MTE2, PIPE_MTE3>();
        } else {
            __VEC_SCOPE__ {
                vector_u8 zero;
                vbr(zero, (uint8_t)0);
                for (uint16_t j = 0; j < static_cast<uint16_t>(Hidden / 256 + 1); ++j)
                    vsts(zero, data, j * 256, NORM_B8, pset_b8(PAT_ALL));
            }
            sync<PIPE_V, PIPE_MTE3>();
        }
        if (count <= Rows / 2 && i >= Rows / 2) {
            // The last half-panel is absent. Preserve zero-padded
            // latent output without executing another projection.
            store(latent + i * Latent, (__ubuf__ BF *)data, 1, Latent, Latent);
        } else {
            store(pad + i * Hidden, data, 1, Hidden, Hidden);
            store(scales + i * (Hidden / 32), codes, 1, Hidden / 32, Hidden / 32);
        }
        pipe_barrier(PIPE_ALL);
    }
}

template <int Width>
__simd_callee__ inline void prior_rows(__ubuf__ float *raw, __ubuf__ BF *hist) {
    auto all = pset_b32(PAT_ALL);
#pragma unroll
    for (uint16_t j = 0; j < 3 * Width / 64; ++j) {
        vector_f32 x;
        vector_bf16 bf;
        vlds(x, raw, j * 64, NORM);
        vcvt(bf, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(bf, hist, j * 64, PK_B32, all);
    }
}

template <int S, int BN> struct Convolution {
    float data[(S + 3) * 2 * DV];
    BF hist[(S + 3) * 2 * DV];
    float filter[4 * 2 * DV];
    BF qkv[S * 2 * DV];
    BF g[S * DK];
    BF beta[S * BN];
    float bias[DK];
    float a[8];
    float qkd[3 * S * DK];
    float weight[S];
};

// Q, K, decay and V are head-major for the state loop. A final partial
// tile may compute padded taps, but exports exactly the last three live rows.
template <int Heads, int S>
__aicore__ inline void convolve(Grid grid, __gm__ float *raw, __gm__ BF *g, __gm__ BF *beta,
                                 __gm__ float *filter, __gm__ float *a, __gm__ float *bias,
                                 __gm__ BF *previous, __gm__ BF *history, __gm__ float *qkd, __gm__ BF *v,
                                 __gm__ float *weight, int m, int tokens, float scale, float lower) {
    constexpr int P = Heads * DV, Q = Heads * DK, BN = Heads < 16 ? 16 : Heads;
    using Block = Convolution<S, BN>;
    static_assert(2 * sizeof(Block) <= 248 * 1024 && sizeof(Block) % 32 == 0);
    // A bank is free once MTE3 has exported its previous scan inputs.
    int slot = 0;
    int tiles = (tokens + S - 1) / S;
    for (int job = grid.id * 2 + grid.lane; job < tiles * Heads; job += 2 * grid.workers) {
        int h = job % Heads, row = job / Heads * S;
        auto b = ub<Block>((slot % 2) * sizeof(Block));
        auto ev = static_cast<event_t>(slot % 2);
        if (slot >= 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        ++slot;
        load(b->a, a + h, 1, 1, 1);
        load(b->bias, bias + h * DK, 1, DK, DK);
        load(b->g, g + row * Q + h * DK, S, DK, Q);
        load(b->beta, beta + row * BN, 1, S * BN, S * BN);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int width = i == 2 ? DV : DK;
            int col = i * Q + h * width;
            auto data = b->data + i * (S + 3) * DK;
            load(b->filter + i * 4 * DK, filter + col, 4, width, 2 * P);
            if (row == 0) {
                load(b->hist + i * (S + 3) * DK, previous + col, 3, width, 2 * P);
                load(data + 3 * width, raw + col, S, width, 2 * P);
            } else {
                load(data, raw + (row - 3) * 2 * P + col, S + 3, width, 2 * P);
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (row != 0) {
            __VEC_SCOPE__ {
                prior_rows<DK>(b->data, b->hist);
                prior_rows<DK>(b->data + (S + 3) * DK, b->hist + (S + 3) * DK);
                prior_rows<DV>(b->data + (S + 3) * DV, b->hist + (S + 3) * DV);
            }
        }
        __VEC_SCOPE__ {
            mem_bar(VST_VLD);
            mix<S, DK>(b->data + 3 * DK, b->hist, b->filter, b->qkv);
            mix<S, DK>(b->data + (S + 6) * DK, b->hist + (S + 3) * DK, b->filter + 4 * DK, b->qkv + S * DK);
            mix<S, DV>(b->data + (S + 6) * DV, b->hist + (S + 3) * DV, b->filter + 4 * DV, b->qkv + S * DV);
            prepare<S, BN, false>(b->qkv, b->g, b->beta + h, b->bias, b->a, b->qkd + 2 * S * DK, b->weight,
                                  b->qkd, nullptr, scale, lower);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if (row + S >= tokens) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                int width = i == 2 ? DV : DK;
                auto hist = b->hist + i * (S + 3) * DK;
                store(history + i * Q + h * width, hist + (tokens - row) * width, 3, width, 2 * P);
            }
        }
        store(qkd + (h * m + row) * (3 * DK), b->qkd, 1, S * 3 * DK, S * 3 * DK);
        store(v + (h * m + row) * DV, b->qkv + S * DV, 1, S * DV, S * DV);
        store(weight + h * m + row, b->weight, 1, S, S);
        if (job + 4 * grid.workers < tiles * Heads)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}

template <int Heads, int S>
__aicore__ inline void gate(Grid grid, __gm__ float *attention, __gm__ BF *logits, __gm__ float *norm,
                            __gm__ uint8_t *y, __gm__ uint8_t *ys, int m, int tokens, float eps) {
    constexpr int P = Heads * DV;
    struct Output {
        float values[S * DV];
        GateTile<S> mix;
    };
    auto w = ub<float>(0);
    static_assert(2 * sizeof(Output) + DV * sizeof(float) <= 248 * 1024);
    static_assert(sizeof(Output) % 32 == 0);
    load(w, norm, 1, DV, DV);
    int groups = (tokens + S - 1) / S;
    int slot = 0;
    for (int job = grid.id * 2 + grid.lane; job < groups * Heads; job += grid.workers * 2) {
        int h = job % Heads, row = job / Heads * S;
        int live = tokens - row < S ? tokens - row : S;
        auto b = ub<Output>(DV * sizeof(float) + (slot % 2) * sizeof(Output));
        auto ev = static_cast<event_t>(slot % 2);
        if (slot >= 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        ++slot;
        load(b->values, attention + (h * m + row) * DV, live, DV, DV);
        load(b->mix.gate, logits + row * P + h * DV, S, DV, P);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        activate(b->values, &b->mix, w, live, eps);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        store_mx<Heads>(y, ys, &b->mix, row, h);
        if (job + 4 * grid.workers < groups * Heads)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}
} // namespace prompt
