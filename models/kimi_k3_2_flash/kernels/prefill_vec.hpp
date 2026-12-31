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
// Only an MX panel ending between two 16-row boundaries needs
// a padded copy. Aligned input rows are read directly by Cube.
__aicore__ inline void pad_input(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs,
                                 __gm__ uint8_t *pad, __gm__ uint8_t *scales, int count, int height) {
    static_assert(Hidden + 256 <= StateBase);
    auto data = ub<uint8_t>(0);
    auto codes = ub<uint8_t>(Hidden);
    for (int i = 2 * grid.id + grid.lane; i < height; i += grid.workers * 2) {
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
        store(pad + i * Hidden, data, 1, Hidden, Hidden);
        store(scales + i * (Hidden / 32), codes, 1, Hidden / 32, Hidden / 32);
        pipe_barrier(PIPE_ALL);
    }
}

// These unused latent rows are only read by the BF16 projection.
// Zero each lane's contiguous range while Cube starts the first GEMM.
template <int Rows>
__aicore__ inline void pad_latent(Grid grid, __gm__ BF *latent, int count) {
    static_assert((Rows / 2) * Latent * sizeof(BF) <= StateBase);
    int lane = 2 * grid.id + grid.lane, workers = 2 * grid.workers;
    int first = count * lane / workers;
    int rows = count * (lane + 1) / workers - first;
    if (!rows)
        return;
    auto data = ub<uint8_t>(0);
    int vectors = (rows * Latent * sizeof(BF) + 255) / 256;
    __VEC_SCOPE__ {
        vector_u8 zero;
        vbr(zero, uint8_t(0));
        for (uint16_t j = 0; j < static_cast<uint16_t>(vectors); ++j)
            vsts(zero, data, j * 256, NORM_B8, pset_b8(PAT_ALL));
    }
    sync<PIPE_V, PIPE_MTE3>();
    store(latent + first * Latent, (__ubuf__ BF *)data, rows, Latent, Latent);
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

template <int S, int BN> struct RawTile {
    float data[(S + 3) * 2 * DV];
    BF g[S * DK];
    BF beta[S * BN];
};

template <int S> struct Taps {
    BF hist[(S + 3) * 2 * DV];
    float filter[4 * 2 * DV];
    float bias[DK];
    float a[8];
    // One vector of interleaved Q/K normalization factors.
    float factors[64];
};

template <int Heads, int S>
__aicore__ inline void load_taps(__ubuf__ Taps<S> *b, __gm__ float *filter, __gm__ float *a,
                                 __gm__ float *bias, int h) {
    constexpr int P = Heads * DV, Q = Heads * DK;
    load(b->a, a + h, 1, 1, 1);
    load(b->bias, bias + h * DK, 1, DK, DK);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        int width = i == 2 ? DV : DK;
        load(b->filter + i * 4 * DK, filter + i * Q + h * width, 4, width, 2 * P);
    }
}

// Only the first tile needs the incoming history. Later tiles can
// reconstruct their three preceding BF16 rows from the raw projection.
template <int Heads, int S, int BN>
__aicore__ inline void load_raw(__ubuf__ RawTile<S, BN> *b, __ubuf__ Taps<S> *taps,
                                __gm__ float *raw, __gm__ BF *g, __gm__ BF *beta, __gm__ BF *prior,
                                int h, int row, int span) {
    constexpr int P = Heads * DV, Q = Heads * DK;
    load(b->g, g + row * Q + h * DK, span, DK, Q);
    load(b->beta, beta + row * BN, 1, S * BN, S * BN);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        int width = i == 2 ? DV : DK;
        int col = i * Q + h * width;
        auto data = b->data + i * (S + 3) * DK;
        if (row == 0) {
            load(taps->hist + i * (S + 3) * DK, prior + col, 3, width, 2 * P);
            load(data + 3 * width, raw + col, span, width, 2 * P);
        } else {
            load(data, raw + (row - 3) * 2 * P + col, span + 3, width, 2 * P);
        }
    }
}

template <int S, int BN>
__aicore__ inline void transform(__ubuf__ RawTile<S, BN> *src, __ubuf__ Taps<S> *taps,
                                 __ubuf__ BF *qk, __ubuf__ BF *value, __ubuf__ float *qkd,
                                 __ubuf__ float *weight, int h, int row, int span, float scale, float lower) {
    if (row != 0) {
        __VEC_SCOPE__ {
            prior_rows<DK>(src->data, taps->hist);
            prior_rows<DK>(src->data + (S + 3) * DK, taps->hist + (S + 3) * DK);
            prior_rows<DV>(src->data + (S + 3) * DV, taps->hist + (S + 3) * DV);
        }
    }
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        mix<S, DK>(src->data + 3 * DK, taps->hist, taps->filter, qk, span);
        mix<S, DK>(src->data + (S + 6) * DK, taps->hist + (S + 3) * DK, taps->filter + 4 * DK, qk + S * DK, span);
        mix<S, DV>(src->data + (S + 6) * DV, taps->hist + (S + 3) * DV, taps->filter + 4 * DV, value, span);
        prepare<S, BN, false>(qk, src->g, src->beta + h, taps->bias, taps->a, qkd + 2 * S * DK, weight,
                              qkd, nullptr, scale, lower, span, taps->factors);
    }
}

template <int Heads, int S>
__aicore__ inline void store_history(__gm__ BF *history, __ubuf__ Taps<S> *taps, int h, int live) {
    constexpr int P = Heads * DV, Q = Heads * DK;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        int width = i == 2 ? DV : DK;
        auto hist = taps->hist + i * (S + 3) * DK;
        store(history + i * Q + h * width, hist + live * width, 3, width, 2 * P);
    }
}

template <int S, int BN> struct Convolution {
    RawTile<S, BN> src;
    Taps<S> taps;
    BF qkv[S * 2 * DV];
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
    static_assert(Heads == 8);
    constexpr int BN = 16;
    using Block = Convolution<S, BN>;
    static_assert(2 * sizeof(Block) <= StateBase && sizeof(Block) % 32 == 0);
    // A bank is free once MTE3 has exported its previous scan inputs.
    int slot = 0;
    int tiles = (tokens + S - 1) / S;
    for (int job = grid.id * 2 + grid.lane; job < tiles * Heads; job += 2 * grid.workers) {
        int h = job % Heads, row = job / Heads * S;
        int span = scan_span<Heads>(tokens - row < S ? tokens - row : S);
        auto b = ub<Block>((slot % 2) * sizeof(Block));
        auto ev = static_cast<event_t>(slot % 2);
        if (slot >= 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        ++slot;
        load_taps<Heads>(&b->taps, filter, a, bias, h);
        load_raw<Heads>(&b->src, &b->taps, raw, g, beta, previous, h, row, span);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        transform(&b->src, &b->taps, b->qkv, b->qkv + S * DV, b->qkd, b->weight, h, row, span, scale, lower);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if (row + S >= tokens)
            store_history<Heads>(history, &b->taps, h, tokens - row);
        auto dst = qkd + (h * m + row) * 3 * DK;
        if (span == S) {
            store(dst, b->qkd, 1, 3 * S * DK, 3 * S * DK);
        } else {
            constexpr int PitchBytes = S * DK * sizeof(float);
            copy_ubuf_to_gm_align_v2((__gm__ uint8_t *)dst, (__ubuf__ uint8_t *)b->qkd, 0, 3,
                                     span * DK * sizeof(float), 0, PitchBytes, PitchBytes);
        }
        store(v + (h * m + row) * DV, b->qkv + S * DV, 1, span * DV, span * DV);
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
    static_assert(2 * sizeof(Output) + DV * sizeof(float) <= StateBase);
    static_assert(sizeof(Output) % 32 == 0);
    // Assign shorter strips if fewer than one full wave of 64-row
    // strips is live. Each worker owns whole 16-row Wo input blocks.
    static_assert(S % 16 == 0);
    int per_head = grid.workers * 2 / Heads;
    int span = S;
    if (tokens < per_head * S)
        span = (tokens + per_head * 16 - 1) / (per_head * 16) * 16;
    int groups = (tokens + span - 1) / span;
    int first = grid.id * 2 + grid.lane;
    if (first < groups * Heads)
        load(w, norm, 1, DV, DV);
    int slot = 0;
    for (int job = first; job < groups * Heads; job += grid.workers * 2) {
        int h = job % Heads, row = job / Heads * span;
        int live = tokens - row < span ? tokens - row : span;
        auto b = ub<Output>(DV * sizeof(float) + (slot % 2) * sizeof(Output));
        auto ev = static_cast<event_t>(slot % 2);
        if (slot >= 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        ++slot;
        load(b->values, attention + (h * m + row) * DV, live, DV, DV);
        load(b->mix.gate, logits + row * P + h * DV, live, DV, P);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        activate(b->values, &b->mix, w, live, eps);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        store_mx<Heads>(y, ys, &b->mix, row, h, live);
        if (job + 4 * grid.workers < groups * Heads)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
}

// A TP1 worker owns all 128 value rows. Produce the recurrence inputs
// directly in its scan tile instead of exporting them to GM.
template <int S> struct DirectBank {
    RawTile<S, 64> src;
    GateTile<S> gate;
};

template <int S> struct DirectWork {
    Taps<S> taps;
    BF qk[S * 2 * DK];
    float gain[DV];
    union {
        ScanTile<S, DV> tile;
        float state[DV * DK];
    };
};

template <int S>
__aicore__ inline void direct_scan(Grid grid, __gm__ float *raw, __gm__ BF *beta, __gm__ BF *logits,
                                  __gm__ float *filter, __gm__ float *a, __gm__ float *bias,
                                  __gm__ BF *prior, __gm__ BF *history, __gm__ float *initial, __gm__ float *final,
                                  __gm__ float *norm, __gm__ uint8_t *y, __gm__ uint8_t *ys, float scale,
                                  float lower, float eps, int begin, int end, int tokens, bool first, bool last,
                                  int prefix = 0) {
    constexpr int Heads = 64, P = Heads * DV;
    static_assert(DV == 2 * DK && S % 16 == 0);
    using Bank = DirectBank<S>;
    using Work = DirectWork<S>;
    static_assert(sizeof(Bank) % 32 == 0 && 2 * sizeof(Bank) + sizeof(Work) <= StateBase);
    auto work = ub<Work>(2 * sizeof(Bank));
    auto b = &work->tile;
    auto local = ub<float>(StateBase);
    // G and the MX payload both occupy 128 bytes per head and token.
    // Each head consumes its own G tile before overwriting those bytes.
    auto g = (__gm__ BF *)y;
    int stride = grid.workers * 2;
    bool keep = resident_state<Heads>(grid);
    bool commit = !keep || (last && end == tokens);
    for (int h = grid.id * 2 + grid.lane; h < Heads; h += stride) {
        int offset = h * DV * DK;
        if (!keep) {
            auto source = first && begin == 0 ? initial : final;
            load(work->state, source + offset, 1, DV * DK, DV * DK);
            sync<PIPE_MTE2, PIPE_V>();
            __VEC_SCOPE__ {
                transpose_state<false>(work->state, local);
            }
            pipe_barrier(PIPE_ALL);
        }
        load(work->gain, norm, 1, DV, DV);
        load_taps<Heads>(&work->taps, filter, a, bias, h);
        for (int row = begin; row < end; row += S) {
            // MTE3 releases both MX planes. The suffix is disjoint
            // and does not wait for any other worker.
            if (prefix && row == prefix)
                set_intra_block(PIPE_MTE3, OutputTail::Signal);
            int live = end - row < S ? end - row : S;
            int slot = (row / S) % 2;
            auto input = ub<Bank>(slot * sizeof(Bank));
            auto ev = static_cast<event_t>(slot);
            if (row >= begin + 2 * S)
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            load_raw<Heads>(&input->src, &work->taps, raw, g, beta, prior, h, row, live);
            load(input->gate.gate, logits + row * P + h * DV, live, DV, P);
            set_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            transform(&input->src, &work->taps, work->qk, b->v, b->qkd, b->beta, h, row, live, scale, lower);
            __VEC_SCOPE__ {
                mem_bar(VST_VLD);
                advance_columns<S>(b, local, live);
            }
            activate(b->y, &input->gate, work->gain, live, eps);
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            store_mx<Heads>(y, ys, &input->gate, row, h, live);
            if (row + live == tokens)
                store_history<Heads>(history, &work->taps, h, live);
            if (row + 2 * S < end)
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
        if (commit) {
            __VEC_SCOPE__ {
                mem_bar(VST_VLD);
                transpose_state<true>(work->state, local);
            }
            sync<PIPE_V, PIPE_MTE3>();
            store(final + offset, work->state, 1, DV * DK, DV * DK);
        }
        // The caller drains the final task at its stage boundary.
        if (h + stride < Heads)
            pipe_barrier(PIPE_ALL);
    }
}
} // namespace prompt
