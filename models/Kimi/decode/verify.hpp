// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "config.hpp"

// One wave handles two tiles of 128 or 256 rows. The two ring slots
// alternate between producing and consuming the projected rows.
constexpr int FullGrid = 32;
constexpr int Wave = 2, RingRows = 2 * Wave * M;
constexpr int InputTiles = 4 * P / (2 * D) + 2, OutputTiles = Hidden / 128, LastTiles = Hidden / 256;
static_assert(P % (2 * D) == 0 && Hidden % (2 * D) == 0);

#ifdef __DAV_VEC__
#include "recurrent.hpp"

// Round the gate once after adding its two FP32 contributions.
__aicore__ inline void combine_gate(__ubuf__ float *a, __ubuf__ float *b, __ubuf__ BF *go) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t t = 0; t < static_cast<uint16_t>(S * D / 64); ++t) {
            vector_f32 l, h, val;
            vector_bf16 dst;
            vlds(l, a, t * 64, NORM);
            vlds(h, b, t * 64, NORM);
            vadd(val, l, h, all, MODE_ZEROING);
            vcvt(dst, val, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(dst, go, t * 64, PK_B32, all);
        }
    }
}

// Three depthwise filters use BF16 history. Only the current tap
// consumes the unrounded projection. The next history includes raw QKV.
template <bool Partial>
__aicore__ inline void mix(__ubuf__ float *x, __ubuf__ BF *hist, __ubuf__ BF *f, __ubuf__ BF *out,
                           __ubuf__ float *other) {
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        vector_f32 one;
        vbr(one, 1.f);
        for (uint16_t z = 0; z < 3; ++z) {
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_f32 a, b0, c, w[4];
                vector_bf16 a16, b16, c16;
                vlds(a16, hist, z * D + j * 64, UNPK_B16);
                vlds(b16, hist, (3 + z) * D + j * 64, UNPK_B16);
                vlds(c16, hist, (6 + z) * D + j * 64, UNPK_B16);
                vcvt(a, a16, all, PART_EVEN);
                vcvt(b0, b16, all, PART_EVEN);
                vcvt(c, c16, all, PART_EVEN);
#pragma unroll
                for (uint16_t i = 0; i < 4; ++i) {
                    vector_bf16 w16;
                    vlds(w16, f, (z * 4 + i) * D + j * 64, UNPK_B16);
                    vcvt(w[i], w16, all, PART_EVEN);
                }
                for (uint16_t t = 0; t < static_cast<uint16_t>(S); ++t) {
                    vector_f32 cur, left, right, y, exp;
                    vector_bf16 rounded, act;
                    vlds(cur, x, (t * 3 + z) * D + j * 64, NORM);
                    if constexpr (Partial) {
                        vector_f32 second;
                        vlds(second, other, (t * 3 + z) * D + j * 64, NORM);
                        vadd(cur, cur, second, all, MODE_ZEROING);
                    }
                    vmul(left, a, w[0], all, MODE_ZEROING);
                    vmula(left, b0, w[1], all);
                    vmul(right, c, w[2], all, MODE_ZEROING);
                    vmula(right, cur, w[3], all);
                    vadd(y, left, right, all, MODE_ZEROING);
                    vmuls(exp, y, -1.f, all, MODE_ZEROING);
                    vexp(exp, exp, all, MODE_ZEROING);
                    vadd(exp, exp, one, all, MODE_ZEROING);
                    vdiv(y, y, exp, all, MODE_ZEROING);
                    vcvt(act, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(act, out, (z * S + t) * D + j * 64, PK_B32, all);
                    vcvt(rounded, cur, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(rounded, hist, ((t + 3) * 3 + z) * D + j * 64, PK_B32, all);
                    a = b0;
                    b0 = c;
                    vcvt(c, rounded, all, PART_EVEN);
                }
            }
        }
    }
}
__aicore__ inline void gate_output(__ubuf__ float *value, __ubuf__ BF *g, __ubuf__ float *w, __ubuf__ BF *y,
                                   float eps) {
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        vector_f32 one;
        vbr(one, 1.f);
        for (uint16_t r = 0; r < static_cast<uint16_t>(S); ++r) {
            vector_f32 a[2], sq, sum, inv;
            vlds(a[0], value, r * D, NORM);
            vlds(a[1], value, r * D + 64, NORM);
            vmul(sq, a[0], a[0], all, MODE_ZEROING);
            vmula(sq, a[1], a[1], all);
            vcadd(sum, sq, all, MODE_ZEROING);
            vdup(inv, sum, all, POS_LOWEST, MODE_ZEROING);
            vmuls(inv, inv, 1.f / D, all, MODE_ZEROING);
            vadds(inv, inv, eps, all, MODE_ZEROING);
            vsqrt(inv, inv, all, MODE_ZEROING);
            vdiv(inv, one, inv, all, MODE_ZEROING);
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_bf16 gr, packed;
                vector_f32 logits, gamma;
                vlds(gr, g, r * D + j * 64, UNPK_B16);
                vlds(gamma, w, j * 64, NORM);
                vcvt(logits, gr, all, PART_EVEN);
                vmuls(logits, logits, -1.f, all, MODE_ZEROING);
                vexp(logits, logits, all, MODE_ZEROING);
                vadd(logits, logits, one, all, MODE_ZEROING);
                vmul(a[j], a[j], inv, all, MODE_ZEROING);
                vmul(a[j], a[j], gamma, all, MODE_ZEROING);
                vdiv(a[j], a[j], logits, all, MODE_ZEROING);
                vcvt(packed, a[j], all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(packed, y, r * D + j * 64, PK_B32, all);
            }
        }
    }
}

// At startup, the Cube cores own all the input GEMMs. The Vector
// subblocks can fetch the first checkpoint before those GEMMs complete.
template <bool Prepare>
__aicore__ inline void vector_wave(Grid grid, int first, int count, int capacity, __gm__ float *raw, __gm__ BF *filter,
                                   __gm__ BF *pool, __gm__ int *ids, __gm__ int *accepted, __gm__ BF *g,
                                   __gm__ BF *beta, __gm__ float *log_a, __gm__ float *bias, __gm__ float *state,
                                   __gm__ half *u, __gm__ half *key, __gm__ float *decay, __gm__ BF *gate,
                                   __gm__ float *norm, __gm__ BF *gated, float lower, float eps, int ring_rows,
                                   int skip = 0, int limit = 0) {
    // A single worker owns a complete (request, head). Two private
    // 120 KiB regions let it load the next checkpoint during the scan.
    constexpr int N = 120 * 1024;
    static_assert(2 * N + D * sizeof(float) <= 248 * 1024);
    int worker = grid.id * 2 + grid.lane;
    int workers = grid.workers * 2;
    auto gain = ub<float>(2 * N);
    if constexpr (Prepare)
        load(gain, norm, 1, D, D);
    // At R=1 both checkpoint banks fit and no next wave needs a prefetch.
    int resident = capacity == TP ? 2 : 1;
    int tasks = Prepare && count * H > resident * workers ? resident * workers : count * H;
    if (limit)
        tasks = limit;
    for (int task = worker; task < tasks; task += workers) {
        int batch = first + (skip + task) / H, head = (skip + task) % H;
        int slot = ids[batch], n = accepted[batch];
        bool live = slot > 0 && slot <= capacity && n >= 0 && n <= S;
        int row = batch * S;
        int local = row % ring_rows;
        int off = local * P + head * D;
        int record = row * P + head * D;
        // A split scan must resume in the bank used by its initial prefetch.
        int bank = ((task + skip) / workers) & 1;
        int base = bank * N;
        auto ev = static_cast<event_t>(bank);
        // The first 64 KiB hold the FP32 checkpoint in [Dv,Dk] order.
        auto st = ub<float>(base);
        auto x = ub<float>(base + 65536);
        auto hist = ub<BF>(base + 77824);
        auto f = ub<BF>(base + 86272);
        auto go = ub<BF>(base + 89344);
        auto raw_g = ub<BF>(base + 91392);
        auto br = ub<BF>(base + 93440);
        auto alpha = ub<float>(base + 93696);
        auto dt = ub<float>(base + 93728);
        auto weight = ub<float>(base + 94240);
        auto qkv = ub<BF>(base + 94272);
        auto qn = ub<float>(base + 100416);
        auto kn = ub<float>(base + 104512);
        auto d = ub<float>(base + 108608);
        auto u_values = ub<float>(base + 112704);
        auto attention = u_values + S * D;
        // ShortConv has consumed the raw projection before these writes.
        // Reuse its 12 KiB for the two replay outputs and the dot products.
        auto out = ub<BF>(base + 69632);
        auto up = ub<half>(base + 67584);
        auto kp = ub<half>(base + 65536);
        if (task >= workers * 2)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if (Prepare || first != 0 || task + skip >= resident * workers) {
            load(st, state + (batch * H + head) * D * D, 1, D * D, D * D);
            load(alpha, log_a + head, 1, 1, 1);
            load(dt, bias + head * D, 1, D, D);
            if (live) {
                int start = n > 0 ? n - 1 : 0;
                load(hist, pool + ((slot * (S + 2) + start) * 3) * P + head * D, 9, D, P);
                load(f, filter + head * 4 * D, 3, 4 * D, 4 * P);
            }
        }
        if constexpr (Prepare)
            continue;
        // For R=1, stage the second QKV partial in the 12 KiB used
        // later by normalized Q, normalized K and decay. Stage both
        // gate partials in the 8 KiB used later for state projections.
        static_assert(100416 + 3 * S * D * sizeof(float) == 112704);
        static_assert(112704 + 2 * S * D * sizeof(float) <= 120896);
        const bool partial = capacity == TP;
        if (partial) {
            load(u_values, (__gm__ float *)gate + off, S, D, P);
            load(attention, (__gm__ float *)(beta + M * 16) + off, S, D, P);
            if (live)
                load(qn, (__gm__ float *)(g - M * 6 * P) + local * 3 * P + head * D, 3 * S, D, P);
        } else
            load(go, gate + off, S, D, P);
        load(raw_g, g + off, S, D, P);
        load(br, beta + local * 16, 1, S * 16, S * 16);
        if (live)
            load(x, raw + local * 3 * P + head * D, 3 * S, D, P);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (partial)
            combine_gate(u_values, attention, go);
        if (live) {
            if (partial)
                mix<true>(x, hist, f, qkv, qn);
            else
                mix<false>(x, hist, f, qkv, nullptr);
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            store(pool + slot * (S + 2) * 3 * P + head * D, hist + 3 * D, (S + 2) * 3, D, P);
        } else {
            __VEC_SCOPE__ {
                vector_u16 zero;
                vbr(zero, (uint16_t)0);
                for (uint16_t i = 0; i < static_cast<uint16_t>(3 * S); ++i)
                    vsts(zero, (__ubuf__ uint16_t *)qkv, i * D, NORM_B16, pset_b16(PAT_ALL));
            }
        }
        gates<16>(raw_g, br + head, dt, alpha, d, weight, S, lower);
        normalize(qkv, qn, S, 0.08838834764831845f);
        normalize<true>(qkv + S * D, kn, S, 1.f, kp);
        // K and Q dot products reuse the contiguous 8 KiB projection
        // buffers. The two 8 x 8 coefficient matrices fit in the slot tail.
        auto weighted = ub<float>(base + 69632);
        auto kk = ub<float>(base + 120896);
        auto kq = ub<float>(base + 121152);
        static_assert(121152 + S * S * sizeof(float) <= N);
        coefficients(qn, kn, d, weighted, kk, kq);
        project_state(st, weighted, u_values);
        triangular_solve(u_values, kk, kq, weight, qkv + 2 * S * D, up);
        gate_output(attention, go, gain, out, eps);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        store(gated + off, out, S, D, P);
        store(u + record, up, S, D, P);
        store(key + record, kp, S, D, P);
        store(decay + record, d, S, D, P);
        if (task + 2 * workers < tasks)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}
#elif defined(__DAV_CUBE__)
#include "projection.hpp"

// For unsplit startup tiles, distribute Q, K, V and the gate over
// seven workers each. One row block uses 6 x 112 + 96 columns.
// With two row blocks, the first six jobs each cover twice the
// columns and half the rows. The last job uses all rows.
constexpr int PanelWorkers = 7;
constexpr int ProjectionWorkers = 4 * PanelWorkers;
constexpr int InputWorkers = ProjectionWorkers + 4;
static_assert(InputWorkers == FullGrid);
static_assert(P == (PanelWorkers - 1) * 112 + 96);

template <int Rows, class T>
__aicore__ inline void input_panel(__gm__ BF *in, __gm__ BF *w, __gm__ T *out, int width, int id, int reuse) {
    int unit = id / PanelWorkers, panel = id % PanelWorkers;
    if (panel == PanelWorkers - 1) {
        int col = unit * P + 6 * 112;
        project_input<96, Rows>(in, w + col * 16, out + col, width, 0, reuse);
    } else if constexpr (Rows == 2 * M) {
        int row = (panel % 2) * (Rows / 2);
        int col = unit * P + (panel / 2) * 224;
        project_input<224, Rows / 2>(in + row * Hidden, w + col * 16, out + col + row * width, width, 0, reuse);
    } else {
        int col = unit * P + panel * 112;
        project_input<112, Rows>(in, w + col * 16, out + col, width, 0, reuse);
    }
}

template <int Rows>
__aicore__ inline void full_input(__gm__ BF *x, __gm__ BF *wqkv, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbeta,
                                  __gm__ BF *wg, __gm__ float *raw, __gm__ BF *g, __gm__ BF *beta, __gm__ BF *gate,
                                  int first, int lane, int reuse = 0) {
    static_assert(Rows == M || Rows == 2 * M);
    constexpr int Part = Rows / 2;
    int row = first * M, workspace = row % RingRows;
    if (lane < 3 * PanelWorkers) {
        input_panel<Rows>(x + row * Hidden, wqkv, raw + workspace * 3 * P, 3 * P, lane, reuse);
    } else if (lane < ProjectionWorkers) {
        input_panel<Rows>(x + row * Hidden, wg, gate + workspace * P, P, lane - 3 * PanelWorkers, reuse);
    } else {
        row += (lane % 2) * Part;
        workspace = row % RingRows;
        if (lane < ProjectionWorkers + 2) {
            project_input<D, Part, true, BF>(x + row * Hidden, wa, nullptr, D, 0, 0, wb);
            decay_b<Part>(g + workspace * P);
        } else
            project_input<16, Part>(x + row * Hidden, wbeta, beta + workspace * 16, 16, 0);
    }
}

// The two initial tall input panels use 16 workers each. Eleven handle
// full QKV strips, four handle the gate, and one finishes QKV, decay and beta.
template <int Height>
__aicore__ inline void expanded_input(__gm__ BF *x, __gm__ BF *wqkv, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbeta,
                                      __gm__ BF *wg, __gm__ float *raw, __gm__ BF *g, __gm__ BF *beta,
                                      __gm__ BF *gate, int first, int lane, bool more) {
    int row = (first + lane % 2) * Height;
    int local = row % (4 * Height);
    auto in = x + row * Hidden;
    int tile = lane / 2;
    // The first 12 column jobs keep the same row assignment when
    // the steady wave switches to 256-column weight strips.
    int reuse = first == 0 ? ReadAhead : FromL1 | (more && tile < 12 ? NextX : 0);
    constexpr int end = 11 * 208;
    static_assert(end + 16 == 3 * P && 4 * 192 == P);
    if (tile < 11) {
        project_input<208, Height>(in, wqkv, raw + local * 3 * P, 3 * P, tile, reuse);
    } else if (tile < 15)
        project_input<192, Height>(in, wg, gate + local * P, P, tile - 11, reuse);
    else {
        // Issue the last 16 QKV columns alongside beta and A with the same activation tile.
        project_input<D + 32, Height, true, BF>(in, wa, nullptr, D + 32, 0, 0, wb, wbeta, beta + local * 16,
                                                wqkv + end * 16, raw + local * 3 * P + end);
        decay_b<Height>(g + local * P);
    }
}

// Give each adjacent pair of logical jobs half of K and the same
// output columns. The two results occupy disjoint FP32 buffers.
// A worker may own several jobs on a smaller device partition.
__aicore__ inline void split_input(__gm__ BF *x, __gm__ BF *wqkv, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbeta,
                                   __gm__ BF *wg, __gm__ float *raw, __gm__ BF *g, __gm__ BF *beta, __gm__ BF *gate,
                                   __gm__ BF *out, int slot) {
    if (slot >= ProjectionWorkers) {
        // Four disjoint row strips reuse the same input for decay and beta.
        constexpr int Part = M / (InputWorkers - ProjectionWorkers);
        int row = (slot - ProjectionWorkers) * Part;
        project_input<D + 16, Part, true, BF>(x + row * Hidden, wa, nullptr, D + 16, 0, 0, wb, wbeta,
                                              beta + row * 16);
        decay_b<Part>(g + row * P);
        return;
    }
    static_assert(Hidden % 2 == 0 && 10 * 208 + 224 == 3 * P && 3 * 256 == P);
    constexpr int KPart = Hidden / 2;
    int tile = slot / 2;
    int k = (slot % 2) * KPart;
    auto xin = x + k;
    auto q = k ? (__gm__ float *)out : raw;
    auto o = (__gm__ float *)(k ? beta + M * 16 : gate);
    if (tile < 10)
        project_input<208, M, false, float, KPart>(xin, wqkv + k * 3 * P, q, 3 * P, tile);
    else if (tile == 10)
        project_input<224, M, false, float, KPart>(xin, wqkv + k * 3 * P + 10 * 208 * 16, q + 10 * 208, 3 * P, 0);
    else
        project_input<256, M, false, float, KPart>(xin, wg + k * P, o, P, tile - 11);
}

template <int Cols, int Height = M, int Window = 2 * Wave * Height>
__aicore__ inline void input_tile(__gm__ BF *x, __gm__ BF *wqkv, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbeta,
                                  __gm__ BF *wg, __gm__ float *raw, __gm__ BF *g, __gm__ BF *beta, __gm__ BF *gate,
                                  int first, int job, int reuse = 0) {
    constexpr int QKV = 3 * P / Cols, Side = P / Cols, Tiles = QKV + Side + 2;
    int tile = job % Tiles, row = (first + job / Tiles) * Height;
    auto in = x + row * Hidden;
    int local = row % Window;
    if (tile < QKV)
        project_input<Cols, Height>(in, wqkv, raw + local * 3 * P, 3 * P, tile, reuse);
    else if (tile < QKV + Side)
        project_input<Cols, Height>(in, wg, gate + local * P, P, tile - QKV, reuse);
    else if (tile == QKV + Side) {
        // Reserve the last job in this group for the preceding output.
        project_input<D + 16, Height, true, BF>(in, wa, nullptr, D + 16, 0, 0, wb, wbeta, beta + local * 16);
        decay_b<Height>(g + local * P);
    }
}

// One new input overlaps two earlier Wo panels. They always have
// full height, even when the remaining input has only half as many rows.
template <int Rows, int Height>
__aicore__ inline void mixed_projection(__gm__ BF *x, __gm__ BF *wqkv, __gm__ BF *wa, __gm__ BF *wb,
                                        __gm__ BF *wbeta, __gm__ BF *wg, __gm__ float *raw, __gm__ BF *g,
                                        __gm__ BF *beta, __gm__ BF *gate, __gm__ BF *gated, __gm__ BF *wo,
                                        __gm__ BF *out, int input, int output, int id) {
    constexpr int Window = 2 * Wave * Height;
    // A half-height input can cover more columns per worker. Give
    // the two earlier Wo tiles the remaining workers in equal shares.
    constexpr int Jobs = Rows == Height ? 5 : 4;
    constexpr int QKV = 3 * Jobs, Side = Jobs, Inputs = QKV + Side + 2;
    constexpr int Strips = (FullGrid - Inputs) / Wave;
    constexpr int Thin = P / (16 * Jobs) * 16;
    constexpr int Extra = P / 16 % Jobs;
    constexpr int Broad = Thin + (Extra ? 16 : 0);
    static_assert(Extra * Broad + (Jobs - Extra) * Thin == P && Inputs + Strips * Wave == FullGrid);
    if (id < Inputs) {
        auto in = x + input * Height * Hidden;
        int local = input * Height % Window;
        if (id < QKV + Side) {
            int slab = id % Jobs;
            int col = slab * Thin + (slab < Extra ? slab : Extra) * 16;
            if (id < QKV) {
                col += id / Jobs * P;
                auto dest = raw + local * 3 * P + col;
                if (slab < Extra)
                    project_input<Broad, Rows>(in, wqkv + col * 16, dest, 3 * P, 0);
                else
                    project_input<Thin, Rows>(in, wqkv + col * 16, dest, 3 * P, 0);
            } else {
                auto dest = gate + local * P + col;
                if (slab < Extra)
                    project_input<Broad, Rows>(in, wg + col * 16, dest, P, 0);
                else
                    project_input<Thin, Rows>(in, wg + col * 16, dest, P, 0);
            }
        } else {
            // Share X between decay and beta. Each of the two
            // remaining input workers projects half the live rows.
            constexpr int Part = Rows / 2;
            int offset = (id - QKV - Side) * Part;
            project_input<D + 16, Part, true, BF>(in + offset * Hidden, wa, nullptr, D + 16, 0, 0, wb, wbeta,
                                                    beta + (local + offset) * 16);
            decay_b<Part>(g + (local + offset) * P);
        }
    } else {
        // Keep a single gated tile in L1 for each contiguous strip.
        int rank = id - Inputs;
        int row = (output + rank % Wave) * Height;
        int first = rank / Wave * OutputTiles / Strips;
        int end = (rank / Wave + 1) * OutputTiles / Strips;
        output_strip<Height>(gated + (row % Window) * P, wo, out + row * Hidden, first, end - first);
    }
}
#endif

// Arrive from both Vector subblocks, synchronize all Cube workers and
// then let the subblocks advance. Idle workers participate in each barrier.
__aicore__ inline void barrier() {
    pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
    wait_intra_block(PIPE_S, 0);
    wait_intra_block(PIPE_S, 16);
    ffts_cross_core_sync(PIPE_FIX, (1u << 8) | 1u);
    wait_flag_dev(PIPE_S, 1);
    set_intra_block(PIPE_S, 2);
    set_intra_block(PIPE_S, 18);
#elif defined(__DAV_VEC__)
    set_intra_block(PIPE_MTE3, 0);
    wait_intra_block(PIPE_S, 2);
#endif
}

__aicore__ inline void compute_verify(Grid grid,
    __gm__ BF *x, __gm__ BF *wqkv, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbeta, __gm__ BF *wg,
    __gm__ float *norm, __gm__ BF *wo, __gm__ BF *filter, __gm__ BF *pool, __gm__ float *state, __gm__ half *u,
    __gm__ half *k, __gm__ float *d_out, __gm__ int32_t *ids, __gm__ int32_t *accepted, __gm__ float *a_log,
    __gm__ float *bias, __gm__ BF *out, __gm__ BF *scratch, float lower, float eps, int groups) {

    // Only the final tile may have 128 rows on a 256-row grid.
    const int requests = groups * TP;
    const bool full_waves = groups >= 8 && groups % (2 * Wave) == 0;
    // An even number of 128-row waves packs into half as many 256-row
    // waves, including a single 128-row panel at the end.
    const int narrow_waves = (groups + Wave - 1) / Wave;
    const bool paired = groups >= 4 * Wave && narrow_waves % 2 == 0;
    const bool tall = grid.workers == FullGrid && (paired || groups > 16);
    const int factor = tall ? 2 : 1;
    const int height = M * factor, ring_rows = 2 * Wave * height;
    const int short_tail = groups % factor;
    groups = (groups + factor - 1) / factor;
    const int complete = groups - short_tail;
    int rows = groups * height < ring_rows ? groups * height : ring_rows;
    auto raw = (__gm__ float *)scratch;
    // For R=1 the output buffer can stage data until the final phase.
    // Scratch holds the first QKV and gate partials and the gated result.
    // Out holds the remaining partials, decay and beta until Vector finishes.
    const bool two_parts = groups == 1;
    static_assert(9 * P + 16 <= Hidden);
    auto g = (two_parts ? out : scratch) + rows * 6 * P;
    auto beta = g + rows * P;
    auto gate = two_parts ? scratch + rows * 6 * P : beta + rows * 16;
    auto gated = gate + (two_parts ? 2 : 1) * rows * P;
    int workers = grid.workers;
    int id = grid.id;
    int rounds = (groups + Wave - 1) / Wave;
    // The penultimate phase starts O for complete rows while the
    // remaining request heads finish on Vector. Keep their original
    // request indices even when the split falls inside a head group.
    const bool drain = workers == FullGrid && (full_waves || groups <= Wave);
    const int last_groups = two_parts ? 1 : Wave;
    const int cut = two_parts ? 2 * FullGrid : 128 * factor;
    static_assert(128 % (FullGrid * 2) == 0 && 128 * S >= 160 * H);
    static_assert(160 + 96 == Wave * M);
    const int stages = rounds + 2 + int(drain);
    // Cube reads the previous gated output and prepares the next input
    // while Vector scans the current wave. Finish with the output-only stages.
    for (int wave = 0; wave < stages; ++wave) {
        int input = wave * Wave;
        int current = input - Wave;
        int output = wave == rounds + 2 ? groups - last_groups : current - Wave;
#ifdef __DAV_CUBE__
        int active = input >= groups ? 0 : (groups - input < Wave ? groups - input : Wave);
        // Split wide panels when both halves have an available worker.
        bool split = active * InputTiles * 2 <= workers;
        constexpr int SplitTiles = 4 * H + 2;
        int tasks = active * (split ? SplitTiles : InputTiles);
        // Adjacent workers read one weight panel for the two different row groups.
        int rank_id = tall && output >= 0 && active == Wave && id < tasks ? (id % 2) * InputTiles + id / 2 : id;
        int job = rank_id;
        // Use the extra Cube workers only when they have no simultaneous output.
        bool mixed = workers == FullGrid && active == 1 && output >= 0;
        if (mixed) {
            if (!tall)
                mixed_projection<M, M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, gated, wo, out,
                                       input, output, id);
            else if (short_tail)
                mixed_projection<M, 2 * M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, gated, wo, out,
                                           input, output, id);
            else
                mixed_projection<2 * M, 2 * M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, gated, wo, out,
                                               input, output, id);
        } else if (two_parts && wave == 0) {
            for (int slot = id; slot < InputWorkers; slot += workers)
                split_input(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, out, slot);
        } else if (output < 0 && workers == FullGrid && active == 2 && tall) {
            // The next L1 prefetch needs two complete 256-row panels.
            expanded_input<2 * M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, input, id, complete >= 3 * Wave);
        } else if (!tall && output < 0 && workers == InputWorkers && active > 0) {
            if (active == 1)
                full_input<M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, input, id);
            else
                full_input<2 * M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, input, id,
                                  groups >= 4 ? (wave == 0 ? ReadAhead : FromL1) : 0);
        } else {
            for (; job < tasks; job += workers) {
                if (short_tail && input + active == groups && (split || job >= InputTiles)) {
                    // Address the final half tile in units of M, keeping
                    // the full ring pitch and avoiding the L1 look-ahead.
                    if (split)
                        input_tile<D, M, 4 * Wave * M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate,
                                                       complete * 2, job);
                    else
                        input_tile<2 * D, M, 4 * Wave * M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate,
                                                           complete * 2, job - InputTiles);
                } else if (tall && split)
                    input_tile<D, 2 * M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, input, job);
                else if (tall)
                    input_tile<2 * D, 2 * M>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, input, job,
                                             (input + Wave > complete ? 0 : (wave > 2 ? FromL1 : PreviousX)) |
                                                 (input + 2 * Wave <= complete ? ReadAhead : 0));
                else if (split)
                    input_tile<D>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, input, job);
                else
                    input_tile<2 * D>(x, wqkv, wa, wb, wbeta, wg, raw, g, beta, gate, input, job);
            }
        }
        if (output >= 0 && !mixed) {
            int count = groups - output < Wave ? groups - output : Wave;
            int total = count * OutputTiles;

            // With enough spare workers, stream groups of adjacent output
            // columns. Share the activation read for decay and beta.
            int extra = workers - tasks;
            if (active > 0 && active == count && !split && extra >= active * 2) {
                // Split the previous output between the narrow projection
                // worker, the reserved job and the spare Cube workers.
                constexpr int ForDecay = 2, ForOutput = 18;
                constexpr int Begin = ForDecay + ForOutput;
                constexpr int Left = OutputTiles - Begin;
                static_assert(Left > 0);

                int group = 0, column = 0, length = 0;
                if (rank_id < tasks) {
                    group = rank_id / InputTiles;
                    int tile = rank_id % InputTiles;
                    if (tile == InputTiles - 2)
                        length = ForDecay;
                    else if (tile == InputTiles - 1) {
                        column = ForDecay;
                        length = ForOutput;
                    }
                } else {
                    int rank = id - tasks;
                    group = rank % active;
                    int index = rank / active;
                    int slots = (extra + active - 1 - group) / active;
                    column = Begin + index * Left / slots;
                    length = Begin + (index + 1) * Left / slots - column;
                }
                if (length) {
                    int row = (output + group) * height;
                    if (tall)
                        output_strip<2 * M>(gated + (row % ring_rows) * P, wo, out + row * Hidden, column, length);
                    else
                        output_strip<M>(gated + (row % ring_rows) * P, wo, out + row * Hidden, column, length);
                }
            } else if (!active && workers >= LastTiles) {
                if (id < LastTiles) {
                    if (two_parts && drain) {
                        // The first 64 heads finish 10 whole requests. Keep
                        // their projection in L0C until out is safe to write.
                        constexpr int First = (2 * FullGrid / H) * S;
                        static_assert(First == 80 && M - First == 48);
                        if (wave == rounds + 1)
                            last_projection<First, RingRows, true, true>(gated, wo, out, 0, 1, id, false);
                        else {
                            publish_output<First>(out + id * ONCols, (__cc__ float *)HeldOffset);
                            last_projection<M - First, RingRows, true>(gated, wo, out, First, 1, id, false);
                        }
                    } else if (drain && wave > rounds) {
                        int base = output * height;
                        // The first 128 heads cover 21 complete requests.
                        // Publish 20 per row tile and finish the rest together.
                        if (wave == rounds + 1)
                            last_projection<160, 1024, true>(gated, wo, out, base, factor, id, false);
                        else if (tall)
                            last_projection<192, 1024, true>(gated, wo, out, base + 320, 1, id, false);
                        else
                            last_projection<96, RingRows, true>(gated, wo, out, base + 160, 1, id, false);
                    } else if (short_tail && wave == rounds + 1) {
                        if (count == 2)
                            last_projection<2 * M>(gated, wo, out, output, 1, id, false);
                        last_projection<M, 4 * Wave * M, true>(gated, wo, out, complete * height, 1, id, false);
                    } else if (tall)
                        last_projection<2 * M>(gated, wo, out, output, count, id, wave == rounds);
                    else
                        last_projection<M>(gated, wo, out, output, count, id, wave == rounds);
                }
            } else {
                // 'job' is the first unassigned item in this worker's
                // input stride. Continue the stride through the output.
                for (int i = job - tasks; i < total; i += workers) {
                    int row = (output + i / OutputTiles) * M;
                    output_strip(gated + (row % RingRows) * P, wo, out + row * Hidden, i % OutputTiles, 1);
                }
            }
        }
        // A single wave has no earlier output from which to reuse Wo.
        if (wave == rounds && output < 0 && workers >= LastTiles && id < LastTiles)
            cache_weight(wo, id % LastTiles);
#elif defined(__DAV_VEC__)
        if (current >= 0 && current < groups) {
            int count = groups - current < Wave ? groups - current : Wave;
            int valid = count * factor - (current + count == groups ? short_tail : 0);
            vector_wave<false>(grid, current * TP * factor, valid * TP, requests, raw, filter, pool,
                               ids, accepted, g, beta, a_log, bias, state, u, k, d_out, gate, norm, gated, lower,
                               eps, ring_rows, 0, (drain && wave == rounds) ? cut : 0);
        } else if (drain && wave == rounds + 1) {
            int n = last_groups * TP * factor;
            vector_wave<false>(grid, requests - n, n, requests, raw, filter, pool, ids, accepted, g, beta, a_log,
                               bias, state, u, k, d_out, gate, norm, gated, lower, eps, ring_rows, cut, n * H - cut);
        }
        if (wave == 0) {
            int count = groups - input < Wave ? groups - input : Wave;
            vector_wave<true>(grid, input * TP * factor, count * TP * factor, requests, raw, filter, pool,
                              ids, accepted, g, beta, a_log, bias, state, u, k, d_out, gate, norm, gated, lower,
                              eps, ring_rows);
        }
        // The second private UB region is unused after the first state prefetch
        // and after completed Vector waves. Fetch only the following wave's X.
        if (tall && wave + 1 < rounds) {
            int next = (input + Wave) * height;
            int rows_left = requests * S - next;
            int valid = rows_left < Wave * height ? rows_left : Wave * height;
            int strip = valid / 64;
            int lane = id * 2 + grid.lane;
            constexpr int Depth = 2048;
            static_assert(8 * Depth * sizeof(BF) <= 120 * 1024);
            static_assert(Hidden >= Depth);
            load(ub<BF>(120 * 1024), x + (next + lane * strip) * Hidden, strip, Depth, Hidden);
        }
#endif
        if (wave + 1 < stages)
            barrier();
    }
    pipe_barrier(PIPE_ALL);
}
