// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "cce.hpp"
#ifdef __DAV_CUBE__
#include "projection.hpp"
#elif defined(__DAV_VEC__)
#include "prefill_vec.hpp"
#endif

namespace prompt {
constexpr int Panel = 128;

#ifdef __DAV_CUBE__
// Continue the cyclic assignment on the first worker left idle
// by the previous projection.
__aicore__ inline Grid after(Grid grid, int jobs) {
    grid.id = (grid.id + grid.workers - jobs % grid.workers) % grid.workers;
    return grid;
}

// The input is contiguous up to the last partial panel. Only that
// panel uses the padded copies at the beginning of scratch.
template <int N>
__aicore__ inline void inputs(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *pad,
                               __gm__ uint8_t *pads, __gm__ uint8_t *w, __gm__ uint8_t *ws,
                               __gm__ float *out, int width, int stride, int m, int live) {
    int columns = width / N;
    for (int job = grid.id; job < (m + Panel - 1) / Panel * columns; job += grid.workers) {
        int row = job / columns * Panel, n = job % columns * N;
        int height = m - row < Panel ? m - row : Panel;
        auto data = row + height > live ? pad : x + row * Hidden;
        auto scales = row + height > live ? pads : xs + row * (Hidden / 32);
        Stripe<Hidden, N> tile{w + n * 32, ws + n * (Hidden / 32), width};
        project<Hidden, N, Panel>(data, scales, tile, height, accumulator(0));
        write_tile<Panel, N>(out + row * stride + n, stride, accumulator(0), height);
        sync<PIPE_FIX, PIPE_M>();
    }
}

template <int Heads>
__aicore__ inline void heads(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wqk,
                              __gm__ uint8_t *wqks, __gm__ uint8_t *wg, __gm__ uint8_t *wgs,
                              __gm__ float *raw, __gm__ BF *gate, int m) {
    constexpr int P = Heads * DV, Q = Heads * DK;
    for (int job = grid.id; job < (m + Panel - 1) / Panel * Heads; job += grid.workers) {
        int row = job / Heads * Panel, h = job % Heads;
        int height = m - row < Panel ? m - row : Panel;
        HeadProjection b{wqk + h * DK * 32, wqks + h * DK * (Latent / 32), wg + h * DV * 32,
                         wgs + h * DV * (Latent / 32), P};
        auto acc = accumulator(0);
        project<Latent, HeadProjection::N, Panel>(x + row * Latent, xs + row * (Latent / 32), b, height, acc);
        write_tile<Panel, DK>(raw + row * (2 * P) + h * DK, 2 * P, acc, height);
        write_tile<Panel, DK>(raw + row * (2 * P) + Q + h * DK, 2 * P, acc + height * DK, height);
        write_tile<Panel, DV>(gate + row * P + h * DV, P, acc + 2 * height * DK, height);
        sync<PIPE_FIX, PIPE_M>();
    }
}

template <int P, int M, int N>
__aicore__ inline void output_tile(__gm__ uint8_t *y, __gm__ uint8_t *ys, __gm__ uint8_t *wo,
                                    __gm__ uint8_t *wos, __gm__ BF *out, int col, int live, bool reuse) {
    int height = (live + 15) / 16 * 16;
    Stripe<P, N> tile{wo + col * 32, wos + col * (P / 32), Hidden};
    project<P, N, M>(y, ys, tile, height, accumulator(0), reuse);
    write_tile<M, N>(out + col, Hidden, accumulator(0), live, height);
    sync<PIPE_FIX, PIPE_M>();
}

template <int P, int M>
__aicore__ inline void output(Grid grid, __gm__ uint8_t *y, __gm__ uint8_t *ys, __gm__ uint8_t *wo,
                               __gm__ uint8_t *wos, __gm__ BF *out, int tokens) {
    constexpr int Tiles = 32, Wide = (Hidden - Tiles * 128) / 16;
    for (int job = grid.id; job < (tokens + M - 1) / M * Tiles; job += grid.workers) {
        int row = job / Tiles * M, col = job % Tiles;
        int live = tokens - row < M ? tokens - row : M;
        bool reuse = grid.workers == Tiles && row > 0;
        auto src = y + row * P;
        auto sf = ys + row * (P / 32);
        auto dst = out + row * Hidden;
        if (col < Wide)
            output_tile<P, M, 144>(src, sf, wo, wos, dst, 144 * col, live, reuse);
        else
            output_tile<P, M, 128>(src, sf, wo, wos, dst, 144 * Wide + 128 * (col - Wide), live, reuse);
    }
}
#endif

template <int Heads>
__aicore__ inline void compute(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wc,
    __gm__ uint8_t *wcs, __gm__ BF *gain, __gm__ uint8_t *wqk, __gm__ uint8_t *wqks, __gm__ uint8_t *wv,
    __gm__ uint8_t *wvs, __gm__ BF *wa, __gm__ BF *wb, __gm__ BF *wbet, __gm__ uint8_t *wg,
    __gm__ uint8_t *wgs, __gm__ float *norm, __gm__ uint8_t *wo, __gm__ uint8_t *wos, __gm__ float *filter,
    __gm__ float *a, __gm__ float *bias, __gm__ BF *previous, __gm__ float *initial, __gm__ BF *out,
    __gm__ BF *history, __gm__ float *final, __gm__ BF *latent, __gm__ uint8_t *scratch,
    float scale, float lower, float eps, int tokens) {
    constexpr int P = Heads * DV, Q = Heads * DK, BN = Heads < 16 ? 16 : Heads, S = 32;
    constexpr int Window = Heads == 8 ? 1024 : 512;
    constexpr int Half = Panel / 2;
    static_assert(Half % S == 0 && Window % (2 * Panel) == 0);
    int capacity = tokens < Window ? (tokens + Panel - 1) / Panel * Panel : Window;
    auto pad = scratch;
    auto pads = pad + Panel * Hidden;
    auto temp = (__gm__ BF *)(pads + Panel * (Hidden / 32));
    auto raw = (__gm__ float *)(temp + 3 * 2 * P);
    auto logits = (__gm__ BF *)(raw + capacity * 2 * P);
    // The preceding scan still needs its gate while Cube projects
    // the next one. A split single window shares one allocation.
    int buffers = tokens > Window ? 2 : 1;
    auto g = logits + capacity * buffers * P;
    auto beta = g + capacity * Q;
    auto qkd = (__gm__ float *)(beta + capacity * BN);
    auto val = (__gm__ BF *)(qkd + capacity * 3 * Q);
    auto prob = (__gm__ float *)(val + capacity * P);
    auto attention = prob + capacity * Heads;
    // TP1 computes the complete head on one worker. It can gate
    // directly in UB, alternating the MX output with the preceding
    // Wo. TP8 assembles the 16-row slices first in FP32.
    constexpr bool DirectGate = Heads == 64;
    int mx_rows = DirectGate ? buffers * capacity : capacity;
    auto z = (__gm__ uint8_t *)(attention + (DirectGate ? 0 : capacity * P));
    auto zs = z + capacity * Latent;
    auto y = zs + capacity * (Latent / 32);
    auto ys = y + mx_rows * P;
    auto projected = (__gm__ float *)(ys + mx_rows * (P / 32));

    // Start the scan while Cube projects the remaining panels.
    // TP1 divides a short prompt at a panel boundary. On TP8 keep
    // the first half window intact so C and V can share a wave.
    int gap = tokens > Window ? Window / 2 : 0;
    if constexpr (Heads == 64) {
        if (tokens > Panel && tokens <= Window)
            gap = Window - capacity / (2 * Panel) * Panel;
    } else if (tokens >= Window / 2 + Panel) {
        gap = Window / 2;
    }
    // With two parts in one window, place the second part right
    // after the first. Longer prompts alternate two full buffers.
    int pitch = tokens > Window ? Window : Window - gap;
    int last = (int64_t(tokens) + gap - 1) / Window;
    int tail = tokens - (int64_t(last) * Window - gap);
    if (tail % Panel) {
#ifdef __DAV_VEC__
        int64_t row = tokens - tail % Panel;
        pad_panel<Panel>(grid, x + row * Hidden, xs + row * (Hidden / 32), pad, pads, latent + row * Latent,
                         tail % Panel);
#endif
        end_stage();
    }

    // At step i, project i, update the state for i-1 and write Wo
    // for i-2. On TP1 each scan also produces its gated MX output.
    // TP8 gates the last scan separately before the final Wo.
    for (int part = 0; part <= last + 1; ++part) {
        bool project_more = part <= last;
        bool scan_more = part > 0;
        int live = part == last ? tail : (part == 0 ? Window - gap : Window);
        // Projection tiles can end at a half-panel. The scan buffers
        // keep their full panel pitch across all heads.
        int m = (live + Half - 1) / Half * Half;
        int64_t first = project_more && part > 0 ? int64_t(part) * Window - gap : 0;
        int written = part == 2 ? Window - gap : Window;
        auto c = latent + first * Latent;
#ifdef __DAV_CUBE__
        auto px = x + first * Hidden;
        auto ps = xs + first * (Hidden / 32);
        int panels = (m + Panel - 1) / Panel;
        bool narrow = panels * (Latent / 64) <= grid.workers;
        int strips = narrow ? Latent / 64 : Latent / 240;
        // The first V projection may share the latent wave when
        // both fit. Later V panels run alongside the previous scan.
        int columns = narrow ? P / 128 : P / 256;
        bool together = Heads == 8 && !scan_more && panels * (strips + columns) <= grid.workers;
        if (project_more) {
            if (narrow)
                inputs<64>(grid, px, ps, pad, pads, wc, wcs, projected, Latent, Latent, m, live);
            else
                inputs<240>(grid, px, ps, pad, pads, wc, wcs, projected, Latent, Latent, m, live);
            if (together) {
                auto idle = after(grid, panels * strips);
                if (narrow)
                    inputs<128>(idle, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live);
                else
                    inputs<256>(idle, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live);
            }
        }
#elif defined(__DAV_VEC__)
        int prev = part - 1;
        int old_live = project_more ? (prev == 0 ? Window - gap : Window) : tail;
        int old_m = (old_live + Panel - 1) / Panel * Panel;
        if (!DirectGate && part >= 2) {
            gate<Heads, 64>(grid, attention, logits + (part % 2) * pitch * P, norm, y, ys,
                            written, written, eps);
            pipe_barrier(PIPE_ALL);
        }
        if (scan_more) {
            // Only the final history is caller-visible. Alternate
            // buffers so the first and last tile can run in parallel.
            auto next = (last - prev) % 2 ? temp : history;
            auto prior = prev == 0 ? previous : ((last - prev) % 2 ? history : temp);
            convolve<Heads, S>(grid, raw, g, beta, filter, a, bias, prior, next, qkd, val, prob, old_m, old_live,
                                scale, lower);
        }
#endif
        end_stage();
        if (project_more) {
#ifdef __DAV_CUBE__
            if (!scan_more && !together) {
                if (Heads == 8 && panels * (P / 64) <= grid.workers)
                    inputs<64>(grid, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live);
                else
                    inputs<Heads == 8 ? 128 : 256>(grid, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live);
            }
#elif defined(__DAV_VEC__)
            normalize_latent(grid, projected, Latent, c, gain, z, zs, m, eps);
#endif
            end_stage();
        }
#ifdef __DAV_CUBE__
        if (project_more) {
            if (scan_more)
                inputs<Heads == 8 ? 128 : 256>(grid, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live);
            heads<Heads>(grid, z, zs, wqk, wqks, wg, wgs, raw, logits + (part % 2) * pitch * P, m);
            auto idle = after(grid, panels * Heads);
            project_decay<Heads, Panel>(idle, c, wa, wb, wbet, g, beta, 0, m);
        }
        if (part >= 2) {
            int64_t offset = part == 2 ? 0 : int64_t(part - 2) * Window - gap;
            int bank = DirectGate ? (part % 2) * pitch : 0;
            output<P, Heads == 8 ? 256 : 128>(grid, y + bank * P, ys + bank * (P / 32), wo, wos,
                                               out + offset * Hidden, written);
        }
#elif defined(__DAV_VEC__)
        if (scan_more) {
            int bank = (prev % 2) * pitch;
            int emit = DirectGate ? bank : 0;
            recurrent<Heads, S>(grid, qkd, val, prob, prev == 0 ? initial : final, final, attention,
                                old_m, old_live, logits + bank * P, norm, y + emit * P, ys + emit * (P / 32), eps);
        }
#endif
        end_stage();
    }
    if constexpr (!DirectGate) {
#ifdef __DAV_VEC__
        int height = (tail + Panel - 1) / Panel * Panel;
        gate<Heads, 64>(grid, attention, logits + (last % 2) * pitch * P, norm, y, ys, height, tail, eps);
#endif
        end_stage();
    }
#ifdef __DAV_CUBE__
    int64_t offset = int64_t(last) * Window - gap;
    int bank = DirectGate ? (last % 2) * pitch : 0;
    output<P, Heads == 8 ? 256 : 128>(grid, y + bank * P, ys + bank * (P / 32), wo, wos,
                                       out + offset * Hidden, tail);
#endif
    pipe_barrier(PIPE_ALL);
}
} // namespace prompt
