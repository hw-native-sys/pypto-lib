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

// Spread the rows of the first TP8 projection over the same number
// of panels, keeping every nonfinal tile aligned for MX.
__aicore__ inline int opening_rows(int live) {
    int panels = (live + Panel - 1) / Panel;
    int quantum = 16 * panels;
    return (live + quantum - 1) / quantum * 16;
}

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
                               __gm__ float *out, int width, int stride, int m, int live, int step = Panel) {
    int columns = (width + N - 1) / N;
    for (int job = grid.id; job < (m + Panel - 1) / Panel * columns; job += grid.workers) {
        int row = job / columns * step, n = job % columns * N;
        int height = m - row < step ? m - row : step;
        auto data = row + height > live ? pad : x + row * Hidden;
        auto scales = row + height > live ? pads : xs + row * (Hidden / 32);
        if constexpr (N == 128 || N == 208 || N == 352) {
            // The last latent or value strip can be shorter than N.
            constexpr int Tail = N == 128 ? Latent % N : (8 * DV) % N;
            if (n + N > width) {
                Stripe<Hidden, Tail> tile{w + n * 32, ws + n * (Hidden / 32), width};
                project<Hidden, Tail, Panel>(data, scales, tile, height, accumulator(0));
                write_tile<Panel, Tail>(out + row * stride + n, stride, accumulator(0), height);
                sync<PIPE_FIX, PIPE_M>();
                continue;
            }
        }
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

template <int N, int P>
__aicore__ inline void packed_strip(__gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *w, __gm__ uint8_t *ws,
                                     __gm__ float *raw, __gm__ BF *gate, int row, int col, int height, bool qk) {
    Stripe<Latent, N> tile{w, ws, P};
    auto acc = accumulator(0);
    project<Latent, N, Panel>(x, xs, tile, height, acc);
    if (qk)
        write_tile<Panel, N>(raw + row * (2 * P) + col, 2 * P, acc, height);
    else
        write_tile<Panel, N>(gate + row * P + col, P, acc, height);
    sync<PIPE_FIX, PIPE_M>();
}

// Read Q/K and gate as contiguous ranges. Three workers cover
// 1,024 columns or ten workers cover 4,096 columns.
template <int Heads, bool Expand = false>
__aicore__ inline void packed_heads(Grid grid, __gm__ uint8_t *x, __gm__ uint8_t *xs, __gm__ uint8_t *wqk,
                                     __gm__ uint8_t *wqks, __gm__ uint8_t *wg, __gm__ uint8_t *wgs,
                                     __gm__ float *raw, __gm__ BF *gate, int m) {
    constexpr bool Large = Heads == 64 && Expand;
    constexpr int Slab = Large ? 4096 : 1024, Pieces = Large ? 10 : 3;
    constexpr int Width = Large ? 416 : 352, Last = Slab - (Pieces - 1) * Width;
    constexpr int P = Heads * DV, Jobs = 2 * (P / Slab) * Pieces;
    static_assert(P % Slab == 0 && (Last == 320 || Last == 352));
    for (int job = grid.id; job < (m + Panel - 1) / Panel * Jobs; job += grid.workers) {
        int row = job / Jobs * Panel;
        int height = m - row < Panel ? m - row : Panel;
        int tile = job % Jobs;
        int part = tile % Pieces;
        int col = tile / (2 * Pieces) * Slab + part * Width;
        auto data = x + row * Latent;
        auto scales = xs + row * (Latent / 32);
        bool qk = tile % (2 * Pieces) < Pieces;
        auto w = (qk ? wqk : wg) + col * 32;
        auto ws = (qk ? wqks : wgs) + col * (Latent / 32);
        if (part == Pieces - 1)
            packed_strip<Last, P>(data, scales, w, ws, raw, gate, row, col, height, qk);
        else
            packed_strip<Width, P>(data, scales, w, ws, raw, gate, row, col, height, qk);
    }
}

template <int P, int M, int N>
__aicore__ inline void output_tile(__gm__ uint8_t *y, __gm__ uint8_t *ys, __gm__ uint8_t *wo,
                                    __gm__ uint8_t *wos, __gm__ BF *out, int col, int live, bool reuse) {
    int height = (live + 15) / 16 * 16;
    auto tile = weight_strip<P, N>(wo, wos, col);
    int n = output_column(col);
    project<P, N, M>(y, ys, tile, height, accumulator(0), reuse);
    write_tile<M, N>(out + n, Hidden, accumulator(0), live, height);
    sync<PIPE_FIX, PIPE_M>();
}

template <int P, int M>
__aicore__ inline void output(Grid grid, __gm__ uint8_t *y, __gm__ uint8_t *ys, __gm__ uint8_t *wo,
                               __gm__ uint8_t *wos, __gm__ BF *out, int tokens, bool resident = false) {
    for (int job = grid.id; job < (tokens + M - 1) / M * OutputTiles; job += grid.workers) {
        int row = job / OutputTiles * M, col = job % OutputTiles;
        int live = tokens - row < M ? tokens - row : M;
        // The first column is known even on a smaller grid. Later
        // jobs can change columns unless the grid covers all strips.
        bool reuse = (resident && job == grid.id) || (grid.workers == OutputTiles && row > 0);
        auto src = y + row * P;
        auto sf = ys + row * (P / 32);
        auto dst = out + row * Hidden;
        if (col < WideTiles)
            output_tile<P, M, 144>(src, sf, wo, wos, dst, col, live, reuse);
        else
            output_tile<P, M, 128>(src, sf, wo, wos, dst, col, live, reuse);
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
    // TP1 keeps Q/K/decay and V in UB. Reuse their staging space for
    // the next raw panel and beta. Inputs alternate with the previous
    // scan. The gate uses the same two banks on both layouts.
    constexpr bool DirectGate = Heads == 64;
    int buffers = tokens > Window ? 2 : 1;
    int raw_rows = DirectGate ? buffers * capacity : capacity;
    auto logits = (__gm__ BF *)(raw + raw_rows * 2 * P);
    auto g = logits + capacity * buffers * P;
    auto beta = g + (DirectGate ? 0 : capacity * Q);
    auto qkd = (__gm__ float *)(beta + raw_rows * BN);
    __gm__ BF *val = nullptr;
    __gm__ float *prob = nullptr;
    __gm__ float *attention = nullptr;
    auto z = (__gm__ uint8_t *)qkd;
    if constexpr (!DirectGate) {
        val = (__gm__ BF *)(qkd + capacity * 3 * Q);
        prob = (__gm__ float *)(val + capacity * P);
        attention = prob + capacity * Heads;
        z = (__gm__ uint8_t *)(attention + capacity * P);
    }
    auto zs = z + capacity * Latent;
    auto y = zs + capacity * (Latent / 32);
    // TP1 rotates three slots. Cube writes G for the next scan, Vector
    // replaces the preceding G with its MX payload and Wo reads the
    // previous payload. Only two exponent buffers are live at once.
    int slots = DirectGate && buffers == 2 ? 3 : 1;
    auto ys = y + slots * capacity * P;
    auto projected = (__gm__ float *)(ys + raw_rows * (P / 32));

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
    // On TP1 each Vector worker owns one complete head on the
    // full grid. Publish a prefix only at a Wo panel boundary, with
    // at least one scan tile left to overlap the output projection.
    int prefix = (tail + Panel - 1) / (2 * Panel) * Panel;
    if (!DirectGate || grid.workers != 32 || tail - prefix < S)
        prefix = 0;
    int remainder = tail % Panel;
    if (remainder) {
        int height = (remainder + 15) / 16 * 16;
#ifdef __DAV_VEC__
        int64_t row = tokens - remainder;
#endif
        if (remainder != height) {
#ifdef __DAV_VEC__
            // The input copy follows the projection split. Latent
            // padding below still follows the scan's 128-row pitch.
            int valid = remainder;
            if (Heads == 8 && last == 0)
                valid = tail - (tail / Panel) * opening_rows(tail);
            int64_t source = tokens - valid;
            pad_input(grid, x + source * Hidden, xs + source * (Hidden / 32), pad, pads, valid,
                      (valid + 15) / 16 * 16);
#endif
            // Later windows cannot consume this panel until after
            // the first projection has already synchronized.
            if (last == 0)
                end_stage();
        }
#ifdef __DAV_VEC__
        if (height < Panel)
            pad_latent<Panel>(grid, latent + (row + height) * Latent, Panel - height);
#endif
    }

    // At step i, project i, update the state for i-1 and write Wo
    // for i-2. On TP1 each scan also produces its gated MX output.
    // TP8 gates the last scan separately before the final Wo.
    for (int part = 0; part <= last + 1; ++part) {
        bool project_more = part <= last;
        // After the first full scan, Cube can project C for the next
        // window while Vector finishes the prior scan. Its final
        // barrier publishes the projected rows to normalization.
        bool prepared = grid.workers == 32 && part >= 3 && project_more;
        bool scan_more = part > 0;
        int live = part == last ? tail : (part == 0 ? Window - gap : Window);
        // MXFP8 ends at 16 rows. The BF16 path produces whole scan
        // tiles from the zero-padded latent, including the final beta.
        int m = (live + 15) / 16 * 16;
        int64_t first = project_more && part > 0 ? int64_t(part) * Window - gap : 0;
        int written = part == 2 ? Window - gap : Window;
        auto c = latent + first * Latent;
#ifdef __DAV_CUBE__
        auto px = x + first * Hidden;
        auto ps = xs + first * (Hidden / 32);
        int panels = (m + Panel - 1) / Panel;
        bool opening = Heads == 8 && !scan_more;
        int step = opening ? opening_rows(live) : Panel;
        int available = grid.workers / panels;
        int strips = available >= Latent / 64 ? Latent / 64 : Latent / 240;
        bool together = opening && available >= 2 * 3;
        if (together) {
            // Pick the largest number of C and V strips that fit
            // together. The 960 and 1024 columns need one wave.
            if (available >= Latent / 64 + P / 128)
                strips = Latent / 64;
            else if (available >= 2 * 8)
                strips = 8;
            else if (available >= 2 * 5)
                strips = 5;
            else if (available >= 2 * 4)
                strips = 4;
            else
                strips = 3;
        }
        if (project_more && !prepared) {
            if (DirectGate && !scan_more) {
                // Each pair of TP1 heads consumes one common X tile.
                constexpr int Pairs = P / (2 * DV);
                for (int job = grid.id; job < panels * Pairs; job += grid.workers) {
                    int row = job / Pairs * Panel;
                    int height = m - row < Panel ? m - row : Panel;
                    auto data = row + height > live ? pad : px + row * Hidden;
                    auto scales = row + height > live ? pads : ps + row * (Hidden / 32);
                    paired_input<64>(data, scales, wc, wcs, wv, wvs, projected + row * Latent,
                                     raw + row * (2 * P) + P, 2 * P, job % Pairs, height);
                }
            } else if (strips == Latent / 64)
                inputs<64>(grid, px, ps, pad, pads, wc, wcs, projected, Latent, Latent, m, live, step);
            else if (strips == 8)
                inputs<128>(grid, px, ps, pad, pads, wc, wcs, projected, Latent, Latent, m, live, step);
            else if (strips == 5)
                inputs<192>(grid, px, ps, pad, pads, wc, wcs, projected, Latent, Latent, m, live, step);
            else if (strips == 3)
                inputs<320>(grid, px, ps, pad, pads, wc, wcs, projected, Latent, Latent, m, live, step);
            else
                inputs<240>(grid, px, ps, pad, pads, wc, wcs, projected, Latent, Latent, m, live, step);
            if (together) {
                auto idle = after(grid, panels * strips);
                if (available >= strips + P / 64)
                    inputs<64>(idle, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live, step);
                else if (strips >= 8)
                    inputs<128>(idle, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live, step);
                else if (strips == 5)
                    inputs<208>(idle, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live, step);
                else if (strips == 3)
                    inputs<352>(idle, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live, step);
                else
                    inputs<256>(idle, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live, step);
            }
        } else if constexpr (!DirectGate) {
            // No further input tile needs L1. Load the first Wo
            // stripe while Vector convolves the last window.
            if (!project_more)
                stage_output<P>(grid, wo, wos);
        }
#elif defined(__DAV_VEC__)
        int prev = part - 1;
        int old_live = project_more ? (prev == 0 ? Window - gap : Window) : tail;
        int old_m = (old_live + Panel - 1) / Panel * Panel;
        int old_bank = ((part + 1) % 2) * pitch;
        int old_slot = slots == 3 ? (part + 2) % 3 * capacity : old_bank;
        // Start the scan while Cube produces the next latent panel.
        static_assert(2 * S <= Panel);
        int early = project_more && !prepared ? 2 * S : 0;
        auto next = (last - prev) % 2 ? temp : history;
        auto prior = prev == 0 ? previous : ((last - prev) % 2 ? history : temp);
        if (!DirectGate && part >= 2) {
            gate<Heads, 64>(grid, attention, logits + (part % 2) * pitch * P, norm, y, ys,
                            written, written, eps);
            pipe_barrier(PIPE_ALL);
        }
        if constexpr (DirectGate) {
            if (scan_more && early)
                direct_scan<S>(grid, raw + old_bank * 2 * P, beta + old_bank * BN, logits + old_bank * P,
                               filter, a, bias, prior, next, initial, final, norm, y + old_slot * P,
                               ys + old_bank * (P / 32), scale, lower, eps, 0, early, old_live, prev == 0,
                               prev == last);
        } else if (scan_more) {
            convolve<Heads, S>(grid, raw, g, beta, filter, a, bias, prior, next, qkd, val, prob, old_m, old_live,
                                scale, lower);
        }
#endif
        // TP1 has no separate convolution pass in the last step.
        if ((project_more || !DirectGate) && !prepared)
            end_stage();
#ifdef __DAV_VEC__
        // Reuse the convolution banks for normalization on this lane.
        if (prepared && !DirectGate)
            pipe_barrier(PIPE_ALL);
#endif
        if (project_more) {
#ifdef __DAV_CUBE__
            if (!DirectGate && !scan_more && !together) {
                if (Heads == 8 && panels * (P / 64) <= grid.workers)
                    inputs<64>(grid, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live, step);
                else
                    inputs<128>(grid, px, ps, pad, pads, wv, wvs, raw + P, P, 2 * P, m, live, step);
            }
#elif defined(__DAV_VEC__)
            normalize_latent(grid, projected, Latent, c, gain, z, zs, m, eps);
#endif
            end_stage();
        }
#ifdef __DAV_CUBE__
        if (project_more) {
            int bank = (part % 2) * pitch;
            int slot = slots == 3 ? part % 3 * capacity : bank;
            auto data = DirectGate ? raw + bank * 2 * P : raw;
            if (scan_more) {
                // Pair 128-column strips if widening V adds no work
                // to the busiest worker. Each pair shares one X load.
                int waves = (panels * (P / 128) + grid.workers - 1) / grid.workers;
                bool wide = m % Panel == 0 && waves % 2 == 0;
                if (Heads == 8 && !wide)
                    inputs<128>(grid, px, ps, pad, pads, wv, wvs, data + P, P, 2 * P, m, live);
                else
                    inputs<256>(grid, px, ps, pad, pads, wv, wvs, data + P, P, 2 * P, m, live);
            }
            int aux = (live + S - 1) / S * S;
            constexpr int Parts = Heads == 64 ? 4 : 1;
            int decay_jobs = (aux + Panel - 1) / Panel * Parts;
            int jobs = panels * Heads;
            int packed = panels * (Heads / 8) * 6;
            int expanded = Heads == 64 ? panels * (Heads / 8) * 5 : packed;
            // Use the narrowest partition that minimizes the number
            // of waves across the initial head and decay projections.
            int last_wave = (expanded + decay_jobs - 1) / grid.workers;
            if (!scan_more && last_wave < (jobs + decay_jobs - 1) / grid.workers) {
                if (last_wave < (packed + decay_jobs - 1) / grid.workers) {
                    packed_heads<Heads, true>(grid, z, zs, wqk, wqks, wg, wgs, data, logits + bank * P, m);
                    jobs = expanded;
                } else {
                    packed_heads<Heads>(grid, z, zs, wqk, wqks, wg, wgs, data, logits + bank * P, m);
                    jobs = packed;
                }
            } else
                heads<Heads>(grid, z, zs, wqk, wqks, wg, wgs, data, logits + bank * P, m);
            auto idle = after(grid, jobs);
            auto dest = DirectGate ? (__gm__ BF *)(y + slot * P) : g;
            auto coef = DirectGate ? beta + bank * BN : beta;
            int spare = grid.workers - jobs % grid.workers;
            int tile = Panel;
            if (!scan_more && (aux + Half - 1) / Half * Parts <= spare)
                tile = Half;
            project_decay<Heads, Panel, true>(idle, c, wa, wb, wbet, dest, coef, 0, aux, tile);
        }
        if (part >= 2) {
            int64_t offset = part == 2 ? 0 : int64_t(part - 2) * Window - gap;
            int bank = DirectGate ? (part % 2) * pitch : 0;
            int slot = slots == 3 ? (part - 2) % 3 * capacity : bank;
            output<P, Heads == 8 ? 256 : 128>(grid, y + slot * P, ys + bank * (P / 32), wo, wos,
                                               out + offset * Hidden, written, !DirectGate && !project_more);
        }
        if constexpr (DirectGate) {
            if (!project_more && prefix) {
                // The prior Wo and the first scan tiles can finish in
                // either order. Only the Cube side waits for all heads.
                wait_for_output_rows();
                int bank = (last % 2) * pitch;
                int slot = slots == 3 ? last % 3 * capacity : bank;
                int64_t offset = int64_t(last) * Window - gap;
                output<P, Panel>(grid, y + slot * P, ys + bank * (P / 32), wo, wos,
                                 out + offset * Hidden, prefix, true);
            }
        }
        if (grid.workers == 32 && part >= 2 && part < last) {
            int next = part + 1 == last ? tail : Window;
            int padded = (next + 15) / 16 * 16;
            int64_t row = int64_t(part + 1) * Window - gap;
            auto src = x + row * Hidden;
            auto sf = xs + row * (Hidden / 32);
            if ((padded + Panel - 1) / Panel * (Latent / 64) <= grid.workers)
                inputs<64>(grid, src, sf, pad, pads, wc, wcs, projected, Latent, Latent, padded, next);
            else
                inputs<240>(grid, src, sf, pad, pads, wc, wcs, projected, Latent, Latent, padded, next);
        }
#elif defined(__DAV_VEC__)
        if (!scan_more) {
            import_state<Heads>(grid, initial);
        } else {
            if constexpr (DirectGate) {
                direct_scan<S>(grid, raw + old_bank * 2 * P, beta + old_bank * BN, logits + old_bank * P,
                               filter, a, bias, prior, next, initial, final, norm, y + old_slot * P,
                               ys + old_bank * (P / 32), scale, lower, eps, early, old_live, old_live, prev == 0,
                               prev == last, project_more ? 0 : prefix);
            } else {
                recurrent<Heads, S>(grid, qkd, val, prob, prev == 0 ? initial : final, final, attention,
                                    old_m, old_live, prev == last);
            }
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
    int slot = slots == 3 ? last % 3 * capacity : bank;
    // No other Cube projection has touched L1 since the preceding
    // Wo. On a full grid each worker still has the same B columns.
    output<P, Heads == 8 ? 256 : 128>(grid, y + (slot + prefix) * P, ys + (bank + prefix) * (P / 32), wo, wos,
                                       out + (offset + prefix) * Hidden, tail - prefix,
                                       last > 0 ? grid.workers == OutputTiles : !DirectGate);
#endif
    pipe_barrier(PIPE_ALL);
}
} // namespace prompt
