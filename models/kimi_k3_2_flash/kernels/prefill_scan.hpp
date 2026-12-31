// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <type_traits>
#include "recurrent.hpp"

namespace prompt {
template <int S> struct GateTile {
    BF gate[S * DV];
    uint8_t payload[S * DV];
    uint16_t codes[S * 16];
    float factors[64];
};

template <int S>
__aicore__ inline void activate(__ubuf__ float *values, __ubuf__ GateTile<S> *b, __ubuf__ float *w,
                                int live, float eps) {
    // The final Wo tile reads up to a 16-row boundary. Zero its
    // inactive MX lanes without normalizing or encoding padded rows.
    int height = (live + 15) / 16 * 16;
    if (live < height) {
        __VEC_SCOPE__ {
            vector_u8 zero;
            vbr(zero, uint8_t(0));
            auto data = pset_b8(PAT_VL128);
            auto scale = pset_b8(PAT_VL4);
            for (uint16_t i = live; i < static_cast<uint16_t>(height); ++i) {
                vsts(zero, b->payload, i * DV, NORM_B8, data);
                vsts(zero, (__ubuf__ uint8_t *)b->codes, i * 32, NORM_B8, scale);
            }
        }
    }
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        gate_output<S, true>(values, b->gate, w, b->payload, b->codes, eps, live, b->factors);
    }
}

template <int Heads, int S>
__aicore__ inline void store_mx(__gm__ uint8_t *y, __gm__ uint8_t *ys, __ubuf__ GateTile<S> *b,
                                int row, int h, int live) {
    constexpr int P = Heads * DV;
    int height = (live + 15) / 16 * 16;
    store(y + row * P + h * DV, b->payload, height, DV, P);
    copy_ubuf_to_gm_align_v2(ys + row * (P / 32) + h * 4, (__ubuf__ uint8_t *)b->codes, 0, height, 4, 0,
                             P / 32, 32);
}

// Each worker owns complete value rows throughout the window.
// TP8 uses FP32 block broadcasts. TP1 widens V in registers.
template <int S, int Rows> struct ScanTile {
    float qkd[S * 3 * DK];
    float beta[S];
    std::conditional_t<Rows == DV, BF, float> v[S * Rows];
    float y[S * Rows];
};

// A TP8 register widens four tokens at a time. Keep the last such group
// whole. TP1 consumes one token at a time.
template <int Heads>
__aicore__ inline int scan_span(int live) {
    return Heads == 8 ? (live + 3) / 4 * 4 : live;
}

// TP8 assigns 16 value rows to each Vector worker. Arrange the
// 16 x 64 state in 8 x 8 blocks so each register holds one block.
// Restore the caller's row order only after the last live token.
template <bool Restore>
__simd_callee__ inline void reorder_blocks(__ubuf__ float *rows, __ubuf__ float *blocks) {
    auto all = pset_b32(PAT_ALL);
    vector_u32 lane, row, col, index, mask;
    vci((vector_s32 &)lane, 0, INC_ORDER);
    vshrs(row, lane, 3, all, MODE_ZEROING);
    vshls(row, row, 6, all, MODE_ZEROING);
    vbr(mask, uint32_t(7));
    vand(col, lane, mask, all);
    vadd(index, row, col, all, MODE_ZEROING);
    for (uint16_t i = 0; i < 16; ++i) {
        int offset = (i % 8) * 8 + (i / 8) * 8 * DK;
        vector_f32 z;
        if constexpr (Restore) {
            vlds(z, blocks, i * 64, NORM);
            vscatter(z, rows + offset, index, all);
        } else {
            vgather2(z, rows + offset, index, all);
            vsts(z, blocks, i * 64, NORM_B32, all);
        }
    }
}

// Broadcast each K block across eight rows. Accumulate even and
// odd blocks independently, then reduce eight products per row.
template <int S>
__simd_callee__ inline void advance_blocks(__ubuf__ ScanTile<S, 16> *b, __ubuf__ float *state, uint16_t live) {
    auto all = pset_b32(PAT_ALL);
    auto block = pset_b32(PAT_VL8);
    vector_u32 row;
    vci((vector_s32 &)row, 0, INC_ORDER);
    vshrs(row, row, 3, all, MODE_ZEROING);
    vector_f32 z[16];
#pragma unroll
    for (uint16_t i = 0; i < 16; ++i)
        vlds(z[i], state, i * 64, NORM);
    for (uint16_t t = 0; t < live; ++t) {
        auto q = b->qkd + t * DK;
        auto k = q + S * DK;
        auto decay = k + S * DK;
        vector_f32 dot[4], delta[2], keys[8];
#pragma unroll
        for (uint16_t i = 0; i < 4; ++i)
            vbr(dot[i], 0.f);
#pragma unroll
        for (uint16_t i = 0; i < 8; ++i) {
            vector_f32 d;
            vlds(keys[i], k, i * 8, BLK);
            vlds(d, decay, i * 8, BLK);
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                int r = j * 8 + i;
                vmul(z[r], z[r], d, all, MODE_ZEROING);
                vmula(dot[(i % 2) * 2 + j], keys[i], z[r], all);
            }
        }
        vector_f32 beta;
        vlds(beta, b->beta, t, BRC_B32);
#pragma unroll
        for (uint16_t j = 0; j < 2; ++j) {
            vector_f32 val;
            vlds(val, b->v, t * 16 + j * 8, BLK);
            vadd(dot[j], dot[j], dot[j + 2], all, MODE_ZEROING);
            vcgadd(dot[j], dot[j], all, MODE_ZEROING);
            vsub(dot[j], val, dot[j], all, MODE_ZEROING);
            vmul(dot[j], dot[j], beta, all, MODE_ZEROING);
            vselr((vector_u32 &)delta[j], (vector_u32 &)dot[j], row);
        }
#pragma unroll
        for (uint16_t i = 0; i < 4; ++i)
            vbr(dot[i], 0.f);
#pragma unroll
        for (uint16_t i = 0; i < 8; ++i) {
            vector_f32 query;
            vlds(query, q, i * 8, BLK);
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                int r = j * 8 + i;
                vmula(z[r], keys[i], delta[j], all);
                vmula(dot[(i % 2) * 2 + j], query, z[r], all);
            }
        }
#pragma unroll
        for (uint16_t j = 0; j < 2; ++j) {
            vadd(dot[j], dot[j], dot[j + 2], all, MODE_ZEROING);
            vcgadd(dot[j], dot[j], all, MODE_ZEROING);
            vsts(dot[j], b->y, t * 16 + j * 8, NORM_B32, block);
        }
    }
#pragma unroll
    for (uint16_t i = 0; i < 16; ++i)
        vsts(z[i], state, i * 64, NORM_B32, all);
}

// A TP1 worker owns a complete head. Keep its state transposed for
// the entire window so each vector holds 64 independent value rows.
// Offset successive key columns by one extra 32-byte block in UB.
template <bool Restore>
__simd_callee__ inline void transpose_state(__ubuf__ float *rows, __ubuf__ float *columns) {
    auto all = pset_b32(PAT_ALL);
    vector_u32 lane, offsets;
    vci((vector_s32 &)lane, 0, INC_ORDER);
    vmuls(offsets, lane, uint32_t(StatePitch), all, MODE_ZEROING);
    for (uint16_t r = 0; r < static_cast<uint16_t>(DV); ++r) {
        vector_f32 z;
        if constexpr (Restore) {
            vgather2(z, columns + r, offsets, all);
            vsts(z, rows, r * DK, NORM_B32, all);
        } else {
            vlds(z, rows, r * DK, NORM);
            vscatter(z, columns + r, offsets, all);
        }
    }
}

// Each pass streams the state once. In steady state, finish the
// rank-one update and query product at t, then decay those same
// columns and form the K product at t+1 before storing them.
// The first and last passes have only one of these two jobs.
template <bool Emit, bool Prepare, int S>
__simd_callee__ inline void scan_columns(__ubuf__ ScanTile<S, DV> *b, __ubuf__ float *state, uint16_t t,
                                        vector_f32 &low, vector_f32 &high) {
    static_assert(Emit || Prepare);
    auto all = pset_b32(PAT_ALL);
    auto q = b->qkd + t * DK;
    auto k = q + S * DK;
    auto next = k + (Emit ? DK : 0);
    auto decay = next + S * DK;
    vector_f32 delta[2], out[4], dot[4];
    if constexpr (Emit) {
        vector_bf16 a, c;
        vector_f32 beta;
        vlds(beta, b->beta, t, BRC_B32);
        vlds(a, b->v, t * DV, UNPK_B16);
        vlds(c, b->v, t * DV + 64, UNPK_B16);
        vcvt(delta[0], a, all, PART_EVEN);
        vcvt(delta[1], c, all, PART_EVEN);
        vsub(delta[0], delta[0], low, all, MODE_ZEROING);
        vsub(delta[1], delta[1], high, all, MODE_ZEROING);
        vmul(delta[0], delta[0], beta, all, MODE_ZEROING);
        vmul(delta[1], delta[1], beta, all, MODE_ZEROING);
    }
#pragma unroll
    for (uint16_t i = 0; i < 4; ++i) {
        if constexpr (Emit)
            vbr(out[i], 0.f);
        if constexpr (Prepare)
            vbr(dot[i], 0.f);
    }
    mem_bar(VST_VLD);
    for (uint16_t col = 0; col < static_cast<uint16_t>(DK); col += 2) {
#pragma unroll
        for (uint16_t i = 0; i < 2; ++i) {
            vector_f32 key, query, weight, upcoming;
            if constexpr (Emit) {
                vlds(key, k, col + i, BRC_B32);
                vlds(query, q, col + i, BRC_B32);
            }
            if constexpr (Prepare) {
                vlds(weight, decay, col + i, BRC_B32);
                vlds(upcoming, next, col + i, BRC_B32);
            }
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                int pos = (col + i) * StatePitch + j * 64;
                vector_f32 z;
                vlds(z, state, pos, NORM);
                if constexpr (Emit) {
                    vmula(z, key, delta[j], all);
                    vmula(out[2 * i + j], query, z, all);
                }
                if constexpr (Prepare) {
                    vmul(z, z, weight, all, MODE_ZEROING);
                    vmula(dot[2 * i + j], upcoming, z, all);
                }
                vsts(z, state, pos, NORM_B32, all);
            }
        }
    }
    if constexpr (Emit) {
        vadd(low, out[0], out[2], all, MODE_ZEROING);
        vadd(high, out[1], out[3], all, MODE_ZEROING);
        vsts(low, b->y, t * DV, NORM_B32, all);
        vsts(high, b->y, t * DV + 64, NORM_B32, all);
    }
    if constexpr (Prepare) {
        vadd(low, dot[0], dot[2], all, MODE_ZEROING);
        vadd(high, dot[1], dot[3], all, MODE_ZEROING);
    }
}

template <int S>
__simd_callee__ inline void advance_columns(__ubuf__ ScanTile<S, DV> *b, __ubuf__ float *state, uint16_t live) {
    vector_f32 low, high;
    scan_columns<false, true>(b, state, 0, low, high);
    for (uint16_t t = 0; t + 1 < live; ++t)
        scan_columns<true, true>(b, state, t, low, high);
    scan_columns<true, false>(b, state, live - 1, low, high);
}

// During the first Q/K projection, Vector has no preceding scan.
// Use this interval to import state into the slots retained across
// windows. On smaller grids a worker may need more slots than fit.
template <int Heads>
__aicore__ inline bool resident_state(Grid grid) {
    static_assert(Heads == 8 || Heads == 64);
    constexpr int Slots = Heads == 64 ? 1 : StatePitch / (DV / 8);
    return grid.workers * 2 * Slots >= 64;
}

template <int Heads>
__aicore__ inline void import_state(Grid grid, __gm__ float *initial) {
    if (!resident_state<Heads>(grid))
        return;
    constexpr int Rows = DV * Heads / 64;
    static_assert(Rows * DK * sizeof(float) <= StateBase);
    auto state = ub<float>(0);
    int stride = grid.workers * 2;
    int slot = 0;
    for (int task = grid.id * 2 + grid.lane; task < 64; task += stride, ++slot) {
        auto local = ub<float>(StateBase) + slot * Rows * DK;
        if (slot)
            sync<PIPE_V, PIPE_MTE2>();
        load(state, initial + task * Rows * DK, 1, Rows * DK, Rows * DK);
        sync<PIPE_MTE2, PIPE_V>();
        __VEC_SCOPE__ {
            if constexpr (Heads == 64)
                transpose_state<false>(state, local);
            else
                reorder_blocks<false>(state, local);
        }
    }
}

template <int Heads, int S>
__aicore__ inline void recurrent(Grid grid, __gm__ float *qkd, __gm__ BF *v, __gm__ float *beta,
                                 __gm__ float *initial, __gm__ float *final, __gm__ float *attention, int m,
                                 int tokens, bool last) {
    static_assert(Heads == 8);
    constexpr int Parts = 64 / Heads, Rows = DV / Parts;
    using Tile = ScanTile<S, Rows>;
    constexpr int Bank = sizeof(Tile);
    static_assert(Bank % 32 == 0 && 2 * Bank + Rows * DK * sizeof(float) <= StateBase);
    auto state = ub<float>(2 * Bank);
    // The assignment is invariant across windows. Keep one slot per
    // owned task if all fit. Smaller grids can spill between windows.
    int stride = grid.workers * 2;
    bool keep = resident_state<Heads>(grid);
    bool commit = last || !keep;
    int slot = 0;
    for (int task = grid.id * 2 + grid.lane; task < Heads * Parts; task += stride, ++slot) {
        auto local = ub<float>(StateBase) + (keep ? slot * Rows * DK : 0);
        int h = task / Parts, col = task % Parts * Rows;
        int offset = (h * DV + col) * DK;
        if (!keep)
            load(state, initial + offset, 1, Rows * DK, Rows * DK);
        for (int row = 0; row < tokens; row += S) {
            int bank = (row / S) % 2;
            auto b = ub<Tile>(bank * Bank);
            auto ev = static_cast<event_t>(bank);
            if (row >= 2 * S)
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            int start = h * m + row;
            int live = tokens - row < S ? tokens - row : S;
            int span = scan_span<Heads>(live);
            // Full Q, K and decay planes form a single burst. Only the
            // final partial slice needs three transfers at the tile pitch.
            auto in = qkd + start * 3 * DK;
            if (span == S) {
                load(b->qkd, in, 1, 3 * S * DK, 3 * S * DK);
            } else {
                constexpr int PitchBytes = S * DK * sizeof(float);
                copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)b->qkd, (__gm__ uint8_t *)in, 0, 3,
                                         span * DK * sizeof(float), 0, 0, false, 0, PitchBytes, PitchBytes);
            }
            load((__ubuf__ BF *)b->y, v + start * DV + col, span, Rows, DV);
            load(b->beta, beta + start, 1, S, S);
            set_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (!keep && row == 0) {
                __VEC_SCOPE__ {
                    reorder_blocks<false>(state, local);
                }
            }
            __VEC_SCOPE__ {
                // TP8 stages BF16 in the unused output buffer.
                // Widen once per tile before the block broadcasts.
                auto all = pset_b32(PAT_ALL);
                for (uint16_t i = 0; i < static_cast<uint16_t>(span * Rows / 64); ++i) {
                    vector_f32 value;
                    vector_bf16 low;
                    vlds(low, (__ubuf__ BF *)b->y, i * 64, UNPK_B16);
                    vcvt(value, low, all, PART_EVEN);
                    vsts(value, b->v, i * 64, NORM_B32, all);
                }
                mem_bar(VST_VLD);
                advance_blocks<S>(b, local, live);
            }
            if (commit && row + S >= tokens) {
                __VEC_SCOPE__ {
                    mem_bar(VST_VLD);
                    reorder_blocks<true>(state, local);
                }
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            store(attention + start * DV + col, b->y, live, Rows, DV);
            if (row + 2 * S < tokens)
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
        if (commit)
            store(final + offset, state, 1, Rows * DK, Rows * DK);
        // The caller drains the final task at its stage boundary.
        if (task + stride < Heads * Parts)
            pipe_barrier(PIPE_ALL);
    }
}
} // namespace prompt
