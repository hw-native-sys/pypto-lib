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
    uint16_t codes[S * 16 + 128];
};

template <int S>
__aicore__ inline void activate(__ubuf__ float *values, __ubuf__ GateTile<S> *b, __ubuf__ float *w,
                                int live, float eps) {
    if (live < S) {
        __VEC_SCOPE__ {
            vector_f32 zero;
            vbr(zero, 0.f);
            for (uint16_t i = live * DV / 64; i < static_cast<uint16_t>(S * DV / 64); ++i)
                vsts(zero, values, i * 64, NORM_B32, pset_b32(PAT_ALL));
        }
    }
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        gate_output<S>(values, b->gate, w, b->payload, b->codes, eps);
    }
}

template <int Heads, int S>
__aicore__ inline void store_mx(__gm__ uint8_t *y, __gm__ uint8_t *ys, __ubuf__ GateTile<S> *b,
                                int row, int h) {
    constexpr int P = Heads * DV;
    store(y + row * P + h * DV, b->payload, S, DV, P);
    copy_ubuf_to_gm_align_v2(ys + row * (P / 32) + h * 4, (__ubuf__ uint8_t *)b->codes, 0, S, 4, 0,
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
constexpr int StatePitch = DV + 8;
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

template <int Heads, int S>
__aicore__ inline void recurrent(Grid grid, __gm__ float *qkd, __gm__ BF *v, __gm__ float *beta,
                                 __gm__ float *initial, __gm__ float *final, __gm__ float *attention, int m,
                                 int tokens, __gm__ BF *logits, __gm__ float *norm, __gm__ uint8_t *y,
                                 __gm__ uint8_t *ys, float eps) {
    constexpr int P = DV * Heads;
    constexpr int Parts = 64 / Heads, Rows = DV / Parts;
    using Tile = ScanTile<S, Rows>;
    constexpr int Bank = sizeof(Tile) + (Rows == DV ? sizeof(GateTile<S>) : 0);
    constexpr int StateRows = Rows + (Rows == DV ? StatePitch : Rows);
    static_assert(Bank % 32 == 0 && 2 * Bank + (StateRows * DK + DV) * sizeof(float) <= 248 * 1024);
    auto state = ub<float>(2 * Bank);
    auto w = state + StateRows * DK;
    if constexpr (Rows == DV)
        load(w, norm, 1, DV, DV);
    for (int task = grid.id * 2 + grid.lane; task < Heads * Parts; task += grid.workers * 2) {
        int h = task / Parts, col = task % Parts * Rows;
        int offset = (h * DV + col) * DK;
        load(state, initial + offset, 1, Rows * DK, Rows * DK);
        for (int row = 0; row < tokens; row += S) {
            int bank = (row / S) % 2;
            auto b = ub<Tile>(bank * Bank);
            auto gate = ub<GateTile<S>>(bank * Bank + sizeof(Tile));
            auto ev = static_cast<event_t>(bank);
            if (row >= 2 * S)
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            int start = h * m + row;
            int live = tokens - row < S ? tokens - row : S;
            load(b->qkd, qkd + start * 3 * DK, 1, S * 3 * DK, S * 3 * DK);
            if constexpr (Rows == DV) {
                load(b->v, v + start * DV + col, S, Rows, DV);
                load(gate->gate, logits + row * P + h * DV, S, DV, P);
            } else {
                load((__ubuf__ BF *)b->y, v + start * DV + col, S, Rows, DV);
            }
            load(b->beta, beta + start, 1, S, S);
            set_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            auto local = state + Rows * DK;
            if (row == 0) {
                __VEC_SCOPE__ {
                    if constexpr (Rows == DV)
                        transpose_state<false>(state, local);
                    else
                        reorder_blocks<false>(state, local);
                }
            }
            __VEC_SCOPE__ {
                if constexpr (Rows == DV) {
                    advance_columns<S>(b, local, live);
                } else {
                    // TP8 stages BF16 in the unused output buffer.
                    // Widen once per tile before the block broadcasts.
                    auto all = pset_b32(PAT_ALL);
                    for (uint16_t i = 0; i < static_cast<uint16_t>(S * Rows / 64); ++i) {
                        vector_f32 value;
                        vector_bf16 low;
                        vlds(low, (__ubuf__ BF *)b->y, i * 64, UNPK_B16);
                        vcvt(value, low, all, PART_EVEN);
                        vsts(value, b->v, i * 64, NORM_B32, all);
                    }
                    mem_bar(VST_VLD);
                    advance_blocks<S>(b, local, live);
                }
            }
            if (row + S >= tokens) {
                __VEC_SCOPE__ {
                    mem_bar(VST_VLD);
                    if constexpr (Rows == DV)
                        transpose_state<true>(state, local);
                    else
                        reorder_blocks<true>(state, local);
                }
            }
            if constexpr (Rows == DV)
                activate(b->y, gate, w, live, eps);
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            if constexpr (Rows == DV)
                store_mx<Heads>(y, ys, gate, row, h);
            else
                store(attention + start * DV + col, b->y, live, Rows, DV);
            if (row + 2 * S < tokens)
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        }
        store(final + offset, state, 1, Rows * DK, Rows * DK);
        pipe_barrier(PIPE_ALL);
    }
}
} // namespace prompt
