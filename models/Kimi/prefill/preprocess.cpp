// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "block.hpp"

namespace cp {
namespace prep {
// Each mixed block owns one head in one 64-token chunk. The two vector
// lanes produce Q and K, respectively. Stacking [K;Q] in L1 sends the
// KK result to the Q lane for the solve. The K lane builds the right
// panels and the key transform, then applies the causal mask to QK.
constexpr int Left = 0, Right = 65536, Values = 81920, Keys = 98304, Inverse = 114688;
constexpr int Gram = 0, Result = 32768;
constexpr int Data = 0, Gate = 16384, Norm = 32768, Log = 65536, Fix = 98304, Rows = 114688;
constexpr int Packed = 131072, LeftBuf = 147968, RightBuf = 181760, Extra = 198656, Aux = 215552;
constexpr int Bias = Aux, Rate = Bias + 512, Beta = Rate + 32, Weight = Beta + 128, Factor = Weight + 256;
constexpr int RowScales = Factor + 2 * Dim * sizeof(float);
constexpr float Scale = 0.08838834764831845f;

#ifdef __DAV_VEC__
__aicore__ inline void normalize(__ubuf__ BF *raw, __ubuf__ float *norm, uint16_t n) {
    // A single vector holds all squared norms in the chunk. Keep the reduction
    // order within a row, then apply the same FP32 sqrt and division to 64 rows.
    static_assert(Chunk == 64);
    auto scales = ub<float>(RowScales);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one, zero;
        vbr(one, 1.f);
        vbr(zero, 0.f);
        auto first = pset_b32(PAT_VL1);
        vsts(zero, scales, 0, NORM_B32, all);
        mem_bar(VST_VST);
        for (uint16_t i = 0; i < n; ++i) {
            vector_bf16 a, b;
            vector_f32 x, y, s;
            vlds(a, raw, i * Dim, UNPK_B16);
            vlds(b, raw, i * Dim + 64, UNPK_B16);
            vcvt(x, a, all, PART_EVEN);
            vcvt(y, b, all, PART_EVEN);
            vmul(s, x, x, all, MODE_ZEROING);
            vmula(s, y, y, all);
            vcadd(s, s, all, MODE_ZEROING);
            vsts(s, scales, i, ONEPT_B32, first);
        }
        mem_bar(VST_VLD);
        {
            vector_f32 r;
            vlds(r, scales, 0, NORM);
            vadds(r, r, 1.e-6f, all, MODE_ZEROING);
            vsqrt(r, r, all, MODE_ZEROING);
            vdiv(r, one, r, all, MODE_ZEROING);
            vsts(r, scales, 0, NORM_B32, all);
        }
        mem_bar(VST_VLD);
        for (uint16_t i = 0; i < n; ++i) {
            vector_bf16 a, b;
            vector_f32 x, y, r;
            vlds(a, raw, i * Dim, UNPK_B16);
            vlds(b, raw, i * Dim + 64, UNPK_B16);
            vcvt(x, a, all, PART_EVEN);
            vcvt(y, b, all, PART_EVEN);
            vlds(r, scales, i, BRC_B32);
            vmul(x, x, r, all, MODE_ZEROING);
            vmul(y, y, r, all, MODE_ZEROING);
            vcvt(a, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x, a, all, PART_EVEN);
            vcvt(y, b, all, PART_EVEN);
            vsts(x, norm, i * Dim, NORM_B32, all);
            vsts(y, norm, i * Dim + 64, NORM_B32, all);
        }
        for (uint16_t i = n; i < static_cast<uint16_t>(Chunk); ++i) {
            vsts(zero, norm, i * Dim, NORM_B32, all);
            vsts(zero, norm, i * Dim + 64, NORM_B32, all);
        }
    }
}

__aicore__ inline void prefix(__ubuf__ BF *gate, __ubuf__ float *bias, __ubuf__ float *rate, __ubuf__ float *log,
                              __ubuf__ float *factor, uint16_t n, float lower) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 a, one;
        vbr(one, 1.f);
        vlds(a, rate, 0, BRC_B32);
        vexp(a, a, all, MODE_ZEROING);
        vmuls(a, a, -1.f, all, MODE_ZEROING);
#pragma unroll
        for (uint16_t j = 0; j < 2; ++j) {
            vector_f32 offset, acc;
            vlds(offset, bias, j * 64, NORM);
            vbr(acc, 0.f);
            for (uint16_t i = 0; i < n; ++i) {
                vector_bf16 val;
                vector_f32 x;
                vlds(val, gate, i * Dim + j * 64, UNPK_B16);
                vcvt(x, val, all, PART_EVEN);
                vadd(x, x, offset, all, MODE_ZEROING);
                vmul(x, x, a, all, MODE_ZEROING);
                vexp(x, x, all, MODE_ZEROING);
                vadd(x, x, one, all, MODE_ZEROING);
                vdiv(x, one, x, all, MODE_ZEROING);
                vmuls(x, x, lower, all, MODE_ZEROING);
                vadd(acc, acc, x, all, MODE_ZEROING);
                vsts(acc, log, i * Dim + j * 64, NORM_B32, all);
            }
            for (uint16_t i = n; i < static_cast<uint16_t>(Chunk); ++i)
                vsts(acc, log, i * Dim + j * 64, NORM_B32, all);
            vexp(acc, acc, all, MODE_ZEROING);
            vsts(acc, factor, j * 64, NORM_B32, all);
        }
    }
}

// Recenter each 32-column panel to bound the positive exponent by 16*5.
// Rows above the panel do not contribute to either causal product.
template <int Start, bool RHS>
__aicore__ inline void panel(__ubuf__ float *x, __ubuf__ float *log, __ubuf__ BF *dst) {
    constexpr int Height = RHS ? 32 : Chunk;
    constexpr int First = RHS ? Start : 0;
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto full = pset_b16(PAT_ALL);
        vector_f32 pivot[2];
        vlds(pivot[0], log, (Start + 15) * Dim, NORM);
        vlds(pivot[1], log, (Start + 15) * Dim + 64, NORM);
        if constexpr (!RHS && Start > 0) {
            vector_u16 zero;
            vbr(zero, (uint16_t)0);
            for (uint16_t r = 0; r < static_cast<uint16_t>(Start); ++r) {
                auto ptr = (__ubuf__ uint16_t *)dst + r * 16;
                vsstb(zero, ptr, uint32_t((Height + 1) << 16), full, POST_UPDATE);
            }
        }
        for (uint16_t r = (!RHS ? Start : 0); r < static_cast<uint16_t>(Height); ++r) {
            vector_bf16 piece[2], packed, tmp;
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_f32 a, d;
                vlds(a, x, (r + First) * Dim + j * 64, NORM);
                vlds(d, log, (r + First) * Dim + j * 64, NORM);
                if constexpr (RHS)
                    vsub(d, pivot[j], d, all, MODE_ZEROING);
                else
                    vsub(d, d, pivot[j], all, MODE_ZEROING);
                vexp(d, d, all, MODE_ZEROING);
                vmul(a, a, d, all, MODE_ZEROING);
                vcvt(piece[j], a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            }
            vdintlv(packed, tmp, piece[0], piece[1]);
            auto ptr = (__ubuf__ uint16_t *)dst + r * 16;
            vsstb((vector_u16 &)packed, ptr, uint32_t((Height + 1) << 16), full, POST_UPDATE);
        }
    }
}

template <bool Key>
__aicore__ inline void transform(__ubuf__ float *x, __ubuf__ float *log, __ubuf__ BF *out, __ubuf__ BF *tilde) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto full = pset_b16(PAT_ALL);
        vector_f32 last[2];
        vlds(last[0], log, (Chunk - 1) * Dim, NORM);
        vlds(last[1], log, (Chunk - 1) * Dim + 64, NORM);
        for (uint16_t r = 0; r < static_cast<uint16_t>(Chunk); ++r) {
            vector_bf16 packed, tmp, piece[2];
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_f32 a, d, g, f;
                vector_bf16 b;
                vlds(a, x, r * Dim + j * 64, NORM);
                vlds(d, log, r * Dim + j * 64, NORM);
                vexp(g, d, all, MODE_ZEROING);
                vmul(f, a, g, all, MODE_ZEROING);
                if constexpr (Key) {
                    vmuls(f, f, -1.f, all, MODE_ZEROING);
                    vcvt(piece[j], f, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsub(d, last[j], d, all, MODE_ZEROING);
                    vexp(d, d, all, MODE_ZEROING);
                    vmul(f, a, d, all, MODE_ZEROING);
                } else
                    vmuls(f, f, Scale, all, MODE_ZEROING);
                vcvt(b, f, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(b, out, r * Dim + j * 64, PK_B32, all);
            }
            if constexpr (Key) {
                vdintlv(packed, tmp, piece[0], piece[1]);
                auto ptr = (__ubuf__ uint16_t *)tilde + r * 16;
                vsstb((vector_u16 &)packed, ptr, uint32_t((Chunk + 1) << 16), full, POST_UPDATE);
            }
        }
    }
}

__aicore__ inline void mask_query(__ubuf__ float *gram, __ubuf__ BF *mqk) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 col;
        vector_f32 zero;
        vci(col, 0, INC_ORDER);
        vbr(zero, 0.f);
#pragma unroll 4
        for (uint16_t i = 0; i < static_cast<uint16_t>(Chunk); ++i) {
            vector_f32 x;
            vector_bf16 b;
            vector_bool lower;
            vlds(x, gram, i * Chunk, NORM);
            vcmps_lt(lower, col, (int32_t)(i + 1), all);
            vsel(x, x, zero, lower);
            vmuls(x, x, Scale, all, MODE_ZEROING);
            vcvt(b, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b, mqk, i * Chunk, PK_B32, all);
        }
    }
}

__aicore__ inline void beta_sigmoid(__ubuf__ BF *beta, __ubuf__ float *weight, uint16_t n) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_bf16 raw;
        vector_f32 b, one, zero;
        vector_s32 idx;
        vector_bool active;
        vbr(one, 1.f);
        vbr(zero, 0.f);
        vlds(raw, beta, 0, UNPK_B16);
        vcvt(b, raw, all, PART_EVEN);
        vmuls(b, b, -1.f, all, MODE_ZEROING);
        vexp(b, b, all, MODE_ZEROING);
        vadd(b, b, one, all, MODE_ZEROING);
        vdiv(b, one, b, all, MODE_ZEROING);
        vci(idx, 0, INC_ORDER);
        vcmps_lt(active, idx, (int32_t)n, all);
        vsel(b, b, zero, active);
        vsts(b, weight, 0, NORM_B32, all);
    }
}

// Solve (I + diag(beta) tril(KK,-1)) A = diag(beta) in row order.
// Each previous row feeds all Group accumulators before we advance k.
template <uint16_t Group>
__simd_callee__ inline void solve_group(__ubuf__ float *gram, __ubuf__ float *weight, __ubuf__ float *rows,
                                       __ubuf__ BF *packed, uint16_t start, vector_s32 col, vector_f32 zero,
                                       vector_f32 one, vector_bool all, vector_bool half) {
    vector_f32 sums[Group];
#pragma unroll
    for (uint16_t i = 0; i < Group; ++i)
        vbr(sums[i], 0.f);
    for (uint16_t k = 0; k < start; ++k) {
        // Start the next broadcast before consuming the previous coefficient.
        // The first broadcast also gets the shared history load under way.
        vector_f32 coeff[Group], row;
#pragma unroll
        for (uint16_t i = 0; i < Group; ++i) {
            vlds(coeff[i], gram, (start + i) * Chunk + k, BRC_B32);
            if (i == 0)
                vlds(row, rows, k * Chunk, NORM);
            else
                vmula(sums[i - 1], coeff[i - 1], row, all);
        }
        vmula(sums[Group - 1], coeff[Group - 1], row, all);
    }
#pragma unroll
    for (uint16_t i = 0; i < Group; ++i) {
        vector_f32 b, d;
        vector_bf16 part, out, tmp;
        vector_bool diag;
        int idx = start + i;
        vlds(b, weight, idx, BRC_B32);
        vcmps_eq(diag, col, (int32_t)idx, all);
        vsel(d, one, zero, diag);
        vsub(d, d, sums[i], all, MODE_ZEROING);
        vmul(d, d, b, all, MODE_ZEROING);
#pragma unroll
        for (uint16_t j = 0; j < Group; ++j) {
            if (j > i) {
                vector_f32 coeff;
                vlds(coeff, gram, (start + j) * Chunk + idx, BRC_B32);
                vmula(sums[j], coeff, d, all);
            }
        }
        vsts(d, rows, idx * Chunk, NORM_B32, all);
        vcvt(part, d, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vdintlv(out, tmp, part, part);
        auto ptr = (__ubuf__ uint16_t *)packed + idx * 16;
        vsstb((vector_u16 &)out, ptr, uint32_t((Chunk + 1) << 16), half, POST_UPDATE);
    }
    // Later groups reload these FP32 rows from UB.
    mem_bar(VST_VLD);
}

__aicore__ inline void solve(__ubuf__ float *gram, __ubuf__ float *weight, __ubuf__ float *rows,
                             __ubuf__ BF *packed, int n) {
    constexpr uint16_t Group = 5;
    constexpr uint16_t First = Chunk % Group;
    // Round the tail up to the next complete group after the first four rows.
    // Inactive rows in that group have zero beta.
    uint16_t groups = (n - First + Group - 1) / Group;
    uint16_t filled = First + groups * Group;
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto half = pset_b16(PAT_VL64);
        vector_s32 col;
        vector_f32 zero, one;
        vci(col, 0, INC_ORDER);
        vbr(one, 1.f);
        vbr(zero, 0.f);
        solve_group<First>(gram, weight, rows, packed, 0, col, zero, one, all, half);
        for (uint16_t group = 0; group < groups; ++group) {
            solve_group<Group>(gram, weight, rows, packed, First + group * Group, col, zero, one, all, half);
        }
    }
    // Cube reads the full packed tile. Clear the remaining rows without
    // solving them, and keep the padding loop off the full-chunk path.
    if (filled < Chunk) {
        auto base = packed + filled * 16;
        uint16_t padding = Chunk - filled;
        __VEC_SCOPE__ {
            vector_u16 blank;
            auto half = pset_b16(PAT_VL64);
            vbr(blank, (uint16_t)0);
            for (uint16_t r = 0; r < padding; ++r) {
                auto ptr = (__ubuf__ uint16_t *)base + r * 16;
                vsstb(blank, ptr, uint32_t((Chunk + 1) << 16), half, POST_UPDATE);
            }
        }
    }
}

constexpr int Next = 220 * 1024;
static_assert(Next + Chunk * Dim * sizeof(BF) <= 248 * 1024 && RowScales + Chunk * sizeof(float) <= Next);
__aicore__ inline void load_input(__ubuf__ BF *raw, __ubuf__ BF *gate, __gm__ BF *q, __gm__ BF *k, __gm__ BF *g,
                                  __gm__ BF *beta, __gm__ float *bias, __gm__ float *log_a, int index, int tokens,
                                  int lane) {
    int head = index % Heads;
    int row = index / Heads * Chunk;
    int n = tokens - row < Chunk ? tokens - row : Chunk;
    int pos = row * Width + head * Dim;
    if (!lane && n < Chunk) {
        auto dst = ub<uint16_t>(Beta);
        __VEC_SCOPE__ {
            vector_u16 blank;
            vbr(blank, (uint16_t)0);
            vsts(blank, dst, 0, NORM_B16, pset_b16(PAT_VL64));
        }
        sync<PIPE_V, PIPE_MTE2>();
    }
    load(raw, (lane ? k : q) + pos, n, Dim, Width);
    load(gate, g + pos, n, Dim, Width);
    load(ub<float>(Bias), bias + head * Dim, 1, Dim, Dim);
    load(ub<float>(Rate), log_a + head, 1, 1, 1);
    if (!lane)
        load(ub<BF>(Beta), beta + row * Heads + head, n, 1, Heads);
}
#endif

__aicore__ inline void chunk(__gm__ BF *q, __gm__ BF *k, __gm__ BF *v, __gm__ BF *g, __gm__ BF *beta,
                             __gm__ float *log_a, __gm__ float *bias, __gm__ float *decay, __gm__ BF *qg,
                             __gm__ BF *kg, __gm__ BF *u, __gm__ BF *w, __gm__ BF *mqk, int tokens, float lower,
                             int index) {
    int head = index % Heads;
    int row = index / Heads * Chunk;
    int n = tokens - row < Chunk ? tokens - row : Chunk;
    int pos = row * Width + head * Dim;
    int part = head * ((tokens + Chunk - 1) / Chunk) + index / Heads;
#ifdef __DAV_CUBE__
    fetch<Chunk, Dim>(Values, v + pos, Width, n);
    sync<PIPE_MTE2, PIPE_MTE1>();
    join<PIPE_MTE1>(0);
    product<2 * Chunk, 32, Dim>(Gram, Left, Right);
    to_vec<2 * Chunk, 32>(Fix, Gram, Chunk);
    join<PIPE_MTE1>(1);
    product<2 * Chunk, 32, Dim>(Gram + 16384, Left + 32768, Right + 8192);
    to_vec<2 * Chunk, 32>(Fix + 128, Gram + 16384, Chunk);
    both<PIPE_FIX>(2);

    auto iv = (__ca__ uint16_t *)0;
    auto vb = (__cb__ uint16_t *)0;
    auto kb = (__cb__ uint16_t *)16384;
    load_cbuf_to_cb(vb, l1(Values), 0, 0, Chunk / 16, Dim / 16, Chunk / 16, Dim / 16, true);
    wait_intra_block(PIPE_MTE1, 21);
    load_cbuf_to_cb(kb, l1(Keys), 0, 0, Chunk / 16, Dim / 16, Chunk / 16, Dim / 16, true);
    wait_intra_block(PIPE_MTE1, 3);
    load_cbuf_to_ca(iv, l1(Inverse), 0, 0, Chunk / 16, Chunk / 16, Chunk / 16, Chunk / 16, false);
    sync<PIPE_MTE1, PIPE_M>();
    mad((__cc__ float *)Result, (__ca__ BF *)iv, (__cb__ BF *)vb, Chunk, Chunk, Dim, 0, false, false, true);
    publish<Chunk, Dim>(u + pos, Result, Width, n);
    mad((__cc__ float *)(Result + 32768), (__ca__ BF *)iv, (__cb__ BF *)kb, Chunk, Chunk, Dim, 0, false, false,
        true);
    publish<Chunk, Dim>(w + pos, Result + 32768, Width, n);
    both<PIPE_FIX>(4);
#elif defined(__DAV_VEC__)
    int lane = get_subblockid();
    int bank = (index / get_block_num()) & 1;
    auto raw = ub<BF>(bank ? Next : Data);
    // A short next chunk can finish its prefix while MTE3 still
    // reads this chunk's decay. The next pipe barrier drains that
    // store before the same bank is used again.
    auto factor = ub<float>(Factor) + bank * Dim;
    auto gate = ub<BF>(Gate);
    auto norm = ub<float>(Norm);
    auto log = ub<float>(Log);
    auto left = ub<BF>(LeftBuf);
    auto right = ub<BF>(RightBuf);
    auto packed = ub<BF>(Packed);
    auto extra = ub<BF>(Extra);
    if (index < get_block_num())
        load_input(raw, gate, q, k, g, beta, bias, log_a, index, tokens, lane);
    sync<PIPE_MTE2, PIPE_V>();
    if (!lane)
        beta_sigmoid(ub<BF>(Beta), ub<float>(Weight), n);
    normalize(raw, norm, n);
    prefix(gate, ub<float>(Bias), ub<float>(Rate), log, factor, n, lower);
    pipe_barrier(PIPE_ALL);
    int next = index + get_block_num();
    if (next / Heads * Chunk < tokens)
        load_input(ub<BF>(bank ? Data : Next), gate, q, k, g, beta, bias, log_a, next, tokens, lane);
    panel<0, false>(norm, log, left);
    if (lane)
        panel<0, true>(norm, log, right);
    sync<PIPE_V, PIPE_MTE3>();
    // Start the next tile while Cube drains U and W. Wait for the
    // previous tile just before reusing its first shared L1 panel.
    if (index >= get_block_num())
        wait_intra_block(PIPE_MTE3, 4);
    to_l1(Left + (1 - lane) * 2048, left, Dim / 16, Chunk, 1, Chunk);
    if (lane)
        to_l1(Right, right, Dim / 16, 32, 1, 0);
    set_intra_block(PIPE_MTE3, 0);
    panel<32, false>(norm, log, left + 8 * 65 * 16);
    if (lane)
        panel<32, true>(norm, log, right + 8 * 33 * 16);
    sync<PIPE_V, PIPE_MTE3>();
    to_l1(Left + 32768 + (1 - lane) * 2048, left + 8 * 65 * 16, Dim / 16, Chunk, 1, Chunk);
    if (lane)
        to_l1(Right + 8192, right + 8 * 33 * 16, Dim / 16, 32, 1, 0);
    set_intra_block(PIPE_MTE3, 1);
    if (lane)
        transform<true>(norm, log, packed, extra);
    else
        transform<false>(norm, log, packed, extra);
    sync<PIPE_V, PIPE_MTE3>();
    store((lane ? kg : qg) + pos, packed, n, Dim, Width);
    if (lane) {
        to_l1(Keys, extra, Dim / 16, Chunk, 1, 0);
        set_intra_block(PIPE_MTE3, 5);
    } else
        store(decay + part * Dim, factor, 1, Dim, Dim);
    wait_intra_block(PIPE_V, 2);
    if (!lane) {
        solve(ub<float>(Fix), ub<float>(Weight), ub<float>(Rows), raw, n);
        sync<PIPE_V, PIPE_MTE3>();
        to_l1(Inverse, raw, 4, Chunk, 1, 0);
        set_intra_block(PIPE_MTE3, 3);
    } else {
        mask_query(ub<float>(Fix), raw);
        sync<PIPE_V, PIPE_MTE3>();
        store(mqk + part * Chunk * Chunk, raw, 1, Chunk * Chunk, Chunk * Chunk);
    }
    // Drain the last producer even when this worker owns a partial tile.
    if (next / Heads * Chunk >= tokens) {
        wait_intra_block(PIPE_MTE3, 4);
        pipe_barrier(PIPE_ALL);
    }
#endif
#ifdef __DAV_CUBE__
    pipe_barrier(PIPE_ALL);
#endif
}
} // namespace prep
} // namespace cp

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_preprocess(__gm__ BF *q, __gm__ BF *k, __gm__ BF *v,
                                                                    __gm__ BF *g, __gm__ BF *beta,
                                                                    __gm__ float *log_a, __gm__ float *bias,
                                                                    __gm__ float *decay, __gm__ BF *qg,
                                                                    __gm__ BF *kg, __gm__ BF *u, __gm__ BF *w,
                                                                    __gm__ BF *mqk, int tokens, float lower) {
#ifdef __DAV_CUBE__
    set_loop3_para(1);
#endif
    int count = (tokens + cp::Chunk - 1) / cp::Chunk * cp::Heads;
    for (int i = get_block_idx(); i < count; i += get_block_num())
        cp::prep::chunk(q, k, v, g, beta, log_a, bias, decay, qg, kg, u, w, mqk, tokens, lower, i);
}

extern "C" void run_preprocess(void *stream, BF *q, BF *k, BF *v, BF *g, BF *beta, float *log_a, float *bias,
                               float *decay, BF *qg, BF *kg, BF *u, BF *w, BF *mqk, int tokens, float lower,
                               int workers) {
    int count = (tokens + cp::Chunk - 1) / cp::Chunk * cp::Heads;
    int blocks = count < workers ? count : workers;
    kimi_preprocess<<<blocks, nullptr, stream>>>(q, k, v, g, beta, log_a, bias, decay, qg, kg, u, w, mqk, tokens,
                                                 lower);
}
