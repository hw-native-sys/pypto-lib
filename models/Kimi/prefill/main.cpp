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
constexpr int Q = 0, K = 16384, W = 32768, A = 49152, State = 65536, Delta = 98304;
constexpr int Corr = 0, Output = 16384, Update = 32768;
constexpr int Raw = 0, Current = 32768, Packed = 65536, Fix = 98304, Factors = 131072, Values = 132096,
              New = 141312;

#ifdef __DAV_VEC__
// Identity for the linear part of a CP summary, zero for the translation.
template <int Rows> __aicore__ inline void seed(__ubuf__ float *dst, int base, int linear) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 zero, one;
        vector_s32 index;
        vci(index, 0, INC_ORDER);
        vbr(zero, 0.f);
        vbr(one, 1.f);
        for (uint16_t row = 0; row < static_cast<uint16_t>(Rows); ++row) {
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_bool mask;
                vector_f32 x;
                vcmps_eq(mask, index, (int32_t)(base + row - j * 64), all);
                vsel(x, one, zero, mask);
                if (linear)
                    vsts(x, dst, row * Dim + j * 64, NORM_B32, all);
                else
                    vsts(zero, dst, row * Dim + j * 64, NORM_B32, all);
            }
        }
    }
}

// Store an NZ panel per 16 key channels. The extra block removes the
// power-of-two UB stride. The carry used by MAD and decay has BF16 precision.
template <int Rows>
__aicore__ inline void pack_state(__ubuf__ float *state, __ubuf__ BF *nz, __ubuf__ float *rounded) {
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        auto full = pset_b16(PAT_ALL);
        for (uint16_t r = 0; r < static_cast<uint16_t>(Rows); ++r) {
            vector_f32 x, y;
            vector_bf16 a, b, both, tmp;
            vlds(x, state, r * Dim, NORM);
            vlds(y, state, r * Dim + 64, NORM);
            vcvt(a, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x, a, all, PART_EVEN);
            vcvt(y, b, all, PART_EVEN);
            vsts(x, rounded, r * Dim, NORM_B32, all);
            vsts(y, rounded, r * Dim + 64, NORM_B32, all);
            vdintlv(both, tmp, a, b);
            auto ptr = (__ubuf__ uint16_t *)nz + r * 16;
            vsstb((vector_u16 &)both, ptr, uint32_t((Rows + 1) << 16), full, POST_UPDATE);
        }
    }
}

// Each summary lane handles 32 columns. Pack four corrected rows into
// two 16-column NZ panels while they are still in registers. A single
// contiguous transfer to L1 replaces two strided transfers per lane.
template <int Rows, bool AddValue, bool Tail>
__aicore__ inline void delta_nz(__ubuf__ float *projected, __ubuf__ BF *values, __ubuf__ BF *delta, int n) {
    static_assert(Rows == 32);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 idx;
        vector_f32 zero;
        vbr(zero, 0.f);
        vci(idx, 0, INC_ORDER);

        vector_s16 sel, row, low, high;
        auto first = pset_b16(PAT_VL64);
        vci(sel, (int16_t)0, INC_ORDER);
        vshrs(row, sel, (int16_t)4, first, MODE_ZEROING);
        vshls(row, row, (int16_t)4, first, MODE_ZEROING);
        vadd(low, sel, row, first, MODE_ZEROING);
        vadds(high, low, (int16_t)16, first, MODE_ZEROING);

        constexpr int Vectors = 2;
        for (uint16_t i = 0; i < static_cast<uint16_t>(Chunk * Rows / (64 * Vectors)); ++i) {
            vector_bf16 pack[Vectors];
#pragma unroll
            for (uint16_t j = 0; j < static_cast<uint16_t>(Vectors); ++j) {
                int at = (i * Vectors + j) * 64;
                vector_f32 x;
                vlds(x, projected, at, NORM);
                if constexpr (AddValue) {
                    vector_f32 u;
                    vector_bf16 v;
                    vlds(v, values, at, UNPK_B16);
                    vcvt(u, v, all, PART_EVEN);
                    vadd(x, x, u, all, MODE_ZEROING);
                }
                if constexpr (Tail) {
                    vector_bool live;
                    vcmps_lt(live, idx, (int32_t)(n * Rows - at), all);
                    vsel(x, x, zero, live);
                }
                vcvt(pack[j], x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            }

            vector_bf16 whole, tmp, left, right;
            vdintlv(whole, tmp, pack[0], pack[1]);
            vselr(left, whole, (vector_u16 &)low);
            vselr(right, whole, (vector_u16 &)high);
            vsts(left, delta, i * 64, NORM_B16, first);
            vsts(right, delta, i * 64 + 16 * Chunk, NORM_B16, first);
        }
    }
}
template <int Rows, bool AddValue>
__aicore__ inline void correction(__ubuf__ float *projected, __ubuf__ BF *values, __ubuf__ BF *delta, int n) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < static_cast<uint16_t>(Chunk * Rows / 64); ++i) {
            vector_f32 x;
            vector_bf16 val, packed;
            vlds(x, projected, i * 64, NORM);
            vector_s32 idx;
            vector_bool live;
            vector_f32 zero;
            vbr(zero, 0.f);
            vci(idx, 0, INC_ORDER);
            vcmps_lt(live, idx, (int32_t)(n * Rows - i * 64), all);
            if constexpr (AddValue) {
                vector_f32 u;
                vlds(val, values, i * 64, UNPK_B16);
                vcvt(u, val, live, PART_EVEN);
                vadd(x, x, u, live, MODE_ZEROING);
            }
            vsel(x, x, zero, live);
            vcvt(packed, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(packed, delta, i * 64, PK_B32, all);
        }
    }
}

template <int Rows>
__aicore__ inline void advance(__ubuf__ float *prev, __ubuf__ float *decay, __ubuf__ float *change,
                               __ubuf__ float *dst) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 factor[2];
        vlds(factor[0], decay, 0, NORM);
        vlds(factor[1], decay, 64, NORM);
        for (uint16_t r = 0; r < static_cast<uint16_t>(Rows); ++r) {
#pragma unroll
            for (uint16_t i = 0; i < 2; ++i) {
                vector_f32 x, y;
                vlds(x, prev, r * Dim + i * 64, NORM);
                vlds(y, change, r * Dim + i * 64, NORM);
                vmula(y, x, factor[i], all);
                vsts(y, dst, r * Dim + i * 64, NORM_B32, all);
            }
        }
    }
}

// Produce both forms of the next carry directly from the update.
// The matrix path reads NZ BF16. The decay path reads the same rounded
// values widened to FP32. Only the final carry stays in full precision.
template <int Rows>
__aicore__ inline void advance_pack(__ubuf__ float *current, __ubuf__ float *factors, __ubuf__ float *change,
                                    __ubuf__ BF *packed) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto full = pset_b16(PAT_ALL);
        vector_f32 decay[2];
        vlds(decay[0], factors, 0, NORM);
        vlds(decay[1], factors, 64, NORM);
        for (uint16_t i = 0; i < static_cast<uint16_t>(Rows); ++i) {
            vector_bf16 q[2], p, tmp;
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_f32 x, y;
                vlds(x, current, i * Dim + j * 64, NORM);
                vlds(y, change, i * Dim + j * 64, NORM);
                vmula(y, x, decay[j], all);
                vcvt(q[j], y, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(y, q[j], all, PART_EVEN);
                vsts(y, current, i * Dim + j * 64, NORM_B32, all);
            }
            vdintlv(p, tmp, q[0], q[1]);
            auto ptr = (__ubuf__ uint16_t *)packed + i * 16;
            vsstb((vector_u16 &)p, ptr, uint32_t((Rows + 1) << 16), full, POST_UPDATE);
        }
    }
}

#endif

// Split value rows across mixed workers. Both vector lanes send their
// state stripes to L1, receive the correction, then publish delta for
// the output and state-update products. Alternate chunks use distinct
// L1 and UB input buffers.
template <int V, bool Summary, bool Linear>
__aicore__ inline void recurse(__gm__ BF *qg, __gm__ BF *kg, __gm__ BF *u, __gm__ BF *w, __gm__ BF *mqk,
                               __gm__ float *decay, __gm__ float *start, __gm__ BF *out, __gm__ float *final_state,
                               int tokens, int index) {
    constexpr int R = V / 2;
    int head = index / (Dim / V);
    int vbase = index % (Dim / V) * V;
    int count = (tokens + Chunk - 1) / Chunk;
#ifdef __DAV_CUBE__
    set_loop3_para(1);
#elif defined(__DAV_VEC__)
    int lane = get_subblockid();
    int col = vbase + lane * R;
    int offset = (head * Dim + col) * Dim;
    auto raw = ub<float>(Raw);
    auto current = ub<float>(Current);
    auto packed = ub<BF>(Packed);
    auto fix = ub<float>(Fix);

    auto delta = ub<BF>(New);
    if constexpr (Summary)
        seed<R>(raw, col, Linear);
    else
        load(raw, start + offset, 1, R * Dim, R * Dim);
    pipe_barrier(PIPE_ALL);
#endif
    for (int chunk = 0; chunk < count; ++chunk) {
        int row = chunk * Chunk;
        int n = tokens - row < Chunk ? tokens - row : Chunk;
        int pos = row * Width + head * Dim;
        int part = head * count + chunk;
        int slot = chunk & 1;
        auto ev = static_cast<event_t>(slot);
#ifdef __DAV_CUBE__
        int stage = slot * 131072;
        if (chunk >= 2)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        fetch<Chunk, Dim>(stage + W, w + pos, Width, n);
        if constexpr (!Summary) {
            fetch<Chunk, Dim>(stage + Q, qg + pos, Width, n);
            fetch<Chunk, Chunk>(stage + A, mqk + part * Chunk * Chunk, Chunk);
        }
        fetch<Chunk, Dim>(stage + K, kg + pos, Width, n);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);

        // W and Q occupy 16 KiB each in L0A. The causal matrix and
        // transposed delta need at most 8 KiB each. In L0B, keep the
        // incoming state resident for the correction and the output.
        static_assert(V <= 64 && Dim == 128 && Chunk == 64);
        auto aw = (__ca__ uint16_t *)0;
        auto aq = (__ca__ uint16_t *)16384;
        auto am = (__ca__ uint16_t *)32768;
        auto ad = (__ca__ uint16_t *)40960;
        auto bs = (__cb__ uint16_t *)0;
        auto bd = (__cb__ uint16_t *)16384;
        auto bk = (__cb__ uint16_t *)32768;
        // Retire the previous chunk's operands before loading W and Q.
        // Both transfers can proceed while Vector prepares the carry.
        if (chunk)
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        load_cbuf_to_ca(aw, l1(stage + W), 0, 0, Chunk / 16, Dim / 16, Chunk / 16, Chunk / 16, false);
        if constexpr (!Summary)
            load_cbuf_to_ca(aq, l1(stage + Q), 0, 0, Chunk / 16, Dim / 16, Chunk / 16, Chunk / 16, false);
        join<PIPE_MTE1>(0);
        load_cbuf_to_cb(bs, l1(State), 0, 0, V / 16, Dim / 16, V / 16, V / 16, false);
        sync<PIPE_MTE1, PIPE_M>();
        mad((__cc__ float *)Corr, (__ca__ BF *)aw, (__cb__ BF *)bs, Chunk, Dim, V, 0, false, false, true);
        to_vec<Chunk, V, 2>(Fix, Corr);
        both<PIPE_FIX>(1);
        if constexpr (!Summary) {
            if (chunk)
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            mad((__cc__ float *)Output, (__ca__ BF *)aq, (__cb__ BF *)bs, Chunk, Dim, V, 0, false, false, true);
            load_cbuf_to_ca(am, l1(stage + A), 0, 0, Chunk / 16, Chunk / 16, Chunk / 16, Chunk / 16, false);
        }
        load_cbuf_to_cb(bk, l1(stage + K), 0, 0, Chunk / 16, Dim / 16, Chunk / 16, Dim / 16, true);
        if (chunk + 2 < count)
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        join<PIPE_MTE1>(2);
        load_cbuf_to_ca(ad, l1(Delta), 0, 0, Chunk / 16, V / 16, Chunk / 16, V / 16, true);
        if constexpr (!Summary)
            load_cbuf_to_cb(bd, l1(Delta), 0, 0, Chunk / 16, V / 16, Chunk / 16, V / 16, true);
        sync<PIPE_MTE1, PIPE_M>();
        // Send the update back first so Vector can pack the next state
        // while Cube finishes the causal output and Fixpipe writes it.
        mad((__cc__ float *)Update, (__ca__ BF *)ad, (__cb__ BF *)bk, V, Chunk, Dim, 0, false, false, true);
        to_vec<V, Dim>(Fix, Update);
        both<PIPE_FIX>(3);
        if constexpr (!Summary) {
            mad((__cc__ float *)Output, (__ca__ BF *)am, (__cb__ BF *)bd, Chunk, Chunk, V, 0, false, false, false);
            publish<Chunk, V>(out + pos + vbase, Output, Width, n);
            if (chunk + 1 < count)
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
        if (chunk + 1 < count)
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
#elif defined(__DAV_VEC__)
        auto factors = ub<float>(Factors + slot * 16384);
        auto values = ub<BF>(Values + slot * 16384);
        if (chunk >= 2)
            wait_flag(PIPE_V, PIPE_MTE2, ev);
        load(factors, decay + part * Dim, 1, Dim, Dim);
        if constexpr (!Linear)
            load(values, u + pos + col, n, R, Width);
        if (chunk == 0)
            pack_state<R>(raw, packed, current);
        sync<PIPE_V, PIPE_MTE3>();
        to_l1(State + lane * R * 32, packed, Dim / 16, R, 1, R);
        set_intra_block(PIPE_MTE3, 0);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        wait_intra_block(PIPE_V, 1);
        if constexpr (R == 32) {
            if (n == Chunk)
                delta_nz<R, !Linear, false>(fix, values, delta, n);
            else
                delta_nz<R, !Linear, true>(fix, values, delta, n);
        } else {
            static_assert(R == 16);
            correction<R, !Linear>(fix, values, delta, n);
        }
        sync<PIPE_V, PIPE_MTE3>();
        to_l1(Delta + lane * (R / 16) * Chunk * 32, delta, 1, Chunk * (R / 16), 0, 0);
        set_intra_block(PIPE_MTE3, 2);
        wait_intra_block(PIPE_V, 3);
        if (chunk + 1 < count)
            advance_pack<R>(current, factors, fix, packed);
        else
            advance<R>(current, factors, fix, raw);
        if (chunk + 2 < count)
            set_flag(PIPE_V, PIPE_MTE2, ev);
#endif
    }
    pipe_barrier(PIPE_ALL);
#ifdef __DAV_VEC__
    store(final_state + offset, raw, 1, R * Dim, R * Dim);
    pipe_barrier(PIPE_ALL);
#endif
}
} // namespace cp

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_main(__gm__ BF *qg, __gm__ BF *kg, __gm__ BF *u,
                                                              __gm__ BF *w, __gm__ BF *mqk, __gm__ float *decay,
                                                              __gm__ float *start, __gm__ BF *out,
                                                              __gm__ float *final_state, int tokens) {
    for (int i = get_block_idx(); i < 24; i += get_block_num())
        cp::recurse<32, false, false>(qg, kg, u, w, mqk, decay, start, out, final_state, tokens, i);
}

extern "C" void run_main(void *stream, BF *qg, BF *kg, BF *u, BF *w, BF *mqk, float *decay, float *start, BF *out,
                         float *final_state, int tokens, int workers) {
    int blocks = workers < 24 ? workers : 24;
    kimi_main<<<blocks, nullptr, stream>>>(qg, kg, u, w, mqk, decay, start, out, final_state, tokens);
}
// The two independent affine components use the same transition as the
// output scan, starting from I with no input, and from 0 with input U.
extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_summary(__gm__ BF *kg, __gm__ BF *u, __gm__ BF *w,
                                                                 __gm__ float *decay, __gm__ float *transition,
                                                                 __gm__ float *extension, int tokens) {
    for (int i = get_block_idx(); i < 24; i += get_block_num()) {
        if (i < 12)
            cp::recurse<64, true, true>(nullptr, kg, nullptr, w, nullptr, decay, nullptr, nullptr, transition,
                                        tokens, i);
        else
            cp::recurse<64, true, false>(nullptr, kg, u, w, nullptr, decay, nullptr, nullptr, extension, tokens,
                                         i - 12);
    }
}
extern "C" void run_summary(void *stream, BF *kg, BF *u, BF *w, float *decay, float *transition, float *extension,
                            int tokens, int workers) {
    int blocks = workers < 24 ? workers : 24;
    kimi_summary<<<blocks, nullptr, stream>>>(kg, u, w, decay, transition, extension, tokens);
}
