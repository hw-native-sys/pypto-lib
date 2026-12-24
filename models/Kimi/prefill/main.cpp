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
constexpr int Raw = 0, Current = 32768, Packed = 65536, Fix = 98304, Factors = 131072;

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

// The final step stays in FP32. All intermediate steps form a BF16
// snapshot for the next MMAD and expand that same rounded carry for decay.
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

// Identity is constant for the entire chain. Each subblock packs 32 rows
// into four NZ panels, then Cube keeps all 64 rows in the top of L0A.
// The last 8 KiB in each 64 KiB operand region hold U.
constexpr int Eye = 114688, Value = 57344;
static_assert(Value + Chunk * 64 * sizeof(BF) <= State);
static_assert(Eye + Chunk * Chunk * sizeof(BF) <= 131072);
#ifdef __DAV_VEC__
__aicore__ inline void write_identity(int lane) {
    auto eye = ub<BF>(176 * 1024);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto half = pset_b16(PAT_VL64);
        vector_s32 col;
        vector_f32 zero, one;
        vci(col, 0, INC_ORDER);
        vbr(zero, 0.f);
        vbr(one, 1.f);
        for (uint16_t i = 0; i < 32; ++i) {
            vector_bool diag;
            vector_f32 row;
            vector_bf16 odd, nz, tmp;
            vcmps_eq(diag, col, (int32_t)(lane * 32 + i), all);
            vsel(row, one, zero, diag);
            vcvt(odd, row, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vdintlv(nz, tmp, odd, odd);
            auto ptr = (__ubuf__ uint16_t *)eye + i * 16;
            vsstb((vector_u16 &)nz, ptr, uint32_t(33 << 16), half, POST_UPDATE);
        }
    }
    sync<PIPE_V, PIPE_MTE3>();
    to_l1(Eye + lane * 32 * 32, eye, 4, 32, 1, 32);
    set_intra_block(PIPE_MTE3, 6);
}
#else
template <int N> __aicore__ inline void store_delta() {
    copy_matrix_cc_to_cbuf((__cbuf__ BF *)l1(Delta), (__cc__ float *)Corr, 0, N, Chunk, Chunk * 16, Chunk, 0, 0, 3,
                           QuantMode_t::F322BF16, 0, false, false, 0, 0, false, false, 0, false, false, false,
                           false, false, false);
}
#endif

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
    static_assert(V == 32 || V == 64);
    auto identity = (__ca__ uint16_t *)49152;
    auto addend = (__cb__ uint16_t *)49152;
    if constexpr (!Linear) {
        join<PIPE_MTE1>(6);
        load_cbuf_to_ca(identity, l1(Eye), 0, 0, 4, 4, 4, 4, false);
    }

#elif defined(__DAV_VEC__)
    int lane = get_subblockid();
    int col = vbase + lane * R;
    int offset = (head * Dim + col) * Dim;
    auto raw = ub<float>(Raw);
    auto current = ub<float>(Current);
    auto packed = ub<BF>(Packed);
    auto fix = ub<float>(Fix);

    if constexpr (Summary)
        seed<R>(raw, col, Linear);
    else
        load(raw, start + offset, 1, R * Dim, R * Dim);
    pipe_barrier(PIPE_ALL);
    if constexpr (!Linear)
        write_identity(lane);
    pack_state<R>(raw, packed, current);
    sync<PIPE_V, PIPE_MTE3>();
    to_l1(State + lane * R * 32, packed, Dim / 16, R, 1, R);
    set_intra_block(PIPE_MTE3, 0);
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
        if constexpr (!Linear)
            fetch<Chunk, V>(stage + Value, u + pos + vbase, Width, n);

        if constexpr (!Summary) {
            fetch<Chunk, Dim>(stage + Q, qg + pos, Width, n);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            fetch<Chunk, Chunk>(stage + A, mqk + part * Chunk * Chunk, Chunk);
        }
        fetch<Chunk, Dim>(stage + K, kg + pos, Width, n);
        if constexpr (Summary)
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        // Place all distinct operands in disjoint L0A/L0B ranges.
        auto aw = (__ca__ uint16_t *)0;
        auto aq = (__ca__ uint16_t *)16384;
        auto am = (__ca__ uint16_t *)32768;
        auto ad = (__ca__ uint16_t *)40960;
        auto bs = (__cb__ uint16_t *)0;
        auto bd = (__cb__ uint16_t *)16384;
        auto bk = (__cb__ uint16_t *)32768;
        if (chunk)
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        load_cbuf_to_ca(aw, l1(stage + W), 0, 0, Chunk / 16, Dim / 16, Chunk / 16, Chunk / 16, false);
        if constexpr (!Linear)
            load_cbuf_to_cb(addend, l1(stage + Value), 0, 0, Chunk / 16, V / 16, Chunk / 16, V / 16, true);
        if constexpr (!Summary)
            load_cbuf_to_ca(aq, l1(stage + Q), 0, 0, Chunk / 16, Dim / 16, Chunk / 16, Chunk / 16, false);
        join<PIPE_MTE1>(0);
        load_cbuf_to_cb(bs, l1(State), 0, 0, V / 16, Dim / 16, V / 16, V / 16, false);
        sync<PIPE_MTE1, PIPE_M>();
        // Keep W @ state.T in FP32. The identity multiply adds U without
        // changing the BF16 rounding boundary. FIX writes the corrected
        // values to L1 for both the state update and the attention output.
        mad((__cc__ float *)Corr, (__ca__ BF *)aw, (__cb__ BF *)bs, Chunk, Dim, V, Linear ? 3 : 2, false, false,
            true);
        if constexpr (!Linear)
            // Keep W @ state.T in FP32. The identity multiply adds U without
            // changing the BF16 rounding boundary. FIX writes the corrected
            // values to L1 for both the state update and the attention output.
            mad((__cc__ float *)Corr, (__ca__ BF *)identity, (__cb__ BF *)addend, Chunk, Chunk, V, 3, false, false,
                false);
        store_delta<V>();
        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        if constexpr (!Summary) {
            if (chunk)
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            mad((__cc__ float *)Output, (__ca__ BF *)aq, (__cb__ BF *)bs, Chunk, Dim, V, 0, false, false, true);
            load_cbuf_to_ca(am, l1(stage + A), 0, 0, Chunk / 16, Chunk / 16, Chunk / 16, Chunk / 16, false);
        }
        load_cbuf_to_cb(bk, l1(stage + K), 0, 0, Chunk / 16, Dim / 16, Chunk / 16, Dim / 16, true);
        if (chunk + 2 < count)
            set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);
        load_cbuf_to_ca(ad, l1(Delta), 0, 0, Chunk / 16, V / 16, Chunk / 16, V / 16, true);
        if constexpr (!Summary)
            load_cbuf_to_cb(bd, l1(Delta), 0, 0, Chunk / 16, V / 16, Chunk / 16, V / 16, true);
        sync<PIPE_MTE1, PIPE_M>();
        mad((__cc__ float *)Update, (__ca__ BF *)ad, (__cb__ BF *)bk, V, Chunk, Dim, 3, false, false, true);
        to_vec<V, Dim, true>(Fix, Update);
        both<PIPE_FIX>(3);
        if constexpr (!Summary) {
            mad((__cc__ float *)Output, (__ca__ BF *)am, (__cb__ BF *)bd, Chunk, Chunk, V, 3, false, false, false);
            publish<Chunk, V, true>(out + pos + vbase, Output, Width, n);
            if (chunk + 1 < count)
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
        if (chunk + 1 < count)
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
#elif defined(__DAV_VEC__)
        auto factors = ub<float>(Factors + slot * 16384);

        if (chunk >= 2)
            wait_flag(PIPE_V, PIPE_MTE2, ev);
        load(factors, decay + part * Dim, 1, Dim, Dim);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        wait_intra_block(PIPE_V, 3);
        if (chunk + 1 < count) {
            advance_pack<R>(current, factors, fix, packed);
            sync<PIPE_V, PIPE_MTE3>();
            to_l1(State + lane * R * 32, packed, Dim / 16, R, 1, R);
            set_intra_block(PIPE_MTE3, 0);
        } else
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
                                                              __gm__ float *final_state, int tokens, int first) {
    cp::recurse<32, false, false>(qg, kg, u, w, mqk, decay, start, out, final_state, tokens,
                                  first + get_block_idx());
}

extern "C" void run_main(void *stream, BF *qg, BF *kg, BF *u, BF *w, BF *mqk, float *decay, float *start, BF *out,
                         float *final_state, int tokens, int workers) {
    // Keep each recurrence in a separate mixed block. On smaller grids
    // start the remaining chains with fresh MAD and FIX synchronization.
    constexpr int chains = cp::Heads * (cp::Dim / 32);
    for (int first = 0; first < chains; first += workers) {
        int blocks = workers < chains - first ? workers : chains - first;
        kimi_main<<<blocks, nullptr, stream>>>(qg, kg, u, w, mqk, decay, start, out, final_state, tokens, first);
    }
}
// The two independent affine components use the same transition as the
// output scan, starting from I with no input, and from 0 with input U.
extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_summary(__gm__ BF *kg, __gm__ BF *u, __gm__ BF *w,
                                                                 __gm__ float *decay, __gm__ float *transition,
                                                                 __gm__ float *extension, int tokens, int first) {
    constexpr int per_component = cp::Heads * (cp::Dim / 64);
    int i = first + get_block_idx();
    if (i < per_component)
        cp::recurse<64, true, true>(nullptr, kg, nullptr, w, nullptr, decay, nullptr, nullptr, transition, tokens,
                                    i);
    else
        cp::recurse<64, true, false>(nullptr, kg, u, w, nullptr, decay, nullptr, nullptr, extension, tokens,
                                     i - per_component);
}
extern "C" void run_summary(void *stream, BF *kg, BF *u, BF *w, float *decay, float *transition, float *extension,
                            int tokens, int workers) {
    constexpr int chains = 2 * cp::Heads * (cp::Dim / 64);
    for (int first = 0; first < chains; first += workers) {
        int blocks = workers < chains - first ? workers : chains - first;
        kimi_summary<<<blocks, nullptr, stream>>>(kg, u, w, decay, transition, extension, tokens, first);
    }
}
