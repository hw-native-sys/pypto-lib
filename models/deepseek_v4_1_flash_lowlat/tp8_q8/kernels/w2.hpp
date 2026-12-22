// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "core.hpp"
#if defined(STACK_LOCAL_FOLD) && defined(__DAV_VEC__)
namespace fast::mesh {
__aicore__ inline void begin_fold(args_t a, int worker);
}
#endif

namespace fast::down {
constexpr int Rows = 8;
constexpr int Per = Rows / 2;
constexpr int Depth = DOWN_DEPTH;
static_assert(Depth >= 3 && Depth <= 8);
constexpr int SharedEvent = Depth == 8 ? 15 : 2 * Depth;
constexpr int K = 320, N = 160, Width = 5120, Slots = 48;
constexpr int B = K * N, A = 16 * K, Sb = B / 32, Sa = A / 32;
#if defined(W2_STAGE_SHARED)
constexpr int LoadSlots = Depth, SharedL1 = 384 * 1024;
#else
constexpr int LoadSlots = Depth, SharedL1 = (Depth == 8   ? 455
                                             : Depth == 7 ? 408
                                             : Depth > 4  ? 352
                                                          : 256) *
                                            1024;
#endif
#ifdef STACK_INDEXED_ENTRY
// The reader usually trails the writer by four packets. Alternate
// groups of four pages between the two 256 KiB halves. The final
// two pages can overlap the shared expert. Their first writes wait
// for MTE1 credits 0 and 1, both issued after its final read.
constexpr int L1B = 0, L1A = 4 * B;
static_assert(Depth == 6 && L1A + LoadSlots * (A + Sa) + Depth * Sb <= 256 * 1024);
static_assert(256 * 1024 + 4 * B <= up::L1Sb);
__aicore__ inline int panel_address(int slot, int ring) {
    return ((slot & 4) << 16) + (slot & 3) * B;
}
#else
constexpr int L1B = 0, L1A = B * Depth;
__aicore__ inline int panel_address(int slot, int ring) {
    return L1B + ring * B;
}
#endif
constexpr int L1Sb = L1A + LoadSlots * A, L1Sa = L1Sb + Depth * Sb;
static_assert(L1Sa + LoadSlots * Sa <= SharedL1 && SharedL1 + B + A + Sb + Sa <= 512 * 1024);
#ifdef W2_STAGE_SHARED
static_assert(SharedL1 == up::L1A && B + A + Sb + Sa <= 16 * 4096);
#endif
#ifdef PREFETCH_W2_AT_TAIL
constexpr int RawPitch = 16384;
static_assert(Depth == 6 && (288 * N / 4) <= RawPitch);
#else
constexpr int RawPitch = B / 4;
#endif
// In the standalone control keep the original CCEC expression for the
// compressed offset. Folding the division into a constant changes scalar
// register assignment in the generated AIV loop. The multi-layer images
// use the fixed pitch used when they were first profiled.
#if defined(STATIC_LAYER_FRAME) || defined(PREFETCH_W2_AT_TAIL) || defined(FFN_CLOCKS)
#define DOWN_RAW(index) (Raw + (index) * RawPitch)
#else
static_assert(RawPitch * 4 == B);
#define DOWN_RAW(index) (Raw + (index) * B / 4)
#endif
constexpr int Raw = 0, Expand = Raw + Depth * RawPitch, Result = Expand + B;
#ifdef STACK_INDEXED_ENTRY
// Shift each consecutive FP32 result by one UB bank. The accumulator
// starts on the opposite bank from the first result of every pair.
constexpr int ResultPad = 256;
#else
constexpr int ResultPad = 0;
#endif
constexpr int ResultStep = 8 * N * 4 + ResultPad;
constexpr int Total = Result + Depth * ResultStep + ResultPad, Rounded = Total + 8 * N * 4;
constexpr int Factors = Rounded + 8 * N * 2, Table = Factors + Slots * 64;
static_assert(Table + 256 <= 240 * 1024 && L1Sa + Depth * Sa <= 512 * 1024);

#ifdef __DAV_CUBE__
#ifdef W2_STAGE_SHARED
// Reserve the unused W13 scale bank until all W2 readers finish.
// The final W13 job uses (jobs - 1) & 1. Groups with no job use bank 0.
constexpr int Initial = 3;
static_assert(Initial <= Depth);
__aicore__ inline int phase_scales(int jobs) {
    constexpr int Bank = up::K * up::N / 32;
    static_assert(Depth * Sb <= Bank && up::L1Sb + 2 * Bank <= 512 * 1024);
    static_assert(up::L1Sb >= SharedL1 + B + A + Sb + Sa);
    return up::L1Sb + (jobs & 1) * Bank;
}
__aicore__ inline void prime_scales(bytes sw, int col, int slots, index_list ids, int jobs) {
    const int dst = phase_scales(jobs);
#pragma unroll
    for (int t = 0; t < Initial; ++t)
        if (t < slots)
            to_l1(dst + t * Sb, sw + (ids[t] * 32 + col) * Sb, Sb);
}
#endif

__aicore__ inline void read_shared(bytes x, bytes sx, bytes w, bytes sw, int col) {
    constexpr int W = SharedL1, X = W + B, SW = X + A, SX = SW + Sb;
    SetLoop3Para();
    to_l1(W, w + col * B, B);
    to_l1(SW, sw + col * Sb, Sb);
    nd_to_l1<K>(X, x);
    to_l1(SX, sx, Sa);
}
#ifdef W2_STAGE_SHARED
__aicore__ inline void start_shared(int slots) {
#else
__aicore__ inline void shared(bytes x, bytes sx, bytes w, bytes sw, int col, int slots) {
#endif
    // Independent L1 region lets the two vector lanes push expert 0 immediately.
    constexpr int W = SharedL1, X = W + B, SW = X + A, SX = SW + Sb;
    constexpr int C = Depth * 16 * N * 4;
#ifndef STACK_OPEN_SHARED
    read_shared(x, sx, w, sw, col);
#endif
    order<PIPE_MTE2, PIPE_MTE1>(6);
    a_panel<K>(0, X, SX);
    b_panel<K, N, true>(0, W, SW);
    order<PIPE_MTE1, PIPE_M>();
    dot<K, N>(C, 0, 0);
    if (slots > 0)
        signal<PIPE_M, PIPE_MTE1>(0);
    order<PIPE_M, PIPE_FIX>();
#ifdef W2_STAGE_SHARED
}
__aicore__ inline void publish_shared() {
    constexpr int C = Depth * 16 * N * 4;
#endif
    give_result<N, Rows>(Total, C);
    send2<PIPE_FIX>(SharedEvent);
}
template <bool packed, bool routed = false>
__aicore__ inline void project(bytes x, bytes sx, bytes w, bytes sw, int col, int slots,
                               index_list ids = nullptr, index_list ready = nullptr) {
    SetLoop3Para();
#ifdef W2_ROW_INPUT
    static_assert(Rows == 8 && K == 320);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
#endif
#ifdef W2_WAVE_RELEASE
    const int late = up::early_slots(slots);
#endif
#ifdef W2_STAGE_SHARED
    const int jobs = (4 * slots + (slots + 1) / 2 + 31 - col) / 32;
    const int scales = phase_scales(jobs);
#else
    constexpr int Initial = 0, scales = L1Sb;
#endif
#ifdef W2_ROW_INPUT
    // Pairs never cross the end of the six-slot ring. Read the
    // last activation separately when the expert count is odd.
    constexpr int Batch = 2;
    static_assert(Depth % Batch == 0 && 2 * Depth * A <= 65536);
    static_assert((2 * Depth - 1) * A / 16 + Sa <= 4096);
    const int grouped = slots / Batch * Batch;
#endif
    for (int t = 0; t < slots + Depth - 1; ++t) {
        if (t < slots) {
            int ring = t % Depth;
            if (t >= Depth)
                take<PIPE_MTE1, PIPE_MTE2>(ring);
            int expert = t;
            if constexpr (routed)
                expert = ids[t];
            if constexpr (!packed)
                to_l1(L1B + ring * B, w + (expert * 32 + col) * B, B, ROUTED_READ_HINT);
            if (t >= Initial)
                to_l1(scales + ring * Sb, sw + (expert * 32 + col) * Sb, Sb);
#ifdef W2_WAVE_RELEASE
            if (late && t == late)
                wait_flag_dev(PIPE_MTE2, 12);
#else
            if (slots >= 29 && t == 14)
                wait_flag_dev(PIPE_S, 12);
            if (slots >= 15 && slots < 29 && t == 7)
                wait_flag_dev(PIPE_S, 12);
#endif
#ifdef W2_ROW_INPUT
            copy_gm_to_cbuf_multi_nd2nz((block)(uint64_t)(L1A + ring * A), x + t * A, 0, K, 0, Rows, K, 0,
                                        false);
            if (t % Batch == Batch - 1 || t >= grouped) {
                const int count = t < grouped ? Batch : 1;
                const int head = ring + 1 - count;
                to_l1(L1Sa + head * Sa, sx + (t + 1 - count) * Sa, count * Sa);
                signal<PIPE_MTE2, PIPE_MTE1>(head);
            }
#else
            to_l1(L1A + ring * A, x + t * A, A);
            to_l1(L1Sa + ring * Sa, sx + t * Sa, Sa);
            signal<PIPE_MTE2, PIPE_MTE1>(ring);
#endif
        }
        if (t >= Depth - 1) {
            const int i = t - Depth + 1;
            const int ring = i % Depth;
            const int acc = ring * 16 * N * 4;
#ifdef W2_ROW_INPUT
            if (i % Batch == 0 || i >= grouped)
                take<PIPE_MTE2, PIPE_MTE1>(ring);
#else
            take<PIPE_MTE2, PIPE_MTE1>(ring);
#endif
            // The entire 160 x 320 right matrix occupies 50 KiB in L0B.
            // Two 80-column subpanels allow the next transfer during MAD.
            static_assert(N == 160 && K == 320 && routed && packed);
            constexpr int First = N / 2;
#ifdef W2_ROW_INPUT
            // Retain the fixed zero stripe in both L0B halves.
            constexpr int Live = 288;
            static_assert(K == Live + 32 && First * K * 2 <= 65536);
            const int blocks = i ? Live / 32 : K / 32;
#else
            constexpr int blocks = K / 32;
#endif
            if (i == 0)
                take<PIPE_M, PIPE_MTE1>(0);
#ifdef W2_ROW_INPUT
            // MTE1 alternates two full sets of six L0A pages.
            // The 160-byte scales use a 320-byte L0A MX stride.
            const int a = (i % (2 * Depth)) * A;
            if (i % Batch == 0 || i >= grouped) {
                const int count = i < grouped ? Batch : 1;
                auto src = (__cbuf__ int8_t *)(uint64_t)(L1A + ring * A);
                auto mx = (__cbuf__ void *)(uint64_t)(L1Sa + ring * Sa);
                load_cbuf_to_ca((__ca__ int8_t *)(uint64_t)a, src, 0, 0, 1, count * (K / 32), 1, 1, false);
                load_cbuf_to_ca_mx(a / 16, mx, 0, 0, count, K / 64, K / 64, K / 32);
            }
#else
            int a = (i & 1) * A;
            a_panel<K>(a, L1A + (i % LoadSlots) * A, L1Sa + (i % LoadSlots) * Sa);
#endif
            recv2<PIPE_MTE1>(ring);
            if (i >= Depth)
                take<PIPE_FIX, PIPE_M>(ring);
#pragma unroll
            for (int p = 0; p < 2; p++) {
                int b = p * First * K;
                int width = p ? N - First : First;
                if (i)
                    take<PIPE_M, PIPE_MTE1>(p);
                load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b,
                                (__cbuf__ int8_t *)(uint64_t)panel_address(i, ring), p * (First / 16), 0,
                                width / 16, blocks, N / 16, width / 16, false);
                load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)(uint64_t)(scales + ring * Sb + b / 32), 0, 0,
                                   width / 16, K / 64, K / 64, K / 64);
                if (p && i + Depth < slots) {
                    signal<PIPE_MTE1, PIPE_MTE2>(ring);
                    send2<PIPE_MTE1>(ring);
                }
                order<PIPE_MTE1, PIPE_M>(p);
                if (p)
                    dot<K, N - First>(acc + 16 * First * 4, a, b);
                else
                    dot<K, First>(acc, a, b);
                if (i + 1 < slots)
                    signal<PIPE_M, PIPE_MTE1>(p);
            }
            order<PIPE_M, PIPE_FIX>();
            if (i >= Depth)
                recv2<PIPE_FIX>(Depth + ring);
            give_result<N, Rows>(Result + ring * ResultStep, acc);
            send2<PIPE_FIX>(Depth + ring);
            if (i + Depth < slots)
                signal<PIPE_FIX, PIPE_M>(ring);
        }
    }
}
#endif

#ifdef __DAV_VEC__
#ifdef PAIR_RETIRE
// Route factors were included before activation quantization. Consume
// two independent Cube outputs with a single accumulator load and store.
// Keep the two FP32 additions in chronological order, including odd tails.
template <bool Second> __aicore__ inline void sum_pair(__ubuf__ float *acc, __ubuf__ float *src) {
    static_assert(Per == 4 && Per * N == 640 && (Depth == 4 || Depth == 6));
    __VEC_SCOPE__ {
        auto full = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 10; ++i) {
            vector_f32 y, a, b;
            vlds(y, acc, 64 * i, NORM);
            vlds(a, src, 64 * i, NORM);
            if constexpr (Second)
                vlds(b, src + ResultStep / sizeof(float), 64 * i, NORM);
            vadd(y, y, a, full, MODE_ZEROING);
            if constexpr (Second)
                vadd(y, y, b, full, MODE_ZEROING);
            vsts(y, acc, 64 * i, NORM_B32, full);
        }
    }
}
#endif
__aicore__ inline void increment(__ubuf__ float *y, __ubuf__ float *z, __ubuf__ float *coeff, int init) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
#if defined(W2_ROW_INPUT) && defined(WEIGHT_HIDDEN)
        // Coefficients were folded into the rounded hidden values.
        // Across the four rows there are exactly ten full vectors.
        static_assert(N * Per == 640);
        for (uint16_t j = 0; j < 10; ++j) {
            vector_f32 p, v;
            vlds(p, z, j * 64, NORM);
            if (!init) {
                vlds(v, y, j * 64, NORM);
                vadd(p, v, p, all, MODE_ZEROING);
            }
            vsts(p, y, j * 64, NORM_B32, all);
        }
#else
        auto last = pset_b32(PAT_VL32);
        for (uint16_t r = 0; r < Per; ++r) {
#pragma unroll
            for (uint16_t j = 0; j < 3; j++) {
                auto mask = j == 2 ? last : all;
                vector_f32 a, b, p;
                int off = r * N + j * 64;
                vlds(p, z, off, NORM);
                if (!init) {
                    vlds(b, y, off, NORM);
                    vadd(p, b, p, mask, MODE_ZEROING);
                }
                vsts(p, y, off, NORM_B32, mask);
            }
        }
#endif
    }
}
__aicore__ inline void round16(__ubuf__ float *y, __ubuf__ bfloat16_t *dst) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < Per * N / 64; ++i) {
            vector_f32 a;
            vector_bf16 b;
            vlds(a, y, i * 64, NORM);
            vcvt(b, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b, dst, i * 64, PK_B32, all);
        }
    }
}
template <bool packed, bool routed = false>
__aicore__ inline void finish(bytes w, bytes weights, bytes lut, bytes out, int col, int lane, int slots,
                              index_list ids = nullptr
#ifdef STACK_LOCAL_FOLD
                              ,
                              args_t following = nullptr
#endif
) {
    constexpr int Lead = packed ? Depth - 1 : 0;
    static_assert(packed && routed && K == 320 && N == 160);
    // Physical input stride remains K=320. Only 288 channels can be live.
    // The layer chain needs the L1 zero stripe only for the initial
    // pair of L0B loads. The standalone entry fills every L1 page.
    constexpr int Piece = 288 * N / 2;
    constexpr int Blank = Table + 256;
    static_assert(Blank + 32 * N <= 240 * 1024);
#ifdef W2_SEED_PAIR
    static_assert(Depth == 6 && Expand == up::Expand && L1B == 0 && RawPitch == 16384);
    const bool seeded = slots >= 2 && col < 4 * slots + (slots + 1) / 2;
    static_assert(Piece == up::DownPiece && up::DownPitch + Piece == B);
    constexpr int Pitch = up::DownPitch;
    const bool sent = slots >= up::FirstPush;
#else
    constexpr int Pitch = B / 2;
    constexpr bool sent = false;
#endif
    if (lane == 1 && slots > 0 && !sent) {
        __VEC_SCOPE__ {
            vector_u8 z;
            auto mask = pset_b8(PAT_ALL);
            vbr(z, (uint8_t)0);
            for (uint16_t i = 0; i < 20; i++)
                vsts(z, (row)Blank, i * 256, NORM_B8, mask);
        }
        order<PIPE_V, PIPE_MTE3>(6);
#ifdef W2_ROW_INPUT
        copy_ubuf_to_cbuf((block)(L1B + Piece * 2), (row)Blank, 0, 1, N, 0, 0);
#else
        for (int ring = 0; ring < Depth && ring < slots; ++ring)
            copy_ubuf_to_cbuf((block)(L1B + ring * B + Piece * 2), (row)Blank, 0, 1, N, 0, 0);
#endif
    }
    if constexpr (packed && routed)
        make_lut((row)Table);
    if constexpr (packed && !routed)
        to_ub(Table, lut, 256);
    signal<PIPE_MTE2, PIPE_V>(6);
    const int count = slots + 2 * Lead;
#ifdef W2_CURSOR
    // With a five-packet lead each successive consumer is on the
    // next page of a six-page ring. Advance once per loop, including
    // the drain iterations, without scalar division on the hot path.
    static_assert(Depth == 6 && Lead == 5 && packed && routed);
    int next = 0;
#endif
    for (int t = 0; t < count; ++t) {
#ifdef W2_CURSOR
        const int index = next;
        next = index + 1 == Depth ? 0 : index + 1;
#endif
        if constexpr (packed) {
            if (t < slots) {
#ifdef W2_CURSOR
                const int ring = index;
#else
                const int ring = t % Depth;
#endif
                if (t >= Depth)
                    take<PIPE_V, PIPE_MTE2>(ring);
                int expert = t;
                if constexpr (routed)
                    expert = ids[t];
#ifdef PREFETCH_W2_AT_TAIL
                static_assert(packed && routed && Piece == 288 * 160 / 2);
                // A worker with no W13 job cannot have handed off its pages.
                const bool primed = col < 4 * slots + (slots + 1) / 2;
                if (!primed || t >= Depth)
#endif
                    to_ub(DOWN_RAW(ring), w + (expert * 32 + col) * B / 2 + lane * Piece / 2, Piece / 2,
                          ROUTED_READ_HINT);
                signal<PIPE_MTE2, PIPE_V>(ring);
            }
        }
        if (!t)
            take<PIPE_MTE2, PIPE_V>(6);
        // With eight banks, event 15 first publishes the shared result,
        // then protects result slot seven. Consume it on the vector pipe
        // BEFORE expanding input slot seven. V -> MTE3 -> Cube guarantees
        // the second publication cannot overtake this first wait. Small
        // slot counts also execute this point before any accumulation.
        if constexpr (routed && Depth == 8) {
            static_assert(packed && Lead == 7);
            if (t == Lead + 3)
                wait_intra_block(PIPE_V, SharedEvent);
        }
        if constexpr (packed) {
            int k = t - Lead;
            if (k >= 0 && k < slots) {
#ifdef W2_CURSOR
                int ring = next;
#else
                int ring = k % Depth;
#endif
                int half = k % 2;
                int dest = Expand + half * Pitch;
                take<PIPE_MTE2, PIPE_V>(ring);
                if (k >= 2)
                    take<PIPE_MTE3, PIPE_V>(half);
#ifdef W2_SEED_PAIR
                if (!seeded || k >= 2)
#endif
                    unpack<Piece>((row)DOWN_RAW(ring), (row)Table, (row)dest);
                if (k + Depth < slots)
                    signal<PIPE_V, PIPE_MTE2>(ring);
                // Return both credits at the usual point, even for the
                // first pair of weight halves already in L1.
                if (k || !sent) {
                    order<PIPE_V, PIPE_MTE3>();
                    if (k >= Depth)
                        wait_intra_block(PIPE_MTE3, ring);
                    copy_ubuf_to_cbuf((block)(uint64_t)(panel_address(k, ring) + lane * Piece), (row)dest,
                                      0, 1, Piece / 32, 0, 0);
                    set_intra_block(PIPE_MTE3, ring);
                }
                if (k + 2 < slots)
                    signal<PIPE_MTE3, PIPE_V>(half);
#ifdef STACK_LOCAL_FOLD
                // Only expanded weights and W2 accumulators are live now.
                // Reuse 13 KiB of the expired packed input pages.
                static_assert(Depth == 6 && Expand >= 32768);
                if (k + 1 == slots && following) {
                    order<PIPE_V, PIPE_MTE2>(6);
                    mesh::begin_fold(following, 2 * col + lane);
                }
#endif
            }
        }
#ifdef PAIR_RETIRE
        static_assert(packed && routed && (Lead == 3 || Lead == 5));
        if (t >= 2 * Lead) {
            int j = t - 2 * Lead;
            int ring = next + 1 == Depth ? 0 : next + 1;
            if (!j)
                wait_intra_block(PIPE_V, SharedEvent);
            wait_intra_block(PIPE_V, Depth + ring);
            if (j & 1) {
                sum_pair<true>((__ubuf__ float *)Total, (__ubuf__ float *)(Result + (ring - 1) * ResultStep));
                if (j - 1 + Depth < slots)
                    set_intra_block(PIPE_V, Depth - 1 + ring);
                if (j + Depth < slots)
                    set_intra_block(PIPE_V, Depth + ring);
            } else if (j + 1 == slots) {
                sum_pair<false>((__ubuf__ float *)Total, (__ubuf__ float *)(Result + ring * ResultStep));
            }
        }
#else
        if (t >= 2 * Lead) {
            const int j = t - 2 * Lead;
            const int ring = j % Depth;
            if constexpr (routed && Depth < 8)
                if (j == 0)
                    wait_intra_block(PIPE_V, SharedEvent);
            wait_intra_block(PIPE_V, Depth + ring);
            increment((__ubuf__ float *)Total, (__ubuf__ float *)(Result + ring * ResultStep),
                      (__ubuf__ float *)Factors + j * 16 + lane * Per, !routed && j == 0);
            if (j + Depth < slots)
                set_intra_block(PIPE_V, Depth + ring);
        }
#endif
    }
    if constexpr (routed && Depth < 8)
        if (!slots)
            wait_intra_block(PIPE_V, SharedEvent);
#ifndef OWNER_RAW_DATA
    round16((__ubuf__ float *)Total, (__ubuf__ bfloat16_t *)Rounded);
    order<PIPE_V, PIPE_MTE3>();
#endif
#ifndef OWNER_EPILOGUE
    to_gm(out + (lane * Per * Width + col * N) * 2, Rounded, Per, N * 2, Width * 2);
#endif
}
#undef DOWN_RAW
#endif
template <bool packed> __aicore__ inline void invoke(args_t args) {
    int col = get_block_idx(args);
    int slots = (int)args[7];
    auto ctrl = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(ctrl, 51));
    project<packed>(arg(args, 0), arg(args, 1), arg(args, 2), arg(args, 3), col, slots);
#elif defined(__DAV_VEC__)
    set_ctrl(sbitset1(ctrl, 60));
    finish<packed>(arg(args, 2), (bytes)arg<float>(args, 4), arg(args, 5), (bytes)arg<bfloat16_t>(args, 6),
                   col, get_sub_block_id(args), slots);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
} // namespace fast::down
