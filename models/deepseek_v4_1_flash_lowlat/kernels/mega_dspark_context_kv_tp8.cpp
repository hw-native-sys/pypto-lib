// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Split pure-unit TP8 DSpark context projection & KV cache publication (zero SYNCALL, zero sync_start):
//   Pure AIC (mode 0, 32 Cubes): 4-slot K=512 ring main_proj [16, 15360] x [15360, 5120] -> PROJ_BF16.
//   Pure AIC (mode 1, 24 Cubes): all 3 draft layers' wkv [16, 5120] x [5120, 512] in parallel -> KV_PROJ_ALL.
//   Pure AIV (mode 0, 40 AIVs): target_hidden [active, 15360] BF16 -> MXFP8 MAIN_PAYLOAD + MAIN_SCALES.
//   Pure AIV (mode 1, 8 AIVs): per-row Newton RMSNorm, BF16 rounding and MXFP8 KV quantization.
//   Pure AIV (mode 3, 24 AIVs): all 3 draft layers' window_publish (RMSNorm + RoPE + FP8 -> WIN_CACHE).
#include <cstdint>
#include <pto/pto-inst.hpp>
#define MEGA_SYNC_ONLY
#include "mega_tp8_args.hpp"
#undef MEGA_SYNC_ONLY
#include "tensor.h"
#include "draft/context_layout.hpp"
#include "intrinsic.h"
#include "mega_reuse_qkv_vf.hpp"

using namespace pto;

namespace {
constexpr int T_PAD = 16;
constexpr int D = 5120;
constexpr int MAIN_IN = 3 * D; // 15360
constexpr int HEAD_DIM = 512;
constexpr int DRAFT_LAYERS = 3;
constexpr int WIN_BYTES = 544;

constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }

enum CtxField {
    MAIN_PAYLOAD = 0,                                  // [16, 15360] FP8 = 245,760 B
    MAIN_SCALES = MAIN_PAYLOAD + T_PAD * MAIN_IN,      // [16, 480] MX_A_ZZ = 7,680 B
    PROJ_BF16 = MAIN_SCALES + aligned(T_PAD * (MAIN_IN / 32)),
    KV_PAYLOAD = PROJ_BF16 + T_PAD * D * 2,            // [16, 5120] FP8 = 81,920 B
    KV_SCALES = KV_PAYLOAD + T_PAD * D,                // [16, 160] exponent bytes
    KV_PROJ_ALL = KV_SCALES + aligned(T_PAD * (D / 32))
};
constexpr int CTX_WS_BYTES = aligned(KV_PROJ_ALL + DRAFT_LAYERS * T_PAD * HEAD_DIM * 2) + 512;
static_assert(MAIN_SCALES == 245760 && PROJ_BF16 == 253440);
static_assert(KV_PAYLOAD == 417280 && KV_SCALES == 499200 && KV_PROJ_ALL == 501760);
static_assert(CTX_WS_BYTES == 551424 && KV_PROJ_ALL == draft_group::ContextProjection);

using Args = __gm__ int64_t*;
using BF = bfloat16_t;
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;

#if defined(__DAV_CUBE__)
#ifdef LM_HEAD_TARGET_TAP
enum CubeArg {
    C_MAIN_W = TAP_WEIGHT, C_MAIN_SW = TAP_SCALE, C_WKV = CONTEXT_WEIGHT, C_SWKV = CONTEXT_SCALE,
    C_WS = CONTEXT_WS
};
#else
enum CubeArg {
    // In (0..6) -> InOut (7) -> Scalar (8..10)
    C_MAIN_W = 0,
    C_MAIN_SW = 1,
    C_WKV = 2,
    C_SWKV = 3,
    C_WS = 7,
    C_TOKENS = 8,
    C_BANK_SIZE = 9,
    C_MODE = 10
};
static_assert(C_MAIN_W == 0 && C_WS == 7 && C_BANK_SIZE == 9 && C_MODE == 10);
#endif

template <class T>
__aicore__ inline __gm__ T* c_data(Args args, CubeArg arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <class T>
__aicore__ inline __gm__ T* c_ws(Args args, CtxField field) {
    auto base = reinterpret_cast<uint64_t>(c_data<uint8_t>(args, C_WS));
    auto alignedBase = (base + 511) & ~uint64_t(511);
    return reinterpret_cast<__gm__ T*>(alignedBase + static_cast<int>(field));
}

template <int R, int C, Layout L>
using Scale = GlobalTensor<E8, TileShape2D<E8, R, C, L>, BaseShape2D<E8, R, C, L>, L>;
template <int R, int C> using Mat = Tile<TileType::Mat, F8, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template <int K>
using ScaleA = Tile<TileType::Mat, E8, T_PAD, K / 32, BLayout::RowMajor, T_PAD, K / 32, SLayout::RowMajor, 32>;
template <int K, int N>
using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
template <int N> using Acc = Tile<TileType::Acc, float, T_PAD, N, BLayout::ColMajor, T_PAD, N, SLayout::RowMajor, 1024>;

// The standalone projection covers 32 x 160 columns. With the target head
// each rank instead owns twenty N32 panels of the same replicated matrix.
template <int NT = 160>
__aicore__ __attribute__((noinline)) void run_main_proj(Args args, int worker) {
    static_assert(NT == 32 || NT == 160);
    constexpr int KT = 512;
    constexpr int INNER_K = 128;
    constexpr int K_STEPS = MAIN_IN / KT; // 30
    constexpr int RING_SLOTS = 4;
    constexpr int SA_L1_BASE = 0;                                // 7,680 B
    constexpr int SB_L1_BASE = 8192;                             // 76,800 B
    constexpr int RING_BASE = NT == 32 ? 24 * 1024 : 86016;
    constexpr int A_SLOT_BYTES = T_PAD * KT;                     // 8,192 B
    constexpr int W_SLOT_BYTES = KT * NT;                        // 81,920 B
    constexpr int SLOT_BYTES = A_SLOT_BYTES + W_SLOT_BYTES;      // 90,112 B
    constexpr int A_L0_BYTES = T_PAD * INNER_K;                  // 2,048 B
    constexpr int B_L0_BYTES = INNER_K * NT;                     // 20,480 B
    static_assert(SA_L1_BASE + T_PAD * (MAIN_IN / 32) <= SB_L1_BASE);
    static_assert(SB_L1_BASE + (MAIN_IN / 32) * NT <= RING_BASE);
    static_assert(RING_BASE + RING_SLOTS * SLOT_BYTES <= (NT == 32 ? 160 : 512) * 1024);
    static_assert(2 * A_L0_BYTES <= 65536 && 2 * B_L0_BYTES <= 65536);
    static_assert(2 * (A_L0_BYTES / 16) <= 4096 && 2 * (B_L0_BYTES / 16) <= 4096);

    const int col = worker * NT;
    auto a_gm = c_ws<F8>(args, MAIN_PAYLOAD);
    auto sa_gm = c_ws<E8>(args, MAIN_SCALES);
    auto w_gm = c_data<F8>(args, C_MAIN_W);
    auto sw_gm = c_data<E8>(args, C_MAIN_SW);
    auto out_gm = c_ws<BF>(args, PROJ_BF16);

    ScaleA<MAIN_IN> sa_l1;
    ScaleB<MAIN_IN, NT> sb_l1;
    TASSIGN(sa_l1, SA_L1_BASE);
    TASSIGN(sb_l1, SB_L1_BASE);
    Scale<T_PAD, MAIN_IN / 32, Layout::MX_A_ZZ> sa_src(sa_gm);
    Scale<MAIN_IN / 32, NT, Layout::MX_B_NN> sb_src(sw_gm + static_cast<int64_t>(col) * (MAIN_IN / 32));
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sb_l1, sb_src);
    auto load_weight = [&](int step, int slot) __aicore__ {
        const int base = RING_BASE + slot * SLOT_BYTES;
        const int k0 = step * KT;
        Mat<KT, NT> w_tile;
        TASSIGN(w_tile, base + A_SLOT_BYTES);
        using NZ = GlobalTensor<F8, Shape<1, NT / 32, KT / 16, 16, 32>,
                                pto::Stride<MAIN_IN * D, MAIN_IN * 32, 512, 32, 1>, Layout::NZ>;
        NZ w_src(w_gm + static_cast<int64_t>(col) * MAIN_IN + static_cast<int64_t>(k0) * 32);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w_tile, w_src);
    };
    auto issue_slot = [&](int step, int slot) __aicore__ {
        Mat<T_PAD, KT> a_tile;
        TASSIGN(a_tile, RING_BASE + slot * SLOT_BYTES);
        ND<F8, T_PAD, KT, MAIN_IN> a_src(a_gm + step * KT);
        TLOAD(a_tile, a_src);
        if (NT != 32 || step >= RING_SLOTS) load_weight(step, slot);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    };
#ifdef LM_HEAD_TARGET_TAP
    // The first four Tap panels and all five vocabulary slots coexist.
    // Only the scale and payload of X depend on the vector quantizers.
    static_assert(NT == 32 && RING_BASE + RING_SLOTS * SLOT_BYTES <= head_projection::XBytes);
    for (int s = 0; s < RING_SLOTS; ++s) load_weight(s, s);
    wait_intra_block(PIPE_MTE2, tap_schedule::InputReady);
#endif
    TLOAD(sa_l1, sa_src);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    for (int s = 0; s < RING_SLOTS; ++s)
        issue_slot(s, s);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    Acc<NT> acc;
    TASSIGN(acc, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

    for (int step = 0; step < K_STEPS; ++step) {
        const int slot = step & (RING_SLOTS - 1);
        const int base = RING_BASE + slot * SLOT_BYTES;
        Mat<T_PAD, KT> a_tile;
        Mat<KT, NT> w_tile;
        TASSIGN(a_tile, base);
        TASSIGN(w_tile, base + A_SLOT_BYTES);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));

#pragma unroll
        for (int sub = 0; sub < KT / INNER_K; ++sub) {
            const int bank = sub & 1;
            const auto ev = static_cast<event_t>(bank);
            const int global_k = step * KT + sub * INNER_K;
            Tile<TileType::Left, F8, T_PAD, INNER_K, BLayout::ColMajor, T_PAD, INNER_K, SLayout::RowMajor, 512> la;
            Tile<TileType::Right, F8, INNER_K, NT, BLayout::RowMajor, INNER_K, NT, SLayout::ColMajor, 512> lb;
            Tile<TileType::ScaleLeft, E8, T_PAD, INNER_K / 32, BLayout::RowMajor, T_PAD, INNER_K / 32,
                 SLayout::RowMajor, 32> lsa;
            Tile<TileType::ScaleRight, E8, INNER_K / 32, NT, BLayout::ColMajor, INNER_K / 32, NT,
                 SLayout::ColMajor, 32> lsb;
            TASSIGN(la, bank * A_L0_BYTES);
            TASSIGN(lb, bank * B_L0_BYTES);
            TASSIGN(lsa, bank * (A_L0_BYTES / 16));
            TASSIGN(lsb, bank * (B_L0_BYTES / 16));
            wait_flag(PIPE_M, PIPE_MTE1, ev);
            TEXTRACT(la, a_tile, 0, sub * INNER_K);
            TEXTRACT(lsa, sa_l1, 0, global_k / 32);
            TExtractToB<decltype(lb), Mat<KT, NT>, true, false>(lb.data(), w_tile.data(), sub * INNER_K, 0);
            TEXTRACT(lsb, sb_l1, global_k / 32, 0);
            set_flag(PIPE_MTE1, PIPE_M, ev);
            wait_flag(PIPE_MTE1, PIPE_M, ev);
            if (step == 0 && sub == 0)
                TMATMUL_MX(acc, la, lsa, lb, lsb);
            else
                TMATMUL_MX(acc, acc, la, lsa, lb, lsb);
            set_flag(PIPE_M, PIPE_MTE1, ev);
        }

        if (step + RING_SLOTS < K_STEPS) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            issue_slot(step + RING_SLOTS, slot);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<BF, T_PAD, NT, D> out(out_gm + col);
    TSTORE(out, acc);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}

// Mode 1: 24 Cubes (3 draft layers x 8 N=64 panels) run all 3 layers' kv_proj in parallel
// with a 4-slot K=512 pipelined W ring so TMATMUL_MX begins after the first 32 KiB weight chunk.
template <bool Grouped>
__aicore__ __attribute__((noinline)) void run_kv_proj_3layers(Args args, int worker, int bank_size) {
    constexpr int NT = 64;
    constexpr int KT = 512;
    constexpr int STEPS = D / KT; // 10
    constexpr int RING_SLOTS = 4;
    constexpr int A_BASE = 0;                          // 81,920 B ([16, 5120] FP8)
    constexpr int SA_BASE = A_BASE + T_PAD * D;        // 81,920 + 2,560 -> 84,480
    constexpr int SW_BASE = 84992;                     // 10,240 B ([160, 64] MX_B_NN)
    constexpr int W_RING_BASE = 96256;                 // 512-B aligned
    constexpr int W_SLOT_BYTES = KT * NT;              // 32,768 B
    constexpr int A_L0_BYTES = T_PAD * KT;             // 8,192 B
    constexpr int B_L0_BYTES = KT * NT;                // 32,768 B
    static_assert(SA_BASE + T_PAD * (D / 32) <= SW_BASE);
    static_assert(SW_BASE + (D / 32) * NT <= W_RING_BASE);
    static_assert(W_RING_BASE + RING_SLOTS * W_SLOT_BYTES <= 512 * 1024);
    static_assert(2 * A_L0_BYTES <= 65536 && 2 * B_L0_BYTES <= 65536);

    const int layer = worker / 8;
    const int panel = worker % 8;
    const int weight_layer = bank_size > 1 ? (layer % bank_size) : 0;

    Mat<T_PAD, D> a;
    ScaleA<D> sa;
    ScaleB<D, NT> sw;
    TASSIGN(a, A_BASE);
    TASSIGN(sa, SA_BASE);
    TASSIGN(sw, SW_BASE);

    auto w_base = c_data<F8>(args, C_WKV) + static_cast<int64_t>(weight_layer) * (D * HEAD_DIM) +
                  static_cast<int64_t>(panel * NT) * D;
    Scale<D / 32, NT, Layout::MX_B_NN> gsw(
        c_data<E8>(args, C_SWKV) + static_cast<int64_t>(weight_layer) * ((D / 32) * HEAD_DIM) + panel * (D / 32) * NT);
    ND<F8, T_PAD, D> ga(c_ws<F8>(args, KV_PAYLOAD));
    auto load_input = [&]() __aicore__ {
        TLOAD(a, ga);
        // Convert 80 consecutive exponent pairs per row to MX_A_ZZ on ingress.
        constexpr uint64_t pairs = D / 64;
        set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
        pto::A5LoadOp<>::template TLoadCubeInstr<pto::Layout::DN>(
            reinterpret_cast<__cbuf__ uint16_t*>(SA_BASE),
            reinterpret_cast<__gm__ uint16_t*>(c_ws<E8>(args, KV_SCALES)), D / 32, pairs, T_PAD, 512);
    };
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sw, gsw);

    auto issue_w = [&](int step, int slot) __aicore__ {
        Mat<KT, NT> w_tile;
        TASSIGN(w_tile, W_RING_BASE + slot * W_SLOT_BYTES);
        using NZ = GlobalTensor<F8, Shape<1, NT / 32, KT / 16, 16, 32>,
                                pto::Stride<D * HEAD_DIM, D * 32, 512, 32, 1>, Layout::NZ>;
        NZ gw(w_base + static_cast<int64_t>(step * KT) * 32);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w_tile, gw);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    };

    for (int s = 0; s < RING_SLOTS; ++s)
        issue_w(s, s);
    // The projection weights can enter the retired LM banks before
    // the all-gather and RMS release the two context operands.
#ifdef LM_HEAD_TARGET_TAP
    wait_intra_block(PIPE_MTE2, tap_schedule::ContextReady);
#else
    if constexpr (Grouped) mega_sync::aic_wait<4, PIPE_MTE2>();
#endif
    load_input();
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    Acc<NT> acc;
    TASSIGN(acc, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

    for (int step = 0; step < STEPS; ++step) {
        const int slot = step & (RING_SLOTS - 1);
        const int bank = step & 1;
        const auto ev = static_cast<event_t>(bank);
        Mat<KT, NT> w_tile;
        TASSIGN(w_tile, W_RING_BASE + slot * W_SLOT_BYTES);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));

        Tile<TileType::Left, F8, T_PAD, KT, BLayout::ColMajor, T_PAD, KT, SLayout::RowMajor, 512> la;
        Tile<TileType::Right, F8, KT, NT, BLayout::RowMajor, KT, NT, SLayout::ColMajor, 512> lb;
        Tile<TileType::ScaleLeft, E8, T_PAD, KT / 32, BLayout::RowMajor, T_PAD, KT / 32, SLayout::RowMajor, 32> lsa;
        Tile<TileType::ScaleRight, E8, KT / 32, NT, BLayout::ColMajor, KT / 32, NT, SLayout::ColMajor, 32> lsb;
        TASSIGN(la, bank * A_L0_BYTES);
        TASSIGN(lb, bank * B_L0_BYTES);
        TASSIGN(lsa, bank * (A_L0_BYTES / 16));
        TASSIGN(lsb, bank * (B_L0_BYTES / 16));
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(la, a, 0, step * KT);
        TEXTRACT(lsa, sa, 0, step * (KT / 32));
        TExtractToB<decltype(lb), Mat<KT, NT>, true, false>(lb.data(), w_tile.data(), 0, 0);
        TEXTRACT(lsb, sw, step * (KT / 32), 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (step == 0)
            TMATMUL_MX(acc, la, lsa, lb, lsb);
        else
            TMATMUL_MX(acc, acc, la, lsa, lb, lsb);
        set_flag(PIPE_M, PIPE_MTE1, ev);

        if (step + RING_SLOTS < STEPS) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            issue_w(step + RING_SLOTS, slot);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<BF, T_PAD, NT, HEAD_DIM> out(c_ws<BF>(args, KV_PROJ_ALL) + layer * (T_PAD * HEAD_DIM) + panel * NT);
    TSTORE(out, acc);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}

#elif defined(__DAV_VEC__)
#ifdef LM_HEAD_TARGET_TAP
enum VecArg { V_TARGET_HIDDEN = TAPS, V_WS = CONTEXT_WS };
#else
enum VecArg {
    // In (0..5) -> InOut (6..7) -> Scalar (8..10)
    V_TARGET_HIDDEN,
    V_MAIN_NORM,
    V_KV_NORM,
    V_CTX_COS,
    V_CTX_SIN,
    V_CTX_SLOTS,
    V_WIN_CACHE,
    V_WS,
    V_TOKENS,
    V_BANK_SIZE,
    V_MODE
};
static_assert(V_TARGET_HIDDEN == 0 && V_WIN_CACHE == 6 && V_WS == 7 && V_TOKENS == 8 && V_MODE == 10);
#endif

template <class T>
__aicore__ inline __gm__ T* v_data(Args args, int arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int64_t v_stride0(Args args, VecArg arg) {
    return reinterpret_cast<__gm__ Tensor*>(args[arg])->strides[0];
}

template <class T>
__aicore__ inline __gm__ T* v_ws(Args args, CtxField field) {
    auto base = reinterpret_cast<uint64_t>(v_data<uint8_t>(args, V_WS));
    auto alignedBase = (base + 511) & ~uint64_t(511);
    return reinterpret_cast<__gm__ T*>(alignedBase + static_cast<int>(field));
}

template <class T, int R, int C> using Vec = Tile<TileType::Vec, T, R, C>;

using mega_sync::load_vec;
using mega_sync::store_vec;
using mega_sync::loaded;
using mega_sync::computed;

template <class T, int C, int Pitch, class TileT>
__aicore__ inline void load_rows(TileT& tile, __gm__ T* ptr, int rows) {
    using Dims = Shape<1, 1, 1, -1, C>;
    using Steps = pto::Stride<T_PAD * Pitch, T_PAD * Pitch, T_PAD * Pitch, Pitch, 1>;
    GlobalTensor<T, Dims, Steps> gm(ptr, Dims(1, 1, 1, rows, C), Steps());
    TLOAD(tile, gm);
}

// Quantize one [active, 128] BF16 strip into [16, 128] FP8 + [1, 64] MX_A_ZZ scales.
template <int Pitch>
__aicore__ inline void quantize_strip_128(__gm__ BF* src_gm, __gm__ int8_t* dst_x, __gm__ uint8_t* dst_sx,
                                          int col, int active) {
    Tile<TileType::Vec, BF, T_PAD, 128, BLayout::RowMajor, -1, 128> live(active);
    Tile<TileType::Vec, BF, T_PAD, 128, BLayout::RowMajor, T_PAD, 128, SLayout::NoneBox, 512,
         PadValue::Zero> padded;
    Vec<BF, T_PAD, 128> full_bf;
    Vec<int8_t, T_PAD, 128> packed;
    Vec<BF, 1, 64> maximum, scale;
    Tile<TileType::Vec, uint8_t, 1, 64, BLayout::RowMajor, 1, 64, SLayout::NoneBox, 32> exponents;
    Tile<TileType::Vec, uint8_t, 16, 4, BLayout::RowMajor, 16, 4, SLayout::RowMajor, 32> zz;
    Vec<uint8_t, 1, 96> tmp;
    Vec<uint8_t, 1, 64> flat;

    TASSIGN(live, 0);
    TASSIGN(padded, 0);
    TASSIGN(full_bf, 0);
    TASSIGN(packed, 4096);
    TASSIGN(maximum, 6144);
    TASSIGN(scale, 6400);
    TASSIGN(exponents, 6656);
    TASSIGN(tmp, 6912);
    TASSIGN(zz, 7168);
    TASSIGN(flat, 7168);

    if (active > 0) {
        load_rows<BF, 128, Pitch>(live, src_gm + col, active);
        loaded();
        TFILLPAD<TFillPadMode::InPlace>(padded, live);
    } else {
        TEXPANDS(full_bf, BF(0));
    }
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, full_bf, &exponents, &maximum, &scale);
    TMOV(zz, exponents, tmp);
    computed();
    store_vec<int8_t, T_PAD, 128, Pitch>(dst_x + col, packed);
    store_vec<uint8_t, 1, 64>(dst_sx + col / 2, flat);
    mega_sync::drain_mte3<EVENT_ID7>();
}

// Build all six radix-8 planes once for the three grouped layers.
// The sparse timing fixture does not upload the routed weight tensors.
// Signed radix-8 digits in units of 1/512. Both E4M3FN NaNs map to zero.
// Preserve the checkpoint table's signed zeros and tie choices.
__aicore__ inline uint64_t digits(unsigned raw) {
    const unsigned mag = raw & 127;
    if (mag == 127) return 0;
    const int exp = mag >> 3;
    int units = exp ? (8 + (mag & 7)) << (exp - 1) : mag;
    uint64_t codes = 0;
    for (int c = 0; c < 6; ++c) {
        int d = c == 5 ? units : ((units + 3) & 7) - 3;
        if (d == 4 && (c == 4 ? units == 44 : units > 32)) d = -4;
        if (c == 4 && (units == 40 || units == 56)) d = 8;
        units = (units - d) >> 3;
        const int abs_d = d < 0 ? -d : d;
        const int code = abs_d <= 4 ? abs_d : (abs_d == 6 ? 5 : 6);
        codes |= uint64_t(code | ((d < 0) ^ (raw >= 128) ? 8 : 0)) << (8 * c);
    }
    return codes;
}

__aicore__ inline void prepare_digit_table(Args args, int lane) {
    auto* ws = reinterpret_cast<__gm__ Tensor*>(args[V_WS]);
    if (lane >= 32 || ws->shapes[0] < draft_group::DigitTable + draft_group::DigitBytes + 511) return;
    auto* table = reinterpret_cast<__gm__ uint64_t*>(v_ws<uint8_t>(args, MAIN_PAYLOAD) + draft_group::DigitTable);
    // Transpose eight six-byte digit sets into one word per LUT plane.
    uint64_t bits[6];
#pragma unroll
    for (int c = 0; c < 6; ++c) bits[c] = 0;
#pragma clang loop unroll(disable)
    for (int i = 0; i < 8; ++i) {
        auto codes = digits(lane * 8 + i);
#pragma unroll
        for (int c = 0; c < 6; ++c)
            bits[c] |= ((codes >> (8 * c)) & 255) << (8 * i);
    }
#pragma unroll
    for (int c = 0; c < 6; ++c) st_dev(bits[c], table + c * 32 + lane, 0);
    dsb(DSB_DDR);
}

// Mode 0: 40 AIVs x 384 cols = 15360 cols (leaves 24 AIVs free for accept_state/accept_rows).
__aicore__ inline void run_dspark_quant(Args args, int v, int active) {
#ifndef LM_HEAD_TARGET_TAP
    prepare_digit_table(args, v);
#endif
    auto src = v_data<BF>(args, V_TARGET_HIDDEN);
    auto dst_x = v_ws<int8_t>(args, MAIN_PAYLOAD);
    auto dst_sx = v_ws<uint8_t>(args, MAIN_SCALES);
    for (int sub = 0; sub < 3; ++sub)
        quantize_strip_128<MAIN_IN>(src, dst_x, dst_sx, v * 384 + sub * 128, active);
}

// Mode 1 (norm_arg=1) / Mode 2 grouped (norm_arg=4): 8 AIVs (1 per token row).
__aicore__ inline void run_ctx_rms_norm(Args args, int v, int active, int norm_arg,
                                              __gm__ BF* gathered = nullptr) {
    Vec<BF, 1, D> raw, gamma, normalized;
    Vec<float, 1, D> src_f32, squares;
    Vec<float, 1, 1024> leading, trailing;
    constexpr int RAW_BASE = 0;
    constexpr int GAMMA_BASE = D * 2;                    // 10,240
    constexpr int F32_BASE = GAMMA_BASE + D * 2;         // 20,480
    constexpr int SQ_BASE = F32_BASE + D * 4;            // 40,960
    constexpr int NORM_BASE = SQ_BASE + D * 4;           // 61,440
    constexpr int PACKED_BASE = NORM_BASE + D * 2;
    constexpr int SCALE_BASE = PACKED_BASE + D;
    constexpr int MAX_BASE = SCALE_BASE + 256;
    constexpr int RECIP_BASE = MAX_BASE + 512;
    static_assert(RECIP_BASE + 512 <= 240 * 1024);
    Vec<int8_t, 1, D> packed;
    Vec<BF, 1, D / 32> maximum, scale;
    Tile<TileType::Vec, uint8_t, 1, D / 32, BLayout::RowMajor, 1, D / 32, SLayout::NoneBox, 32> codes;
    TASSIGN(packed, PACKED_BASE);
    TASSIGN(codes, SCALE_BASE);
    TASSIGN(maximum, MAX_BASE);
    TASSIGN(scale, RECIP_BASE);

    load_vec<BF, 1, D>(gamma, GAMMA_BASE, v_data<BF>(args, norm_arg));
    TASSIGN(src_f32, F32_BASE);
    TASSIGN(squares, SQ_BASE);
    TASSIGN(leading, SQ_BASE);
    TASSIGN(trailing, SQ_BASE + 4096 * 4);
    TASSIGN(normalized, NORM_BASE);
    for (int row = v; row < T_PAD; row += 8) {
        if (row < active) {
            auto* source = gathered ? gathered : v_ws<BF>(args, PROJ_BF16);
            load_vec<BF, 1, D>(raw, RAW_BASE, source + row * D);
            loaded();
            TCVT(src_f32, raw, RoundMode::CAST_NONE);
            TMUL(squares, src_f32, src_f32);
            TADD(leading, leading, trailing);
            rowRmsNorm5120VF<decltype(src_f32), decltype(normalized)>(
                normalized.data(), src_f32.data(), squares.data(), gamma.data());
        } else {
            TEXPANDS(normalized, BF(0));
        }
        TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, normalized, &codes, &maximum, &scale);
        computed();
        store_vec<int8_t, 1, D>(v_ws<int8_t>(args, KV_PAYLOAD) + row * D, packed);
        store_vec<uint8_t, 1, D / 32>(v_ws<uint8_t>(args, KV_SCALES) + row * (D / 32), codes);
        if (row + 8 < T_PAD)
            mega_sync::drain_mte3<EVENT_ID7>();
    }
}

// Mode 3: 24 AIVs (3 layers x 8 rows) fuse all 3 layers' window_publish in parallel.
#ifndef LM_HEAD_TARGET_TAP
__aicore__ inline void run_ctx_window_publish(Args args, int v, int active, int bank_size) {
    const int layer = v / 8;
    const int lane_row = v % 8;
    const int weight_layer = bank_size > 1 ? (layer % bank_size) : 0;
    auto slots_ptr = v_data<int64_t>(args, V_CTX_SLOTS) + layer * v_stride0(args, V_CTX_SLOTS);
    auto kv_layer = v_ws<BF>(args, KV_PROJ_ALL) + layer * (T_PAD * HEAD_DIM);
    auto norm_ptr = v_data<BF>(args, V_KV_NORM) + weight_layer * HEAD_DIM;
    auto cos_ptr = v_data<float>(args, V_CTX_COS);
    auto sin_ptr = v_data<float>(args, V_CTX_SIN);
    auto cache_layer = v_data<uint8_t>(args, V_WIN_CACHE) + layer * v_stride0(args, V_WIN_CACHE);

    dsb(DSB_DDR);
    // Context workspace is consumed by MTE2 TLOAD after the cross-core handoff.
    // Only the scalar slot descriptors need explicit cache-line invalidation.
    dcci(slots_ptr, cache_line_t::SINGLE_CACHE_LINE);
    dcci(slots_ptr + 8, cache_line_t::SINGLE_CACHE_LINE);
    int64_t slots[T_PAD];
    for (int r = 0; r < active; ++r)
        slots[r] = ld_dev(slots_ptr + r, 0);

    Vec<BF, 1, HEAD_DIM> gamma;
    load_vec<BF, 1, HEAD_DIM>(gamma, 1024, norm_ptr);
    for (int row = lane_row; row < active; row += 8) {
        const int64_t slot = slots[row];
        if (slot < 0)
            continue;
        bool overwritten = false;
        for (int r = row + 1; r < active; ++r) {
            if (slots[r] == slot) {
                overwritten = true;
                break;
            }
        }
        if (overwritten)
            continue;
        Vec<BF, 1, HEAD_DIM> kv;
        Vec<float, 1, 32> cosv, sinv;
        Vec<uint8_t, 1, WIN_BYTES> packed;
        load_vec<BF, 1, HEAD_DIM>(kv, 0, kv_layer + row * HEAD_DIM);
        load_vec<float, 1, 32>(cosv, 2048, cos_ptr + row * 32);
        load_vec<float, 1, 32>(sinv, 2304, sin_ptr + row * 32);
        TASSIGN(packed, 2560);
        loaded();
        windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cosv)>(
            packed.data(), kv.data(), gamma.data(), cosv.data(), sinv.data(), 1);
        computed();
        store_vec<uint8_t, 1, WIN_BYTES>(cache_layer + slot * WIN_BYTES, packed);
        if (row + 8 < active)
            mega_sync::drain_mte3<EVENT_ID7>();
    }
}
#endif
#endif
} // namespace

#ifndef LM_HEAD_TARGET_TAP
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const auto saved = get_ctrl();
#if defined(__DAV_CUBE__)
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    const int bank_size = static_cast<int>(args[C_BANK_SIZE]);
    const int mode = static_cast<int>(args[C_MODE]);
    if (mode == 2) {
        // Grouped mixed task: main_proj -> AIV0 rms_norm -> 3-layer kv_proj.
        run_main_proj(args, worker);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        mega_sync::aic_signal<3>();
        if (worker < 8) {
            mega_sync::aic_forward_to_aiv<3, 9, true, false>();
            mega_sync::aic_wait_aiv0<10, PIPE_FIX>();
        } else {
            mega_sync::aic_wait<3, PIPE_FIX>();
        }
        mega_sync::aic_signal<4>();
        if (worker < 24)
            run_kv_proj_3layers<true>(args, worker, bank_size);
        else
            mega_sync::aic_wait<4, PIPE_FIX>();
    } else if (mode == 0) {
        if (worker < 32)
            run_main_proj(args, worker);
    } else {
        if (worker < 24)
            run_kv_proj_3layers<false>(args, worker, bank_size);
    }
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved);
#elif defined(__DAV_VEC__)
    const int tokens = static_cast<int>(args[V_TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > T_PAD ? T_PAD : tokens);
    const int bank_size = static_cast<int>(args[V_BANK_SIZE]);
    const int mode = static_cast<int>(args[V_MODE]);
    if (mode == 2) {
        if (worker < 8) {
            set_ctrl(sbitset0(saved, 60));
            set_mask_norm();
            set_vector_mask(-1, -1);
            wait_intra_block(PIPE_MTE2, 9);
            run_ctx_rms_norm(args, worker, active, 4);
            set_intra_block(PIPE_MTE3, 10);
        }
        pipe_barrier(PIPE_ALL);
        set_ctrl(saved);
        return;
    }
    set_ctrl(sbitset0(saved, 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    if (mode == 0) {
        if (worker < 40)
            run_dspark_quant(args, worker, active);
    } else if (mode == 1) {
        if (worker < 8)
            run_ctx_rms_norm(args, worker, active, V_MAIN_NORM);
    } else {
        if (worker < 24)
            run_ctx_window_publish(args, worker, active, bank_size);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved);
#endif
}
#endif
