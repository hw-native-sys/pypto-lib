// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// draft group argument views and shared FP8, router and HC projections.
#pragma once

using namespace pto;
namespace {
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;
using Args = draft_group::Layer<true>;
template <class T>
__aicore__ inline __gm__ T* data(Args args, Arg arg) {
    if (arg >= NORM_WEIGHT && arg <= S3_SHARED) {
        auto table = draft_group::weights(args, draft_group::Workspace, args.layer);
        return reinterpret_cast<__gm__ T*>(table[arg - NORM_WEIGHT]);
    }
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    if (arg >= ATTN_PRE && arg <= ATTN_COMB) {
        auto mix = reinterpret_cast<__gm__ float*>(tensor->buffer.addr) + tensor->start_offset;
        return reinterpret_cast<__gm__ T*>(mix + (arg - ATTN_PRE) * 16 * 4);
    }
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;
template <int R, int C, Layout L>
using Scale = GlobalTensor<E8, TileShape2D<E8, R, C, L>, BaseShape2D<E8, R, C, L>, L>;
template <int R, int C>
using Mat = Tile<TileType::Mat, F8, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template <int K>
using ScaleA = Tile<TileType::Mat, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32>;
template <int K, int N>
using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
template <int N>
using Acc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 16, N, SLayout::RowMajor, 1024>;
template <class T, int R, int C>
using Vec = Tile<TileType::Vec, T, R, C>;

constexpr int MOE_LOCAL_RESIDUAL_READY = 8, MOE_LOCAL_BF16_NORM_READY = 8;
constexpr int MOE_LOCAL_NORM_READY = 9, MOE_LOCAL_GATE_READY = 10;
constexpr int MOE_LOCAL_SHARED_READY = 10, MOE_LOCAL_HC_READY = 11;
constexpr int MOE_LOCAL_PLAN_READY = 11;
constexpr uint16_t MOE_AIC_GATE_DONE = 0, MOE_AIC_SHARED_DONE = 11, MOE_AIC_HC_DONE = 14;
constexpr uint16_t MOE_AIV_PLAN_DONE = 4, MOE_AIV_SHARED_DONE = 5;
constexpr int MOE_LOCAL_SHARED_INPUT = 12;
} // namespace

#define DSPARK_HC_PRODUCER
#include "../../mega_hc_mesh.hpp"
#undef DSPARK_HC_PRODUCER
namespace {
#if defined(__DAV_CUBE__)
template <int FullK, int BRows, int K, int N, bool Init>
__aicore__ inline void multiply(Mat<16, FullK>& x, ScaleA<FullK>& sx, Mat<BRows, N>& w, ScaleB<FullK, N>& sw,
                                Acc<N>& result, int k, int wk, int bank) {
    Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
    Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
    Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
    Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
    TASSIGN(a, bank * (K >= 320 ? 8192 : 4096));
    TASSIGN(b, bank * 32768);
    // L0 scale bank pitches use physical MX storage, including alignment padding.
    TASSIGN(sa, bank * (K >= 320 ? 512 : 256));
    TASSIGN(sb, bank * 2048);
    auto flag = static_cast<event_t>(bank);
    wait_flag(PIPE_M, PIPE_MTE1, flag);
    TEXTRACT(a, x, 0, k);
    TEXTRACT(sa, sx, 0, k / 32);
    if constexpr (K == BRows)
        TMOV(b, w);
    else
        TEXTRACT(b, w, wk, 0);
    TEXTRACT(sb, sw, k / 32, 0);
    set_flag(PIPE_MTE1, PIPE_M, flag);
    wait_flag(PIPE_MTE1, PIPE_M, flag);
    if constexpr (Init)
        TMATMUL_MX(result, a, sa, b, sb);
    else
        TMATMUL_MX(result, result, a, sa, b, sb);
    set_flag(PIPE_M, PIPE_MTE1, flag);
}

template <int K, int N>
__aicore__ inline void load_panel(Args args, Arg w, Arg s, int col, int base, int scales) {
    Mat<K, N> weight;
    ScaleB<K, N> scale;
    TASSIGN(weight, base);
    TASSIGN(scale, scales);
    GlobalTensor<F8, Shape<1, N / 32, K / 16, 16, 32>, pto::Stride<K * N, K * 32, 512, 32, 1>, Layout::NZ> gm(
        data<F8>(args, w) + col * K);
    Scale<K / 32, N, Layout::MX_B_NN> gs(data<E8>(args, s) + col * (K / 32));
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(weight, gm);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(scale, gs);
}

template <int Base>
__aicore__ inline void load_x(Args args, Mat<16, 5120>& x, ScaleA<5120>& sx) {
    TASSIGN(x, Base);
    TASSIGN(sx, Base + 16 * 5120);
    Tile<TileType::Mat, F8, 16, 5120, BLayout::ColMajor, 8, 5120, SLayout::RowMajor, 512> live;
    TASSIGN(live, Base);
    ND<F8, 8, 5120> gx(data<F8>(args, X));
    TLOAD(live, gx);
    mega_sync::load_hc_row_scales<Base + 16 * 5120>(data<E8>(args, SX));
}
constexpr int GATE_X = 32 * 5120 * sizeof(BF);
constexpr int SHARED_SCALE = 64 * 5120;
constexpr int SHARED_X_TMP = SHARED_SCALE + 160 * 64;
constexpr int SHARED_END = SHARED_X_TMP + 16 * (5120 + 160);
static_assert(32 * 5120 * sizeof(BF) <= GATE_X && GATE_X + 16 * 5120 * sizeof(BF) <= 512 * 1024);
static_assert(64 * 5120 <= SHARED_SCALE && SHARED_SCALE + 160 * 64 <= SHARED_X_TMP);
static_assert(SHARED_END <= 512 * 1024);
template <int N>
__aicore__ inline void shared_project(Args args, int panel, Mat<16, 5120>& x, ScaleA<5120>& sx) {
    Mat<5120, N> w;
    ScaleB<5120, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, SHARED_SCALE);
    Acc<N> acc;
    TASSIGN(acc, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    multiply<5120, 5120, 512, N, true>(x, sx, w, sw, acc, 0, 0, 0);
#pragma clang loop unroll(disable)
    for (int step = 1; step < 10; ++step)
        multiply<5120, 5120, 512, N, false>(x, sx, w, sw, acc, step * 512, step * 512, step & 1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<BF, 16, N, 320> gm(data<BF>(args, panel < 5 ? GATE : UP) + panel % 5 * 64);
    TSTORE(gm, acc);
}

template <int N, int Experts>
__aicore__ inline void gate_project(Args args, int worker, int active) {
    // Load NORMALIZED in three pipelined chunks so pair 0 starts after the first 20%.
    // L0B banks 0 and 1 were pre-extracted by stage_gate during the mesh exchange.
    auto norm = data<BF>(args, NORMALIZED);
    NZMat<BF, 16, 1024> x0(active);
    NZMat<BF, 16, 2048> x1(active), x2(active);
    TASSIGN(x0, GATE_X);
    TASSIGN(x1, GATE_X + 16 * 1024 * static_cast<int>(sizeof(BF)));
    TASSIGN(x2, GATE_X + 16 * 3072 * static_cast<int>(sizeof(BF)));
    load_rows<BF, 1024, 5120>(x0, norm, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    load_rows<BF, 2048, 5120>(x1, norm + 1024, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    load_rows<BF, 2048, 5120>(x2, norm + 3072, active);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    NZMat<BF, 16, 5120> x(active);
    Transposed<BF, 5120, N> w(N);
    TASSIGN(x, GATE_X);
    TASSIGN(w, 0);
    Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, -1, N, SLayout::RowMajor, 1024> acc(active);
    TASSIGN(acc, 0);
    using LeftPair = Tile<TileType::Left, BF, 16, 1024, BLayout::ColMajor, -1, 1024, SLayout::RowMajor, 512,
                          PadValue::Null, CompactMode::Normal>;
    using LeftHalf = Tile<TileType::Left, BF, 16, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512,
                          PadValue::Null, CompactMode::Normal>;
    using RightHalf = Tile<TileType::Right, BF, 512, N, BLayout::RowMajor, 512, N, SLayout::ColMajor, 512>;
#pragma clang loop unroll(disable)
    for (int pair = 0; pair < 5; ++pair) {
        const int a_off = (pair & 1) * 32768;
        LeftPair a_pair(active);
        LeftHalf lo(active), hi(active);
        RightHalf b0, b1;
        TASSIGN(a_pair, a_off);
        TASSIGN(lo, a_off);
        TASSIGN(hi, a_off + 16384);
        TASSIGN(b0, 0);
        TASSIGN(b1, 32768);
        if (pair == 0) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (pair == 1) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        if (pair == 3) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        TEXTRACT(a_pair, x, 0, pair * 1024);
        if (pair > 0) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            TEXTRACT(b0, w, pair * 1024, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (pair == 0)
            TMATMUL(acc, lo, b0);
        else
            TMATMUL_ACC(acc, acc, lo, b0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        if (pair > 0) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            TEXTRACT(b1, w, pair * 1024 + 512, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        TMATMUL_ACC(acc, acc, hi, b1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<float, 16, N, Experts> gm(data<float>(args, LOGITS) + worker * N);
    TSTORE(gm, acc);
}

__aicore__ inline void load_gate(Args args, int panel) {
    NZMat<BF, 32, 5120> w(32);
    TASSIGN(w, 0);
    ND<BF, 32, 5120> gm(data<BF>(args, GATE_W) + panel * 32 * 5120);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, gm);
}

__aicore__ inline void stage_gate() {
    // Pre-stage pair-0 L0B banks while waiting for early BF16 normalized input.
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    Transposed<BF, 5120, 32> wt(32);
    TASSIGN(wt, 0);
    Tile<TileType::Right, BF, 512, 32, BLayout::RowMajor, 512, 32, SLayout::ColMajor, 512> b0, b1;
    TASSIGN(b0, 0);
    TASSIGN(b1, 32768);
    TEXTRACT(b0, wt, 0, 0);
    TEXTRACT(b1, wt, 512, 0);
}

__aicore__ inline void load_shared_w13(Args args, int panel) {
    Arg w = panel < 5 ? W1_SHARED : W3_SHARED;
    Arg s = panel < 5 ? S1_SHARED : S3_SHARED;
    int col = panel % 5 * 64;
    if (col == 256)
        load_panel<5120, 32>(args, w, s, col, 0, SHARED_SCALE);
    else
        load_panel<5120, 64>(args, w, s, col, 0, SHARED_SCALE);
}

// One low-bank lease spans the attention/FFN handoff. OB's weight,
// scale and activation all lie above this interval. L0B belongs to
// OB until its final MMAD, so only MTE2 is allowed to run ahead.
static_assert(SHARED_X_TMP == lowlat::DraftTailContract::L1::kWobOaBase);
static_assert(GATE_X <= SHARED_X_TMP && HC_WEIGHT_BASE + 4 * HC_WEIGHT_BYTES <= SHARED_X_TMP);
__aicore__ __attribute__((noinline, minsize)) void prime_front(Args args, int worker) {
    if (worker < 4) load_gate(args, worker);
    else if (worker < 14) load_shared_w13(args, worker - 4);
    else preload_hc<0, 4>(args, worker - 14);
}

// Each completion is forwarded on FIX to just its consumer lane. No
// routed FP8 packet is staged after the prolog on any of the 32 Cubes.
__aicore__ __attribute__((noinline, minsize)) void cube_front(Args args, int worker) {
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    const bool gate = worker < 4, shared = worker >= 4 && worker < 14;
    const bool hc = worker >= 14 && worker < 18;
    if (!gate) mega_sync::aic_signal<MOE_AIC_GATE_DONE>();
    if (!shared) mega_sync::aic_signal<MOE_AIC_SHARED_DONE>();
    if (!hc) mega_sync::aic_signal<MOE_AIC_HC_DONE>();
    if (gate) {
        stage_gate();
        mega_sync::aic_wait_aiv0<MOE_LOCAL_BF16_NORM_READY, PIPE_MTE2>();
        gate_project<32, 128>(args, worker, 8);
        mega_sync::aic_signal<MOE_AIC_GATE_DONE>();
    } else if (hc) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    }
    if (worker == 0) mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
    if (hc) {
        mega_sync::aic_wait_aiv0<MOE_LOCAL_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        draft_group::hc_project(data<float>(args, RESIDUAL), data<float>(args, FUNCTION),
                                data<float>(args, MIXES), worker - 14, 8);
        mega_sync::aic_signal<MOE_AIC_HC_DONE>();
    }
    if (shared) {
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        Mat<16, 5120> x;
        ScaleA<5120> sx;
        load_x<SHARED_X_TMP>(args, x, sx);
        if ((worker - 4) % 5 == 4)
            shared_project<32>(args, worker - 4, x, sx);
        else
            shared_project<64>(args, worker - 4, x, sx);
        mega_sync::aic_signal<MOE_AIC_SHARED_DONE>();
    }
    if (worker < 5) mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
    if (worker >= 5 && worker < 9)
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
    mega_sync::aic_wait_aiv0<MOE_LOCAL_PLAN_READY, PIPE_S>();
    dsb(DSB_DDR);
}
#else
template <int N>
__aicore__ inline void shared_swiglu(Args args, int panel, int active) {
    Vec<BF, 16, N> g, u;
    Vec<float, 16, N> gate, up;
    Vec<float, 16, 128> pair;
    load_vec<BF, 16, N, 320>(g, 0, data<BF>(args, GATE) + panel * 64);
    load_vec<BF, 16, N, 320>(u, 2048, data<BF>(args, UP) + panel * 64);
    TASSIGN(gate, 4096);
    TASSIGN(up, 8192);
    TASSIGN(pair, 12288);
    if constexpr (N == 32) TEXPANDS(pair, 0.0f);
    loaded();
    TCVT(gate, g, RoundMode::CAST_NONE);
    TCVT(up, u, RoundMode::CAST_NONE);
    TINSERT(pair, gate, 0, 0);
    TINSERT(pair, up, 0, 64);
    Vec<float, 16, 64> tmp;
    Vec<float, 1, 32> maximum;
    Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 32> inverse;
    Vec<int8_t, 16, 64> packed;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
    TASSIGN(tmp, 20480);
    TASSIGN(maximum, 24576);
    TASSIGN(inverse, 24832);
    TASSIGN(packed, 25088);
    TASSIGN(exponents, 26112);
    gateMx(pair, tmp, maximum, inverse, packed, exponents, active);
    computed();
    store_vec<int8_t, 16, 64, 320>(data<int8_t>(args, SHARED_X) + panel * 64, packed);
    store_vec<uint8_t, 1, 32>(data<uint8_t>(args, SHARED_SX) + panel * 32, exponents);
}
#endif
} // namespace
