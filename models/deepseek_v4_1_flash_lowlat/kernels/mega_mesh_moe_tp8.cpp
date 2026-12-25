// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 attention mesh, HC update, routing and shared/routed expert projections.
#include "dspark_width.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace {
enum Arg {
    X_HC_IN, ATTN_PRE, ATTN_POST, ATTN_COMB, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE, GATE_W, BIAS,
    W13, S13, W2, S2, W1_SHARED, S1_SHARED, SHARED_W, SHARED_SW, W3_SHARED, S3_SHARED,
#ifdef PAIRED_FFN
    MESH_WINDOW = 26, MESH_SIGNAL = 27, RESIDUAL = 23, OUT = 29, NEXT_MIX = 30, HC_MIX = 24, WORKSPACE = 31,
    WIN_CTX = 32, SIG_CTX = 33, RANK = 34, EPOCH = 37, TOKENS = 36, SLOTS = 38
#else
    MESH_WINDOW, MESH_SIGNAL, RESIDUAL, OUT, NEXT_MIX, HC_MIX, WORKSPACE,
    WIN_CTX, SIG_CTX, RANK, EPOCH, TOKENS, SLOTS
#endif
};
#ifndef PAIRED_FFN
static_assert(MESH_WINDOW == 20 && RESIDUAL == 22 && OUT == 23 && WORKSPACE == 26);
static_assert(WIN_CTX == 27 && SIG_CTX == 28 && SLOTS == 32);
#endif
constexpr bool PRELOADED = true;
constexpr int TARGET_SLOTS = dspark::WIDTH == 5 ? 40 : 48;
constexpr int ROUTE_LANES = (dspark::WIDTH + 1) * 8;
static_assert(ROUTE_LANES <= 64);
constexpr int SHARED_X_OFFSET = 0;
constexpr int Y_OFFSET = 0;

// Workspace byte offsets. Each scale bank and scalar result starts on a separate 512-byte boundary.
constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
enum Field {
    COLLAPSED = 0,
    SQ = COLLAPSED + 16 * 5120 * 2,
    NORMALIZED = SQ + 16 * 20 * 16 * 4,
    X = NORMALIZED + 16 * 5120 * 2,
    SX = X + 16 * 5120,
    INV_RMS = SX + 16 * 160,
    SHARED_X = INV_RMS + aligned(16 * 4),
    SHARED_SX = SHARED_X + 16 * 320,
    Y = SHARED_SX + aligned(16 * 10),
    SY = Y + TARGET_SLOTS * 16 * 320,
    IDS = SY + aligned(TARGET_SLOTS * 16 * 10),
    COEFF = IDS + aligned(TARGET_SLOTS * 4),
    COUNT = COEFF + TARGET_SLOTS * 16 * 4,
    LOGITS = COUNT + aligned(4),
    GATE = LOGITS + 16 * 384 * 4,
    UP = GATE + 16 * 320 * 2,
    MIXES = UP + 16 * 320 * 2,
    ROW_IDS = MIXES + 64 * 32 * 4,
    ROW_WEIGHTS = ROW_IDS + aligned(ROUTE_LANES * 4)
};
static_assert(ROW_WEIGHTS + aligned(ROUTE_LANES * 4) + 511 <= (dspark::WIDTH == 5 ? 737280 : 780288));
#ifdef PAIRED_FFN
template <class T> __aicore__ inline __gm__ T* data(reuse_pair::LayerArgs args, Field field);
#else
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);
#endif
} // namespace
#include "routed_nz_impl.hpp"
#include "mega_moe_prolog_vf.hpp"
#include "mega_hc_mesh.hpp"

namespace {
#if defined(__DAV_CUBE__)
constexpr int HC_LAST_BASE = HC_WEIGHT_BASE + 3 * HC_WEIGHT_BYTES;
static_assert(2 * HC_BANK_BYTES <= HC_LAST_BASE);
constexpr int GATE_X = 32 * 5120 * sizeof(BF);
constexpr int SHARED_SCALE = 64 * 5120;
constexpr int SHARED_X_TMP = SHARED_SCALE + 160 * 64;
constexpr int SHARED_END = SHARED_X_TMP + 16 * (5120 + 160);
static_assert(32 * 5120 * sizeof(BF) <= GATE_X && GATE_X + 16 * 5120 * sizeof(BF) <= 512 * 1024);
static_assert(64 * 5120 <= SHARED_SCALE && SHARED_SCALE + 160 * 64 <= SHARED_X_TMP);
static_assert(SHARED_END <= 512 * 1024);
// Phase 1's temporary overlaps routed X. sync_mix retires it before the phase 2 load.
static_assert(SHARED_X_TMP < X_BASE && X_BASE < SHARED_END && SHARED_END <= SX_BASE);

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
    for (int step = 1; step < 10; ++step)
        multiply<5120, 5120, 512, N, false>(x, sx, w, sw, acc, step * 512, step * 512, step & 1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<BF, 16, N, 320> gm(data<BF>(args, panel < 5 ? GATE : UP) + panel % 5 * 64);
    TSTORE(gm, acc);
}

template <int N>
__aicore__ inline void gate_project(Args args, int worker, int active) {
    // Load NORMALIZED in three pipelined chunks so pair 0 starts after the first 20%.
    // L0B banks 0 and 1 were pre-extracted by preload_gate_l0b during the mesh exchange.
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
#pragma unroll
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
    ND<float, 16, N, 384> gm(data<float>(args, LOGITS) + worker * N);
    TSTORE(gm, acc);
}

__aicore__ inline void load_gate(Args args, int panel, int active) {
    NZMat<BF, 32, 5120> w(32);
    TASSIGN(w, 0);
    ND<BF, 32, 5120> gm(data<BF>(args, GATE_W) + panel * 32 * 5120);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, gm);
    if (active > 0) {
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

__aicore__ inline bool cube_prolog(Args args, int worker, int active, int slots) {
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    const bool gate = worker < 12;
    const bool shared = worker >= 12 && worker < 22;
    const bool hc = worker >= 22 && worker < 26;
    HcAcc acc(active);
    TASSIGN(acc, 0);
    Mat<16, 5120> x;
    ScaleA<5120> sx;
    const bool row_scales = active == 8 && direct_hc(args, static_cast<int>(args[EPOCH]));

    // Non-producers pre-arrive independent AIC FFTS cohorts upfront so Gate, Shared W13 and HC
    // release their downstream AIV consumers independently without full-chip barriers.
    if (!gate)
        mega_sync::aic_signal<MOE_AIC_GATE_DONE>();
    if (!shared)
        mega_sync::aic_signal<MOE_AIC_SHARED_DONE>();
    if (!hc)
        mega_sync::aic_signal<MOE_AIC_HC_DONE>();

    if (gate) {
        load_gate(args, worker, active);
        // Gate starts as soon as BF16 NORMALIZED lands, overlapping with FP8 quantize_norm.
        mega_sync::aic_wait_aiv0<MOE_LOCAL_BF16_NORM_READY, PIPE_MTE2>();
        if (active > 0)
            gate_project<32>(args, worker, active);
        mega_sync::aic_signal<MOE_AIC_GATE_DONE>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        if (active > 0) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        load_x(args, x, sx, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        load_a_packet(x, sx, 0);
        load_a_packet(x, sx, 4);
        if (active > 0) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    } else if (shared) {
        const int panel = worker - 12;
        load_shared_w13(args, panel);
        // Forward Gate completion on PIPE_FIX concurrently with Shared W13 MTE2/MTE1/M.
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        load_x<SHARED_X_TMP>(args, x, sx, row_scales);
        if (panel % 5 == 4)
            shared_project<32>(args, panel, x, sx);
        else
            shared_project<64>(args, panel, x, sx);
        mega_sync::aic_signal<MOE_AIC_SHARED_DONE>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        // SHARED_X_TMP overlaps X_BASE; retire MTE1 reads before loading routed X.
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        load_x(args, x, sx, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        load_a_packet(x, sx, 0);
        load_a_packet(x, sx, 4);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    } else if (hc) {
        if (active > 0) {
            preload_hc<0, 3>(args, worker - 22);
            preload_hc<7, 10, HC_LAST_BASE>(args, worker - 22);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        mega_sync::aic_wait_aiv0<MOE_LOCAL_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        // Run all 10 HC slices continuously without mid-projection SYNCALL interruptions.
        if (active > 0) {
            hc_slice<HC_WEIGHT_BASE>(args, worker - 22, active, acc, 0, 3, false);
            hc_slice(args, worker - 22, active, acc, 3, 7, false);
            hc_slice<HC_LAST_BASE>(args, worker - 22, active, acc, 7, 10, true);
        }
        mega_sync::aic_signal<MOE_AIC_HC_DONE>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        if (active > 0) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        }
        load_x(args, x, sx, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        load_a_packet(x, sx, 0);
        load_a_packet(x, sx, 4);
        if (active > 0) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
    } else if (worker < 32) {
        mega_sync::aic_wait_aiv0<MOE_LOCAL_NORM_READY, PIPE_MTE2>();
        load_x(args, x, sx, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        load_a_packet(x, sx, 0);
        load_a_packet(x, sx, 4);
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    } else {
        mega_sync::aic_forward_to_aiv<MOE_AIC_GATE_DONE, MOE_LOCAL_GATE_READY, true, false>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_SHARED_DONE, MOE_LOCAL_SHARED_READY, false, true>();
        mega_sync::aic_forward_to_aiv<MOE_AIC_HC_DONE, MOE_LOCAL_HC_READY, false, true>();
    }
    // W13 Pre-Plan: stable first-occurrence guarantees IDS[0..5] == ROW_IDS[0..5] for active > 0,
    // and w13_panel_order(job, used) == job for all job < 24. Preload cold S13 during compact().
    bool s13_preloaded = false;
    if (worker < 24) {
        mega_sync::aic_wait_aiv0<MOE_LOCAL_ROUTE_READY, PIPE_S>();
        if (active > 0 && slots == TARGET_SLOTS) {
            auto row_ids = data<int32_t>(args, ROW_IDS);
            dcci(row_ids, cache_line_t::SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
            const int panel = row_ids[worker / 4] * 5 + worker % 4;
            ScaleB<5120, 128> sw;
            TASSIGN(sw, SB_BASE);
            Scale<160, 128, Layout::MX_B_NN> gsw(data<E8>(args, S13) + panel * S13_BYTES);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sw, gsw);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            s13_preloaded = true;
        }
    }
    mega_sync::aic_wait_aiv0<MOE_LOCAL_PLAN_READY, PIPE_S>();
    return s13_preloaded;
}
#endif

#if defined(__DAV_VEC__)
template <int R>
__aicore__ inline void sinkhorn(Args args, int start) {
    packed_sinkhorn<R>(args, start, data<float>(args, NEXT_MIX));
}

__aicore__ inline void route_row(Args args, int row) {
    using Row = Vec<float, 1, 384>;
    Row raw, bias, scores;
    Vec<int32_t, 1, 8> ids;
    Vec<float, 1, 8> weights;
    load_vec<float, 1, 384>(raw, 0, data<float>(args, LOGITS) + row * 384);
    load_vec<float, 1, 384>(bias, 1536, data<float>(args, BIAS));
    TASSIGN(scores, 3072);
    TASSIGN(ids, 4608);
    TASSIGN(weights, 4864);
    loaded();
    routeRowVF<Row, decltype(ids), decltype(weights)>(ids.data(), weights.data(), scores.data(), raw.data(), bias.data());
    computed();
    store_vec<int32_t, 1, 8>(data<int32_t>(args, ROW_IDS) + row * 8, ids);
    store_vec<float, 1, 8>(data<float>(args, ROW_WEIGHTS) + row * 8, weights);
}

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
    if constexpr (N == 32)
        TEXPANDS(pair, 0.0f);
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

template <int Slots>
__aicore__ inline void compact(Args args, int active) {
    Vec<int32_t, 1, ROUTE_LANES> rows;
    Vec<float, 1, ROUTE_LANES> weights;
    Vec<uint32_t, 1, 384> first;
    Vec<int32_t, 1, Slots> ids;
    Vec<float, Slots, 16> coeff;
    Vec<int32_t, 1, 64> prefix;
    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1> count;
    load_vec<int32_t, 1, ROUTE_LANES>(rows, 0, data<int32_t>(args, ROW_IDS));
    load_vec<float, 1, ROUTE_LANES>(weights, 256, data<float>(args, ROW_WEIGHTS));
    TASSIGN(first, 512);
    TASSIGN(ids, 2048);
    TASSIGN(coeff, 2560);
    TASSIGN(prefix, 2560 + TARGET_SLOTS * 64);
    TASSIGN(count, 2560 + TARGET_SLOTS * 64);
    TEXPANDS(ids, -1);
    TEXPANDS(coeff, 0.0f);
    loaded();
    compactVF<decltype(rows), decltype(weights), decltype(first), decltype(ids), decltype(coeff), decltype(prefix)>(
        ids.data(), coeff.data(), prefix.data(), first.data(), rows.data(), weights.data(), active * 8);
    computed();
    store_vec<int32_t, 1, Slots>(data<int32_t>(args, IDS), ids);
    store_vec<float, Slots, 16>(data<float>(args, COEFF), coeff);
    store_vec<int32_t, 1, 1>(data<int32_t>(args, COUNT), count);
}

__aicore__ inline void prefetch_w13_row0(Args args, int worker, int lane) {
    auto row_ids = data<int32_t>(args, ROW_IDS);
    dcci(row_ids, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    const int panel = row_ids[worker / 4] * 5 + worker % 4;
    auto weights = data<uint8_t>(args, W13);
    constexpr int LaneBytes = W13_GROUPS * W13_RAW_BYTES;
    auto base = weights + (panel * 2 + lane) * LaneBytes;
#pragma unroll
    for (int i = 0; i < RAW_SLOTS; ++i) {
        W13Raw raw;
        TASSIGN(raw, raw_addr(i));
        ND<uint8_t, 1, W13_RAW_BYTES> gm(base + i * W13_RAW_BYTES);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(raw, gm);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(i));
    }
}

__aicore__ inline bool vector_prolog(Args args, int worker, int active, int slots) {
    int lane = get_sub_block_id(args);
    int v = worker * 2 + lane;
    if (worker < 32) {
        mesh_normalize_tickets<22, 26, 0, 32, MOE_LOCAL_RESIDUAL_READY, MOE_LOCAL_NORM_READY,
                               MOE_AIV_BF16_NORM_DONE, MOE_LOCAL_BF16_NORM_READY, 12>(
            args, v, active, data<float>(args, ATTN_PRE), data<float>(args, ATTN_POST),
            data<float>(args, ATTN_COMB), data<BF>(args, NORMALIZED), true);
    } else {
        mega_sync::aiv_signal<mega_sync::AIV_MESH_READY>();
        mega_sync::aiv_wait<mega_sync::AIV_MESH_READY, PIPE_MTE3>();
        mega_sync::aiv_signal<mega_sync::AIV_MESH_DONE>();
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
        mega_sync::aiv_signal<MOE_AIV_BF16_NORM_DONE>();
        mega_sync::aiv_wait<MOE_AIV_BF16_NORM_DONE, PIPE_MTE3>();
        mega_sync::aiv_signal<mega_sync::AIV_NORM_DONE>();
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE3>();
    }

    bool w13_preloaded = false;
    const bool preplan = active > 0 && slots == TARGET_SLOTS && worker < 24;
    if (lane == 0) {
        // Lane 0 never runs shared_swiglu; pre-arrive Shared X completion before Gate routing.
        mega_sync::aiv_signal<MOE_AIV_SHARED_X_DONE>();
        wait_intra_block(PIPE_MTE2, MOE_LOCAL_GATE_READY);
        if (worker < active)
            route_row(args, worker);
        mega_sync::aiv_signal<MOE_AIV_ROUTE_DONE>();
        if (worker == 0) {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_S>();
            dsb(DSB_DDR);
            set_intra_block(PIPE_S, MOE_LOCAL_ROUTE_READY);
            // Retire worker 0's own route_row TSTORE before compact's TEXPANDS(coeff, 0) writes UB.
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            if (slots == TARGET_SLOTS)
                compact<TARGET_SLOTS>(args, active);
            else
                compact<16>(args, active);
            mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        } else if (worker < 24) {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_S>();
            dsb(DSB_DDR);
            set_intra_block(PIPE_S, MOE_LOCAL_ROUTE_READY);
            mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
            if (preplan) {
                prefetch_w13_row0(args, worker, 0);
                w13_preloaded = true;
            }
        } else {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_MTE3>();
            mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        }
        mega_sync::aiv_forward_to_aic_scalar<MOE_AIV_PLAN_DONE, MOE_LOCAL_PLAN_READY>(true);
        mega_sync::aiv_forward_to_aic<MOE_AIV_SHARED_X_DONE, MOE_LOCAL_SHARED_X_READY>(true);
    } else {
        // Lane 1 never runs route_row or compact; pre-arrive both before waiting on Shared W13.
        mega_sync::aiv_signal<MOE_AIV_ROUTE_DONE>();
#ifdef PAIRED_FFN
        // The last lane has no shared panel or prefetch. Publish the hidden
        // RMS through PLAN_DONE before any routed Sinkhorn consumer starts.
        if (v == 63)
            compute_inv_rms(args, active);
#endif
        mega_sync::aiv_signal<MOE_AIV_PLAN_DONE>();
        wait_intra_block(PIPE_MTE2, MOE_LOCAL_SHARED_READY);
        if (worker < 5) {
            if (worker < 4)
                shared_swiglu<64>(args, worker, active);
            else
                shared_swiglu<32>(args, 4, active);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
        mega_sync::aiv_signal<MOE_AIV_SHARED_X_DONE>();
        if (preplan) {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_S>();
            dsb(DSB_DDR);
            prefetch_w13_row0(args, worker, 1);
            w13_preloaded = true;
        } else {
            mega_sync::aiv_wait<MOE_AIV_ROUTE_DONE, PIPE_MTE3>();
        }
        mega_sync::aiv_wait<MOE_AIV_SHARED_X_DONE, PIPE_MTE3>();
        mega_sync::aiv_wait<MOE_AIV_PLAN_DONE, PIPE_S>();
        dsb(DSB_DDR);
    }
    return w13_preloaded;
}
#endif

} // namespace

#ifdef PAIRED_FFN
__aicore__ inline void run_moe(Args args) {
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#endif
    set_atomic_none();
    int worker = get_block_idx(args);
#ifdef PAIRED_FFN
    // The grouped K7 entry validates this layout once for the whole stack.
    constexpr int workers = 32;
    constexpr int active = 8;
    constexpr int slots = TARGET_SLOTS;
#else
    int workers = get_block_num(args);
    int active = static_cast<int>(args[TOKENS]);
    int slots = static_cast<int>(args[SLOTS]);
    active = active < 0 ? 0 : (active > dspark::WIDTH + 1 ? dspark::WIDTH + 1 : active);
#endif
#if defined(__DAV_CUBE__)
    const bool s13_preloaded = cube_prolog(args, worker, active, slots);
#elif defined(__DAV_VEC__)
    set_ctrl(sbitset0(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    const bool w13_preloaded = vector_prolog(args, worker, active, slots);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    set_ctrl(sbitset1(get_ctrl(), 60));
#endif
    // MTE3 published these fields. Invalidate only the lines read by the scalar pipes.
    auto count = data<int32_t>(args, COUNT);
    auto ids = data<int32_t>(args, IDS);
    dcci(count, cache_line_t::SINGLE_CACHE_LINE);
    for (int i = 0; i < slots; i += 16)
        dcci(ids + i, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    int used = count[0];
    W13Pipe w13(nullptr, 0, 0);
    YPipe y(nullptr, Y_PIPE_BASE, Y_PIPE_BASE);
    OutPipe out(nullptr, OUT_PIPE_BASE, OUT_PIPE_BASE);
#if defined(__DAV_CUBE__)
    set_intra_block(PIPE_MTE1, 14);
    set_intra_block(PIPE_MTE1, 30);
    const bool preloaded = worker < 32;
    project(args, worker, workers, used, w13, y, out, preloaded, preloaded, s13_preloaded);
#elif defined(__DAV_VEC__)
    wait_intra_block(PIPE_MTE3, 14);
    activate(args, worker, workers, used, w13, y, out, hc_output(args), active, w13_preloaded);
#endif
    pipe_barrier(PIPE_ALL);
}
