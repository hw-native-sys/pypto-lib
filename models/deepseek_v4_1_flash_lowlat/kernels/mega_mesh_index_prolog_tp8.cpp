// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 deferred MoE mesh and joint attention/index projections for up to six live rows.
#include "dspark_width.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace {
enum Arg {
    X_HC_IN, MOE_MIX, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE,
    WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM,
    INDEX_WQB, INDEX_SQB, INDEX_W, COSINE, SINE, WINDOW_SLOTS,
    WINDOW, MESH_WINDOW, MESH_SIGNAL, OUT, RESIDUAL,
    QUERY, INDEX_QUERY, INDEX_QUERY_SCALE, INDEX_WEIGHTS, HC_MIX, WORKSPACE, X_NORM_OUT,
    WIN_CTX, SIG_CTX, RANK, EPOCH, TOKENS, DO_MESH
};
static_assert(WINDOW == 20 && OUT == 23 && RESIDUAL == 24 && QUERY == 25 && WORKSPACE == 30 && X_NORM_OUT == 31);
static_assert(WIN_CTX == 32 && SIG_CTX == 33 && RANK == 34 && EPOCH == 35 && TOKENS == 36 && DO_MESH == 37);
constexpr int MAX_T = dspark::WIDTH + 1;
static_assert(MAX_T <= 8);
constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
enum Field {
    COLLAPSED = 0,
    SQ = COLLAPSED + 16 * 5120 * 2,
    X = SQ + 16 * 20 * 16 * 4,
    SX = X + 16 * 5120,
    INV_RMS = SX + 16 * 160,
    Q_PROJ = INV_RMS + aligned(16 * 4),
    Q_SQ = Q_PROJ + 16 * 1280 * 2,
    QB_X = Q_SQ + aligned(20 * 16 * 4),
    QB_SX = QB_X + 16 * 1280,
    KV_PROJ = QB_SX + aligned(16 * 40),
    MIXES = KV_PROJ + 16 * 512 * 2
};
static_assert(MIXES == 349696);
static_assert(MIXES + 64 * 32 * 4 + 512 == 358400);
} // namespace

#define MEGA_PROLOG_ONLY
#include "mega_attn_impl.hpp"
#include "mega_hc_mesh.hpp"
#include "mega_reuse_qkv_vf.hpp"

namespace {
// Place WEIGHT_SUM above QB_ACC (32768..40960) so reduce_weight on workers 20..21 lane 1
// never aliases Q-B's UB destination across decoupled FFTS tickets.
constexpr int WEIGHT_SUM = 65536;
constexpr int WEIGHT_FLAG = 7;
// Use intra-block flag 6 (and 22 for lane 1) for Q-B delivery so it never aliases OAPipe flags 0/1.
constexpr int QB_FLAG = 6;
constexpr uint16_t PROLOG_AIC_KV_DONE = 1;
constexpr int PROLOG_LOCAL_HC_READY = 12; // C -> V0 & V1 (all 32 clusters, 12 & 28)
constexpr int PROLOG_LOCAL_KV_READY = 13; // C -> V0 & V1 (all 32 clusters, 13 & 29)
// FIX can deliver Q-B while Sinkhorn is still using UB [0, 9856).
constexpr int QB_ACC = 32768;
static_assert(9472 + MAX_T * 16 * 4 <= QB_ACC && QB_ACC + 16 * 128 * 4 <= WEIGHT_SUM);

#if defined(__DAV_CUBE__)
constexpr int QKV_X_BASE = 337920;
static_assert(5120 * 64 + 160 * 64 == QKV_X_BASE && QKV_X_BASE + 16 * (5120 + 160) <= 512 * 1024);
static_assert(2 * HC_BANK_BYTES <= 512 * 1024);

template <int K, int N>
constexpr int PanelBytes = (K + K / 32) * N;
static_assert(PanelBytes<1280, 128> == 168960 && 2 * PanelBytes<1280, 128> == QKV_X_BASE);

template <int K, int N, int Width, int Base = 0>
__aicore__ inline void preload(Args args, Arg weight, Arg scale, int panel) {
    Mat<K, N> w;
    ScaleB<K, N> sw;
    static_assert(Base + PanelBytes<K, N> <= 512 * 1024);
    TASSIGN(w, Base);
    TASSIGN(sw, Base + K * N);
    load_panel<K, N, Width>(w, sw, data<F8>(args, weight), data<E8>(args, scale), panel);
}

template <int FullK, int K, int N, int Base, class Pipe, bool WaitPreloadEv2 = false>
__aicore__ inline void project_panel(Args args, int worker, Field input, Field scales) {
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_activation<FullK, Base, Base + 16 * FullK, 8>(
        x, sx, data<F8>(args, input), data<E8>(args, scales), (worker & 1) != 0);
    if constexpr (WaitPreloadEv2)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    Acc<N> acc;
    project<FullK, K, N>(x, sx, w, sw, acc, true);
    // Scope the pipe to this phase. Lane 0 consumes flag 0 before the next phase.
    Pipe pipe(nullptr, 0, 0);
    TPUSH<Pipe, Acc<N>, ONE>(pipe, acc);
}

template <int FullK, int K, int N, int Pitch, int Base, bool WaitPreloadEv2 = false>
__aicore__ inline void project_direct_bf16(Args args, int worker, Field input, Field scales, __gm__ BF* dst) {
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_activation<FullK, Base, Base + 16 * FullK, 8>(
        x, sx, data<F8>(args, input), data<E8>(args, scales), (worker & 1) != 0);
    if constexpr (WaitPreloadEv2)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    Acc<N> acc;
    project<FullK, K, N>(x, sx, w, sw, acc, true);
    ND<BF, 16, N, Pitch> out(dst);
    TSTORE(out, acc);
}

template <int FullK, int N, int Width>
__aicore__ inline void preload_panels(Args args, int block, Arg weight, Arg scale) {
    // The last Q-A or KV extract must finish before MTE2 overwrites its L1 panel.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    preload<FullK, N, Width>(args, weight, scale, block * 2);
    preload<FullK, N, Width, PanelBytes<FullK, N>>(args, weight, scale, block * 2 + 1);
}

template <int FullK, int K, int N, bool Preloaded = false>
__aicore__ inline void project_panels(Mat<16, FullK>& x, ScaleA<FullK>& sx) {
    Mat<FullK, N> w0, w1;
    ScaleB<FullK, N> sw0, sw1;
    TASSIGN(w0, 0);
    TASSIGN(sw0, FullK * N);
    TASSIGN(w1, PanelBytes<FullK, N>);
    TASSIGN(sw1, PanelBytes<FullK, N> + FullK * N);

    Acc<N> acc;
    Vec<float, 16, N> dst;
    TASSIGN(dst, QB_ACC);
    project<FullK, K, N>(x, sx, w0, sw0, acc, Preloaded);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    TMOV<decltype(dst), Acc<N>, AccToVecMode::SingleModeVec0>(dst, acc);
    set_intra_block(PIPE_FIX, QB_FLAG);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    // Retire the activation event before reusing its ID for the second weight.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    project<FullK, K, N>(x, sx, w1, sw1, acc, false);
    TMOV<decltype(dst), Acc<N>, AccToVecMode::SingleModeVec1>(dst, acc);
    set_intra_block(PIPE_FIX, 16 + QB_FLAG);
}

// Direct Fixpipe TSTORE for all non-RoPE attention Q-B panels (all 16 w0 panels and 8 even-worker
// w1 panels). Only the 8 odd-worker w1 panels (v % 4 == 3) forward FP32 accumulators to AIV1 RoPE.
template <int FullK, int K, int N, int Width>
__aicore__ inline void project_attn_qb_preloaded(Args args, int worker, Field input, Field scales) {
    constexpr int Base = 2 * PanelBytes<FullK, N>;
    static_assert(N == 128 && Width == 32 * N);
    static_assert(Base + 16 * (FullK + FullK / 32) <= 512 * 1024);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_activation<FullK, Base, Base + 16 * FullK, 8>(
        x, sx, data<F8>(args, input), data<E8>(args, scales), (worker & 1) != 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    Mat<FullK, N> w0, w1;
    ScaleB<FullK, N> sw0, sw1;
    TASSIGN(w0, 0);
    TASSIGN(sw0, FullK * N);
    TASSIGN(w1, PanelBytes<FullK, N>);
    TASSIGN(sw1, PanelBytes<FullK, N> + FullK * N);

    Acc<N> acc;
    project<FullK, K, N>(x, sx, w0, sw0, acc, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    ND<BF, 16, N, Width> out0(data<BF>(args, QUERY) + (worker * 2) * N);
    TSTORE(out0, acc);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    project<FullK, K, N>(x, sx, w1, sw1, acc, false);
    if ((worker & 1) != 0) {
        Vec<float, 16, N> dst;
        TASSIGN(dst, QB_ACC);
        TMOV<decltype(dst), Acc<N>, AccToVecMode::SingleModeVec1>(dst, acc);
        set_intra_block(PIPE_FIX, 16 + QB_FLAG);
    } else {
        ND<BF, 16, N, Width> out1(data<BF>(args, QUERY) + (worker * 2 + 1) * N);
        TSTORE(out1, acc);
    }
}

template <int FullK, int K, int N, int Width>
__aicore__ inline void panels_preloaded(Args args, int worker, Field input, Field scales) {
    constexpr int Base = 2 * PanelBytes<FullK, N>;
    static_assert(N == 128 && Width == 32 * N);
    static_assert(Base + 16 * (FullK + FullK / 32) <= 512 * 1024);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    // Wait EVENT_ID2 after queuing activation MTE2 so preload_panels completes before L0B staging.
    load_activation<FullK, Base, Base + 16 * FullK, 8>(
        x, sx, data<F8>(args, input), data<E8>(args, scales), (worker & 1) != 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    project_panels<FullK, K, N, true>(x, sx);
}

// Four consecutive NZ accumulators appear as one [16,64] tile to FIX.
__aicore__ inline void index_weight(Args args, int tile) {
    constexpr int Dim = 5120, Step = 320, Cols = 16;
    constexpr int B = 16 * Dim * 2;
    static_assert(Dim == 4 * 4 * Step);
    static_assert(2 * 16 * Step * 2 <= 65536 && 2 * Step * Cols * 2 <= 65536);
    static_assert(B + Dim * Cols * 2 <= 512 * 1024);
    using Panel = Tile<TileType::Mat, BF, Dim, Cols, BLayout::ColMajor, Dim, Cols, SLayout::RowMajor>;
    Panel w;
    NZMat<BF, 16, Dim> x(16);
    TASSIGN(x, 0);
    TASSIGN(w, B);
    ND<BF, 16, Dim> source(data<BF>(args, X_NORM_OUT));
    GlobalTensor<BF, Shape<1, 1, Dim / 16, 16, 16>,
                 pto::Stride<Dim * 32, Dim * 16, 256, 16, 1>, Layout::NZ> weight(
        data<BF>(args, INDEX_W) + tile * Dim * Cols);
    TLOAD(x, source);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, weight);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int split = 0; split < 4; ++split) {
        Acc<Cols> acc;
        TASSIGN(acc, split * 16 * Cols * 4);
        for (int k = 0; k < 4; ++k) {
            const int bank = k & 1;
            const auto flag = static_cast<event_t>(bank);
            const int offset = (4 * split + k) * Step;
            Tile<TileType::Left, BF, 16, Step, BLayout::ColMajor, 16, Step, SLayout::RowMajor> a;
            Tile<TileType::Right, BF, Step, Cols, BLayout::RowMajor, Step, Cols, SLayout::ColMajor> b;
            TASSIGN(a, bank * Step * 16 * 2);
            TASSIGN(b, bank * Step * Cols * 2);
            if (split || k >= 2)
                wait_flag(PIPE_M, PIPE_MTE1, flag);
            TEXTRACT(a, x, 0, offset);
            TEXTRACT(b, w, offset, 0);
            set_flag(PIPE_MTE1, PIPE_M, flag);
            wait_flag(PIPE_MTE1, PIPE_M, flag);
            if (k == 0)
                TMATMUL(acc, a, b);
            else
                TMATMUL_ACC(acc, acc, a, b);
            if (split < 3 || k < 2)
                set_flag(PIPE_M, PIPE_MTE1, flag);
        }
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    // Retire final TMATMUL reads of L0A/L0B before subsequent Q-B / Index Q-B extracts.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    Acc<64> parts;
    Vec<float, 16, 64> dst;
    TASSIGN(parts, 0);
    TASSIGN(dst, WEIGHT_SUM);
    TMOV<decltype(dst), Acc<64>, AccToVecMode::SingleModeVec1>(dst, parts);
    set_intra_block(PIPE_FIX, 16 + WEIGHT_FLAG);
}

__aicore__ inline void prolog_cube(Args args, int worker, int active) {
    auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    HcAcc hc_acc(active);
    TASSIGN(hc_acc, 0);
    if (worker < 28) {
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        if (worker < 20) {
            mega_sync::aic_signal<PROLOG_AIC_KV_DONE>();
            preload<5120, 64, 1280>(args, WQA, SQA, worker);
        } else {
            preload<5120, 64, 512>(args, WKV, SKV, worker - 20);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_NORM_READY, PIPE_MTE2>();
        if (worker < 20) {
            project_panel<5120, 512, 64, QKV_X_BASE, OAPipe, true>(args, worker, X, SX);
        } else {
            // Direct Fixpipe store to KV_PROJ skips OAPipe and AIV conversion.
            project_direct_bf16<5120, 640, 64, 512, QKV_X_BASE, true>(
                args, worker, X, SX, data<BF>(args, KV_PROJ) + (worker - 20) * 64);
            mega_sync::aic_signal<PROLOG_AIC_KV_DONE>();
        }
        mega_sync::aic_forward_to_aiv<PROLOG_AIC_KV_DONE, PROLOG_LOCAL_KV_READY, true, true>();
        if (worker < 16) {
            preload_panels<1280, 128, 4096>(args, worker, WQB, SQB);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        } else {
            // Preload INDEX_WQB on ALL workers 16..27 (including 20..21) to eliminate the cold-load straggler.
            preload_panels<1280, 128, 4096>(args, worker - 16, INDEX_WQB, INDEX_SQB);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        if (worker < 16)
            project_attn_qb_preloaded<1280, 320, 128, 4096>(args, worker, QB_X, QB_SX);
        else
            panels_preloaded<1280, 256, 128, 4096>(args, worker, QB_X, QB_SX);
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, PROLOG_LOCAL_HC_READY, true, true>();
        if (worker >= 20 && worker < 22) {
            // Run index_weight AFTER INDEX_WQB so it overlaps AIV index_query instead of stalling INDEX_WQB preload.
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            index_weight(args, worker - 20);
        }
    } else {
        mega_sync::aic_signal<PROLOG_AIC_KV_DONE>();
        if (active > 0)
            preload_hc<0, 4>(args, worker - 28);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (active > 0) {
            hc_slice<HC_WEIGHT_BASE>(args, worker - 28, active, hc_acc, 0, 4, false);
            hc_slice(args, worker - 28, active, hc_acc, 4, 10, true);
        }
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        // Release Sinkhorn (v = 60..63 on workers 30..31) immediately after HC finishes.
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, PROLOG_LOCAL_HC_READY, true, true>();
        mega_sync::aic_forward_to_aiv<PROLOG_AIC_KV_DONE, PROLOG_LOCAL_KV_READY, true, true>();
        preload_panels<1280, 128, 4096>(args, worker - 16, INDEX_WQB, INDEX_SQB);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (active > 0) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        panels_preloaded<1280, 256, 128, 4096>(args, worker, QB_X, QB_SX);
    }
    set_ctrl(saved);
}
#elif defined(__DAV_VEC__)

template <int N, class Pipe>
__aicore__ inline void pop_projection(Vec<BF, 16, N>& rounded) {
    Pipe pipe(nullptr, 0, 0);
    Vec<float, 16, N> acc;
    TPOP<Pipe, decltype(acc), ONE>(pipe, acc);
    TASSIGN(rounded, 16384);
    TCVT(rounded, acc, RoundMode::CAST_RINT, SaturationMode::OFF);
    TFREE<Pipe, ONE>(pipe);
}

__aicore__ inline void store_qa(Args args, int worker, int active) {
    Vec<BF, 16, 64> rounded;
    pop_projection<64, OAPipe>(rounded);
    Vec<float, 1, 16> sums;
    TASSIGN(sums, 18432);
    querySquaresVF<decltype(rounded), decltype(sums)>(sums.data(), rounded.data(), active);
    computed();
    store_vec<BF, 16, 64, 1280>(data<BF>(args, Q_PROJ) + worker * 64, rounded);
    store_vec<float, 1, 16>(data<float>(args, Q_SQ) + worker * 16, sums);
}

__aicore__ inline void query_norm_quant(Args args, int strip, int active) {
    const int col = strip * 64;
    Vec<BF, 16, 64> source, normalized;
    Vec<float, 20, 16> sums;
    Vec<BF, 1, 64> gamma;
    load_vec<BF, 16, 64, 1280>(source, 0, data<BF>(args, Q_PROJ) + col);
    load_vec<float, 20, 16>(sums, 2048, data<float>(args, Q_SQ));
    load_vec<BF, 1, 64>(gamma, 3584, data<BF>(args, Q_NORM) + col);
    TASSIGN(normalized, 4096);
    loaded();
    queryNormVF<decltype(source), decltype(sums), decltype(gamma)>(
        normalized.data(), source.data(), sums.data(), gamma.data(), active);
    // A single pair of group-32 exponents per row is already in MX_A_ZZ order.
    Vec<int8_t, 16, 64> packed;
    Vec<BF, 1, 32> maximum, scale;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
    TASSIGN(packed, 6144);
    TASSIGN(maximum, 7168);
    TASSIGN(scale, 7424);
    TASSIGN(exponents, 7680);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, normalized, &exponents, &maximum, &scale);
    computed();
    store_vec<int8_t, 16, 64, 1280>(data<int8_t>(args, QB_X) + col, packed);
    store_vec<uint8_t, 1, 32>(data<uint8_t>(args, QB_SX) + strip * 32, exponents);
}

__aicore__ inline void reduce_weight(Args args, int tile, int active) {
    constexpr int WEIGHT_ROUNDED = WEIGHT_SUM + 16 * 64 * 4;
    static_assert(WEIGHT_ROUNDED + 8 * 16 * 2 <= 240 * 1024);
    // Two groups of four rows cover MAX_T. The DMA below stores only the live rows.
    wait_intra_block(PIPE_V, WEIGHT_FLAG);
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_s32 id, idx, within, mask;
        vci(id, 0, INC_ORDER);
        vbr(mask, 15);
        vand(within, id, mask, p, MODE_ZEROING);
        vshrs(idx, id, (uint16_t)4, p, MODE_ZEROING);
        vshls(idx, idx, (uint16_t)6, p, MODE_ZEROING);
        vadd(idx, idx, within, p, MODE_ZEROING);
#pragma unroll
        for (uint16_t page = 0; page < 2; ++page) {
            auto a = (__ubuf__ uint32_t *)WEIGHT_SUM + page * 256;
            vector_f32 total, next;
            vgather2((vector_u32 &)total, a, (vector_u32 &)idx, p);
#pragma unroll
            for (uint16_t part = 1; part < 4; ++part) {
                vgather2((vector_u32 &)next, a + part * 16, (vector_u32 &)idx, p);
                vadd(total, total, next, p, MODE_ZEROING);
            }
            vector_bf16 y;
            vcvt(y, total, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(y, (__ubuf__ bfloat16_t *)WEIGHT_ROUNDED, page * 64, PK_B32, p);
        }
    }
    computed();
    if (active)
        copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(data<BF>(args, INDEX_WEIGHTS) + tile * 16),
                                 (__ubuf__ uint8_t*)WEIGHT_ROUNDED, 0, active, 32, 0, 64, 32);
}

__aicore__ inline void publish_window_row(Args args, int row, int active) {
    Vec<int64_t, 1, 8> slots;
    load_vec<int64_t, 1, 8>(slots, 3584, data<int64_t>(args, WINDOW_SLOTS));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t slot = slots.GetValue(row);
    if (slot < 0)
        return;
    // Only the last token targeting a slot publishes its row.
    for (int r = row + 1; r < active; ++r) {
        if (slots.GetValue(r) == slot)
            return;
    }

    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<BF, 1, 512>(kv, 0, data<BF>(args, KV_PROJ) + row * 512);
    load_vec<BF, 1, 512>(gamma, 1024, data<BF>(args, KV_NORM));
    load_vec<float, 1, 32>(cos, 2048, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sin, 2304, data<float>(args, SINE) + row * 32);
    TASSIGN(packed, 2560);
    loaded();
    windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(
        packed.data(), kv.data(), gamma.data(), cos.data(), sin.data(), 1);
    computed();
    store_vec<uint8_t, 1, 544>(data<uint8_t>(args, WINDOW) + slot * 544, packed);
}

__aicore__ inline void store_attention_query(Args args, int worker, Vec<BF, 16, 128>& rounded) {
    static_assert(24576 + 16 * 64 * 2 <= QB_ACC);
    if (worker % 4 == 3) {
        Vec<float, 16, 32> cos, sin;
        Vec<BF, 16, 64> tail;
        load_vec<float, 16, 32>(cos, 20480, data<float>(args, COSINE));
        load_vec<float, 16, 32>(sin, 22528, data<float>(args, SINE));
        TASSIGN(tail, 24576);
        loaded();
        queryRopeVF<Vec<BF, 16, 128>, decltype(cos), decltype(tail)>(
            tail.data(), rounded.data(), cos.data(), sin.data());
        TINSERT(rounded, tail, 0, 64);
    }
    computed();
    store_vec<BF, 16, 128, 4096>(data<BF>(args, QUERY) + worker * 128, rounded);
}

__aicore__ inline void attention_query(Args args, int worker) {
    Vec<float, 16, 128> acc;
    Vec<BF, 16, 128> rounded;
    TASSIGN(acc, QB_ACC);
    TASSIGN(rounded, 16384);
    wait_intra_block(PIPE_V, QB_FLAG);
    TCVT(rounded, acc, RoundMode::CAST_RINT, SaturationMode::OFF);
    store_attention_query(args, worker, rounded);
}

// Index RoPE consumes FP32 values before E2M1 rounding, unlike attention.
__aicore__ inline void encode(__ubuf__ float *accum, __ubuf__ float *c, __ubuf__ float *s, __ubuf__ uint8_t *codes,
                              __ubuf__ uint32_t *scales, uint16_t rows) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto lo = pset_b32(PAT_VL32);
        auto first = pset_b32(PAT_VL1);
        MaskReg hi;
        pnot(hi, lo, p);
        vector_s32 one, zero, sign_mask, bias;
        vbr(one, 1);
        vbr(zero, 0);
        vbr(sign_mask, 8);
        vbr(bias, 254);
        for (uint16_t t = 0; t < rows; ++t) {
            vector_s32 bytes2[2], exp2[2];
#pragma unroll
            for (uint16_t half = 0; half < 2; ++half) {
                vector_f32 z;
                vlds(z, accum, t * 128 + half * 64, NORM);
                if (half) {
                    vector_f32 co, si, a, b, x0, x1, y0, y1, real, imag, unused;
                    vlds(co, c, t * 32, NORM);
                    vlds(si, s, t * 32, NORM);
                    vdintlv(a, b, z, z);
                    vmul(x0, a, co, lo, MODE_ZEROING);
                    vmul(x1, b, si, lo, MODE_ZEROING);
                    vmul(y0, a, si, lo, MODE_ZEROING);
                    vmul(y1, b, co, lo, MODE_ZEROING);
                    vsub(real, x0, x1, lo, MODE_ZEROING);
                    vadd(imag, y0, y1, lo, MODE_ZEROING);
                    vintlv(z, unused, real, imag);
                }
                vector_f32 magnitude, l, h;
                vector_s32 lcode, hcode, el, eh, exponent, inv;
                vabs(magnitude, z, p, MODE_ZEROING);
                vcmax(l, magnitude, lo, MODE_ZEROING);
                vcmax(h, magnitude, hi, MODE_ZEROING);
                // The indexer uses its own E8M0 scale floor.
                vmaxs(l, l, 6.f * 0x1p-126f, p, MODE_ZEROING);
                vmaxs(h, h, 6.f * 0x1p-126f, p, MODE_ZEROING);
                vmuls(l, l, 1.f / 6.f, p, MODE_ZEROING);
                vmuls(h, h, 1.f / 6.f, p, MODE_ZEROING);
                vadds(lcode, (vector_s32 &)l, 8388607, p, MODE_ZEROING);
                vadds(hcode, (vector_s32 &)h, 8388607, p, MODE_ZEROING);
                vshrs(lcode, lcode, (uint16_t)23, p, MODE_ZEROING);
                vshrs(hcode, hcode, (uint16_t)23, p, MODE_ZEROING);
                vdup(el, lcode, p, POS_LOWEST, MODE_ZEROING);
                vdup(eh, hcode, p, POS_LOWEST, MODE_ZEROING);
                vsel(exponent, el, eh, lo);
                vshls(hcode, hcode, (uint16_t)8, p, MODE_ZEROING);
                vor(exp2[half], lcode, hcode, p, MODE_ZEROING);
                vsub(inv, bias, exponent, p, MODE_ZEROING);
                vmaxs(inv, inv, 0, p, MODE_ZEROING);
                vshls(inv, inv, (uint16_t)23, p, MODE_ZEROING);
                vmul(z, z, (vector_f32 &)inv, p, MODE_ZEROING);
                vabs(magnitude, z, p, MODE_ZEROING);
                // E2M1 selects the larger magnitude at a halfway point.
                // The two transitions below the first normal are .25 and .75.
                vector_s32 code, subnormal, sign, even, odd;
                vadds(code, (vector_s32 &)magnitude, 1 << 21, p, MODE_ZEROING);
                vshrs(code, code, (uint16_t)22, p, MODE_ZEROING);
                vadds(code, code, -252, p, MODE_ZEROING);
                vmaxs(code, code, 2, p, MODE_ZEROING);
                vmins(code, code, 7, p, MODE_ZEROING);
                MaskReg nonzero, normal;
                vcmps_ge(nonzero, magnitude, .25f, p);
                vcmps_ge(normal, magnitude, .75f, p);
                vsel(subnormal, one, zero, nonzero);
                vsel(code, code, subnormal, normal);
                vshrs(sign, (vector_s32 &)z, (uint16_t)28, p, MODE_ZEROING);
                vand(sign, sign, sign_mask, p, MODE_ZEROING);
                vor(code, code, sign, p, MODE_ZEROING);
                vdintlv(even, odd, code, code);
                vshls(odd, odd, (uint16_t)4, p, MODE_ZEROING);
                vor(bytes2[half], even, odd, p, MODE_ZEROING);
            }
            vector_s32 packed, word;
            vsel(packed, bytes2[0], bytes2[1], lo);
            vsts((vector_u8 &)packed, codes, t * 64, PK4_B32, p);
            vshls(word, exp2[1], (uint16_t)16, p, MODE_ZEROING);
            vor(word, word, exp2[0], p, MODE_ZEROING);
            vsts((vector_u32 &)word, scales, t * 8, ONEPT_B32, first);
        }
    }
}

__aicore__ inline void index_query(Args args, int head, int active) {
    constexpr int Cos = 8192, Sin = Cos + 2048, Codes = Sin + 2048, Scales = Codes + 1024;
    static_assert(Scales + 16 * 32 <= QB_ACC);
    Vec<float, 16, 32> cos, sin;
    load_vec<float, 16, 32>(cos, Cos, data<float>(args, COSINE));
    load_vec<float, 16, 32>(sin, Sin, data<float>(args, SINE));
    loaded();
    wait_intra_block(PIPE_V, QB_FLAG);
    if (active) {
        encode((__ubuf__ float*)QB_ACC, (__ubuf__ float*)Cos, (__ubuf__ float*)Sin,
               (__ubuf__ uint8_t*)Codes, (__ubuf__ uint32_t*)Scales, active);
        computed();
        copy_ubuf_to_gm_align_v2(data<uint8_t>(args, INDEX_QUERY) + head * 64,
                                 (__ubuf__ uint8_t*)Codes, 0, active, 64, 0, 2048, 64);
        copy_ubuf_to_gm_align_v2(data<uint8_t>(args, INDEX_QUERY_SCALE) + head * 4,
                                 (__ubuf__ uint8_t*)Scales, 0, active, 4, 0, 128, 32);
    }
}

template <class Streams, class Mix, class Row>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void collapseFreshVF(typename Row::TileDType __out__ collapsed, typename Streams::TileDType __in__ streams,
                     typename Mix::TileDType __in__ pre) {
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(streams);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(pre);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(collapsed);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        vector_f32 weight[4];
#pragma unroll
        for (uint16_t h = 0; h < 4; ++h)
            vlds(weight[h], weights, h, BRC_B32);
        for (uint16_t chunk = 0; chunk < 80; ++chunk) {
            vector_f32 combined;
#pragma unroll
            for (uint16_t h = 0; h < 4; ++h) {
                vector_f32 value, product;
                vlds(value, x, h * 5120 + chunk * 64, NORM);
                vmul(product, value, weight[h], all, MODE_ZEROING);
                if (h == 0)
                    combined = product;
                else
                    vadd(combined, combined, product, all, MODE_ZEROING);
            }
            vector_bf16 rounded;
            vcvt(rounded, combined, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(combined, rounded, all, PART_EVEN);
            vsts(combined, dst, chunk * 64, NORM_B32, all);
        }
    }
}

template <class Row, class Output>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void freshNormVF(typename Output::TileDType __out__ normalized, typename Row::TileDType __in__ collapsed,
                 typename Row::TileDType __in__ squares, typename Output::TileDType __in__ gamma) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(collapsed);
    auto folded = (__ubuf__ float*)__cce_get_tile_ptr(squares);
    auto gain = (__ubuf__ BF*)__cce_get_tile_ptr(gamma);
    auto dst = (__ubuf__ BF*)__cce_get_tile_ptr(normalized);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        vector_u32 lane;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vector_f32 partials, total, inverse;
        vbr(partials, 0.0f);
        for (uint16_t chunk = 0; chunk < 64; ++chunk) {
            vector_f32 square, partial;
            MaskReg slot;
            vlds(square, folded, chunk * 64, NORM);
            vcadd(partial, square, all, MODE_ZEROING);
            vdup(partial, partial, all, POS_LOWEST, MODE_ZEROING);
            vcmps_eq(slot, lane, uint32_t(chunk), all);
            vsel(partials, partial, partials, slot);
        }
        vcadd(total, partials, all, MODE_ZEROING);
        vdup(total, total, all, POS_LOWEST, MODE_ZEROING);
        vmuls(total, total, 1.0f / 5120, all, MODE_ZEROING);
        vadds(total, total, 1.e-6f, all, MODE_ZEROING);
        windowInverse(inverse, total, all);
        for (uint16_t chunk = 0; chunk < 80; ++chunk) {
            vector_f32 value, g;
            vector_bf16 weight, rounded;
            vlds(value, src, chunk * 64, NORM);
            vlds(weight, gain, chunk * 64, UNPK_B16);
            vcvt(g, weight, all, PART_EVEN);
            vmul(value, value, inverse, all, MODE_ZEROING);
            vmul(value, value, g, all, MODE_ZEROING);
            vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, dst, chunk * 64, PK_B32, all);
        }
    }
}

__aicore__ inline void fresh_head_norm(Args args, int row, __gm__ float* pre) {
    Vec<float, 4, 5120> streams;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 4> mix;
    Vec<BF, 1, 5120> gamma, normalized;
    Vec<float, 1, 5120> collapsed, squares;
    Vec<float, 1, 1024> leading, trailing;
    constexpr int gammaBase = 4 * 5120 * 4;
    constexpr int rowBase = gammaBase + 5120 * 2;
    constexpr int squareBase = rowBase + 5120 * 4;
    constexpr int normBase = squareBase + 5120 * 4;
    constexpr int mixBase = normBase + 5120 * 2;
    load_vec<float, 4, 5120>(streams, 0, data<float>(args, RESIDUAL) + row * 20480);
    load_vec<float, 1, 4>(mix, mixBase, pre + row * 4);
    load_vec<BF, 1, 5120>(gamma, gammaBase, data<BF>(args, NORM_WEIGHT));
    TASSIGN(collapsed, rowBase);
    TASSIGN(squares, squareBase);
    TASSIGN(leading, squareBase);
    TASSIGN(trailing, squareBase + 4096 * 4);
    TASSIGN(normalized, normBase);
    loaded();
    collapseFreshVF<decltype(streams), decltype(mix), decltype(collapsed)>(
        collapsed.data(), streams.data(), mix.data());
    TMUL(squares, collapsed, collapsed);
    TADD(leading, leading, trailing);
    freshNormVF<decltype(collapsed), decltype(normalized)>(
        normalized.data(), collapsed.data(), squares.data(), gamma.data());
    computed();
    store_vec<BF, 1, 5120>(data<BF>(args, X_NORM_OUT) + row * 5120, normalized);
}

__aicore__ inline void fresh_hc_sq(Args args, int tile) {
    const int offset = tile * 1024;
    Vec<float, 8, 1024> streams, squares, tmp;
    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor> sums;
    Vec<float, 1, 8> flat;
    constexpr int bytes = 8 * 1024 * 4;
    load_vec<float, 8, 1024, 20480>(streams, 0, data<float>(args, RESIDUAL) + offset);
    TASSIGN(squares, bytes);
    TASSIGN(tmp, 2 * bytes);
    TASSIGN(sums, 3 * bytes);
    TASSIGN(flat, 3 * bytes);
    loaded();
    TMUL(squares, streams, streams);
    TROWSUM(sums, squares, tmp);
    computed();
    store_vec<float, 1, 8>(data<float>(args, SQ) + tile * 8, flat);
}

template <class Sums, class Variance>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void freshVarianceVF(typename Variance::TileDType __out__ variance, typename Sums::TileDType __in__ sums) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(sums);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(variance);
    __VEC_SCOPE__ {
        MaskReg rows = pset_b32(PAT_VL8);
        vector_f32 total;
        vbr(total, 0.0f);
        for (uint16_t kb = 0; kb < 20; ++kb) {
            vector_f32 part;
            vlds(part, src, kb * 8, NORM);
            vadd(total, total, part, rows, MODE_ZEROING);
        }
        vmuls(total, total, 1.0f / 20480, rows, MODE_ZEROING);
        vadds(total, total, 1.e-6f, rows, MODE_ZEROING);
        vsts(total, dst, 0, NORM_B32, rows);
    }
}

__aicore__ inline void fresh_inv_rms(Args args, int active) {
    Vec<float, 20, 8> sums;
    Vec<float, 1, 8> variance, tmp;
    Vec<float, 1, 16> padded;
    TASSIGN(padded, 1536);
    TEXPANDS(padded, 1000.0f);
    if (active > 0) {
        load_vec<float, 20, 8>(sums, 0, data<float>(args, SQ));
        TASSIGN(variance, 1024);
        TASSIGN(tmp, 1280);
        loaded();
        freshVarianceVF<decltype(sums), decltype(variance)>(variance.data(), sums.data());
        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, -1> live(active), inverse(active);
        TASSIGN(live, 1024);
        TASSIGN(inverse, 1536);
        TRSQRT<RsqrtAlgorithm::HIGH_PRECISION>(inverse, live, tmp);
    }
    computed();
    store_vec<float, 1, 16>(data<float>(args, INV_RMS), padded);
}

__aicore__ inline void fresh_normalize_tickets(Args args, int v, int active, __gm__ float* pre) {
    if (v < active) {
        fresh_head_norm(args, v, pre);
    } else if (v < 16) {
        Vec<BF, 1, 5120> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, BF(0));
        computed();
        store_vec<BF, 1, 5120>(data<BF>(args, X_NORM_OUT) + v * 5120, zero);
    } else if (v < 36) {
        fresh_hc_sq(args, v - 16);
    } else if (v >= 60) {
        Vec<float, 16, 32> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, 0.0f);
        computed();
        store_vec<float, 16, 32>(data<float>(args, MIXES) + (v - 60) * 512, zero);
    }
    mega_sync::aiv_signal<mega_sync::AIV_MESH_DONE>();
    const int worker = v >> 1;
    const int lane = v & 1;
    const bool fwd_hc = lane == 0 && worker >= 28 && worker < 32;
    if (fwd_hc) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, ATTN_LOCAL_RESIDUAL_READY);
    } else if (v <= 40) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE2>();
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
    }

    if (v < 40) {
        const int col = v * 128;
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, -1, 128> source(active);
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, 16, 128, SLayout::NoneBox, 512,
             PadValue::Zero> padded;
        TASSIGN(source, 0);
        TASSIGN(padded, 0);
        if (active > 0)
            load_rows<BF, 128, 5120>(source, data<BF>(args, X_NORM_OUT) + col, active);
        loaded();
        TFILLPAD<TFillPadMode::InPlace>(padded, source);
        quantize_norm<5120, 0>(args, col, X, SX);
    } else if (v == 40) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        fresh_inv_rms(args, active);
    }
    mega_sync::aiv_signal<mega_sync::AIV_NORM_DONE>();
    const bool fwd_norm = lane == 0 && worker < 28;
    if (fwd_norm) {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, ATTN_LOCAL_NORM_READY);
        if (v <= 40) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        }
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE2>();
    }
}

__aicore__ inline void prolog_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    auto mix = data<float>(args, MOE_MIX);
    if (args[DO_MESH])
        mesh_normalize_tickets<28, 32, 0, 28, ATTN_LOCAL_RESIDUAL_READY, ATTN_LOCAL_NORM_READY>(
            args, v, active, mix, mix + 64, mix + 128, data<BF>(args, X_NORM_OUT));
    else
        fresh_normalize_tickets(args, v, active, mix);

    // Only Q-A (workers 0..19) traverses OAPipe; WKV (workers 20..27) writes KV_PROJ directly via Fixpipe.
    if (worker < 20 && lane == 0) {
        store_qa(args, worker, active);
        mega_sync::aiv_signal<ATTN_AIV_QA_DONE>();
    } else {
        mega_sync::aiv_signal<ATTN_AIV_QA_DONE>();
    }

    // query_norm_quant depends only on Q-A; publish_window_row waits on direct Fixpipe PROLOG_LOCAL_KV_READY.
    if (v < 20) {
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE2>();
        query_norm_quant(args, v, active);
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        wait_intra_block(PIPE_MTE3, PROLOG_LOCAL_KV_READY);
    } else if (v < 20 + active) {
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        wait_intra_block(PIPE_MTE2, PROLOG_LOCAL_KV_READY);
        publish_window_row(args, v - 20, active);
        // Retire window TSTORE from UB before attention_query reuses UB on PIPE_V/PIPE_MTE2.
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE3>();
    } else {
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE3>();
        wait_intra_block(PIPE_MTE3, PROLOG_LOCAL_KV_READY);
    }
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QBNORM_DONE, ATTN_LOCAL_QBNORM_READY>(lane == 0);

    if (v >= 60 && v < 64) {
        wait_intra_block(PIPE_MTE2, PROLOG_LOCAL_HC_READY);
        packed_sinkhorn<4>(args, (v - 60) * 4);
        pipe_barrier(PIPE_ALL);
    }
    if (worker < 16) {
        // 24 of 32 attention Q-B panels were stored directly via Cube Fixpipe; only v % 4 == 3 needs RoPE.
        if (v % 4 == 3)
            attention_query(args, v);
    } else {
        // Retire prior PIPE_V (compute_inv_rms, normalize, store_qa) before PIPE_S flips CTRL[60]
        // and before index_query's PIPE_MTE2 loads Cos/Sin into UB [8192, 12288).
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        set_ctrl(sbitset1(get_ctrl(), 60));
        index_query(args, v - 32, active);
        if (worker >= 20 && worker < 22 && lane == 1) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            set_ctrl(sbitset0(get_ctrl(), 60));
            reduce_weight(args, worker - 20, active);
        }
    }
    if (v < 60)
        wait_intra_block(PIPE_MTE3, PROLOG_LOCAL_HC_READY);
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int tokens = static_cast<int>(args[TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > MAX_T ? MAX_T : tokens);
#if defined(__DAV_CUBE__)
    prolog_cube(args, worker, active);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, 60));
    prolog_vector(args, worker, active);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(saved);
#endif
    pipe_barrier(PIPE_ALL);
}
