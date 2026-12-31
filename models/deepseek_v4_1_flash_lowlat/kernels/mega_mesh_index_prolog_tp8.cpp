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

#ifdef MLA_SOURCE_MODE
#include "source/arguments.hpp"
#endif

namespace {
#ifdef MLA_SOURCE_MODE
using namespace source_bank;
using WeightArg = Weight;
#ifdef MLA_LAYER_BLOCK
// Hide the outer Reuse slot names. Weight access still uses the
// source_bank overload with an immutable binding row.
constexpr Weight NORM_WEIGHT = source_bank::NORM_WEIGHT, FUNCTION = source_bank::FUNCTION;
constexpr Weight HC_BASE = source_bank::HC_BASE, HC_SCALE = source_bank::HC_SCALE;
constexpr Weight WQA = source_bank::WQA, SQA = source_bank::SQA, Q_NORM = source_bank::Q_NORM;
constexpr Weight WQB = source_bank::WQB, SQB = source_bank::SQB;
constexpr Weight WKV = source_bank::WKV, SKV = source_bank::SKV, KV_NORM = source_bank::KV_NORM;
#endif
enum Arg {
    X_HC_IN = source_task::Hidden, MOE_MIX = source_task::Mix, ROPE_CS = source_task::Rope,
    WINDOW_SLOTS = source_task::WindowSlots, WINDOW = source_task::Window,
    MESH_WINDOW = source_task::Mesh, MESH_SIGNAL = source_task::Signal,
    OUT = source_task::Partial, RESIDUAL = source_task::Residual, QUERY = OUT,
    INDEX_QUERY = source_task::Query, INDEX_QUERY_SCALE = source_task::QueryScale,
    INDEX_WEIGHTS = source_task::Weights, HC_MIX = MOE_MIX, WORKSPACE = source_task::Scratch,
    WIN_CTX = source_task::WinCtx, SIG_CTX = source_task::SigCtx, RANK = source_task::Rank,
    EPOCH = source_task::Epoch, TOKENS = source_task::Tokens, DO_MESH = source_task::MeshEnabled,
    ROPE_SIN_ROW = source_task::SineRow
};
#else
enum Arg {
    // In (0..20)
    X_HC_IN, MOE_MIX, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE,
    WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM,
    INDEX_WQB, INDEX_SQB, INDEX_W, ROPE_CS, WINDOW_SLOTS, CMP_WKV, CMP_WGATE,
    // InOut (21..25)
    WINDOW, MESH_WINDOW, MESH_SIGNAL, OUT, RESIDUAL,
    // Out (26..31)
    QUERY, INDEX_QUERY, INDEX_QUERY_SCALE, INDEX_WEIGHTS, HC_MIX, WORKSPACE,
    // Scalar (32..39)
    WIN_CTX, SIG_CTX, RANK, EPOCH, TOKENS, DO_MESH, SOURCE_MODE, ROPE_SIN_ROW
};
static_assert(ROPE_CS == 17 && WINDOW_SLOTS == 18 && CMP_WKV == 19 && CMP_WGATE == 20);
static_assert(WINDOW == 21 && OUT == 24 && RESIDUAL == 25);
static_assert(QUERY == 26 && WORKSPACE == 31);
static_assert(WIN_CTX == 32 && DO_MESH == 37 && SOURCE_MODE == 38 && ROPE_SIN_ROW == 39);
using WeightArg = Arg;
#endif
constexpr int MAX_T = dspark::WIDTH + 1;
static_assert(MAX_T <= 8 && 8 * 64 <= 16 * 40);
constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
enum Field {
    COLLAPSED = 0,
    SQ = COLLAPSED + 16 * 5120 * 2,
    X = SQ + 16 * 20 * 16 * 4,
    SX = X + 16 * 5120,
    INV_RMS = SX + 16 * 160,
    Q_PROJ = INV_RMS + aligned(16 * 4),
    // Preserve the source-compression ABI after dropping the strip sums.
    QB_X = Q_PROJ + 16 * 1280 * 2 + aligned(20 * 16 * 4),
    QB_SX = QB_X + 16 * 1280,
    KV_PROJ = QB_SX + aligned(16 * 40),
    MIXES = KV_PROJ + 16 * 512 * 2,
    X_NORM_WS = aligned(MIXES + 64 * 32 * 4),
    CMP_KV = X_NORM_WS + 16 * 5120 * 2,
    CMP_SCORE = CMP_KV + 16 * 512 * 4
};
static_assert(MIXES == 349696 && X_NORM_WS == 357888 && CMP_KV == 521728 && CMP_SCORE == 554496);
static_assert(CMP_SCORE + 16 * 512 * 4 + 512 <= 587776);
} // namespace

#define MEGA_PROLOG_ONLY
#ifdef MLA_LAYER_BLOCK
// The fused translation unit already instantiated the common QKV
// projection primitives. Source has a distinct tensor and field ABI.
namespace pto { using namespace ::pto; }
namespace {
using Args = source_task::Raw;
template <class T> __aicore__ inline __gm__ T* data(Args args, Arg arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}
}
#else
#include "mega_attn_impl.hpp"
#endif
#include "mega_hc_mesh.hpp"
#ifdef MLA_SOURCE_MODE
#include "mla/direct_hc.hpp"
namespace {
#include "mla/direct_norm.hpp"
}
#endif
#if defined(MLA_SOURCE_MODE) && defined(__DAV_CUBE__)
namespace {
template <int K, int N, int Width, int WeightBase = 0>
__aicore__ inline void preload(Args args, WeightArg weight, WeightArg scale, int panel) {
    Mat<K, N> w;
    ScaleB<K, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + K * N);
    load_panel<K, N, Width>(w, sw, data<F8>(args, weight), data<E8>(args, scale), panel);
}
} // namespace
#endif
#include "mega_reuse_qkv_vf.hpp"
#ifdef MLA_LAYER_BLOCK
#include "mla/source_fresh.hpp"
#endif

namespace {
// Place WEIGHT_SUM above QB_ACC (32768..40960) so reduce_weight on workers 16..17 lane 1
// never aliases Q-B's UB destination across decoupled FFTS tickets.
constexpr int WEIGHT_SUM = 65536;
constexpr int WEIGHT_FLAG = 7;
#ifdef MLA_SOURCE_MODE
// Eight independent 8x16 products. Each tile retains its original
// four K320 MADs. The two V1 reducers consume the four K1280 sums in
// order while the index Q-B owners are still publishing their heads.
constexpr uint16_t WeightParts = 6;
constexpr int PartRows = 8, PartCols = 16, PartK = 1280;
static_assert(2 * PartRows * 4 * PartCols * sizeof(float) <= SQ - COLLAPSED);
#endif
// Use intra-block flag 6 (and 22 for lane 1) for Q-B delivery.
constexpr int QB_FLAG = 6;
constexpr uint16_t PROLOG_AIC_KV_DONE = 1;
constexpr int PROLOG_LOCAL_HC_READY = 12; // C -> V0 & V1 (all 32 clusters, 12 & 28)
constexpr int PROLOG_LOCAL_KV_READY = 13; // C -> V0 & V1 (all 32 clusters, 13 & 29)
// FIX can deliver Q-B while Sinkhorn is still using UB [0, 9856).
constexpr int QB_ACC = 32768;
static_assert(9472 + MAX_T * 16 * 4 <= QB_ACC && QB_ACC + 16 * 128 * 4 <= WEIGHT_SUM);

#if defined(__DAV_CUBE__)
constexpr int QKV_X_BASE = 337920;
constexpr int QKV_SX_BASE = QKV_X_BASE + 16 * 5120;
constexpr int WQB_HC_BASE = HC_WEIGHT_BASE + 4 * HC_WEIGHT_BYTES;
static_assert(5120 * 64 + 160 * 64 == QKV_X_BASE && QKV_X_BASE + 16 * (5120 + 160) <= 512 * 1024);
static_assert(2 * HC_BANK_BYTES <= WQB_HC_BASE);

template <int K, int N>
constexpr int PanelBytes = (K + K / 32) * N;
static_assert(PanelBytes<1280, 128> == 168960 && 2 * PanelBytes<1280, 128> == QKV_X_BASE);
static_assert(WQB_HC_BASE + PanelBytes<1280, 128> <= 512 * 1024);
constexpr int INDEX_WEIGHT_BASE = QKV_X_BASE + 16 * (1280 + 40);
constexpr int INDEX_WEIGHT_BYTES = 5120 * 16 * sizeof(BF);
static_assert(INDEX_WEIGHT_BASE + INDEX_WEIGHT_BYTES <= 512 * 1024);
static_assert(INDEX_WEIGHT_BYTES <= PanelBytes<1280, 128>);
#ifdef MLA_SOURCE_MODE
constexpr int PartX = QKV_SX_BASE + 16 * 160;
constexpr int PartW = PartX + 16 * PartK * sizeof(BF);
static_assert(PartW + PartK * PartCols * sizeof(BF) <= 512 * 1024);
static_assert(PartX >= INDEX_WEIGHT_BASE);
using PartInput = Tile<TileType::Mat, BF, 16, PartK, BLayout::ColMajor, 16, PartK, SLayout::RowMajor>;
using PartWeight = Tile<TileType::Mat, BF, PartK, PartCols, BLayout::ColMajor, PartK, PartCols, SLayout::RowMajor>;

__aicore__ inline void prime_part(__gm__ BF* weights, __gm__ BF* input, int owner) {
    PartWeight w;
    TASSIGN(w, PartW);
    GlobalTensor<BF, Shape<1, 1, PartK / 16, 16, 16>,
                 pto::Stride<5120 * 32, 5120 * 16, 256, 16, 1>, Layout::NZ> gw(
        weights + owner * PartK * PartCols);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, gw);
    Tile<TileType::Mat, BF, 16, PartK, BLayout::ColMajor, PartRows, PartK, SLayout::RowMajor> live;
    TASSIGN(live, PartX);
    ND<BF, PartRows, PartK, 5120> gx(input + (owner % 4) * PartK);
    TLOAD(live, gx);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
}

__aicore__ inline void project_part(__gm__ float* partials, int owner) {
    constexpr int Step = 320;
    static_assert(PartK == 4 * Step);
    PartInput x;
    PartWeight w;
    Acc<PartCols> acc;
    TASSIGN(x, PartX);
    TASSIGN(w, PartW);
    TASSIGN(acc, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const auto flag = static_cast<event_t>(k & 1);
        Tile<TileType::Left, BF, 16, Step, BLayout::ColMajor, 16, Step, SLayout::RowMajor> a;
        Tile<TileType::Right, BF, Step, PartCols, BLayout::RowMajor, Step, PartCols, SLayout::ColMajor> b;
        TASSIGN(a, (k & 1) * Step * 16 * sizeof(BF));
        TASSIGN(b, (k & 1) * Step * PartCols * sizeof(BF));
        if (k >= 2) wait_flag(PIPE_M, PIPE_MTE1, flag);
        TEXTRACT(a, x, 0, k * Step);
        TEXTRACT(b, w, k * Step, 0);
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (k == 0) TMATMUL(acc, a, b);
        else TMATMUL_ACC(acc, acc, a, b);
        if (k < 2) set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    Tile<TileType::Acc, float, 16, PartCols, BLayout::ColMajor, PartRows, PartCols, SLayout::RowMajor, 1024> live;
    TASSIGN(live, 0);
    ND<float, PartRows, PartCols, 64> out(partials + (owner / 4) * PartRows * 64 + (owner % 4) * PartCols);
    TSTORE(out, live);
    mega_sync::aic_signal<WeightParts>();
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
}
#else
using IndexWeight = Tile<TileType::Mat, BF, 5120, 16, BLayout::ColMajor, 5120, 16, SLayout::RowMajor>;

__aicore__ inline void preload_index_weight(Args args, int tile) {
    IndexWeight w;
    TASSIGN(w, INDEX_WEIGHT_BASE);
    GlobalTensor<BF, Shape<1, 1, 320, 16, 16>,
                 pto::Stride<5120 * 32, 5120 * 16, 256, 16, 1>, Layout::NZ> weight(
        data<BF>(args, INDEX_W) + tile * 5120 * 16);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, weight);
}

#endif

constexpr int HC_QB_X_BASE = 172032;
static_assert(PanelBytes<1280, 128> <= HC_QB_X_BASE && HC_QB_X_BASE + 16 * (1280 + 40) <= WQB_HC_BASE);

template <int FullK, int N, int Width>
__aicore__ inline void preload_panels_split(Args args, int block, WeightArg weight, WeightArg scale) {
    // Overlap first 80 KiB of panel w0 with WQA steps 5..9; stream remaining 80 KiB + scales + w1 after step 9.
    auto* w0_ptr = data<F8>(args, weight) + (block * 2) * FullK * N;
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    raw_panel<81920>(w0_ptr, 0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    raw_panel<81920>(w0_ptr + 81920, 81920);
    {
        ScaleB<FullK, N> sw0;
        TASSIGN(sw0, FullK * N);
        Scale<FullK / 32, N, Layout::MX_B_NN> gsw0(data<E8>(args, scale) + (block * 2) * (FullK / 32) * N);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sw0, gsw0);
    }
    preload<FullK, N, Width, PanelBytes<FullK, N>>(args, weight, scale, block * 2 + 1);
}

template <int FullK, int K, int N, int W0Base, int W1Base, bool LoadIndexX>
__aicore__ inline void project_dual_panels(Args args, int worker, Mat<16, FullK>& x, ScaleA<FullK>& sx) {
    Mat<FullK, N> w0, w1;
    ScaleB<FullK, N> sw0, sw1;
    TASSIGN(w0, W0Base);
    TASSIGN(sw0, W0Base + FullK * N);
    TASSIGN(w1, W1Base);
    TASSIGN(sw1, W1Base + FullK * N);
    Acc<N> acc;
    Vec<float, 16, N> dst;
    TASSIGN(dst, QB_ACC);
    project<FullK, K, N>(x, sx, w0, sw0, acc, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    TMOV<decltype(dst), Acc<N>, AccToVecMode::SingleModeVec0>(dst, acc);
    set_intra_block(PIPE_FIX, QB_FLAG);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
#ifndef MLA_SOURCE_MODE
    if constexpr (LoadIndexX) {
        if (worker == 16 || worker == 17) {
            NZMat<BF, 16, 5120> index_input(16);
            TASSIGN(index_input, 0);
            ND<BF, 16, 5120> source(data<BF>(args, X_NORM_WS));
            TLOAD(index_input, source);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        }
    }
#endif
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    project<FullK, K, N>(x, sx, w1, sw1, acc, false);
    TMOV<decltype(dst), Acc<N>, AccToVecMode::SingleModeVec1>(dst, acc);
    set_intra_block(PIPE_FIX, 16 + QB_FLAG);
}

template <int FullK, int K, int N, int W0Base, int W1Base, int ActBase, bool LoadIndexX = false>
__aicore__ inline void panels_preloaded_split_bases(Args args, int worker) {
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_qb_activation<ActBase>(data<F8>(args, QB_X), data<E8>(args, QB_SX), worker, x, sx);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    project_dual_panels<FullK, K, N, W0Base, W1Base, LoadIndexX>(args, worker, x, sx);
}

template <int FullK, int K, int N, int Pitch, int Base, bool WaitPreloadEv2 = false>
__aicore__ inline void project_direct_bf16(Args args, int worker, Field input, Field scales, __gm__ BF* dst) {
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
#ifdef MLA_SOURCE_MODE
    if (args[DO_MESH]) {
        static_assert(FullK == 5120);
        TASSIGN(x, Base);
        TASSIGN(sx, Base + 16 * FullK);
        Tile<TileType::Mat, F8, 16, FullK, BLayout::ColMajor, 8, FullK, SLayout::RowMajor, 512> live;
        TASSIGN(live, Base);
        ND<F8, 8, FullK> gx(data<F8>(args, input));
        TLOAD(live, gx);
        mega_sync::load_hc_row_scales<Base + 16 * FullK>(data<E8>(args, scales));
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else
#endif
    {
        load_activation<FullK, Base, Base + 16 * FullK, 8>(
            x, sx, data<F8>(args, input), data<E8>(args, scales), (worker & 1) != 0);
    }
    if constexpr (WaitPreloadEv2)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    Acc<N> acc;
    project<FullK, K, N>(x, sx, w, sw, acc, true);
    ND<BF, 16, N, Pitch> out(dst);
    TSTORE(out, acc);
}

template <int FullK, int N, int Width>
__aicore__ inline void preload_panels(Args args, int block, WeightArg weight, WeightArg scale) {
    // The last Q-A or KV extract must finish before MTE2 overwrites its L1 panel.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    preload<FullK, N, Width>(args, weight, scale, block * 2);
    preload<FullK, N, Width, PanelBytes<FullK, N>>(args, weight, scale, block * 2 + 1);
}

// Direct Fixpipe TSTORE for all non-RoPE attention Q-B panels (all 16 w0 panels and 8 even-worker
// w1 panels). Only the 8 odd-worker w1 panels (v % 4 == 3) forward FP32 accumulators to AIV1 RoPE.
template <int FullK, int K, int N, int Width>
__aicore__ inline void project_attn_qb_preloaded(Args args, int worker) {
    constexpr int Base = 2 * PanelBytes<FullK, N>;
    static_assert(N == 128 && Width == 32 * N);
    static_assert(Base + 16 * (FullK + FullK / 32) <= 512 * 1024);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_qb_activation<Base>(data<F8>(args, QB_X), data<E8>(args, QB_SX), worker, x, sx);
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
__aicore__ inline void panels_preloaded(Args args, int worker) {
    constexpr int Base = 2 * PanelBytes<FullK, N>;
    static_assert(N == 128 && Width == 32 * N);
    static_assert(Base + 16 * (FullK + FullK / 32) <= 512 * 1024);
    panels_preloaded_split_bases<FullK, K, N, 0, PanelBytes<FullK, N>, Base, true>(args, worker);
}

#ifndef MLA_SOURCE_MODE
// Four consecutive NZ accumulators appear as one [16,64] tile to FIX.
__aicore__ inline void index_weight() {
    constexpr int Dim = 5120, Step = 320, Cols = 16;
    static_assert(Dim == 4 * 4 * Step);
    static_assert(2 * 16 * Step * 2 <= 65536 && 2 * Step * Cols * 2 <= 65536);
    IndexWeight w;
    NZMat<BF, 16, Dim> x(16);
    TASSIGN(x, 0);
    TASSIGN(w, INDEX_WEIGHT_BASE);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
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

#endif

template <class OutT>
__aicore__ inline void bf16_cmp_gemm(__gm__ BF* x_ptr, __gm__ BF* w_ptr, __gm__ OutT* out_ptr,
                                     int tile, int active) {
    if (active <= 0)
        return;
    constexpr int K = 5120, K0 = 2048, K1 = 3072, Step = 512, N = 32, OutWidth = 512;
    constexpr int X0_BASE = 0;
    constexpr int X1_BASE = 16 * K0 * sizeof(BF);
    constexpr int W0_BASE = X1_BASE + 16 * K1 * sizeof(BF);
    constexpr int W1_BASE = W0_BASE + K0 * N * sizeof(BF);
    static_assert(K0 + K1 == K && W1_BASE + K1 * N * sizeof(BF) <= 512 * 1024);
    static_assert(2 * 16 * Step * sizeof(BF) <= 65536 && 2 * Step * N * sizeof(BF) <= 65536);

    NZMat<BF, 16, K0> x0(active);
    NZMat<BF, 16, K1> x1(active);
    using W0Tile = Tile<TileType::Mat, BF, K0, N, BLayout::ColMajor, K0, N, SLayout::RowMajor, 512>;
    using W1Tile = Tile<TileType::Mat, BF, K1, N, BLayout::ColMajor, K1, N, SLayout::RowMajor, 512>;
    using AccTile = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    W0Tile w0;
    W1Tile w1;
    TASSIGN(x0, X0_BASE);
    TASSIGN(x1, X1_BASE);
    TASSIGN(w0, W0_BASE);
    TASSIGN(w1, W1_BASE);

    // Pipeline 40%/60% K chunks so TMATMUL starts while the second 192 KiB weight chunk streams from HBM.
    load_rows<BF, K0, K>(x0, x_ptr, active);
    GlobalTensor<BF, Shape<1, N / 16, K0 / 16, 16, 16>,
                 pto::Stride<K * OutWidth, K * 16, 256, 16, 1>, Layout::NZ> gw0(w_ptr + tile * K * N);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w0, gw0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    load_rows<BF, K1, K>(x1, x_ptr + K0, active);
    GlobalTensor<BF, Shape<1, N / 16, K1 / 16, 16, 16>,
                 pto::Stride<K * OutWidth, K * 16, 256, 16, 1>, Layout::NZ> gw1(w_ptr + tile * K * N + K0 * 16);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w1, gw1);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    AccTile acc;
    TASSIGN(acc, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    for (int s = 0; s < 10; ++s) {
        if (s == 4)
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        const int bank = s & 1;
        const auto ev = static_cast<event_t>(bank);
        Tile<TileType::Left, BF, 16, Step, BLayout::ColMajor, 16, Step, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, BF, Step, N, BLayout::RowMajor, Step, N, SLayout::ColMajor, 512> b;
        TASSIGN(a, bank * 16 * Step * sizeof(BF));
        TASSIGN(b, bank * Step * N * sizeof(BF));
        if (s >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        if (s < 4) {
            TEXTRACT(a, x0, 0, s * Step);
            TEXTRACT(b, w0, s * Step, 0);
        } else {
            TEXTRACT(a, x1, 0, (s - 4) * Step);
            TEXTRACT(b, w1, (s - 4) * Step, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (s == 0)
            TMATMUL(acc, a, b);
        else
            TMATMUL_ACC(acc, acc, a, b);
        if (s + 2 < 10)
            set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    ND<OutT, 8, N, OutWidth> gout(out_ptr + tile * N);
    TSTORE(gout, acc);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
}

__aicore__ inline void source_cmp_cube(Args args, int worker, int active, bool is_c2a) {
    // Retire all L1, L0A/B, and L0C usage from Q-B / Index Q-B / index_weight before reusing L1.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);

    if (is_c2a) {
        if (worker < 16)
            bf16_cmp_gemm<float>(data<BF>(args, X_NORM_WS), data<BF>(args, CMP_WKV),
                                 data<float>(args, CMP_KV), worker, active);
        else
            bf16_cmp_gemm<float>(data<BF>(args, X_NORM_WS), data<BF>(args, CMP_WGATE),
                                 data<float>(args, CMP_SCORE), worker - 16, active);
    } else if (worker < 16) {
        bf16_cmp_gemm<BF>(data<BF>(args, X_NORM_WS), data<BF>(args, CMP_WKV),
                          data<BF>(args, CMP_KV), worker, active);
    }
}

__aicore__ inline void prolog_cube(Args args, int worker, int active, int source_mode) {
    auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
#ifdef MLA_SOURCE_MODE
    if (worker >= 8) mega_sync::aic_signal<WeightParts>();
#endif
    HcAcc hc_acc(active);
    TASSIGN(hc_acc, 0);
    if (worker < 28) {
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        if (worker < 20) {
            mega_sync::aic_signal<PROLOG_AIC_KV_DONE>();
            preload<5120, 64, 1280>(args, WQA, SQA, worker);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            stage_rhs_nz<5120, 512, 64, 0, 5120 * 64>();
        } else {
            preload<5120, 64, 512>(args, WKV, SKV, worker - 20);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        }
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_NORM_READY, PIPE_MTE2>();
        if (worker < 20) {
            Mat<5120, 64> w;
            ScaleB<5120, 64> sw;
            TASSIGN(w, 0);
            TASSIGN(sw, 5120 * 64);
            Mat<16, 5120> x;
            ScaleA<5120> sx;
#ifdef MLA_SOURCE_MODE
            const bool row_scales = args[DO_MESH] != 0;
#else
            constexpr bool row_scales = false;
#endif
            load_activation_split_5120<QKV_X_BASE, QKV_SX_BASE, true>(
                x, sx, data<F8>(args, X), data<E8>(args, SX), (worker & 1) != 0, row_scales);
#ifdef MLA_SOURCE_MODE
            // Both panels fit above the Q-A activation. H0 NormDone
            // publishes the same BF16 row read by the compressor.
            if (worker < 8) prime_part(data<BF>(args, INDEX_W), data<BF>(args, X_NORM_WS), worker);
#endif
            Acc<64> acc;
            project_wqa_split<QKV_SX_BASE>(x, w, sw, acc);
            ND<BF, 16, 64, 1280> dst(data<BF>(args, Q_PROJ) + worker * 64);
            TSTORE(dst, acc);
            mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        } else {
            mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
            project_direct_bf16<5120, 640, 64, 512, QKV_X_BASE, true>(
                args, worker, X, SX, data<BF>(args, KV_PROJ) + (worker - 20) * 64);
            mega_sync::aic_signal<PROLOG_AIC_KV_DONE>();
        }
        if (worker < 4)
            mega_sync::aic_forward_to_aiv<ATTN_AIC_QB_DONE, ATTN_LOCAL_QKV_L1_FREE>();
        else
            mega_sync::aic_wait<ATTN_AIC_QB_DONE, PIPE_FIX>();
        mega_sync::aic_forward_to_aiv<PROLOG_AIC_KV_DONE, PROLOG_LOCAL_KV_READY, true, true>();
        if (worker < 16) {
            preload_panels_split<1280, 128, 4096>(args, worker, WQB, SQB);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        } else if (worker < 20) {
            preload_panels_split<1280, 128, 4096>(args, worker - 16, INDEX_WQB, INDEX_SQB);
#ifndef MLA_SOURCE_MODE
            if (worker == 16 || worker == 17) preload_index_weight(args, worker - 16);
#endif
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        } else {
            preload_panels<1280, 128, 4096>(args, worker - 16, INDEX_WQB, INDEX_SQB);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
#ifdef MLA_SOURCE_MODE
        // The norm input and both Q-B weight transfers are independent
        // of the four local MADs. Keep the projection off the Q-B tail.
        if (worker < 8) project_part(data<float>(args, COLLAPSED), worker);
        if (worker == 4 || worker == 6)
            mega_sync::aic_forward_to_aiv<WeightParts, WEIGHT_FLAG, false, true>();
#endif
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        if (worker < 16)
            project_attn_qb_preloaded<1280, 320, 128, 4096>(args, worker);
        else
            panels_preloaded<1280, 256, 128, 4096>(args, worker);
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, PROLOG_LOCAL_HC_READY, true, true>();
#ifndef MLA_SOURCE_MODE
        if (worker >= 16 && worker < 18) {
            // The second panel has retired both input banks. Only its FIX
            // reader still needs the accumulator before the next multiply.
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            index_weight();
        }
#endif
    } else {
        mega_sync::aic_signal<PROLOG_AIC_KV_DONE>();
        mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        mega_sync::aic_wait<ATTN_AIC_QB_DONE, PIPE_FIX>();
        // Preload panel w1 of INDEX_WQB into WQB_HC_BASE concurrently with mesh + HC weights!
        preload<1280, 128, 4096, WQB_HC_BASE>(args, INDEX_WQB, INDEX_SQB, (worker - 16) * 2 + 1);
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
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        preload<1280, 128, 4096, 0>(args, INDEX_WQB, INDEX_SQB, (worker - 16) * 2);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (active > 0) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        panels_preloaded_split_bases<1280, 256, 128, 0, WQB_HC_BASE, HC_QB_X_BASE>(args, worker);
    }
#ifdef MLA_SOURCE_MODE
    if (worker != 4 && worker != 6) mega_sync::aic_wait<WeightParts, PIPE_FIX>();
#endif
    if (source_mode != 0)
        source_cmp_cube(args, worker, active, source_mode == 2);
    set_ctrl(saved);
}
#elif defined(__DAV_VEC__)

__aicore__ inline void reduce_weight(Args args, int tile, int active) {
    constexpr int WEIGHT_ROUNDED = WEIGHT_SUM + 16 * 64 * 4;
    static_assert(WEIGHT_ROUNDED + 8 * 16 * 2 <= 240 * 1024);
    // Two groups of four rows cover MAX_T. The DMA below stores only the live rows.
#ifdef MLA_SOURCE_MODE
    wait_intra_block(PIPE_MTE2, WEIGHT_FLAG);
    Vec<float, PartRows, 64> parts;
    load_vec<float, PartRows, 64>(parts, WEIGHT_SUM, data<float>(args, COLLAPSED) + tile * PartRows * 64);
    loaded();
#else
    wait_intra_block(PIPE_V, WEIGHT_FLAG);
#endif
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

__aicore__ inline void store_attention_query(Args args, int worker, Vec<BF, 16, 128>& rounded) {
    static_assert(24576 + 16 * 64 * 2 <= QB_ACC);
    if (worker % 4 == 3) {
        Vec<float, 16, 32> cos, sin;
        Vec<BF, 16, 64> tail;
        auto cos_gm = data<float>(args, ROPE_CS);
        auto sin_gm = cos_gm + static_cast<int64_t>(args[ROPE_SIN_ROW]) * 32;
        load_vec<float, 16, 32>(cos, 20480, cos_gm);
        load_vec<float, 16, 32>(sin, 22528, sin_gm);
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
                if (half)
                    rotatePair64(z, c, s, t * 32, lo);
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
    auto cos_gm = data<float>(args, ROPE_CS);
    auto sin_gm = cos_gm + static_cast<int64_t>(args[ROPE_SIN_ROW]) * 32;
    load_vec<float, 16, 32>(cos, Cos, cos_gm);
    load_vec<float, 16, 32>(sin, Sin, sin_gm);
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

__aicore__ inline void prolog_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    auto mix = data<float>(args, MOE_MIX);
#if defined(MLA_SOURCE_MODE) && MLA_SOURCE_MODE == 2
    if (!args[DO_MESH])
        mix = data<float>(args, static_cast<Arg>(source_task::FreshMix));
#endif
    if (args[DO_MESH]) {
#ifdef MLA_SOURCE_MODE
        // Every incoming W2 except L14 owns a direct slot. Keep the
        // 512/768-column collapse for Q-A/KV and compressor normalization.
        direct_norm<28, 32, 28, ATTN_LOCAL_RESIDUAL_READY, ATTN_LOCAL_NORM_READY,
                    mega_sync::AIV_MESH_DONE, mega_sync::AIV_NORM_DONE>(
            args, v, mix, data<BF>(args, X_NORM_WS), 1);
#else
        mesh_normalize_tickets<28, 32, 0, 28, ATTN_LOCAL_RESIDUAL_READY, ATTN_LOCAL_NORM_READY>(
            args, v, active, mix, mix + 64, mix + 128, data<BF>(args, X_NORM_WS));
#endif
    } else
        fresh_hc_normalize<16, true, ATTN_LOCAL_RESIDUAL_READY, ATTN_LOCAL_NORM_READY, true>(
            args, v, active, data<float>(args, RESIDUAL), mix, X_NORM_WS);

    // The first eight lanes consume QA after all direct FIX stores. KV
    // publication has its own ticket and can progress independently.
    if (v < 8)
        query_norm_quant_row<ATTN_LOCAL_QKV_L1_FREE>(data<BF>(args, Q_NORM), data<BF>(args, Q_PROJ),
                                                     data<int8_t>(args, QB_X), data<uint8_t>(args, QB_SX), v, active);
    mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
    if (v >= 20 && v < 20 + active) {
        wait_intra_block(PIPE_MTE2, PROLOG_LOCAL_KV_READY);
        auto cos_gm = data<float>(args, ROPE_CS);
        auto sin_gm = cos_gm + static_cast<int64_t>(args[ROPE_SIN_ROW]) * 32;
        publish_window_row_gm(data<int64_t>(args, WINDOW_SLOTS), data<BF>(args, KV_PROJ),
                              data<BF>(args, KV_NORM), cos_gm, sin_gm, data<uint8_t>(args, WINDOW), v - 20, active);
        mega_sync::drain_mte3<EVENT_ID7>();
    } else {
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
        // Retire prior PIPE_V (compute_inv_rms, normalize, query_norm_quant) before PIPE_S flips CTRL[60]
        // and before index_query's PIPE_MTE2 loads Cos/Sin into UB [8192, 12288).
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        set_ctrl(sbitset1(get_ctrl(), 60));
        index_query(args, v - 32, active);
#ifndef MLA_SOURCE_MODE
        if (worker >= 16 && worker < 18 && lane == 1)
            reduce_weight(args, worker - 16, active);
#endif
    }
#ifdef MLA_SOURCE_MODE
    // Neither V1 owns Q normalization, a rotary tail nor a window row.
    if (v == 9 || v == 13) reduce_weight(args, (v - 9) / 4, active);
#endif
    if (v < 60)
        wait_intra_block(PIPE_MTE3, PROLOG_LOCAL_HC_READY);
}
#endif
} // namespace

#ifndef MLA_SOURCE_MODE
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int tokens = static_cast<int>(args[TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > MAX_T ? MAX_T : tokens);
#if defined(__DAV_CUBE__)
    const int source_mode = static_cast<int>(args[SOURCE_MODE]);
    prolog_cube(args, worker, active, source_mode);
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
#endif
