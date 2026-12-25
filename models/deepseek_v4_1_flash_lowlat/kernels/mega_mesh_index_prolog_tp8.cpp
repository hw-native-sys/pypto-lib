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
#include "mega_attn_impl.hpp"
#include "mega_hc_mesh.hpp"
#include "mega_reuse_qkv_vf.hpp"

namespace {
// Place WEIGHT_SUM above QB_ACC (32768..40960) so reduce_weight on workers 20..21 lane 1
// never aliases Q-B's UB destination across decoupled FFTS tickets.
constexpr int WEIGHT_SUM = 65536;
constexpr int WEIGHT_FLAG = 7;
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
using IndexWeight = Tile<TileType::Mat, BF, 5120, 16, BLayout::ColMajor, 5120, 16, SLayout::RowMajor>;

__aicore__ inline void preload_index_weight(Args args, int tile) {
    IndexWeight w;
    TASSIGN(w, INDEX_WEIGHT_BASE);
    GlobalTensor<BF, Shape<1, 1, 320, 16, 16>,
                 pto::Stride<5120 * 32, 5120 * 16, 256, 16, 1>, Layout::NZ> weight(
        data<BF>(args, INDEX_W) + tile * 5120 * 16);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w, weight);
}

constexpr int HC_QB_X_BASE = 172032;
static_assert(PanelBytes<1280, 128> <= HC_QB_X_BASE && HC_QB_X_BASE + 16 * (1280 + 40) <= WQB_HC_BASE);

template <int Bytes>
__aicore__ inline void raw_panel(__gm__ F8* src, int base) {
    Tile<TileType::Mat, uint8_t, 1, Bytes, BLayout::RowMajor, 1, Bytes, SLayout::NoneBox> tile;
    TASSIGN(tile, base);
    ND<uint8_t, 1, Bytes> input(reinterpret_cast<__gm__ uint8_t*>(src));
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(tile, input);
}

template <int FullK, int K, int N, int WeightBase, int ScaleBase>
__aicore__ inline void stage_rhs_nz() {
    static_assert(2 * K * N <= 65536 && 2 * (K * N / 16) <= 4096);
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, ScaleBase);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(b, i * K * N);
        TASSIGN(sb, i * (K * N / 16));
        TExtractToB<decltype(b), Mat<FullK, N>, true, false>(b.data(), w.data(), i * K, 0);
        TEXTRACT(sb, sw, i * (K / 32), 0);
    }
}

template <int FullK, int K, int Offset = 0, class ScaleSrc>
__tf__ PTO_INTERNAL void stage_left_scales(ScaleSrc& src) {
    static_assert(FullK <= 4096 && FullK % K == 0 && K % 64 == 0);
    auto* base = (__cbuf__ void*)__cce_get_tile_ptr(src.data());
    load_cbuf_to_ca_mx(Offset, base, 0, 0, FullK / K, K / 64, K / 64, K / 32);
}

template <int Start, int Width, int Base, int ScaleBase>
__aicore__ inline void qa_left(Mat<16, 5120>& x) {
    static_assert(16 * Width + Base <= 65536 && Start + Width <= 5120);
    Tile<TileType::Left, F8, 16, Width, BLayout::ColMajor, 16, Width, SLayout::RowMajor, 512> a;
    ScaleA<Width> scales;
    TASSIGN(a, Base);
    TASSIGN(scales, ScaleBase + Start / 2);
    TEXTRACT(a, x, 0, Start);
    stage_left_scales<Width, 512, Base / 16>(scales);
}

__aicore__ inline void load_activation_split_5120(Mat<16, 5120>& a, ScaleA<5120>& sa, __gm__ F8* x,
                                                  __gm__ E8* scales, bool scales_first) {
    TASSIGN(a, QKV_X_BASE);
    TASSIGN(sa, QKV_SX_BASE);
    Tile<TileType::Mat, F8, 16, 1024, BLayout::ColMajor, 8, 1024, SLayout::RowMajor, 512> lead;
    Tile<TileType::Mat, F8, 16, 4096, BLayout::ColMajor, 8, 4096, SLayout::RowMajor, 512> rest;
    TASSIGN(lead, QKV_X_BASE);
    TASSIGN(rest, QKV_X_BASE + 16 * 1024);
    ND<F8, 8, 1024, 5120> x0(x);
    ND<F8, 8, 4096, 5120> x1(x + 1024);
    Scale<16, 160, Layout::MX_A_ZZ> gs(scales);
    if (!scales_first)
        TLOAD(lead, x0);
    TLOAD(sa, gs);
    if (scales_first)
        TLOAD(lead, x0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TLOAD(rest, x1);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
}

__aicore__ inline void project_wqa_split(Mat<16, 5120>& x, Mat<5120, 64>& w, ScaleB<5120, 64>& sw, Acc<64>& acc) {
    constexpr int K = 512;
    constexpr int N = 64;
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    TASSIGN(acc, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int step = 0; step < 10; ++step) {
        const int bank = step & 1;
        const auto flag = static_cast<event_t>(bank);
        const int left_slot = (step < 2 ? step : step < 6 ? step + 2 : step - 6) * A_BYTES;
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(a, left_slot);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, left_slot / 16);
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, flag);
        if (step == 0) {
            qa_left<0, 1024, 0, QKV_SX_BASE>(x);
        } else if (step == 2) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            qa_left<1024, 2048, 32768, QKV_SX_BASE>(x);
        } else if (step == 6) {
            qa_left<3072, 2048, 0, QKV_SX_BASE>(x);
        }
        if (step >= 2) {
            TExtractToB<decltype(b), Mat<5120, N>, true, false>(b.data(), w.data(), step * K, 0);
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        if (step == 4)
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        if (step == 9)
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (step == 0)
            TMATMUL_MX(acc, a, sa, b, sb);
        else
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        if (step + 2 < 10)
            set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
}

template <int K, int N, int Width, int Base = 0>
__aicore__ inline void preload(Args args, Arg weight, Arg scale, int panel) {
    Mat<K, N> w;
    ScaleB<K, N> sw;
    static_assert(Base + PanelBytes<K, N> <= 512 * 1024);
    TASSIGN(w, Base);
    TASSIGN(sw, Base + K * N);
    load_panel<K, N, Width>(w, sw, data<F8>(args, weight), data<E8>(args, scale), panel);
}

template <int FullK, int N, int Width>
__aicore__ inline void preload_panels_split(Args args, int block, Arg weight, Arg scale) {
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

template <int Base>
__aicore__ inline void load_qb_activation(Args args, int block, Mat<16, 1280>& x, ScaleA<1280>& sx) {
    TASSIGN(x, Base);
    TASSIGN(sx, Base + 16 * 1280);
    Tile<TileType::Mat, F8, 16, 1280, BLayout::ColMajor, 8, 1280, SLayout::RowMajor, 512> live;
    TASSIGN(live, Base);
    ND<F8, 8, 1280> gx(data<F8>(args, QB_X));
    const bool scales_first = (block & 1) != 0;
    if (!scales_first)
        TLOAD(live, gx);
    // 8 rows x 64 B GM row stride, 20 uint16_t scale pairs per row -> MX_A_ZZ directly in L1.
    constexpr uint64_t pairs = 1280 / 64;
    set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
    pto::A5LoadOp<>::template TLoadCubeInstr<pto::Layout::DN>(
        reinterpret_cast<__cbuf__ uint16_t*>(Base + 16 * 1280),
        reinterpret_cast<__gm__ uint16_t*>(data<E8>(args, QB_SX)), 64, pairs, 8, 512);
    if (scales_first)
        TLOAD(live, gx);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
}

template <int FullK, int K, int N, int W0Base, int W1Base, int ActBase>
__aicore__ inline void panels_preloaded_split_bases(Args args, int worker) {
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_qb_activation<ActBase>(args, worker, x, sx);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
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
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    project<FullK, K, N>(x, sx, w1, sw1, acc, false);
    TMOV<decltype(dst), Acc<N>, AccToVecMode::SingleModeVec1>(dst, acc);
    set_intra_block(PIPE_FIX, 16 + QB_FLAG);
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
__aicore__ inline void project_panels(Args args, int worker, Mat<16, FullK>& x, ScaleA<FullK>& sx) {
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
    // The first QB panel has retired. Load X into its slot while the second
    // panel uses the upper weight bank and the resident QB activation.
    if (worker == 20 || worker == 21) {
        NZMat<BF, 16, 5120> index_input(16);
        TASSIGN(index_input, 0);
        ND<BF, 16, 5120> source(data<BF>(args, X_NORM_WS));
        TLOAD(index_input, source);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    project<FullK, K, N>(x, sx, w1, sw1, acc, false);
    TMOV<decltype(dst), Acc<N>, AccToVecMode::SingleModeVec1>(dst, acc);
    set_intra_block(PIPE_FIX, 16 + QB_FLAG);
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
    load_qb_activation<Base>(args, worker, x, sx);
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
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    // Wait EVENT_ID2 after queuing activation MTE2 so preload_panels completes before L0B staging.
    load_qb_activation<Base>(args, worker, x, sx);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    project_panels<FullK, K, N, true>(args, worker, x, sx);
}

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
            load_activation_split_5120(x, sx, data<F8>(args, X), data<E8>(args, SX), (worker & 1) != 0);
            Acc<64> acc;
            project_wqa_split(x, w, sw, acc);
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
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        } else {
            // Preload INDEX_WQB on ALL workers 20..27 (including 20..21) to eliminate the cold-load straggler.
            preload_panels<1280, 128, 4096>(args, worker - 16, INDEX_WQB, INDEX_SQB);
            if (worker == 20 || worker == 21)
                preload_index_weight(args, worker - 20);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        if (worker < 16)
            project_attn_qb_preloaded<1280, 320, 128, 4096>(args, worker);
        else
            panels_preloaded<1280, 256, 128, 4096>(args, worker);
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, PROLOG_LOCAL_HC_READY, true, true>();
        if (worker >= 20 && worker < 22) {
            // The second panel has retired both input banks. Only its FIX
            // reader still needs the accumulator before the next multiply.
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            index_weight();
        }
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
    if (source_mode != 0)
        source_cmp_cube(args, worker, active, source_mode == 2);
    set_ctrl(saved);
}
#elif defined(__DAV_VEC__)

__simd_callee__ inline void qnorm_pair_max(vector_f32& value, vector_f32& mx, __ubuf__ BF* src, __ubuf__ BF* gain,
                                           vector_f32 inverse, uint16_t i, MaskReg all, MaskReg low, MaskReg high) {
    vector_bf16 bf, g;
    vector_f32 weight, mag, lo, hi;
    vlds(bf, src, i * 64, UNPK_B16);
    vlds(g, gain, i * 64, UNPK_B16);
    vcvt(value, bf, all, PART_EVEN);
    vcvt(weight, g, all, PART_EVEN);
    vmul(value, value, inverse, all, MODE_ZEROING);
    vmul(value, value, weight, all, MODE_ZEROING);
    vcvt(bf, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
    vcvt(value, bf, all, PART_EVEN);
    vabs(mag, value, all);
    vcmax(lo, mag, low);
    vcmax(hi, mag, high);
    vdup(lo, lo, all, POS_LOWEST, MODE_ZEROING);
    vdup(hi, hi, all, POS_LOWEST, MODE_ZEROING);
    vsel(mx, lo, hi, low);
}

__simd_callee__ inline void qnorm_pair_pack_ocp(__ubuf__ uint8_t* dst, __ubuf__ uint16_t* scale, vector_f32 value,
                                                vector_f32 mx, vector_s32 exp_mask, vector_s32 emax8,
                                                vector_s32 exp_max254, vector_s32 zero_i32, vector_s32 min_recip,
                                                uint16_t i, MaskReg all, MaskReg one16) {
    vector_s32 exp_raw, sh_exp, recip;
    MaskReg is_zero;
    vand(exp_raw, (vector_s32&)mx, exp_mask, all, MODE_ZEROING);
    vshrs(exp_raw, exp_raw, 23, all, MODE_ZEROING);
    vsub(sh_exp, exp_raw, emax8, all);
    vsub(recip, exp_max254, sh_exp, all);
    vshls(recip, recip, 23, all);
    vcmps_le(is_zero, exp_raw, 8, all);
    vsel(sh_exp, zero_i32, sh_exp, is_zero);
    vsel(recip, min_recip, recip, is_zero);
    vmul(value, value, (vector_f32&)recip, all, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, value, all, ROUND_R, RS_ENABLE, PART_P0);
    vsts((vector_u8&)fp8, dst, i * 64, PK4_B32, all);
    vector_u32 e0, e1;
    vdup(e0, (vector_u32&)sh_exp, all, POS_LOWEST, MODE_ZEROING);
    vdup(e1, (vector_u32&)sh_exp, all, POS_HIGHEST, MODE_ZEROING);
    vshls(e1, e1, 8u, all, MODE_ZEROING);
    vor(e0, e0, e1, all);
    vsts((RegTensor<uint16_t>&)e0, scale, i, ONEPT_B16, one16);
}

template <class Input, class Payload, class Codes>
__tf__ __aicore__ inline void queryRowOcpVF(typename Input::TileDType __in__ projection,
                                            typename Input::TileDType __in__ gamma,
                                            typename Payload::TileDType __out__ payload,
                                            typename Codes::TileDType __out__ codes) {
    auto* src = (__ubuf__ BF*)__cce_get_tile_ptr(projection);
    auto* gain = (__ubuf__ BF*)__cce_get_tile_ptr(gamma);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload);
    auto* scale = (__ubuf__ uint16_t*)__cce_get_tile_ptr(codes);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg low = pset_b32(PAT_VL32);
        const MaskReg one16 = pset_b16(PAT_VL1);
        MaskReg high;
        pnot(high, low, all);
        vector_f32 partials, total, one, inverse;
        vbr(partials, 0.0f);
        vector_u32 lane;
        vci((vector_s32&)lane, 0, INC_ORDER);
        // Preserve the 20-strip square-sum order.
        for (uint16_t s = 0; s < 20; s += 4) {
            vector_bf16 b0, b1, b2, b3;
            vector_f32 x0, x1, x2, x3, s0, s1, s2, s3;
            vlds(b0, src + s * 64, 0, UNPK_B16);
            vlds(b1, src + s * 64, 64, UNPK_B16);
            vlds(b2, src + s * 64, 128, UNPK_B16);
            vlds(b3, src + s * 64, 192, UNPK_B16);
            vcvt(x0, b0, all, PART_EVEN);
            vcvt(x1, b1, all, PART_EVEN);
            vcvt(x2, b2, all, PART_EVEN);
            vcvt(x3, b3, all, PART_EVEN);
            vmul(x0, x0, x0, all, MODE_ZEROING);
            vmul(x1, x1, x1, all, MODE_ZEROING);
            vmul(x2, x2, x2, all, MODE_ZEROING);
            vmul(x3, x3, x3, all, MODE_ZEROING);
            vcadd(s0, x0, all, MODE_ZEROING);
            vcadd(s1, x1, all, MODE_ZEROING);
            vcadd(s2, x2, all, MODE_ZEROING);
            vcadd(s3, x3, all, MODE_ZEROING);
            vdup(s0, s0, all, POS_LOWEST, MODE_ZEROING);
            vdup(s1, s1, all, POS_LOWEST, MODE_ZEROING);
            vdup(s2, s2, all, POS_LOWEST, MODE_ZEROING);
            vdup(s3, s3, all, POS_LOWEST, MODE_ZEROING);
            MaskReg m0, m1, m2, m3;
            vcmps_eq(m0, lane, uint32_t(s + 0), all);
            vcmps_eq(m1, lane, uint32_t(s + 1), all);
            vcmps_eq(m2, lane, uint32_t(s + 2), all);
            vcmps_eq(m3, lane, uint32_t(s + 3), all);
            vsel(partials, s0, partials, m0);
            vsel(partials, s1, partials, m1);
            vsel(partials, s2, partials, m2);
            vsel(partials, s3, partials, m3);
        }
        uint32_t strips = 20;
        MaskReg used = CreatePredicate<float>(strips);
        vcadd(total, partials, used, MODE_ZEROING);
        vdup(total, total, all, POS_LOWEST, MODE_ZEROING);
        vmuls(total, total, 1.0f / 1280.0f, all, MODE_ZEROING);
        vadds(total, total, 1.e-6f, all, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(inverse, one, total, all, MODE_ZEROING);
        vsqrt(inverse, inverse, all, MODE_ZEROING);

        vector_s32 exp_mask, emax8, exp_max254, zero_i32, min_recip;
        vbr(exp_mask, 0x7F800000);
        vbr(emax8, 8);
        vbr(exp_max254, 254);
        vbr(zero_i32, 0);
        vbr(min_recip, 0x7F000000);
        for (uint16_t i = 0; i < 20; i += 4) {
            vector_f32 x0, x1, x2, x3, m0, m1, m2, m3;
            qnorm_pair_max(x0, m0, src, gain, inverse, i + 0, all, low, high);
            qnorm_pair_max(x1, m1, src, gain, inverse, i + 1, all, low, high);
            qnorm_pair_max(x2, m2, src, gain, inverse, i + 2, all, low, high);
            qnorm_pair_max(x3, m3, src, gain, inverse, i + 3, all, low, high);
            qnorm_pair_pack_ocp(dst, scale, x0, m0, exp_mask, emax8, exp_max254, zero_i32, min_recip, i + 0, all, one16);
            qnorm_pair_pack_ocp(dst, scale, x1, m1, exp_mask, emax8, exp_max254, zero_i32, min_recip, i + 1, all, one16);
            qnorm_pair_pack_ocp(dst, scale, x2, m2, exp_mask, emax8, exp_max254, zero_i32, min_recip, i + 2, all, one16);
            qnorm_pair_pack_ocp(dst, scale, x3, m3, exp_mask, emax8, exp_max254, zero_i32, min_recip, i + 3, all, one16);
        }
    }
}

__aicore__ inline void query_norm_quant(Args args, int row, int active) {
    Vec<BF, 1, 1280> x, gain;
    Vec<int8_t, 1, 1280> packed;
    Vec<uint8_t, 1, 64> codes;
    TASSIGN(packed, 13312);
    TASSIGN(codes, 14592);
    TEXPANDS(codes, uint8_t{0});
    if (row < active) {
        load_vec<BF, 1, 1280>(gain, 10752, data<BF>(args, Q_NORM));
        wait_intra_block(PIPE_MTE2, ATTN_LOCAL_QKV_L1_FREE);
        load_vec<BF, 1, 1280>(x, 8192, data<BF>(args, Q_PROJ) + row * 1280);
        loaded();
        const auto saved = get_ctrl();
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(static_cast<uint64_t>(1) << 50);
        queryRowOcpVF<decltype(x), decltype(packed), decltype(codes)>(x.data(), gain.data(), packed.data(), codes.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(saved);
    } else {
        wait_intra_block(PIPE_MTE3, ATTN_LOCAL_QKV_L1_FREE);
        TEXPANDS(packed, int8_t{0});
    }
    computed();
    store_vec<int8_t, 1, 1280>(data<int8_t>(args, QB_X) + row * 1280, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, QB_SX) + row * 64, codes);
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
    auto cos_gm = data<float>(args, ROPE_CS);
    auto sin_gm = cos_gm + static_cast<int64_t>(args[ROPE_SIN_ROW]) * 32;
    load_vec<float, 1, 32>(cos, 2048, cos_gm + row * 32);
    load_vec<float, 1, 32>(sin, 2304, sin_gm + row * 32);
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
    store_vec<BF, 1, 5120>(data<BF>(args, X_NORM_WS) + row * 5120, normalized);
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
        store_vec<BF, 1, 5120>(data<BF>(args, X_NORM_WS) + v * 5120, zero);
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
            load_rows<BF, 128, 5120>(source, data<BF>(args, X_NORM_WS) + col, active);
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
            args, v, active, mix, mix + 64, mix + 128, data<BF>(args, X_NORM_WS));
    else
        fresh_normalize_tickets(args, v, active, mix);

    // The first eight lanes consume QA after all direct FIX stores. KV
    // publication has its own ticket and can progress independently.
    if (v < 8)
        query_norm_quant(args, v, active);
    mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
    if (v >= 20 && v < 20 + active) {
        wait_intra_block(PIPE_MTE2, PROLOG_LOCAL_KV_READY);
        publish_window_row(args, v - 20, active);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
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
        if (worker >= 20 && worker < 22 && lane == 1)
            reduce_weight(args, worker - 20, active);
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
