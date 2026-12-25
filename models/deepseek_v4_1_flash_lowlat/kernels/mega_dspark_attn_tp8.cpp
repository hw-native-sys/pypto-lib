// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// DSpark TP8 draft attention through the O-B partial. Launch 32 mixed clusters with sync_start=True.
// OUT carries the previous MoE partial on layers 1 and 2. Layer 0 only reads the embedding and pre-mix.
#include "dspark_width.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace {
enum Arg {
    X_HC_IN, MOE_MIX, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE,
    WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM, SINK,
    WOA, SWA, WOB, SWB, COSINE, SINE, WINDOW_SLOTS, WINDOW_INDICES,
    WINDOW, MESH_WINDOW, MESH_SIGNAL, OUT,
    RESIDUAL, HC_MIX, WORKSPACE,
    WIN_CTX, SIG_CTX, RANK, EPOCH, TOKENS, DO_MESH
};
static_assert(WINDOW == 23 && OUT == 26 && RESIDUAL == 27 && WORKSPACE == 29);
static_assert(WIN_CTX == 30 && SIG_CTX == 31 && RANK == 32 && EPOCH == 33 && TOKENS == 34 && DO_MESH == 35);
constexpr int DRAFT_T = dspark::WIDTH;

constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
enum Field {
    COLLAPSED = 0,
    SQ = COLLAPSED + 16 * 5120 * 2,
    X = SQ + 16 * 20 * 16 * 4,
    SX = X + 16 * 5120,
    INV_RMS = SX + 16 * 160,
    Q_PROJ = INV_RMS + aligned(16 * 4),
    QB_X = Q_PROJ + 16 * 1280 * 2 + aligned(20 * 16 * 4),
    QB_SX = QB_X + 16 * 1280,
    KV_PROJ = QB_SX + aligned(16 * 40),
    QUERY = KV_PROJ + 16 * 512 * 2,
    KV_STAGE = QUERY + 16 * 4096 * 2,
    ATTN_OUT = KV_STAGE + 192 * 512 * 2,
    PAYLOAD = ATTN_OUT + 16 * 4096 * 2,
    SCALES = PAYLOAD + 16 * 4096,
    QUANT = SCALES + 16 * 128,
    SCALES_B = QUANT + 16 * 1024,
    MIXES = SCALES_B + 16 * 32
};
constexpr int WORKSPACE_BYTES = MIXES + 64 * 32 * 4 + 512;
static_assert(QUERY == 349696 && KV_STAGE == 480768 && ATTN_OUT == 677376);
static_assert(ATTN_OUT - KV_STAGE == 196608 && PAYLOAD == 808448 && MIXES == 892928);
static_assert(WORKSPACE_BYTES == 901632 && WORKSPACE_BYTES <= 1080832);
#ifdef GROUP_DRAFT_ATTN
template <class T> __aicore__ inline __gm__ T* data(draft_group::Layer<false> args, Field field);
#else
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);
#endif

#if defined(__DAV_CUBE__)
constexpr Arg PARTIAL = OUT;
namespace gather {
// QUERY is a contiguous workspace field. The index tensors retain their descriptor strides.
__aicore__ inline int64_t row_stride(__gm__ int64_t*, Field) { return 4096; }
} // namespace gather
#else
// Names required by the unused sparse gather/merge definitions in mega_attn_impl.hpp.
// DSpark has no compressed-cache arguments or five-way partials.
namespace gather {
constexpr Arg COMPRESSED = WINDOW;
constexpr Arg COMPRESSED_INDICES = WINDOW_INDICES;
} // namespace gather
constexpr Field PARTS = ATTN_OUT;
#endif
} // namespace
#include "mega_attn_impl.hpp"
#define DSPARK_HC_PRODUCER
#include "mega_hc_mesh.hpp"
#undef DSPARK_HC_PRODUCER
#include "mega_reuse_qkv_vf.hpp"

namespace {
// Keep intra-cluster transfers clear of the QKV/O pipes (0,1) and attention flags (4..6).
constexpr int LOCAL_QA_READY = 1; // C -> V0, clusters 0..7 before any Q-B pipe use.
constexpr uint16_t DSPARK_AIC_KV_DONE = 1;
constexpr uint16_t DSPARK_AIC_QUERY_DONE = 2;
constexpr int DSPARK_LOCAL_KV_READY = 2;    // C -> V1 (all 32, flag 18 on C)
constexpr int DSPARK_LOCAL_ROPE_DONE = 3;   // V0 -> C (8 RoPE workers (worker & 3) == 3 only)
constexpr int SCORE_READY = 4;
constexpr int PROB_READY = 5;
constexpr int VALUE_READY = 6;
constexpr uint16_t DSPARK_AIV_KV_STAGE_DONE = 8;
constexpr uint16_t DSPARK_AIV_ATTN_OUT_DONE = 9;
constexpr uint16_t DSPARK_AIV_PAYLOAD_DONE = 10;
constexpr uint16_t DSPARK_AIV_OA_DONE = 11;
constexpr int DSPARK_LOCAL_RESIDUAL_READY = 7;  // V0 -> C (HC clusters 28..31 only)
constexpr int DSPARK_LOCAL_NORM_READY = 8;      // V0 -> C (Q-A/KV clusters 0..27 only)
constexpr int DSPARK_LOCAL_QBNORM_READY = 9;    // V0 -> C (all 32)
constexpr int DSPARK_LOCAL_KV_STAGE_READY = 11; // V0 -> C (all 32)
constexpr int DSPARK_LOCAL_PAYLOAD_READY = 12;  // V0 -> C (all 32)
constexpr int DSPARK_LOCAL_OA_READY = 13;       // V0 -> C (all 32)
constexpr int DSPARK_LOCAL_HC_READY = 15;       // C -> V0 & V1 (all 32, 15 & 31)
constexpr int KEY_L1 = 0;
constexpr int QUERY_L1 = KEY_L1 + 3 * 64 * 512 * 2;
constexpr int PROB_L1 = QUERY_L1 + 16 * 512 * 2;
constexpr int SCORE_UB = 0;
constexpr int PROB_UB = 4096;
constexpr int STATE_UB = 8192;
constexpr int SLOTS_UB = 9216;
constexpr int SINK_UB = 10240;
constexpr int VALUE_UB = 12288;
constexpr int RESULT_UB = VALUE_UB + 3 * 4 * 512 * 4;
static_assert(64 * 3 == 192 && DRAFT_T <= 8 && QUERY_L1 == 196608 && PROB_L1 == 212992);
static_assert(PROB_L1 + 3 * 16 * 64 * 2 <= 512 * 1024);
static_assert(SCORE_UB + 3 * 4 * 64 * 4 <= PROB_UB && PROB_UB + 3 * 5 * 64 * 2 <= STATE_UB);
static_assert(STATE_UB + 3 * 64 * 4 <= SLOTS_UB && SLOTS_UB + 192 * 4 <= SINK_UB);
static_assert(SINK_UB + 8 * 4 <= VALUE_UB && RESULT_UB + 4 * 512 * 2 <= 240 * 1024);
static_assert(PROB_L1 + 3 * 16 * 64 * 2 <= WOB_BASE_LO);
using QBPipe = TPipe<0, Direction::DIR_C2V, 4096, 2, 2, true>;

#if defined(__DAV_CUBE__)
constexpr int QKV_X_BASE = 337920;
constexpr int QKV_SX_BASE = QKV_X_BASE + 16 * 5120;
constexpr int QB_X_BASE = 172032;
constexpr int SQB_HI_BASE = 513024;
constexpr int WQB_HC_BASE = HC_WEIGHT_BASE + 4 * HC_WEIGHT_BYTES;
constexpr int QB_X_HC_BASE = WQB_HC_BASE + 172032;
static_assert(5120 * 64 + 160 * 64 == QKV_X_BASE && QKV_SX_BASE + 16 * 160 <= SQB_HI_BASE);
static_assert(SQB_HI_BASE + 40 * 128 <= 512 * 1024);
static_assert(1280 * 128 + 40 * 128 <= QB_X_BASE && QB_X_BASE + 16 * (1280 + 40) <= SQB_HI_BASE);
static_assert(2 * HC_BANK_BYTES <= WQB_HC_BASE);
static_assert(WQB_HC_BASE + (1280 + 40) * 128 <= QB_X_HC_BASE);
static_assert(QB_X_HC_BASE + 16 * (1280 + 40) <= 512 * 1024);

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

template <int FullK, int K, int N>
__aicore__ inline void project_resident(Mat<16, FullK>& x, ScaleA<FullK>& sx, Mat<FullK, N>& w, ScaleB<FullK, N>& sw,
                                        Acc<N>& acc) {
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    static_assert(FullK <= 4096 && FullK % K == 0 && K % 64 == 0);
    static_assert(2 * B_BYTES <= 65536 && 2 * (B_BYTES / 16) <= 4096);
    TASSIGN(acc, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    Tile<TileType::Left, F8, 16, FullK, BLayout::ColMajor, 16, FullK, SLayout::RowMajor, 512> all_a;
    TASSIGN(all_a, 0);
    TEXTRACT(all_a, x, 0, 0);
    stage_left_scales<FullK, K, 0>(sx);
    for (int step = 0; step < FullK / K; ++step) {
        const int bank = step & 1;
        const auto flag = static_cast<event_t>(bank);
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(a, step * A_BYTES);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, step * (A_BYTES / 16));
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= 2) {
            wait_flag(PIPE_M, PIPE_MTE1, flag);
            TExtractToB<decltype(b), Mat<FullK, N>, true, false>(b.data(), w.data(), step * K, 0);
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if (step == 0)
            TMATMUL_MX(acc, a, sa, b, sb);
        else
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        if (step + 2 < FullK / K)
            set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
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

template <int K, int N, int Width, int WeightBase = 0>
__aicore__ inline void preload(Args args, Arg weight, Arg scale, int panel) {
    Mat<K, N> w;
    ScaleB<K, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + K * N);
    load_panel<K, N, Width>(w, sw, data<F8>(args, weight), data<E8>(args, scale), panel);
}

template <int FullK, int K, int N, int Base, int WeightBase = 0, bool WaitPreloadEv2 = false>
__aicore__ inline void project_acc(Args args, int worker, Field input, Field scales, Acc<N>& acc) {
    Mat<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_activation<FullK, Base, Base + 16 * FullK, 8>(
        x, sx, data<F8>(args, input), data<E8>(args, scales), (worker & 1) != 0);
    if constexpr (WaitPreloadEv2)
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    project<FullK, K, N>(x, sx, w, sw, acc, true);
}

template <int FullK, int K, int N, int Base, class Pipe, int WeightBase = 0, bool WaitPreloadEv2 = false>
__aicore__ inline void project_panel(Args args, int worker, Field input, Field scales) {
    Acc<N> acc;
    project_acc<FullK, K, N, Base, WeightBase, WaitPreloadEv2>(args, worker, input, scales, acc);
    // Each projection drains its local pipe before the next phase reuses its flags.
    Pipe pipe(nullptr, 0, 0);
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    TPUSH<Pipe, LiveAcc, ONE>(pipe, live);
}

template <int FullK, int K, int N, int Pitch, int Base, int WeightBase = 0, bool WaitPreloadEv2 = false>
__aicore__ inline void project_direct_bf16(Args args, int worker, Field input, Field scales, __gm__ BF* dst) {
    Acc<N> acc;
    project_acc<FullK, K, N, Base, WeightBase, WaitPreloadEv2>(args, worker, input, scales, acc);
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    ND<BF, 8, N, Pitch> out(dst);
    TSTORE(out, live);
}

__aicore__ inline void reuse_cube(Args args, int worker, int active) {
    // The four HC accumulators remain in L0C across all 10 continuous HC slices.
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    HcAcc acc(active);
    TASSIGN(acc, 0);
    const bool rope_tail = (worker & 3) == 3;
    if (worker < 28) {
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        {
            ScaleB<1280, 128> sqb;
            TASSIGN(sqb, SQB_HI_BASE);
            Scale<40, 128, Layout::MX_B_NN> gsqb(data<E8>(args, SQB) + worker * 40 * 128);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sqb, gsqb);
        }
        if (worker < 20) {
            mega_sync::aic_signal<DSPARK_AIC_KV_DONE>();
            preload<5120, 64, 1280>(args, WQA, SQA, worker);
        } else {
            preload<5120, 64, 512>(args, WKV, SKV, worker - 20);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        stage_rhs_nz<5120, 512, 64, 0, 5120 * 64>();
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_NORM_READY, PIPE_MTE2>();
        Mat<5120, 64> w;
        ScaleB<5120, 64> sw;
        TASSIGN(w, 0);
        TASSIGN(sw, 5120 * 64);
        Mat<16, 5120> x;
        ScaleA<5120> sx;
        load_activation_split_5120(x, sx, data<F8>(args, X), data<E8>(args, SX), (worker & 1) != 0);
        Acc<64> qkv_acc;
        project_wqa_split(x, w, sw, qkv_acc);
        using LiveAcc64 = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 1024>;
        LiveAcc64 live64;
        TASSIGN(live64, 0);
        if (worker < 20) {
            ND<BF, 8, 64, 1280> out(data<BF>(args, Q_PROJ) + worker * 64);
            TSTORE(out, live64);
            mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        } else {
            mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
            ND<BF, 8, 64, 512> out(data<BF>(args, KV_PROJ) + (worker - 20) * 64);
            TSTORE(out, live64);
            mega_sync::aic_signal<DSPARK_AIC_KV_DONE>();
        }
        if (worker < 8)
            mega_sync::aic_forward_to_aiv<ATTN_AIC_QB_DONE, LOCAL_QA_READY, true, false>();
        else
            mega_sync::aic_wait<ATTN_AIC_QB_DONE, PIPE_FIX>();
        mega_sync::aic_forward_to_aiv<DSPARK_AIC_KV_DONE, DSPARK_LOCAL_KV_READY, false, true>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        // Overlap WQB half 0 [0..81,920) with WQA/WKV steps 5..9 and half 1 [81,920..163,840) with
        // step-9 MMAD, TSTORE, and AIV QNorm (strictly zero L1 aliasing).
        auto* wqb_panel = data<F8>(args, WQB) + worker * 1280 * 128;
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        raw_panel<81920>(wqb_panel, 0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        raw_panel<81920>(wqb_panel + 81920, 81920);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        stage_rhs_nz<1280, 256, 128, 0, SQB_HI_BASE>();
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_QBNORM_READY, PIPE_MTE2>();
        Mat<1280, 128> wqb;
        ScaleB<1280, 128> sqb;
        TASSIGN(wqb, 0);
        TASSIGN(sqb, SQB_HI_BASE);
        Mat<16, 1280> qbx;
        ScaleA<1280> qbsx;
        load_qb_activation<QB_X_BASE>(args, worker, qbx, qbsx);
        Acc<128> qb_acc;
        project_resident<1280, 256, 128>(qbx, qbsx, wqb, sqb, qb_acc);
        using LiveAcc128 = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, 8, 128, SLayout::RowMajor, 1024>;
        LiveAcc128 live128;
        TASSIGN(live128, 0);
        if (rope_tail) {
            QBPipe pipe(nullptr, 0, 0);
            TPUSH<QBPipe, LiveAcc128, ONE>(pipe, live128);
        } else {
            ND<BF, 8, 128, 4096> out(data<BF>(args, QUERY) + worker * 128);
            TSTORE(out, live128);
        }
    } else {
        mega_sync::aic_signal<DSPARK_AIC_KV_DONE>();
        mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        mega_sync::aic_wait<ATTN_AIC_QB_DONE, PIPE_FIX>();
        preload<1280, 128, 4096, WQB_HC_BASE>(args, WQB, SQB, worker);
        if (active > 0)
            preload_hc<0, 4>(args, worker - 28);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (active > 0) {
            auto hc_src = args[DO_MESH] ? data<float>(args, RESIDUAL) : data<float>(args, X_HC_IN);
            hc_slice<HC_WEIGHT_BASE>(args, worker - 28, active, acc, 0, 4, false, hc_src);
            hc_slice(args, worker - 28, active, acc, 4, 10, true, hc_src);
        }
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        // Release Sinkhorn (v = 60..63 on workers 30..31) immediately after HC finishes.
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, DSPARK_LOCAL_HC_READY, true, true>();
        mega_sync::aic_forward_to_aiv<DSPARK_AIC_KV_DONE, DSPARK_LOCAL_KV_READY, false, true>();
        if (active > 0) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
        stage_rhs_nz<1280, 256, 128, WQB_HC_BASE, WQB_HC_BASE + 1280 * 128>();
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_QBNORM_READY, PIPE_MTE2>();
        Mat<1280, 128> wqb;
        ScaleB<1280, 128> sqb;
        TASSIGN(wqb, WQB_HC_BASE);
        TASSIGN(sqb, WQB_HC_BASE + 1280 * 128);
        Mat<16, 1280> qbx;
        ScaleA<1280> qbsx;
        load_qb_activation<QB_X_HC_BASE>(args, worker, qbx, qbsx);
        Acc<128> qb_acc;
        project_resident<1280, 256, 128>(qbx, qbsx, wqb, sqb, qb_acc);
        using LiveAcc128 = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, 8, 128, SLayout::RowMajor, 1024>;
        LiveAcc128 live128;
        TASSIGN(live128, 0);
        if (rope_tail) {
            QBPipe pipe(nullptr, 0, 0);
            TPUSH<QBPipe, LiveAcc128, ONE>(pipe, live128);
        } else {
            ND<BF, 8, 128, 4096> out(data<BF>(args, QUERY) + worker * 128);
            TSTORE(out, live128);
        }
    }
    // 24 non-RoPE Cubes wrote QUERY directly on PIPE_FIX; 8 RoPE Cubes wait for V0 query_rope.
    if (rope_tail)
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_ROPE_DONE, PIPE_FIX>();
    mega_sync::aic_signal<DSPARK_AIC_QUERY_DONE, PIPE_FIX>();
    // Retire Q-B L1 and QBPipe L0C before draft_cube preloads WOA/WOB/QUERY_L1.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    set_ctrl(saved);
}
#endif

#if defined(__DAV_VEC__)
static_assert(2 * 8192 <= 16384 && 16384 + 16 * 128 * 2 <= 20480);
static_assert(24576 + 16 * 64 * 2 <= 240 * 1024 && 33792 + 64 <= 240 * 1024);
static_assert(47104 + 2 * 256 * 2 <= 240 * 1024 && 10240 + 5120 * 4 <= 240 * 1024);
static_assert(NUM_BASE + 16 * 64 * 2 <= COS_BASE && SIN_BASE + 16 * 32 * 4 <= MERGED_BASE);

template <int N, class Pipe>
__aicore__ inline void pop_projection(Vec<BF, 8, N>& rounded) {
    Pipe pipe(nullptr, 0, 0);
    Vec<float, 8, N> acc;
    TPOP<Pipe, decltype(acc), ONE>(pipe, acc);
    TASSIGN(rounded, 16384);
    TCVT(rounded, acc, RoundMode::CAST_RINT, SaturationMode::OFF);
    TFREE<Pipe, ONE>(pipe);
}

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
        wait_intra_block(PIPE_MTE2, LOCAL_QA_READY);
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
        wait_intra_block(PIPE_MTE3, LOCAL_QA_READY);
        TEXPANDS(packed, int8_t{0});
    }
    computed();
    store_vec<int8_t, 1, 1280>(data<int8_t>(args, QB_X) + row * 1280, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, QB_SX) + row * 64, codes);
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

__aicore__ inline void query_rope(Args args, int worker) {
    Vec<BF, 8, 128> rounded;
    pop_projection<128, QBPipe>(rounded);
    if (worker % 4 == 3) {
        Vec<float, 8, 32> cos, sin;
        Vec<BF, 8, 64> tail;
        load_vec<float, 8, 32>(cos, 20480, data<float>(args, COSINE));
        load_vec<float, 8, 32>(sin, 22528, data<float>(args, SINE));
        TASSIGN(tail, 24576);
        loaded();
        queryRopeVF<decltype(rounded), decltype(cos), decltype(tail)>(
            tail.data(), rounded.data(), cos.data(), sin.data());
        TINSERT(rounded, tail, 0, 64);
    }
    computed();
    store_vec<BF, 8, 128, 4096>(data<BF>(args, QUERY) + worker * 128, rounded);
}

template <class Streams, class Mix, class Row>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void collapseDraftVF(typename Row::TileDType __out__ collapsed, typename Streams::TileDType __in__ streams,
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
void draftNormVF(typename Output::TileDType __out__ normalized, typename Row::TileDType __in__ collapsed,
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

__aicore__ inline void embedding_head_norm(Args args, int row, __gm__ float* pre) {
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
    static_assert(mixBase + 8 * 4 <= 240 * 1024);
    load_vec<float, 4, 5120>(streams, 0, data<float>(args, X_HC_IN) + row * 20480);
    load_vec<float, 1, 4>(mix, mixBase, pre + row * 4);
    load_vec<BF, 1, 5120>(gamma, gammaBase, data<BF>(args, NORM_WEIGHT));
    TASSIGN(collapsed, rowBase);
    TASSIGN(squares, squareBase);
    TASSIGN(leading, squareBase);
    TASSIGN(trailing, squareBase + 4096 * 4);
    TASSIGN(normalized, normBase);
    loaded();
    collapseDraftVF<decltype(streams), decltype(mix), decltype(collapsed)>(
        collapsed.data(), streams.data(), mix.data());
    TMUL(squares, collapsed, collapsed);
    // Fold the last 1024 squares into the first 1024 before the two 64-way reductions.
    TADD(leading, leading, trailing);
    draftNormVF<decltype(collapsed), decltype(normalized)>(
        normalized.data(), collapsed.data(), squares.data(), gamma.data());
    computed();
    store_vec<BF, 1, 5120>(data<BF>(args, COLLAPSED) + row * 5120, normalized);
}

__aicore__ inline void embedding_hc_sq(Args args, int tile) {
    // Compute HC sum-of-squares directly from X_HC_IN without copying 1.28 MB to RESIDUAL.
    const int offset = tile * 1024;
    Vec<float, 8, 1024> streams, squares, tmp;
    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor> sums;
    Vec<float, 1, 8> flat;
    constexpr int bytes = 8 * 1024 * 4;
    static_assert(DRAFT_T <= 8 && 3 * bytes + 8 * 4 <= 240 * 1024);
    load_vec<float, 8, 1024, 20480>(streams, 0, data<float>(args, X_HC_IN) + offset);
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
void draftVarianceVF(typename Variance::TileDType __out__ variance, typename Sums::TileDType __in__ sums) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(sums);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(variance);
    __VEC_SCOPE__ {
        MaskReg rows = pset_b32(PAT_VL8);
        vector_f32 total;
        vbr(total, 0.0f);
        // Accumulate the 1024-column row sums in increasing K order.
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

__aicore__ inline void embedding_inv_rms(Args args, int active) {
    Vec<float, 20, 8> sums;
    Vec<float, 1, 8> variance, tmp;
    Vec<float, 1, 16> padded;
    static_assert((19 * 8 + 64) * 4 <= 1024 && 1536 + 16 * 4 <= 240 * 1024);
    TASSIGN(padded, 1536);
    TEXPANDS(padded, 1000.0f);
    if (active > 0) {
        load_vec<float, 20, 8>(sums, 0, data<float>(args, SQ));
        TASSIGN(variance, 1024);
        TASSIGN(tmp, 1280);
        loaded();
        draftVarianceVF<decltype(sums), decltype(variance)>(variance.data(), sums.data());
        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, -1> live(active), inverse(active);
        TASSIGN(live, 1024);
        TASSIGN(inverse, 1536);
        TRSQRT<RsqrtAlgorithm::HIGH_PRECISION>(inverse, live, tmp);
    }
    computed();
    store_vec<float, 1, 16>(data<float>(args, INV_RMS), padded);
}

__aicore__ inline void embedding_normalize(Args args, int v, int active, __gm__ float* pre) {
    if (v < active) {
        embedding_head_norm(args, v, pre);
    } else if (v >= DRAFT_T && v < DRAFT_T + 20) {
        embedding_hc_sq(args, v - DRAFT_T);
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
        set_intra_block(PIPE_MTE3, DSPARK_LOCAL_RESIDUAL_READY);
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
        Vec<BF, 16, 128> normalized;
        static_assert(16 * 128 * 2 <= 29696);
        TASSIGN(source, 0);
        TASSIGN(padded, 0);
        TASSIGN(normalized, 0);
        if (active > 0)
            load_rows<BF, 128, 5120>(source, data<BF>(args, COLLAPSED) + col, active);
        loaded();
        TFILLPAD<TFillPadMode::InPlace>(padded, source);
        quantize_norm<5120, 0>(args, col, X, SX);
    } else if (v == 40) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        embedding_inv_rms(args, active);
    }
    mega_sync::aiv_signal<mega_sync::AIV_NORM_DONE>();
    const bool fwd_norm = lane == 0 && worker < 28;
    if (fwd_norm) {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, DSPARK_LOCAL_NORM_READY);
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE2>();
    }
}

__aicore__ inline void reuse_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    auto mix = data<float>(args, MOE_MIX);
    if (args[DO_MESH])
        mesh_normalize_tickets<28, 32, 0, 28, DSPARK_LOCAL_RESIDUAL_READY, DSPARK_LOCAL_NORM_READY>(
            args, v, active, mix, mix + 64, mix + 128);
    else
        embedding_normalize(args, v, active, mix);

    // Query ownership follows token rows. The other lane publishes KV.
    if (lane == 0 && worker < 8) {
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        query_norm_quant(args, worker, active);
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    } else {
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        if (lane == 1) {
            wait_intra_block(PIPE_MTE2, DSPARK_LOCAL_KV_READY);
            if (worker < active) {
                publish_window_row(args, worker, active);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            }
        }
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
    }
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QBNORM_DONE, DSPARK_LOCAL_QBNORM_READY>(lane == 0);

    // Only the 8 RoPE AIV0s wait on QBPipe; all other 56 AIVs roll directly into stage_keys.
    if (lane == 0 && (worker & 3) == 3) {
        query_rope(args, worker);
        set_intra_block(PIPE_MTE3, DSPARK_LOCAL_ROPE_DONE);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
}

__aicore__ inline void sinkhorn_job(Args args, int job) {
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, 60));
    packed_sinkhorn<4>(args, job * 4);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(saved);
}

// Construct the positive E4M3FN table in registers, then attach the original sign bit.
template <class Raw, class Decoded>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void decodeDraftVF(typename Decoded::TileDType __out__ decoded, typename Raw::TileDType __in__ raw) {
    auto src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(raw);
    auto factors = (__ubuf__ uint16_t*)(src + 512);
    auto out = (__ubuf__ BF*)__cce_get_tile_ptr(decoded);
    __VEC_SCOPE__ {
        MaskReg all8 = pset_b8(PAT_ALL), all16 = pset_b16(PAT_ALL), all32 = pset_b32(PAT_ALL);
        vector_s32 lo, hi;
        vector_f32 lower, upper;
        vector_bf16 first, second, table, unused;
        vci(lo, 0, INC_ORDER);
        vci(hi, 64, INC_ORDER);
        vcvt(lower, (vector_f8e4m3&)lo, all8, PART_P0);
        vcvt(upper, (vector_f8e4m3&)hi, all8, PART_P0);
        vcvt(first, lower, all32, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(second, upper, all32, ROUND_R, RS_DISABLE, PART_EVEN);
        vdintlv(table, unused, first, second);
        vector_u16 group, lowBits, signBit;
        vci((vector_s16&)group, 0, INC_ORDER);
        vshrs(group, group, (uint16_t)5, all16, MODE_ZEROING);
        vbr(lowBits, (uint16_t)127);
        vbr(signBit, (uint16_t)32768);
        for (uint16_t row = 0; row < 4; ++row) {
#pragma unroll
            for (uint16_t chunk = 0; chunk < 4; ++chunk) {
                vector_u8 rawCodes;
                vector_u16 magnitude, sign, bits, scale;
                vector_bf16 value;
                vlds(rawCodes, src, row * 544 + chunk * 128, UNPK_B8);
                vand(magnitude, (vector_u16&)rawCodes, lowBits, all16, MODE_ZEROING);
                vshls(sign, (vector_u16&)rawCodes, (uint16_t)8, all16, MODE_ZEROING);
                vand(sign, sign, signBit, all16, MODE_ZEROING);
                vselr(bits, (vector_u16&)table, magnitude);
                vor(bits, bits, sign, all16, MODE_ZEROING);
                vgather2(scale, factors + row * 272 + chunk * 4, group, all16);
                vmul(value, (vector_bf16&)bits, (vector_bf16&)scale, all16, MODE_ZEROING);
                vsts(value, out, row * 512 + chunk * 128, NORM_B16, all16);
            }
        }
    }
}

__aicore__ inline void stage_keys(Args args, int stage_id) {
    // 48 non-RoPE AIVs decode 4 keys each (48 * 4 = 192), completely overlapped with WQB.
    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 4> ids;
    load_vec<int32_t, 1, 4>(ids, 0, data<int32_t>(args, WINDOW_INDICES) + stage_id * 4);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    Vec<uint8_t, 4, 544> raw;
    Vec<BF, 4, 512> decoded;
    TASSIGN(raw, 256);
    TASSIGN(decoded, 2560);
    static_assert(256 + 4 * 544 <= 2560 && 2560 + 4 * 512 * 2 <= 240 * 1024);
    const int64_t s0 = ids.GetValue(0);
    const int64_t s1 = ids.GetValue(1);
    const int64_t s2 = ids.GetValue(2);
    const int64_t s3 = ids.GetValue(3);
    if (s0 >= 0 && s1 == s0 + 1 && s2 == s0 + 2 && s3 == s0 + 3) {
        ND<uint8_t, 4, 544> gm(data<uint8_t>(args, WINDOW) + s0 * 544);
        TLOAD(raw, gm);
    } else {
        for (int i = 0; i < 4; ++i) {
            const int64_t slot = ids.GetValue(i);
            Vec<uint8_t, 1, 544> line;
            TASSIGN(line, 256 + i * 544);
            if (slot >= 0) {
                ND<uint8_t, 1, 544> gm(data<uint8_t>(args, WINDOW) + slot * 544);
                TLOAD(line, gm);
            } else {
                TEXPANDS(line, uint8_t{0});
            }
        }
    }
    loaded();
    decodeDraftVF<decltype(raw), decltype(decoded)>(decoded.data(), raw.data());
    computed();
    store_vec<BF, 4, 512>(data<BF>(args, KV_STAGE) + stage_id * 4 * 512, decoded);
}

// Each lane receives four heads. The probabilities use four 16-key blocks per panel,
// with one spare row per block in UB and a 16-row pitch in L1.
template <class Score, class Slots, class Sink, class Prob, class State>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void draftSoftmaxVF(typename Prob::TileDType __out__ probabilities, typename State::TileDType __out__ state,
                    typename Score::TileDType __in__ scores, typename Slots::TileDType __in__ slots,
                    typename Sink::TileDType __in__ sinks, uint16_t headBase) {
    auto logits = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    auto indices = (__ubuf__ int32_t*)__cce_get_tile_ptr(slots);
    auto bias = (__ubuf__ float*)__cce_get_tile_ptr(sinks) + headBase;
    auto prob = (__ubuf__ uint16_t*)__cce_get_tile_ptr(probabilities);
    auto stats = (__ubuf__ float*)__cce_get_tile_ptr(state);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), one = pset_b32(PAT_VL1), keys = pset_b16(PAT_VL64);
        MaskReg valid[3];
        vector_f32 floor;
        vbr(floor, -1.e30f);
#pragma unroll
        for (uint16_t j = 0; j < 3; ++j) {
            vector_s32 positions;
            vlds(positions, indices, j * 64, NORM);
            vcmps_ge(valid[j], positions, 0, all);
        }
        for (uint16_t head = 0; head < 4; ++head) {
            vector_f32 peak = floor, den;
            vbr(den, 0.0f);
#pragma unroll
            for (uint16_t j = 0; j < 3; ++j) {
                vector_f32 x, masked, panelMax, next, broadcast, weights, mass;
                vlds(x, logits, j * 256 + head * 64, NORM);
                vmuls(x, x, 0.04419417382415922f, all, MODE_ZEROING);
                vsel(masked, x, floor, valid[j]);
                vcmax(panelMax, masked, all, MODE_ZEROING);
                vmax(next, peak, panelMax, one, MODE_ZEROING);
                vdup(broadcast, next, all, POS_LOWEST, MODE_ZEROING);
                vexpdif(weights, x, broadcast, valid[j], PART_ODD);
                vcadd(mass, weights, all, MODE_ZEROING);
                if (j == 0) {
                    den = mass;
                } else {
                    vector_f32 correction, prior;
                    vexpdif(correction, peak, next, one, PART_ODD);
                    vsts(correction, stats, j * 64 + head, ONEPT_B32, one);
                    vmul(prior, den, correction, one, MODE_ZEROING);
                    vadd(den, prior, mass, one, MODE_ZEROING);
                }
                peak = next;
                vector_bf16 rounded, packed, unused;
                vcvt(rounded, weights, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vdintlv(packed, unused, rounded, rounded);
                auto dst = prob + j * 320 + head * 16;
                vsstb((vector_u16&)packed, dst, uint32_t(5 << 16), keys, POST_UPDATE);
            }
            vector_f32 sink, last, keep, extra, scaled, total, inv;
            vlds(sink, bias, head, BRC_B32);
            vmax(last, peak, sink, one, MODE_ZEROING);
            vexpdif(keep, peak, last, one, PART_ODD);
            vexpdif(extra, sink, last, one, PART_ODD);
            vmul(scaled, den, keep, one, MODE_ZEROING);
            vadd(total, scaled, extra, one, MODE_ZEROING);
            vmaxs(total, total, 1.0f, one, MODE_ZEROING);
            vdiv(inv, keep, total, one, MODE_ZEROING);
            vsts(inv, stats, head, ONEPT_B32, one);
        }
    }
}

template <class Value, class State, class Output>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void combineDraftVF(typename Output::TileDType __out__ result, typename Value::TileDType __in__ values,
                    typename State::TileDType __in__ state) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(values);
    auto stats = (__ubuf__ float*)__cce_get_tile_ptr(state);
    auto dst = (__ubuf__ BF*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t head = 0; head < 4; ++head) {
            vector_f32 inv, c1, c2;
            vlds(inv, stats, head, BRC_B32);
            vlds(c1, stats, 64 + head, BRC_B32);
            vlds(c2, stats, 128 + head, BRC_B32);
            for (uint16_t chunk = 0; chunk < 8; ++chunk) {
                const uint32_t off = head * 512 + chunk * 64;
                vector_f32 a, b, c, scaled, value;
                vlds(a, src, off, NORM);
                vlds(b, src, off + 2048, NORM);
                vlds(c, src, off + 4096, NORM);
                vmul(scaled, a, c1, all, MODE_ZEROING);
                vadd(value, scaled, b, all, MODE_ZEROING);
                vmul(scaled, value, c2, all, MODE_ZEROING);
                vadd(value, scaled, c, all, MODE_ZEROING);
                vmul(value, value, inv, all, MODE_ZEROING);
                vector_bf16 rounded;
                vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, dst, off, PK_B32, all);
            }
        }
    }
}

__aicore__ inline void attend_draft(Args args, int token, int lane) {
    Vec<int32_t, 1, 192> slots;
    Vec<float, 1, 8> sink;
    Vec<float, 12, 64> scores;
    Vec<BF, 3, 320> prob;
    Vec<float, 3, 64> state;
    load_vec<int32_t, 1, 192>(slots, SLOTS_UB, data<int32_t>(args, WINDOW_INDICES) + token * 192);
    load_vec<float, 1, 8>(sink, SINK_UB, data<float>(args, SINK));
    TASSIGN(scores, SCORE_UB);
    TASSIGN(prob, PROB_UB);
    TASSIGN(state, STATE_UB);
    loaded();
    wait_intra_block(PIPE_V, SCORE_READY);
    draftSoftmaxVF<decltype(scores), decltype(slots), decltype(sink), decltype(prob), decltype(state)>(
        prob.data(), state.data(), scores.data(), slots.data(), sink.data(), lane * 4);
    computed();
    // Twelve NZ blocks, each with four live rows owned by this lane.
    auto dst = (__cbuf__ uint16_t*)(uint64_t)(PROB_L1 + lane * 4 * 32);
    copy_ubuf_to_cbuf(dst, (__ubuf__ uint16_t*)PROB_UB, 0, 12, 4, 1, 12);
    set_intra_block(PIPE_MTE3, PROB_READY);

    Vec<float, 12, 512> values;
    Vec<BF, 4, 512> result;
    TASSIGN(values, VALUE_UB);
    TASSIGN(result, RESULT_UB);
    wait_intra_block(PIPE_V, VALUE_READY);
    combineDraftVF<decltype(values), decltype(state), decltype(result)>(result.data(), values.data(), state.data());
    computed();
    store_vec<BF, 4, 512>(data<BF>(args, ATTN_OUT) + token * 4096 + lane * 2048, result);
}

template <bool Rope, class Input, class Trig>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void draftStripVF(Strip::TileDType __out__ result, typename Input::TileDType __in__ input,
                  typename Trig::TileDType __in__ cosine, typename Trig::TileDType __in__ sine, uint16_t rows) {
    auto x = (__ubuf__ BF*)__cce_get_tile_ptr(input);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto y = (__ubuf__ float*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), even;
        vector_u32 lane, partner, pair, one;
        if constexpr (Rope) {
            vci((vector_s32&)lane, 0, INC_ORDER);
            vbr(one, 1u);
            vxor(partner, lane, one, all);
            vshrs(pair, lane, 1, all, MODE_ZEROING);
            vcmp_gt(even, partner, lane, all);
        }
        for (uint16_t t = 0; t < rows; ++t) {
            vector_bf16 rounded;
            vector_f32 acc;
            vlds(rounded, x, t * 64, UNPK_B16);
            vcvt(acc, rounded, all, PART_EVEN);
            if constexpr (Rope) {
                vector_f32 cosv, sinv, swapped, real, imag;
                vgather2(cosv, c + t * 32, pair, all);
                vgather2(sinv, s + t * 32, pair, all);
                vmuls(sinv, sinv, -1.0f, all, MODE_ZEROING);
                vselr((vector_u32&)swapped, (vector_u32&)acc, partner);
                vmul(acc, acc, cosv, all, MODE_ZEROING);
                vmul(swapped, swapped, sinv, all, MODE_ZEROING);
                vsub(real, acc, swapped, all, MODE_ZEROING);
                vadd(imag, swapped, acc, all, MODE_ZEROING);
                vsel(acc, real, imag, even);
            }
            vsts(acc, y, t * 64, NORM_B32, all);
        }
        vector_f32 zero;
        vbr(zero, 0.0f);
        for (uint16_t t = rows; t < 16; ++t)
            vsts(zero, y, t * 64, NORM_B32, all);
    }
}

template <bool Rope>
__aicore__ inline void quantize_attention(Args args, int w, int active) {
    Vec<BF, 16, 64> input;
    Vec<float, 16, 32> cosine, sine;
    Strip merged;
    TASSIGN(input, NUM_BASE);
    TASSIGN(cosine, COS_BASE);
    TASSIGN(sine, SIN_BASE);
    TASSIGN(merged, MERGED_BASE);
    if (active > 0) {
        load_rows<BF, 64, 4096>(input, data<BF>(args, ATTN_OUT) + w * 64, active);
        if constexpr (Rope) {
            load_rows<float, 32, 32>(cosine, data<float>(args, COSINE), active);
            load_rows<float, 32, 32>(sine, data<float>(args, SINE), active);
        }
    }
    loaded();
    draftStripVF<Rope, decltype(input), decltype(cosine)>(
        merged.data(), input.data(), cosine.data(), sine.data(), active);
    // quantizeStripVF rounds the inverse rotation to BF16 before finding each group maximum.
    quantize<4096>(merged, data<int8_t>(args, PAYLOAD), data<uint8_t>(args, SCALES), w);
}

__aicore__ inline void quantize_latent(Args args, Strip& acc, int worker) {
    Vec<BF, 16, 64> rounded;
    Vec<BF, 1, 32> maximum;
    Tile<TileType::Vec, BF, 1, 128, BLayout::RowMajor, 1, 32> scale;
    Vec<int8_t, 16, 64> packed;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
    static_assert(ROUND_BASE + 16 * 64 * 2 <= ABS_BASE && INV_BASE + 128 * 2 <= PACK_BASE);
    TASSIGN(rounded, ROUND_BASE);
    TASSIGN(maximum, ABS_BASE);
    TASSIGN(scale, INV_BASE);
    TASSIGN(packed, PACK_BASE);
    TASSIGN(exponents, EXP_BASE);
    TCVT(rounded, acc, RoundMode::CAST_RINT, SaturationMode::OFF);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, rounded, &exponents, &maximum, &scale);
    computed();
    // One pair of group-32 exponents per row is already in MX_A_ZZ order.
    store_vec<int8_t, 16, 64, 1024>(data<int8_t>(args, QUANT) + worker * 64, packed);
    store_vec<uint8_t, 1, 32>(data<uint8_t>(args, SCALES_B) + worker * 32, exponents);
}

__aicore__ inline void draft_vector(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    // Assign 48 non-RoPE AIVs (all 32 lane-1 + first 16 non-RoPE lane-0) to decode 4 keys each,
    // running 100% overlapped with WQB and the 8 RoPE AIV0s.
    int stage_id = -1;
    if (lane == 1) {
        stage_id = worker;
    } else if ((worker & 3) != 3) {
        const int nr = (worker >> 2) * 3 + (worker & 3);
        if (nr < 16)
            stage_id = 32 + nr;
    }
    if (stage_id >= 0) {
        mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE2>();
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        stage_keys(args, stage_id);
        mega_sync::aiv_signal<DSPARK_AIV_KV_STAGE_DONE>();
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    } else {
        mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE3>();
        mega_sync::aiv_signal<DSPARK_AIV_KV_STAGE_DONE>();
    }
    mega_sync::aiv_forward_to_aic<DSPARK_AIV_KV_STAGE_DONE, DSPARK_LOCAL_KV_STAGE_READY>(lane == 0);

    if (worker < active) {
        attend_draft(args, worker, lane);
        mega_sync::aiv_signal<DSPARK_AIV_ATTN_OUT_DONE>();
    } else {
        // Non-attention workers pre-arrive ATTN_OUT completion before Sinkhorn.
        mega_sync::aiv_signal<DSPARK_AIV_ATTN_OUT_DONE>();
        if (v >= 60 && v < 64) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_intra_block(PIPE_MTE2, DSPARK_LOCAL_HC_READY);
            sinkhorn_job(args, v - 60);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
    }
    mega_sync::aiv_wait<DSPARK_AIV_ATTN_OUT_DONE, PIPE_MTE2>();

    if (v % 8 == 7)
        quantize_attention<true>(args, v, active);
    else
        quantize_attention<false>(args, v, active);
    mega_sync::aiv_signal<DSPARK_AIV_PAYLOAD_DONE>();
    mega_sync::aiv_forward_to_aic<DSPARK_AIV_PAYLOAD_DONE, DSPARK_LOCAL_PAYLOAD_READY>(lane == 0);

    OAPipe pipe(nullptr, 0, 0);
    wait_intra_block(PIPE_MTE3, 14);
    if (lane == 0) {
        if (worker >= 16) {
            Strip acc;
            TPOP<OAPipe, Strip, ONE>(pipe, acc);
            quantize_latent(args, acc, worker - 16);
            TFREE<OAPipe, ONE>(pipe);
        }
        mega_sync::aiv_signal<DSPARK_AIV_OA_DONE>();
        mega_sync::aiv_forward_to_aic<DSPARK_AIV_OA_DONE, DSPARK_LOCAL_OA_READY>(true);
    } else {
        mega_sync::aiv_signal<DSPARK_AIV_OA_DONE>();
        mega_sync::aiv_wait<DSPARK_AIV_OA_DONE, PIPE_MTE3>();
    }
    if (v < 60)
        wait_intra_block(PIPE_MTE3, DSPARK_LOCAL_HC_READY);
}
#endif

#if defined(__DAV_CUBE__)
// QK and PV use two 32 KiB L0B banks. Their six independent outputs occupy
// disjoint L0C ranges until the last transfer to each lane has completed.
constexpr int L0_BANK = 32768;
constexpr int PV_BASE = 16384;
static_assert(2 * 16 * 256 * 2 <= 64 * 1024 && 3 * 16 * 64 * 2 <= 64 * 1024);
static_assert(256 * 64 * 2 == L0_BANK && 2 * L0_BANK <= 64 * 1024);
static_assert(3 * 16 * 64 * 4 <= PV_BASE && PV_BASE + 3 * 16 * 512 * 4 <= 256 * 1024);
static_assert(2 * 16 * 256 * 4 <= 64 * 1024 && 2 * 256 * 32 * 4 <= 64 * 1024);

template <int N>
__aicore__ inline void send_heads(int ub, int l0c) {
    // FIX splits just the eight valid rows. The physical source pitch remains 16.
    using Live = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    Live src;
    Vec<float, 4, N> dst;
    TASSIGN(src, l0c);
    TASSIGN(dst, ub);
    TINSERT<decltype(dst), Live, AccToVecMode::DualModeSplitM>(dst, src, 0, 0);
}

__aicore__ inline void attention_cube(Args args) {
    // Query was preloaded into QUERY_L1 during stage_keys and drained by sync_mix.
    gather::Mat<16, 512> padded;
    TASSIGN(padded, QUERY_L1);
    gather::KVTile kv[3];
    for (int j = 0; j < 3; ++j) {
        TASSIGN(kv[j], KEY_L1 + j * 65536);
        ND<BF, 64, 512> panel(data<BF>(args, KV_STAGE) + j * 64 * 512);
        TLOAD(kv[j], panel);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(j));
    }

    gather::Left<16, 256> q[2];
    for (int b = 0; b < 2; ++b) {
        TASSIGN(q[b], b * 8192);
        TEXTRACT(q[b], padded, 0, b * 256);
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
    }
    for (int j = 0; j < 3; ++j) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(j));
        gather::KVTranspose key;
        gather::Acc<16, 64> score;
        TASSIGN(key, KEY_L1 + j * 65536);
        TASSIGN(score, j * 4096);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const auto event = static_cast<event_t>(b);
            gather::Right<256, 64> k;
            TASSIGN(k, b * L0_BANK);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(k, key, b * 256, 0);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            if (b == 0)
                TMATMUL(score, q[b], k);
            else
                TMATMUL_ACC(score, score, q[b], k);
            set_flag(PIPE_M, PIPE_MTE1, event);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    for (int j = 0; j < 3; ++j)
        send_heads<64>(SCORE_UB + j * 1024, j * 4096);
    gather::signal_both<PIPE_FIX>(SCORE_READY);

    gather::wait_both<PIPE_MTE1>(PROB_READY);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int j = 0; j < 3; ++j) {
        gather::Mat<16, 64> prob;
        gather::Left<16, 64> p;
        TASSIGN(prob, PROB_L1 + j * 2048);
        TASSIGN(p, j * 2048);
        TEXTRACT(p, prob, 0, 0);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const auto event = static_cast<event_t>(b);
            gather::Right<64, 256> value;
            gather::Acc<16, 256> pv;
            TASSIGN(value, b * L0_BANK);
            TASSIGN(pv, PV_BASE + j * 32768 + b * 16384);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(value, kv[j], 0, b * 256);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            TMATMUL(pv, p, value);
            set_flag(PIPE_M, PIPE_MTE1, event);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    for (int j = 0; j < 3; ++j)
        send_heads<512>(VALUE_UB + j * 8192, PV_BASE + j * 32768);
    gather::signal_both<PIPE_FIX>(VALUE_READY);
}

__aicore__ inline void draft_cube(Args args, int worker, int active) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, WOB_BASE_LO);
    TASSIGN(sb, SWB_BASE_LO);
    // Remap O-A from workers 0..15 to workers 16..31 so ALL 16 O-A Cubes preload both
    // WOA (264 KiB) and WOB (165 KiB) and pre-stage L0B banks completely overlapped with attention!
    if (worker < active) {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        mega_sync::aic_wait<DSPARK_AIC_QUERY_DONE, PIPE_MTE2>();
        gather::QLoad<512> query(8);
        TASSIGN(query, QUERY_L1);
        load_rows<BF, 512, 512>(query, data<BF>(args, QUERY) + worker * 4096, 8);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_KV_STAGE_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        set_ctrl(sbitset0(get_ctrl(), 51));
        attention_cube(args);
        set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
    } else if (worker >= 16) {
        load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), worker - 16);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        stage_rhs_nz<4096, 512, 64, WOA_BASE, SWA_BASE>();
        mega_sync::aic_wait<DSPARK_AIC_QUERY_DONE, PIPE_FIX>();
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_KV_STAGE_READY, PIPE_FIX>();
    } else {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        mega_sync::aic_wait<DSPARK_AIC_QUERY_DONE, PIPE_FIX>();
        mega_sync::aic_wait_aiv0<DSPARK_LOCAL_KV_STAGE_READY, PIPE_FIX>();
    }

    mega_sync::aic_wait_aiv0<DSPARK_LOCAL_PAYLOAD_READY, PIPE_MTE2>();
    OAPipe pipe(nullptr, 0, 0);
    set_intra_block(PIPE_MTE1, 14);
    set_intra_block(PIPE_MTE1, 30);
    if (worker >= 16) {
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        load_activation<4096, ACT_BASE, SACT_BASE, 8>(
            x, sx, data<F8>(args, PAYLOAD), data<E8>(args, SCALES), (worker & 1) != 0);
        Acc<64> acc;
        project_resident<4096, 512, 64>(x, sx, wa, sa, acc);
        TPUSH<OAPipe, Acc<64>, ONE>(pipe, acc);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }

    mega_sync::aic_wait_aiv0<DSPARK_LOCAL_OA_READY, PIPE_MTE2>();
    Mat<16, 1024> x;
    ScaleA<1024> sx;
    load_activation<1024, ACT_BASE, SACT_BASE, 8>(
        x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B), (worker & 1) != 0);
    Acc<160> acc;
    project_resident<1024, 128, 160>(x, sx, wb, sb, acc);
    ND<BF, 16, 160, 5120> out(hc_output(args) + worker * 160);
    TSTORE(out, acc);
    if (worker < 28)
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, DSPARK_LOCAL_HC_READY, true, true>();
    set_ctrl(saved);
}
#endif
} // namespace

#ifdef GROUP_DRAFT_ATTN
__aicore__ inline void run_draft_attention(Args args) {
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#endif
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int tokens = static_cast<int>(args[TOKENS]);
    const int active = tokens < 0 ? 0 : (tokens > DRAFT_T ? DRAFT_T : tokens);
#if defined(__DAV_CUBE__)
    reuse_cube(args, worker, active);
    draft_cube(args, worker, active);
    publish_draft_hc(args, worker);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    reuse_vector(args, worker, active);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_ctrl(sbitset1(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    draft_vector(args, worker, active);
#endif
    pipe_barrier(PIPE_ALL);
}
