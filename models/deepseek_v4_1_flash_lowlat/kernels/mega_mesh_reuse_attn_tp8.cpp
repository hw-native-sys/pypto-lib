// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 MoE mesh, HC update and reuse attention through the O-B partial.
#include "dspark_width.hpp"
#include "mega_hc_scale.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace {
enum Arg {
#ifndef PAIRED_REUSE
    X_HC_IN, MOE_MIX,
#endif
    NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE,
    WQA, SQA, Q_NORM, WQB, SQB, WKV, SKV, KV_NORM, SINK,
    WOA, SWA, WOB, SWB, COSINE, SINE, WINDOW_SLOTS, WINDOW_INDICES, COMPRESSED_INDICES,
    COMPRESSED,
#ifdef PAIRED_REUSE
    X_HC_IN, MOE_MIX,
#endif
    WINDOW, MESH_WINDOW, MESH_SIGNAL, RESIDUAL, OUT, HC_MIX, WORKSPACE,
    WIN_CTX, SIG_CTX, RANK, EPOCH, TOKENS
};
static_assert(WINDOW == 25 && RESIDUAL == 28 && OUT == 29 && WORKSPACE == 31);
static_assert(WIN_CTX == 32 && SIG_CTX == 33 && RANK == 34 && EPOCH == 35 && TOKENS == 36);

constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
#if 1
// For K=7 (1,249,792 B workspace, 1,249,280 B after 512 B base alignment):
// Zero aliasing across the entire workspace! 5-split bit-exact PARTS_V2 (655,360 B) sits
// strictly above KV_PROJ, and all Phase A / Attend / Merge / O-A / O-B buffers stay 100%
// disjoint with ~65 KiB spare.
enum Field {
    INV_RMS = 0,
    MIXES = INV_RMS + aligned(16 * 4),
    COLLAPSED = MIXES + 64 * 32 * 4,
    SQ = COLLAPSED + 16 * 5120 * 2,
    X = SQ + 16 * 20 * 16 * 4,
    SX = X + 16 * 5120,
    Q_PROJ = SX + 16 * 160,
    Q_SQ = Q_PROJ + 16 * 1280 * 2,
    QB_X = Q_SQ + aligned(20 * 16 * 4),
    QB_SX = QB_X + 16 * 1280,
    KV_PROJ = QB_SX + aligned(16 * 40),
    PARTS = KV_PROJ + 16 * 512 * 2,
    // K=7 reuse_v2 5-split buffers (strictly disjoint from all Phase A buffers including KV_PROJ!).
    PARTS_V2 = PARTS,
    STATS_V2 = PARTS_V2 + (dspark::WIDTH == 7 ? 8 * 5 * 8 * 512 * 4 : 0),
    OA_SCALES_V2 = STATS_V2 + (dspark::WIDTH == 7 ? 8 * 5 * 16 * 4 : 0),
    QUERY = PARTS + (dspark::WIDTH + 1) * 5 * 4224 * 4,
    PAYLOAD = QUERY + (dspark::WIDTH == 7 ? 8 * 4096 * 2 : 16 * 4096 * 2),
    SCALES = PAYLOAD + 16 * 4096,
    QUANT = SCALES + 16 * 128,
    SCALES_B = QUANT + 16 * 1024,
    WORKSPACE_END = SCALES_B + 16 * 32
};
static_assert(PARTS % 512 == 0 && PARTS_V2 % 512 == 0 && STATS_V2 % 512 == 0 && QUERY % 512 == 0);
static_assert(dspark::WIDTH != 7 || (OA_SCALES_V2 + 8 * 8 * 64 <= QUERY && PARTS_V2 >= KV_PROJ + 16 * 512 * 2));
static_assert(WORKSPACE_END + 512 <= (dspark::WIDTH == 5 ? 1080832 : 1249792));
#endif
#ifdef PAIRED_REUSE
template <class T> __aicore__ inline __gm__ T* data(reuse_pair::LayerArgs args, Field field);
#else
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);
#endif

#if defined(__DAV_CUBE__)
constexpr Arg PARTIAL = OUT;
namespace gather {
// QUERY is a contiguous workspace field. The index tensors retain their descriptor strides.
__aicore__ inline int64_t row_stride(__gm__ int64_t*, Field) { return 4096; }
} // namespace gather
#endif
} // namespace
#include "mega_attn_impl.hpp"
#include "mega_hc_mesh.hpp"
#include "mega_reuse_qkv_vf.hpp"

namespace {
static_assert(PART_COUNT == 5 && PART_STRIDE == 4224);
using QBPipe = TPipe<0, Direction::DIR_C2V, 4096, 2, 2, true>;

// =================================================================================================
// Reuse V2 (K=7, active == 8, workers == 32): 100% bit-exact 5-split MLA + exact 4xK5120 HC
//   - Direct Fixpipe WQA/WKV + Early K1024 WQA activation split + bit-exact 4xK5120 hc_slice
//     (4 hc_owner Cubes preload WQB + SQB + 4xK512 HC weights before L_RESIDUAL_READY -> hidden
//     behind normalize()+WQA+QNorm with ZERO hc_helper cold-HBM overhead and 100% bit-exactness!)
//   - 8 row-owned V1 QNorm with exact 20-strip in-register RMSNorm (eps=1e-6) + 4-pair OCP MXFP8
//   - Relay-Q (0dfb25f) + 3-QK overlap (c0e62b8) + P0 PIPE_FIX->PIPE_MTE1 tail guard (f1155e7)
//   - 8 dedicated idle clusters (local 4, 5) run parallel V0/V1 1x128 bit-exact window decode
//     overlapped with WQB (spare slot-2 window-half-0 prefetch) + 1x128 softmax128_vf (zero TMOV!)
//   - 5-split direct Fixpipe PARTS_V2 (zero aliasing with KV_PROJ) + 64-AIV contiguous Merge<5>
//   - Quadrant-balanced OA (16) / OB (32) + grouped MergeLow/High & LatentLow/High early admission
// =================================================================================================
namespace reuse_v2 {
constexpr int SPLITS = 5;
constexpr int SPLIT_STRIDE = 4096;
constexpr int STAT_RECORD = 16;

// Quadrant topology (matches pure-asc-k7 reuse_mla.hpp).
__aicore__ inline bool hc_owner(int block) { return (block & 7) == 7; }
__aicore__ inline int qa_panel(int block) { return block - (block >> 3); }
__aicore__ inline bool norm_owner(int block) { return (block & 6) == 0; }
__aicore__ inline bool window_writer(int block) { return (block & 7) == 3 || (block & 7) == 6; }
__aicore__ inline int window_writer_row(int block) { return 2 * (block >> 3) + ((block & 7) == 6); }
__aicore__ inline int qb_col(int block) {
    return ((block & ~7) | ((block & 1) << 2) | ((block & 6) >> 1)) * 128;
}
__aicore__ inline int qb_panel(int block) { return qb_col(block) / 128; }
// Dedicated 1x128 window owners: local 4, 5 (1 per token, all non-OA, non-HC, non-tail, non-norm, non-writer!).
__aicore__ inline bool win_owner(int block) { return (block & 6) == 4; }

// L1 map (<= 524,288 B, zero aliasing across all cohorts).
constexpr int R_QKV_X_BASE = 337920;                         // 5120*64 + 160*64
constexpr int R_QKV_SX_BASE = R_QKV_X_BASE + 16 * 5120;      // 419840 (ends 422400 <= 425984)
constexpr int R_QB_X_BASE = 172032;                          // >= 1280*128 = 163840
constexpr int R_QB_SX_BASE = R_QB_X_BASE + 16 * 1280;        // 192512 (ends 193152 <= 196608)
constexpr int R_OA_PREFIX = 192 * 1024;                      // 196608 (WOA suffix 64 KiB + SWA 8 KiB = 270336)
constexpr int R_WIN_KV_LO = 192 * 1024;                      // 196608 (64 KiB -> ends 262144 <= 270336, disjoint from WQB & WOB_HI!)
constexpr int R_WIN_KV_HI = GATHER_KV_HI + 65536;            // 425984 (64 KiB -> ends 491520 <= 513024)
constexpr int R_QB_SCALE_L1 = 513024;                        // 513024 (40*128 = 5120 -> ends 518144 <= 524288)
#if defined(__DAV_CUBE__)
// On hc_owner (4 clusters): WQB stays resident at [0..163,840), SQB at [513,024..518,144),
// and bit-exact 4xK5120 hc_slice uses [163,840..491,520) (2x32 KiB input + 4x64 KiB preload weights).
constexpr int R_HC_SCRATCH = 1280 * 128;                     // 163840
constexpr int R_HC_PRELOAD = R_HC_SCRATCH + HC_WEIGHT_BASE;  // 229376 (ends 491520 <= 513024)
static_assert(R_HC_PRELOAD + 4 * HC_WEIGHT_BYTES <= R_QB_SCALE_L1);
static_assert(R_HC_SCRATCH + HC_WEIGHT_BASE + 2 * HC_WEIGHT_BYTES <= R_QB_SCALE_L1);
#endif
static_assert(R_QKV_SX_BASE + 16 * 160 <= R_WIN_KV_HI);
static_assert(R_QB_SX_BASE + 16 * 40 <= R_OA_PREFIX && R_QB_SX_BASE + 16 * 40 <= R_WIN_KV_LO);
static_assert(WOB_BASE_HI + 1024 * 160 + 32 * 160 <= R_WIN_KV_LO && R_WIN_KV_LO + 65536 <= GATHER_Q_WIDE);
static_assert(R_OA_PREFIX + 65536 == SWA_BASE && SWA_BASE + 8192 == GATHER_Q_WIDE);
static_assert(R_WIN_KV_HI + 65536 <= R_QB_SCALE_L1 && R_QB_SCALE_L1 + 40 * 128 <= 524288);

// FFTS & intra-block tickets (disjoint from mega_hc_mesh AIV FFTS 0..2 and TPipe<0> local 0..1 on V0).
enum RVEvent : uint16_t { V_WINDOW_ROWS = 4, V_JOINT_STATS = 5 };
enum RCEvent : uint16_t {
    C_ALL_RAW = 0,
    C_ALL_NORM = 1,
    C_ALL_QUERIES = 2,
    C_ALL_PARTS = 3,
    C_MERGE_LO = 4,
    C_MERGE_HI = 5,
    C_LATENT_LO = 6,
    C_LATENT_HI = 7,
    C_DIRECT_QUERIES = 8,
};
enum RLFlag : int {
    L_RAW_L1_FREE = 2,    // C -> V0 & V1
    L_ALL_RAW_V1 = 3,     // C -> V1 (after C_ALL_RAW, norm_owner & window_writer 16 clusters only)
    L_QBNORM_READY = 4,   // V1 -> C (norm_owner 8 clusters only)
    L_QUERY_READY = 5,    // V0 & V1 -> C (all 32; V0 tail has f1155e7 FIX->MTE1 guard)
    L_WIN_KV_STAGED = 6,  // V0 & V1 -> C (win_owner 8 clusters only, after 128-key window decode)
    L_SCORE_READY = 7,    // C -> V0 (comp, all 32) & C -> V1 (+AIV_BANK, win_owner 8 only)
    L_P_READY = 8,        // V0 -> C (comp, all 32) & V1 -> C (+AIV_BANK, win_owner 8 only)
    L_PARTS_READY = 9,    // C -> V0 & V1 (after C_ALL_PARTS)
    L_MERGE_READY = 10,   // V0 & V1 -> C
    L_RESIDUAL_READY = 11,// V0 -> C (from mesh_normalize_tickets)
    L_NORM_READY = 12,    // V0 -> C (from mesh_normalize_tickets)
    L_LATENT_READY = 13,  // V0 -> C (OA clusters only)
};

#if defined(__DAV_CUBE__)

__aicore__ inline void load_qb_activation(Args args, int block, Mat<16, 1280>& x, ScaleA<1280>& sx) {
    TASSIGN(x, R_QB_X_BASE);
    TASSIGN(sx, R_QB_SX_BASE);
    Tile<TileType::Mat, F8, 16, 1280, BLayout::ColMajor, 8, 1280, SLayout::RowMajor, 512> live;
    TASSIGN(live, R_QB_X_BASE);
    ND<F8, 8, 1280> gx(data<F8>(args, QB_X));
    const bool scales_first = (block & 1) != 0;
    if (!scales_first)
        TLOAD(live, gx);
    // 8 rows x 64 B GM row stride, 20 uint16_t scale pairs per row -> MX_A_ZZ directly in L1.
    constexpr uint64_t pairs = 1280 / 64;
    set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
    pto::A5LoadOp<>::template TLoadCubeInstr<pto::Layout::DN>(
        reinterpret_cast<__cbuf__ uint16_t*>(R_QB_SX_BASE),
        reinterpret_cast<__gm__ uint16_t*>(data<E8>(args, QB_SX)), 64, pairs, 8, 512);
    if (scales_first)
        TLOAD(live, gx);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
}

// Early K1024 activation split for K=5120 WQA/WKV (matches pure-asc-k7 90b9eff).
__aicore__ inline void load_activation_split_5120(Mat<16, 5120>& a, ScaleA<5120>& sa, __gm__ F8* x,
                                                  __gm__ E8* scales, bool scales_first, bool row_scales) {
    TASSIGN(a, R_QKV_X_BASE);
    TASSIGN(sa, R_QKV_SX_BASE);
    Tile<TileType::Mat, F8, 16, 1024, BLayout::ColMajor, 8, 1024, SLayout::RowMajor, 512> lead;
    Tile<TileType::Mat, F8, 16, 4096, BLayout::ColMajor, 8, 4096, SLayout::RowMajor, 512> rest;
    TASSIGN(lead, R_QKV_X_BASE);
    TASSIGN(rest, R_QKV_X_BASE + 16 * 1024);
    ND<F8, 8, 1024, 5120> x0(x);
    ND<F8, 8, 4096, 5120> x1(x + 1024);
    Scale<16, 160, Layout::MX_A_ZZ> gs(scales);
    if (!scales_first)
        TLOAD(lead, x0);
    if (row_scales) {
        load_hc_row_scales<R_QKV_SX_BASE>(scales);
    } else {
        TLOAD(sa, gs);
    }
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
            attn_v2::qa_left<0, 1024, 0, R_QKV_SX_BASE>(x);
        } else if (step == 2) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            attn_v2::qa_left<1024, 2048, 32768, R_QKV_SX_BASE>(x);
        } else if (step == 6) {
            attn_v2::qa_left<3072, 2048, 0, R_QKV_SX_BASE>(x);
        }
        if (step >= 2) {
            TExtractToB<decltype(b), Mat<5120, N>, true, false>(b.data(), w.data(), step * K, 0);
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        // Mat<5120, 64> is ColMajor NZ: n=0 K=[0..2560) occupies [0..81,920) (retired at step 4),
        // and n=0 K=[2560..5120) occupies [81,920..163,840) (retired at step 9). Split WQB (160 KiB)
        // into two 80 KiB raw panels so half 0 overlaps WQA steps 5..9 with ZERO L1 aliasing!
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
    // Async L0A/L0B release (waited after queuing WQB DMA!).
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
}

constexpr int R_HC_L0C = 8192; // Disjoint from WQA [0..4096) and WQB [0..8192)!

__aicore__ inline void oa_preload_suffix(Args args, int tile) {
    const int offset = tile * 4096 * 64;
    attn_v2::raw_panel<65536>(data<F8>(args, WOA) + offset + R_OA_PREFIX, R_OA_PREFIX);
    ScaleB<4096, 64> scales;
    TASSIGN(scales, SWA_BASE);
    Scale<128, 64, Layout::MX_B_NN> src(data<E8>(args, SWA) + offset / 32);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(scales, src);
}

__aicore__ inline void cube_layer(Args args, int block) {
    const uint64_t saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    const bool hc = hc_owner(block);
    const bool oa = attn_v2::oa_owner(block);
    const bool has_win = win_owner(block);
    const int qbp = qb_panel(block);
    const int qbc = qb_col(block);
    const bool tail = (qbc % 512) == 384;
    const int tok = attn_v2::token_of(block);
    const int cidx = attn_v2::comp_idx_of(block);
    const int tile = attn_v2::oa_tile(block);

    // Pre-arrive C_ALL_NORM on the 24 non-norm-owner Cubes.
    if (!norm_owner(block))
        mega_sync::aic_signal<C_ALL_NORM>();

    // Phase 0. Prime weights during mesh_normalize_tickets:
    //   - HC owners (4): SQB (R_QB_SCALE_L1) + WQB ([0..163,840)) + 4xK512 HC weights ([229,376..491,520)).
    //   - Non-HC (28): SQB (R_QB_SCALE_L1) + WQA/WKV ([0..337,920)) with zero HC helper overhead.
    {
        ScaleB<1280, 128> sqb;
        TASSIGN(sqb, R_QB_SCALE_L1);
        Scale<40, 128, Layout::MX_B_NN> gsqb(data<E8>(args, SQB) + qbp * 40 * 128);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sqb, gsqb);
    }
    if (hc) {
        attn_v2::raw_panel<1280 * 128>(data<F8>(args, WQB) + qbp * 1280 * 128, 0);
        preload_hc<0, 4, R_HC_PRELOAD>(args, block >> 3);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        // Bit-exact 4xK5120 hc_slice starts immediately at L_RESIDUAL_READY overlapped with normalize()+WQA+QNorm!
        mega_sync::aic_wait_aiv0<L_RESIDUAL_READY, PIPE_MTE2>();
        mega_sync::aic_signal<C_ALL_RAW>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        HcAcc acc(8);
        TASSIGN(acc, R_HC_L0C);
        hc_slice<R_HC_PRELOAD, R_HC_SCRATCH>(args, block >> 3, 8, acc, 0, 4, false);
        hc_slice<-1, R_HC_SCRATCH>(args, block >> 3, 8, acc, 4, 10, true);
        mega_sync::aic_signal_both<L_RAW_L1_FREE, PIPE_MTE1>();
        mega_sync::aic_wait<C_ALL_RAW, PIPE_FIX>();
        mega_sync::aic_wait_aiv0<L_NORM_READY, PIPE_MTE2>();
    } else {
        const int id = qa_panel(block);
        Mat<5120, 64> w;
        ScaleB<5120, 64> sw;
        TASSIGN(w, 0);
        TASSIGN(sw, 5120 * 64);
        if (id < 20)
            load_panel<5120, 64, 1280>(w, sw, data<F8>(args, WQA), data<E8>(args, SQA), id);
        else
            load_panel<5120, 64, 512>(w, sw, data<F8>(args, WKV), data<E8>(args, SKV), id - 20);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<L_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        attn_v2::stage_rhs_nz<5120, 512, 64, 0, 5120 * 64>();
        mega_sync::aic_wait_aiv0<L_NORM_READY, PIPE_MTE2>();
        Mat<16, 5120> x;
        ScaleA<5120> sx;
        const bool row_scales = direct_hc(args, static_cast<int>(args[EPOCH]));
        load_activation_split_5120(x, sx, data<F8>(args, X), data<E8>(args, SX), (block & 1) != 0, row_scales);
        Acc<64> acc;
        project_wqa_split(x, w, sw, acc);
        mega_sync::aic_signal_both<L_RAW_L1_FREE, PIPE_MTE1>();
        using LiveAcc = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 1024>;
        LiveAcc live;
        TASSIGN(live, 0);
        if (id < 20) {
            ND<BF, 8, 64, 1280> out(data<BF>(args, Q_PROJ) + id * 64);
            TSTORE(out, live);
        } else {
            ND<BF, 8, 64, 512> out(data<BF>(args, KV_PROJ) + (id - 20) * 64);
            TSTORE(out, live);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_signal<C_ALL_RAW>();
        mega_sync::aic_wait<C_ALL_RAW, PIPE_FIX>();
        if (norm_owner(block) || window_writer(block))
            set_intra_block(PIPE_FIX, L_ALL_RAW_V1 + attn_v2::AIV_BANK);
        // Overlap WQB half 0 [0..81,920) with WQA steps 5..9 and half 1 [81,920..163,840) with
        // step-9 MMAD, TSTORE, C_ALL_RAW, and V1 QNorm (strictly zero L1 aliasing!).
        auto* wqb_panel = data<F8>(args, WQB) + qbp * 1280 * 128;
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        attn_v2::raw_panel<81920>(wqb_panel, 0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        attn_v2::raw_panel<81920>(wqb_panel + 81920, 81920);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    }

    // Phase 1. Stage WQB L0B banks 0 & 1 ahead of C_ALL_NORM, then run resident-L0A WQB.
    attn_v2::stage_rhs_nz<1280, 256, 128, 0, R_QB_SCALE_L1>();
    if (norm_owner(block)) {
        wait_intra_block(PIPE_FIX, L_QBNORM_READY + attn_v2::AIV_BANK);
        mega_sync::aic_signal<C_ALL_NORM>();
    }
    mega_sync::aic_wait<C_ALL_NORM, PIPE_MTE2>();
    {
        Mat<1280, 128> wqb;
        ScaleB<1280, 128> sqb;
        TASSIGN(wqb, 0);
        TASSIGN(sqb, R_QB_SCALE_L1);
        Mat<16, 1280> x;
        ScaleA<1280> sx;
        load_qb_activation(args, block, x, sx);
        if (oa)
            oa_preload_suffix(args, tile);
        if (!hc)
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        Acc<128> acc;
        attn_v2::project_resident<1280, 256, 128, false>(x, sx, wqb, sqb, acc);
        using LiveAcc = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, 8, 128, SLayout::RowMajor, 1024>;
        LiveAcc live;
        TASSIGN(live, 0);
        if (tail) {
            QBPipe pipe(nullptr, 0, 0);
            TPUSH<QBPipe, LiveAcc, ONE>(pipe, live);
        } else {
            ND<BF, 8, 128, 4096> out(data<BF>(args, QUERY) + qbc);
            TSTORE(out, live);
        }
    }
    // Retire WQB L1 reads before attend preloads WOA prefix / WOB into [0..196608),
    // and mark WQB Fixpipe L0C [0..8 KiB) retirement BEFORE compute_qk16 so PV never stalls on store_qk16!
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);

    // Phase 2. Overlap QK chunks 0..2 (cols 0..383) with V0 rotary tail (c0e62b8) + exact P0 f1155e7 tail guard!
    auto* q_row = data<BF>(args, QUERY) + tok * 4096;
    mega_sync::aic_signal<C_DIRECT_QUERIES>();
    mega_sync::aic_wait<C_DIRECT_QUERIES, PIPE_MTE2>();
    attn_v2::admit_query<0, 384, 0>(q_row, GATHER_Q_WIDE);
    if (tail) {
        wait_intra_block(PIPE_FIX, L_QUERY_READY);
        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        mega_sync::aic_signal<C_ALL_QUERIES>();
        mega_sync::aic_wait<C_ALL_QUERIES, PIPE_MTE2>();
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
    } else {
        mega_sync::aic_signal<C_ALL_QUERIES>();
        mega_sync::aic_wait<C_ALL_QUERIES, PIPE_MTE2>();
        wait_intra_block(PIPE_MTE1, L_QUERY_READY);
    }
    wait_intra_block(PIPE_MTE1, L_QUERY_READY + attn_v2::AIV_BANK);

    // Load Q rotary tail (cols 384..511), then preload WOA prefix (OA) or entire WOB (non-OA).
    attn_v2::admit_query<384, 128, 1>(q_row, GATHER_Q_WIDE);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, oa ? WOB_BASE_LO : WOB_BASE_HI);
    TASSIGN(sb, oa ? SWB_BASE_LO : SWB_BASE_HI);
    if (oa) {
        attn_v2::raw_panel<R_OA_PREFIX>(data<F8>(args, WOA) + tile * 4096 * 64, WOA_BASE);
    } else {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), block);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    // 4-chunk compressed QK -> V0 (SplitQ=true overlaps chunks 0..2 with V0 rotary tail!);
    // 4-chunk bit-exact 1x128 window QK -> V1 on 8 win_owner clusters (reuses resident L0A Q).
    attn_v2::compute_qk16<false, false, GATHER_KV_LO, GATHER_KV_HI, attn_v2::QK_ACC_BASE, gather::SCORE_UB,
                          L_SCORE_READY, true>(GATHER_Q_WIDE);
    if (has_win) {
        mega_sync::aic_wait_both<L_WIN_KV_STAGED, PIPE_MTE1>();
        attn_v2::compute_qk16<true, true, R_WIN_KV_LO, R_WIN_KV_HI, attn_v2::WIN_QK_ACC_BASE, gather::SCORE_UB,
                              L_SCORE_READY, false>(GATHER_Q_WIDE);
    }
    // Consume WQB L0C [0..8 KiB) Fixpipe retirement (signaled before compute_qk16 -> zero store_qk16 stall!).
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    auto* parts = data<float>(args, PARTS_V2);
    attn_v2::compute_pv16<attn_v2::SA_P_L1, GATHER_KV_LO, GATHER_KV_HI, 0, L_P_READY, false>(
        parts + (tok * SPLITS + 1 + cidx) * SPLIT_STRIDE);
    if (has_win) {
        attn_v2::compute_pv16<attn_v2::SA_WIN_P_L1, R_WIN_KV_LO, R_WIN_KV_HI, 32768, L_P_READY, true>(
            parts + (tok * SPLITS) * SPLIT_STRIDE);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

    // Retire own PV Fixpipe L0C [0..64 KiB) read BEFORE C_ALL_PARTS, and start OA's cold-HBM WOB_BASE_LO
    // DMA immediately (overlapped with win_owner's 2nd QK/PV, stage_rhs_nz<4096>, Merge, and O-A!).
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    if (oa) {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), block);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }

    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    mega_sync::aic_signal<C_ALL_PARTS>();
    mega_sync::aic_forward_to_aiv<C_ALL_PARTS, L_PARTS_READY, true, true>();

    // Phase 3. Back (grouped MergeLow/MergeHigh -> O-A -> LatentLow/LatentHigh -> O-B).
    if (oa)
        mega_sync::aic_signal<C_MERGE_HI>();
    else
        mega_sync::aic_signal<C_MERGE_LO>();
    if (!oa || block >= 16)
        mega_sync::aic_signal<C_LATENT_LO>();
    if (!oa || block < 16)
        mega_sync::aic_signal<C_LATENT_HI>();

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    if (oa)
        attn_v2::stage_rhs_nz<4096, 512, 64, WOA_BASE, SWA_BASE>();
    else
        attn_v2::stage_rhs_nz<1024, 128, 160, WOB_BASE_HI, SWB_BASE_HI>();

    mega_sync::aic_wait_both<L_MERGE_READY, PIPE_FIX>();
    if (oa)
        mega_sync::aic_signal<C_MERGE_LO>();
    else
        mega_sync::aic_signal<C_MERGE_HI>();

    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    if (oa) {
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        TASSIGN(x, ACT_BASE);
        TASSIGN(sx, SACT_BASE);
        attn_v2::load_group<4096, 0, C_MERGE_LO, 8>(data<F8>(args, PAYLOAD), data<E8>(args, OA_SCALES_V2));
        attn_v2::load_group<4096, 1, C_MERGE_HI, 8>(data<F8>(args, PAYLOAD), data<E8>(args, OA_SCALES_V2));
        Acc<64> acc;
        attn_v2::project_resident<4096, 512, 64, true>(x, sx, wa, sa, acc);
        using LiveAcc = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 1024>;
        LiveAcc live;
        TASSIGN(live, 0);
        {
            ProjectionPipe<8> pipe(nullptr, 0, 0);
            TPUSH<ProjectionPipe<8>, LiveAcc, ONE>(pipe, live);
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        attn_v2::stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<L_LATENT_READY, PIPE_FIX>();
        if (block < 16)
            mega_sync::aic_signal<C_LATENT_LO>();
        else
            mega_sync::aic_signal<C_LATENT_HI>();
    } else {
        mega_sync::aic_wait<C_MERGE_LO, PIPE_FIX>();
        mega_sync::aic_wait<C_MERGE_HI, PIPE_FIX>();
    }

    Mat<16, 1024> x;
    ScaleA<1024> sx;
    TASSIGN(x, ACT_BASE);
    TASSIGN(sx, SACT_BASE);
    attn_v2::load_group<1024, 0, C_LATENT_LO, 16>(data<F8>(args, QUANT), data<E8>(args, SCALES_B));
    attn_v2::load_group<1024, 1, C_LATENT_HI, 16>(data<F8>(args, QUANT), data<E8>(args, SCALES_B));
    Acc<160> acc;
    attn_v2::project_resident<1024, 128, 160, true>(x, sx, wb, sb, acc);
    ND<BF, 16, 160, 5120> out(hc_output(args) + block * 160);
    TSTORE(out, acc);
    set_ctrl(saved);
}
#endif

#if defined(__DAV_VEC__)
// Exact 20-strip in-register QNorm (eps=1e-6) + 4-pair unrolled in-register OCP MXFP8 (f32Emax=8).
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
        // Exact 20-strip vcadd order matching querySquaresVF + queryNormVF (100% bit-exact!).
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

// Fused FP32 QBPipe -> BF16 (cols 0..63 pass through, cols 64..127 BF16-rounded then RoPE'd).
template <class Raw, class Trig, class Out>
__tf__ __aicore__ inline void queryRopeDirectVF(typename Out::TileDType __out__ rotated,
                                                typename Raw::TileDType __in__ raw,
                                                typename Trig::TileDType __in__ cosine,
                                                typename Trig::TileDType __in__ sine) {
    auto* q = (__ubuf__ float*)__cce_get_tile_ptr(raw);
    auto* dst = (__ubuf__ BF*)__cce_get_tile_ptr(rotated);
    auto* cos = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto* sin = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t pair = 0; pair < 4; ++pair) {
            vector_f32 c, s, x0, x1;
            vector_bf16 b0, b1;
            vlds(c, cos, pair * 64, NORM);
            vlds(s, sin, pair * 64, NORM);
            vlds(x0, q, pair * 256, NORM);
            vlds(x1, q, pair * 256 + 128, NORM);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b0, dst, pair * 256, PK_B32, all);
            vsts(b1, dst, pair * 256 + 128, PK_B32, all);
            vlds(x0, q, pair * 256 + 64, NORM);
            vlds(x1, q, pair * 256 + 192, NORM);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x0, b0, all, PART_EVEN);
            vcvt(x1, b1, all, PART_EVEN);
            rotateTail(x0, x1, c, s, all);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b0, dst, pair * 256 + 64, PK_B32, all);
            vsts(b1, dst, pair * 256 + 192, PK_B32, all);
        }
    }
}

__aicore__ inline void preload_norm(Args args) {
    Vec<BF, 1, 1280> gain;
    Vec<uint8_t, 1, 64> codes;
    load_vec<BF, 1, 1280>(gain, 10752, data<BF>(args, Q_NORM));
    TASSIGN(codes, 14592);
    TEXPANDS(codes, uint8_t{0});
}

__aicore__ inline void run_qnorm_row(Args args, int row, uint64_t base_ctrl) {
    Vec<BF, 1, 1280> x, gain;
    Vec<int8_t, 1, 1280> packed;
    Vec<uint8_t, 1, 64> codes;
    load_vec<BF, 1, 1280>(x, 8192, data<BF>(args, Q_PROJ) + row * 1280);
    TASSIGN(gain, 10752);
    TASSIGN(packed, 13312);
    TASSIGN(codes, 14592);
    loaded();
    attn_v2::set_ctrl_safe(static_cast<uint64_t>(1) << 50);
    queryRowOcpVF<decltype(x), decltype(packed), decltype(codes)>(x.data(), gain.data(), packed.data(), codes.data());
    attn_v2::set_ctrl_safe(base_ctrl);
    computed();
    store_vec<int8_t, 1, 1280>(data<int8_t>(args, QB_X) + row * 1280, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, QB_SX) + row * 64, codes);
}

__aicore__ inline void preload_window_meta(Args args, int row) {
    Vec<int64_t, 1, 8> slots;
    Vec<BF, 1, 512> gamma;
    Vec<float, 1, 32> cos, sin;
    load_vec<int64_t, 1, 8>(slots, 3584, data<int64_t>(args, WINDOW_SLOTS));
    load_vec<BF, 1, 512>(gamma, 1024, data<BF>(args, KV_NORM));
    load_vec<float, 1, 32>(cos, 2048, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sin, 2304, data<float>(args, SINE) + row * 32);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

__aicore__ inline void publish_window_row_v2(Args args, int row) {
    Vec<int64_t, 1, 8> slots;
    TASSIGN(slots, 3584);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t slot = slots.GetValue(row);
    if (slot < 0)
        return;
    for (int r = row + 1; r < 8; ++r) {
        if (slots.GetValue(r) == slot)
            return;
    }
    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<BF, 1, 512>(kv, 0, data<BF>(args, KV_PROJ) + row * 512);
    TASSIGN(gamma, 1024);
    TASSIGN(cos, 2048);
    TASSIGN(sin, 2304);
    TASSIGN(packed, 2560);
    loaded();
    windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(
        packed.data(), kv.data(), gamma.data(), cos.data(), sin.data(), 1);
    computed();
    store_vec<uint8_t, 1, 544>(data<uint8_t>(args, WINDOW) + slot * 544, packed);
}

// Exact check whether a 32-key window slice is disjoint from all 8 newly published WINDOW_SLOTS
// (caller already issued dcci + dsb(DSB_DDR) once for both slices).
__aicore__ inline bool window_slice_clean_cached(__gm__ const int64_t* slots, __gm__ const int32_t* ids) {
    const int first = ids[0];
    const int last = ids[31];
    if (first < 0 || last < 0)
        return false;
    const bool contig = (last == first + 31);
    const int left = 128 - (first & 127);
    const bool two_page = !contig && (left < 32 && (last & 127) == 31 - left);
    if (!contig && !two_page)
        return false;
    for (int r = 0; r < 8; ++r) {
        const int64_t s = slots[r];
        if (s < 0)
            continue;
        if (contig) {
            if (s >= first && s <= last)
                return false;
        } else {
            const int p2_start = last - (31 - left);
            if ((s >= first && s < first + left) || (s >= p2_start && s <= last))
                return false;
        }
    }
    return true;
}

__aicore__ inline void check_win_slices_clean(__gm__ const int64_t* slots, __gm__ const int32_t* ids0,
                                              __gm__ const int32_t* ids1, bool& clean0, bool& clean1) {
    dcci(const_cast<__gm__ int64_t*>(slots), cache_line_t::SINGLE_CACHE_LINE);
    dcci(const_cast<__gm__ int64_t*>(slots + 7), cache_line_t::SINGLE_CACHE_LINE);
    dcci(const_cast<__gm__ int32_t*>(ids0), cache_line_t::SINGLE_CACHE_LINE);
    dcci(const_cast<__gm__ int32_t*>(ids0 + 31), cache_line_t::SINGLE_CACHE_LINE);
    dcci(const_cast<__gm__ int32_t*>(ids1), cache_line_t::SINGLE_CACHE_LINE);
    dcci(const_cast<__gm__ int32_t*>(ids1 + 31), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    clean0 = window_slice_clean_cached(slots, ids0);
    clean1 = window_slice_clean_cached(slots, ids1);
}

// Parallel V0+V1 1x128 bit-exact window gather/decode on win_owner clusters (local 4, 5).
// Committed half-0 was already prefetched into spare RAW_UB slot 2 (EV_RAW2) during WQA & comp decode!
// L_RAW_L1_FREE already released R_WIN_KV_LO/HI before decode_pair_to_l1<GATHER_KV_LO, GATHER_KV_HI> returned!
__aicore__ inline void stage_window128_v2(Args args, __gm__ int32_t* win_ids, int lane, bool clean0, bool clean1) {
    auto* win_cache = data<uint8_t>(args, WINDOW);
    auto* ids0 = win_ids + lane * attn_v2::VEC_KEYS;
    auto* ids1 = win_ids + attn_v2::KEY_HALF + lane * attn_v2::VEC_KEYS;
    if (!clean0) {
        mega_sync::aiv_wait<V_WINDOW_ROWS, PIPE_MTE2>();
        gather::window_half(win_cache, ids0, 2);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW2));
    }
    if (clean0 && !clean1)
        mega_sync::aiv_wait<V_WINDOW_ROWS, PIPE_MTE2>();
    gather::window_half(win_cache, ids1, 1);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW1));
    attn_v2::decode_pair_to_l1<R_WIN_KV_LO, R_WIN_KV_HI, -1, true, 2, 1>(false, lane);
    set_intra_block(PIPE_MTE3, L_WIN_KV_STAGED);
    if (clean0 && clean1)
        mega_sync::aiv_wait<V_WINDOW_ROWS, PIPE_MTE3>();
}

__aicore__ inline void vector_layer(Args args, int block) {
    const int lane = get_sub_block_id(args);
    const int v = block * 2 + lane;
    const int tok = attn_v2::token_of(block);
    const int cidx = attn_v2::comp_idx_of(block);
    const bool oa = attn_v2::oa_owner(block);
    const bool has_win = win_owner(block);
    const int qbc = qb_col(block);
    const bool tail = (qbc % 512) == 384;
    const bool writer = (lane == 1) && window_writer(block);
    const bool normer = (lane == 1) && norm_owner(block);

    // Phase 0. Mesh AllReduce + HC update + RMSNorm/Quant (signals L_RESIDUAL_READY & L_NORM_READY to all 32 Cubes).
    auto* mix = data<float>(args, MOE_MIX);
    mesh_normalize_tickets<0, 32, 0, 32, L_RESIDUAL_READY, L_NORM_READY>(
        args, v, 8, mix, mix + 64, mix + 128, nullptr, true);
#ifdef PAIRED_REUSE
    // Hidden-state RMS is consumed by Sinkhorn after V_JOINT_STATS.
    // Release QKV first and overlap this reduction with Cube projection.
    if (v == 0)
        compute_inv_rms(args, 8);
#endif
    // Drain prior normalize() UB stores/reads before front reuses UB.
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

    const uint64_t ctrl0 = sbitset0(get_ctrl(), 60);
    const uint64_t ctrl1 = sbitset1(ctrl0, 60);

    // Pre-arrive V_WINDOW_ROWS on the 56 non-writer AIVs.
    if (!writer)
        mega_sync::aiv_signal<V_WINDOW_ROWS>();
    if (writer)
        preload_window_meta(args, window_writer_row(block));
    else if (normer)
        preload_norm(args);
    else if (lane == 0 && tail) {
        Vec<float, 8, 32> cos_v, sin_v;
        load_vec<float, 8, 32>(cos_v, 20480, data<float>(args, COSINE));
        load_vec<float, 8, 32>(sin_v, 22528, data<float>(args, SINE));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    // Gather compressed KV rows into high UB [157696..209920) while Cubes run WQA/WKV/HC.
    // Signal EV_RAW0 immediately after half 0 so half-0 FP4 dequant overlaps with half-1 DMA and WQA!
    // On the 16 critical-path normer/writer V1s, defer half 1 behind QNorm/WindowPublish so PIPE_MTE2
    // is drained when Q_PROJ/KV_PROJ arrives, then hide half 1 behind half-0 decode and WQB!
    // On the 8 dedicated win_owner clusters (local 4, 5), prefetch committed window half 0 into
    // spare RAW_UB slot 2 (EV_RAW2) overlapped with WQA & compressed KV decode!
    auto* comp_ids = data<int32_t>(args, COMPRESSED_INDICES) + tok * gather::row_stride(args, COMPRESSED_INDICES)
                     + cidx * attn_v2::TILE_KEYS;
    auto* win_ids = data<int32_t>(args, WINDOW_INDICES) + tok * gather::row_stride(args, WINDOW_INDICES);
    gather::gather_half(data<uint8_t>(args, COMPRESSED), comp_ids + lane * attn_v2::VEC_KEYS, true, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW0));
    if (!(lane == 1 && (normer || writer))) {
        gather::gather_half(data<uint8_t>(args, COMPRESSED), comp_ids + attn_v2::KEY_HALF + lane * attn_v2::VEC_KEYS,
                            true, 1);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW1));
    }
    bool win_clean0 = false, win_clean1 = false;
    if (has_win) {
        check_win_slices_clean(data<int64_t>(args, WINDOW_SLOTS), win_ids + lane * attn_v2::VEC_KEYS,
                               win_ids + attn_v2::KEY_HALF + lane * attn_v2::VEC_KEYS, win_clean0, win_clean1);
        if (win_clean0) {
            gather::window_half(data<uint8_t>(args, WINDOW), win_ids + lane * attn_v2::VEC_KEYS, 2);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW2));
        }
    }

    // V1 runs 8-row QNorm (norm_owner) and 8-row window publish (window_writer) right after C_ALL_RAW.
    if (lane == 1 && (normer || writer)) {
        wait_intra_block(PIPE_MTE2, L_ALL_RAW_V1);
        if (normer) {
            run_qnorm_row(args, tok, ctrl0);
            set_intra_block(PIPE_MTE3, L_QBNORM_READY);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        } else {
            publish_window_row_v2(args, window_writer_row(block));
            mega_sync::aiv_signal<V_WINDOW_ROWS>();
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        }
        gather::gather_half(data<uint8_t>(args, COMPRESSED), comp_ids + attn_v2::KEY_HALF + lane * attn_v2::VEC_KEYS,
                            true, 1);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(gather::EV_RAW1));
    }

    // Decode half-0 compressed KV into UB overlapped with WQA & half-1 DMA; wait L_RAW_L1_FREE only before L1 TINSERT!
    attn_v2::set_ctrl_safe(ctrl1);
    attn_v2::decode_pair_to_l1<GATHER_KV_LO, GATHER_KV_HI, L_RAW_L1_FREE, true, 0, 1>(true, lane);

    // V0 runs fused query_rope on the 8 tail blocks (local 6, 7), then signals L_QUERY_READY.
    // On the 8 dedicated win_owner clusters (local 4, 5), both V0 and V1 signal L_QUERY_READY
    // immediately and finish the 128-key window (half-0 already prefetched in RAW_UB slot 2!) overlapped with WQB!
    if (lane == 0 && tail) {
        attn_v2::set_ctrl_safe(ctrl0);
        QBPipe pipe(nullptr, 0, 0);
        Vec<float, 8, 128> raw;
        Vec<BF, 8, 128> rounded;
        Vec<float, 8, 32> cos_v, sin_v;
        TASSIGN(rounded, 16384);
        TASSIGN(cos_v, 20480);
        TASSIGN(sin_v, 22528);
        TPOP<QBPipe, decltype(raw), ONE>(pipe, raw);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        queryRopeDirectVF<decltype(raw), decltype(cos_v), decltype(rounded)>(
            rounded.data(), raw.data(), cos_v.data(), sin_v.data());
        TFREE<QBPipe, ONE>(pipe);
        computed();
        store_vec<BF, 8, 128, 4096>(data<BF>(args, QUERY) + qbc, rounded);
        attn_v2::set_ctrl_safe(ctrl1);
    }
    set_intra_block(PIPE_MTE3, L_QUERY_READY);
    if (has_win) {
        stage_window128_v2(args, win_ids, lane, win_clean0, win_clean1);
    } else {
        mega_sync::aiv_wait<V_WINDOW_ROWS, PIPE_MTE3>();
    }

    // Phase 2. Parallel Softmax: V0 runs compressed softmax128; V1 on win_owner runs bit-exact window softmax128.
    auto* stats_base = data<float>(args, STATS_V2);
    if (lane == 0) {
        attn_v2::publish_softmax128_compact<attn_v2::SA_P_L1, L_SCORE_READY, L_P_READY>(
            comp_ids, stats_base + (tok * SPLITS + 1 + cidx) * STAT_RECORD);
    } else if (has_win) {
        attn_v2::publish_softmax128_compact<attn_v2::SA_WIN_P_L1, L_SCORE_READY, L_P_READY>(
            win_ids, stats_base + (tok * SPLITS) * STAT_RECORD);
    }
    mega_sync::aiv_signal<V_JOINT_STATS>();

    // Phase 3. 64-AIV contiguous (token, head) Merge (5 splits/token, overlapped with Cube PV!).
    const int row = tok;
    const int head = (block & 6) + lane;
    Vec<float, 1, 8> sink;
    Vec<float, 1, 32> cos_v, sin_v;
    Vec<float, 2, 64> factors;
    TASSIGN(sink, attn_v2::M_SINK_UB);
    TASSIGN(cos_v, attn_v2::M_COS_UB);
    TASSIGN(sin_v, attn_v2::M_SIN_UB);
    TASSIGN(factors, attn_v2::M_FACTORS_UB);
    {
        ND<float, 1, 8> gsink(data<float>(args, SINK));
        ND<float, 1, 32> gcos(data<float>(args, COSINE) + row * 32);
        ND<float, 1, 32> gsin(data<float>(args, SINE) + row * 32);
        TLOAD(sink, gsink);
        TLOAD(cos_v, gcos);
        TLOAD(sin_v, gsin);
    }
    mega_sync::aiv_wait<V_JOINT_STATS, PIPE_MTE2>();
    Vec<float, SPLITS, STAT_RECORD> stat_rec;
    TASSIGN(stat_rec, attn_v2::M_STAT_M_UB);
    {
        ND<float, SPLITS, STAT_RECORD> gm_st(stats_base + row * SPLITS * STAT_RECORD);
        TLOAD(stat_rec, gm_st);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    attn_v2::jointFactors_vf<SPLITS, true, decltype(stat_rec), decltype(stat_rec), decltype(sink), decltype(factors)>(
        stat_rec.data(), stat_rec.data(), sink.data(), factors.data(), head);

    wait_intra_block(PIPE_MTE2, L_PARTS_READY);
    Vec<float, SPLITS, 512> numerators;
    TASSIGN(numerators, attn_v2::M_PARTS_UB);
    {
        using NumGm = GlobalTensor<float, Shape<1, 1, 1, SPLITS, 512>,
                                   pto::Stride<SPLITS * SPLIT_STRIDE, SPLITS * SPLIT_STRIDE, SPLITS * SPLIT_STRIDE,
                                               SPLIT_STRIDE, 1>>;
        NumGm gm_num(data<float>(args, PARTS_V2) + row * SPLITS * SPLIT_STRIDE + head * 512);
        TLOAD(numerators, gm_num);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    Vec<int8_t, 1, 512> pay;
    Vec<uint8_t, 1, 64> exp_rec;
    TASSIGN(pay, attn_v2::M_PACK_UB);
    TASSIGN(exp_rec, attn_v2::M_EXP_UB);
    TEXPANDS(exp_rec, uint8_t{0});
    attn_v2::set_ctrl_safe(static_cast<uint64_t>(1) << 50);
    attn_v2::mergeRopeQuant512_vf<SPLITS, decltype(factors), decltype(numerators), decltype(cos_v),
                                  decltype(pay), decltype(exp_rec)>(
        factors.data(), numerators.data(), cos_v.data(), sin_v.data(), pay.data(), exp_rec.data());
    attn_v2::set_ctrl_safe(ctrl1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    {
        ND<int8_t, 1, 512> out_pay(data<int8_t>(args, PAYLOAD) + row * 4096 + head * 512);
        ND<uint8_t, 1, 64> out_sc(data<uint8_t>(args, OA_SCALES_V2) + (head * 8 + row) * 64);
        TSTORE(out_pay, pay);
        TSTORE(out_sc, exp_rec);
    }
    set_intra_block(PIPE_MTE3, L_MERGE_READY);

    // Phase 4. V0 on 16 OA clusters quantizes O-A; V0 on 4 non-OA hc_owner clusters runs Sinkhorn overlapped with O-A/O-B!
    if (lane == 0 && oa) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        ProjectionPipe<8> pipe(nullptr, 0, 0);
        Vec<float, 8, 64> acc;
        TPOP<ProjectionPipe<8>, decltype(acc), ONE>(pipe, acc);
        Vec<int8_t, 16, 64> q_out;
        Vec<uint8_t, 1, 32> sc_out;
        TASSIGN(q_out, attn_v2::M_PACK_UB);
        TASSIGN(sc_out, attn_v2::M_EXP_UB);
        attn_v2::set_ctrl_safe(static_cast<uint64_t>(1) << 50);
        attn_v2::encodeOcp8x64_vf<decltype(acc), decltype(q_out), decltype(sc_out)>(
            acc.data(), q_out.data(), sc_out.data());
        attn_v2::set_ctrl_safe(ctrl1);
        TFREE<ProjectionPipe<8>, ONE>(pipe);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const int tile = attn_v2::oa_tile(block);
        ND<int8_t, 16, 64, 1024> gm_q(data<int8_t>(args, QUANT) + tile * 64);
        ND<uint8_t, 1, 32> gm_sc(data<uint8_t>(args, SCALES_B) + tile * 32);
        TSTORE(gm_q, q_out);
        TSTORE(gm_sc, sc_out);
        set_intra_block(PIPE_MTE3, L_LATENT_READY);
    } else if (lane == 0 && hc_owner(block)) {
        // MIXES (4 bit-exact K5120 splits) were published before C_ALL_QUERIES.
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        attn_v2::set_ctrl_safe(ctrl0);
        packed_sinkhorn<4>(args, (block >> 3) * 4);
    }
    attn_v2::set_ctrl_safe(ctrl0);
}
#endif
} // namespace reuse_v2

// =================================================================================================
// Clean fallback path for K=5 and partial-batch (active != 8)
// =================================================================================================
#if defined(__DAV_CUBE__)
constexpr int QKV_X_BASE = 337920;
constexpr int QB_X_BASE = 172032;
constexpr int HC_SCRATCH = 192 * 1024;
constexpr int HC_PRELOAD = HC_SCRATCH + HC_WEIGHT_BASE;
static_assert(5120 * 64 + 160 * 64 == QKV_X_BASE && QKV_X_BASE + 16 * (5120 + 160) <= 512 * 1024);
static_assert(1280 * 128 + 40 * 128 <= QB_X_BASE && QB_X_BASE + 16 * (1280 + 40) <= 512 * 1024);
static_assert(QB_X_BASE + 16 * (1280 + 40) <= HC_SCRATCH && HC_SCRATCH <= GATHER_KV_LO);
static_assert(HC_PRELOAD + 4 * HC_WEIGHT_BYTES <= 512 * 1024);
static_assert(QB_X_BASE + 16 * (1280 + 40) <= gather::WINDOW_KV_LO);

template <int K, int N, int Width, int WeightBase = 0>
__aicore__ inline void preload(Args args, Arg weight, Arg scale, int panel) {
    Mat<K, N> w;
    ScaleB<K, N> sw;
    TASSIGN(w, WeightBase);
    TASSIGN(sw, WeightBase + K * N);
    load_panel<K, N, Width>(w, sw, data<F8>(args, weight), data<E8>(args, scale), panel);
}

template <int FullK, int K, int N, int Base, class Pipe, int WeightBase = 0, bool WaitPreloadEv2 = false>
__aicore__ inline void project_panel(Args args, int worker, Field input, Field scales) {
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
    Acc<N> acc;
    project<FullK, K, N>(x, sx, w, sw, acc, true);
    Pipe pipe(nullptr, 0, 0);
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    TPUSH<Pipe, LiveAcc, ONE>(pipe, live);
}

__aicore__ inline void reuse_cube_fallback(Args args, int worker, int active) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    HcAcc acc(active);
    TASSIGN(acc, 0);
    if (worker < 28) {
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        if (worker < 20)
            preload<5120, 64, 1280>(args, WQA, SQA, worker);
        else
            preload<5120, 64, 512>(args, WKV, SKV, worker - 20);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_NORM_READY, PIPE_MTE2>();
        project_panel<5120, 512, 64, QKV_X_BASE, ProjectionPipe<8>, 0, true>(args, worker, X, SX);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        mega_sync::aic_signal_both<ATTN_LOCAL_QKV_L1_FREE, PIPE_MTE1>();
        preload<1280, 128, 4096>(args, WQB, SQB, worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        project_panel<1280, 256, 128, QB_X_BASE, QBPipe, 0, true>(args, worker, QB_X, QB_SX);
        mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, ATTN_LOCAL_HC_READY, false, true>();
    } else {
        preload<1280, 128, 4096>(args, WQB, SQB, worker);
        if (active > 0)
            preload_hc<0, 4, HC_PRELOAD>(args, worker - 28);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_RESIDUAL_READY, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (active > 0) {
            hc_slice<HC_PRELOAD, HC_SCRATCH>(args, worker - 28, active, acc, 0, 4, false);
            hc_slice<-1, HC_SCRATCH>(args, worker - 28, active, acc, 4, 10, true);
        }
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, ATTN_LOCAL_HC_READY, false, true>();
        mega_sync::aic_signal_both<ATTN_LOCAL_QKV_L1_FREE, PIPE_MTE1>();
        if (active > 0) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
        mega_sync::aic_wait_aiv0<ATTN_LOCAL_QBNORM_READY, PIPE_MTE2>();
        project_panel<1280, 256, 128, QB_X_BASE, QBPipe, 0, false>(args, worker, QB_X, QB_SX);
        mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    set_ctrl(saved);
}
#endif

#if defined(__DAV_VEC__)
template <int N, class Pipe>
__aicore__ inline void pop_projection(Vec<BF, 8, N>& rounded) {
    Pipe pipe(nullptr, 0, 0);
    Vec<float, 8, N> acc;
    TPOP<Pipe, decltype(acc), ONE>(pipe, acc);
    TASSIGN(rounded, 16384);
    TCVT(rounded, acc, RoundMode::CAST_RINT, SaturationMode::OFF);
    TFREE<Pipe, ONE>(pipe);
}

__aicore__ inline void store_qkv(Args args, int worker, int active) {
    Vec<BF, 8, 64> rounded;
    pop_projection<64, ProjectionPipe<8>>(rounded);
    if (worker < 20) {
        Vec<float, 1, 16> sums;
        TASSIGN(sums, 18432);
        querySquaresVF<decltype(rounded), decltype(sums)>(sums.data(), rounded.data(), active);
        computed();
        store_vec<BF, 8, 64, 1280>(data<BF>(args, Q_PROJ) + worker * 64, rounded);
        store_vec<float, 1, 16>(data<float>(args, Q_SQ) + worker * 16, sums);
    } else {
        computed();
        store_vec<BF, 8, 64, 512>(data<BF>(args, KV_PROJ) + (worker - 20) * 64, rounded);
    }
}

__aicore__ inline void query_norm_quant(Args args, int strip, int active) {
    const int col = strip * 128;
    Vec<BF, 16, 128> source, normalized;
    Vec<float, 20, 16> sums;
    Vec<BF, 1, 128> gamma;
    TASSIGN(source, 0);
    if (active > 0) {
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, -1, 128> live(active);
        TASSIGN(live, 0);
        load_rows<BF, 128, 1280>(live, data<BF>(args, Q_PROJ) + col, active);
    }
    load_vec<float, 20, 16>(sums, 4096, data<float>(args, Q_SQ));
    load_vec<BF, 1, 128>(gamma, 5632, data<BF>(args, Q_NORM) + col);
    TASSIGN(normalized, 6144);
    loaded();
    queryNormVF<decltype(source), decltype(sums), decltype(gamma)>(
        normalized.data(), source.data(), sums.data(), gamma.data(), active);
    quantize_norm<1280, 6144>(args, col, QB_X, QB_SX);
}

__aicore__ inline void publish_window_row(Args args, int row, int active) {
    Vec<int64_t, 1, 8> slots;
    load_vec<int64_t, 1, 8>(slots, 3584, data<int64_t>(args, WINDOW_SLOTS));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t slot = slots.GetValue(row);
    if (slot < 0)
        return;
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

__aicore__ inline void reuse_vector_fallback(Args args, int worker, int active) {
    const int lane = get_sub_block_id(args);
    auto mix = data<float>(args, MOE_MIX);
    mesh_normalize_tickets<28, 32, 0, 28, ATTN_LOCAL_RESIDUAL_READY, ATTN_LOCAL_NORM_READY>(
        args, worker * 2 + lane, active, mix, mix + 64, mix + 128);

    static_assert(gather::RAW_UB >= 34304);
    const bool paired = dspark::WIDTH == 7 && pair_windows(active, 32);
    const int part = dspark::WIDTH == 5 ? worker : first_partition(worker, paired);
    const bool has_part = worker < active * PART_COUNT;
    const bool is_window_part = has_part && part % PART_COUNT == 0;
    const bool dual = has_window(worker, paired);
    if (has_part && !is_window_part)
        gather::gather_compressed(args, part, lane);

    if (lane == 0 && worker < 20) {
        mega_sync::aiv_signal<ATTN_AIV_KV_DONE>();
        store_qkv(args, worker, active);
        mega_sync::aiv_signal<ATTN_AIV_QA_DONE>();
    } else if (lane == 0 && worker < 28) {
        mega_sync::aiv_signal<ATTN_AIV_QA_DONE>();
        store_qkv(args, worker, active);
        mega_sync::aiv_signal<ATTN_AIV_KV_DONE>();
    } else {
        mega_sync::aiv_signal<ATTN_AIV_QA_DONE>();
        mega_sync::aiv_signal<ATTN_AIV_KV_DONE>();
    }

    if (lane == 0 && worker < 10) {
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE2>();
        query_norm_quant(args, worker, active);
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        mega_sync::aiv_wait<ATTN_AIV_KV_DONE, PIPE_MTE3>();
    } else if (lane == 1 && worker < active) {
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        mega_sync::aiv_wait<ATTN_AIV_KV_DONE, PIPE_MTE2>();
        publish_window_row(args, worker, active);
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE3>();
    } else {
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
        mega_sync::aiv_wait<ATTN_AIV_QA_DONE, PIPE_MTE3>();
        mega_sync::aiv_wait<ATTN_AIV_KV_DONE, PIPE_MTE3>();
    }
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QBNORM_DONE, ATTN_LOCAL_QBNORM_READY>(lane == 0);

    wait_intra_block(PIPE_MTE3, ATTN_LOCAL_QKV_L1_FREE);
    if (dual) {
        attn_v2::set_ctrl_safe(sbitset1(get_ctrl(), 60));
        gather::prepare_kv(args, part, lane);
        mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE2>();
        gather::prepare_kv<true>(args, part / PART_COUNT * PART_COUNT, lane);
        attn_v2::set_ctrl_safe(sbitset0(get_ctrl(), 60));
    } else if (has_part) {
        if (is_window_part)
            mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE2>();
        attn_v2::set_ctrl_safe(sbitset1(get_ctrl(), 60));
        gather::prepare_kv(args, part, lane);
        attn_v2::set_ctrl_safe(sbitset0(get_ctrl(), 60));
        if (!is_window_part)
            mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE3>();
    } else {
        mega_sync::aiv_wait<ATTN_AIV_WINDOW_DONE, PIPE_MTE3>();
    }
    set_intra_block(PIPE_MTE3, ATTN_LOCAL_KV_STAGED);

    if (lane == 0) {
        if (dual || has_part) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
        query_rope(args, worker);
    }
    mega_sync::aiv_signal<ATTN_AIV_QUERY_DONE>();
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QUERY_DONE, ATTN_LOCAL_QUERY_READY>(lane == 0);
}

struct OASinkhorn {
    __aicore__ static inline void run(Args args, int worker, int) {
        wait_intra_block(PIPE_MTE2, ATTN_LOCAL_HC_READY);
        if (worker < 4) {
            const auto saved = get_ctrl();
            attn_v2::set_ctrl_safe(sbitset0(saved, 60));
            packed_sinkhorn<4>(args, worker * 4);
            attn_v2::set_ctrl_safe(saved);
        }
    }
};
#endif
} // namespace

#ifndef PAIRED_REUSE
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int active = static_cast<int>(args[TOKENS]);
#if defined(__DAV_CUBE__)
    if constexpr (dspark::WIDTH == 7) {
        if (active == 8) {
            reuse_v2::cube_layer(args, worker);
            pipe_barrier(PIPE_ALL);
            return;
        }
    }
    reuse_cube_fallback(args, worker, active);
    if constexpr (dspark::WIDTH == 7)
        cube<8, true>(args, worker, 32, 2, data<float>(args, PARTS), hc_output(args));
    else
        cube<8, true>(args, worker, 32, 2);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    if constexpr (dspark::WIDTH == 7) {
        if (active == 8) {
            reuse_v2::vector_layer(args, worker);
            pipe_barrier(PIPE_ALL);
            return;
        }
    }
    reuse_vector_fallback(args, worker, active);
    attn_v2::set_ctrl_safe(sbitset1(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    vector_project<NoIdleGather, true, 8, OASinkhorn>(args, worker, 32);
#endif
    pipe_barrier(PIPE_ALL);
}
#endif
