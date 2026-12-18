// Copyright (c) PyPTO Contributors.
// Dedicated fused 32-cluster full-occupancy MIX routed gate/up + SYNCALL<Mix> + down-projection kernel
// for DeepSeek-V4.1-Flash Low-Latency Decode on Ascend 950DT (A5).
//
// Features (bit-exact reference numerics, full serving ABI preserved):
//   * Template parameter KPair=false: preserves standard routed gate/up layout
//   * Template parameter KPair=true : K-paired DMA (40->20 loads) + N256 K256 TINSERT (40->20)
//   * 4-stage gate/up L1 ring (per-K128 READY on KPair=false/N320; 2-stage K256 on N256 KPair=true)
//   * LoadAhead=2 register-only VSELR FP4->FP8 NZ unpack (exact signed-zero 0x80 preservation)
//   * Single-FIX N320 lane=1 [16,192] + native hardware VCGMAX.f32 TQUANT<1, OcpMxFp8E4M3> + TX2ZZ
//   * Overlapped shared down-projection (4 TLOADs, exact 5xK64 MX) + slot-0 NN L1 preload in gate/up tail
//   * Down-projection j=0,1 raw packets (20,480 B/lane) primed in retired UB before SwiGLU + SYNCALL<Mix>
//   * Direct FIX DualModeSplitM down-projection batch retire for E<=4 ([5,8,160] FP32 = 25,600 B/lane)
//   * Exact ascending shared + compact-slot add(total, mul(acc, coeff)), no FMA, single BF16 RINT

#pragma once

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;

namespace mk2_fused {

using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;
using BF16 = bfloat16_t;

enum ArgIdx {
    ARG_X = 0,
    ARG_SX = 1,
    ARG_W13 = 2,
    ARG_S13 = 3,
    ARG_W2 = 4,
    ARG_S2 = 5,
    ARG_IDS = 6,
    ARG_COUNT = 7,
    ARG_COEFF = 8,
    ARG_SHARED_X = 9,
    ARG_SHARED_SX = 10,
    ARG_SHARED_W = 11,
    ARG_SHARED_SW = 12,
    ARG_PAYLOAD = 13,
    ARG_BACKING = 14,
    ARG_PARTIAL = 15,
    ARG_WIRE_ROW = 16,
};

constexpr int T_PAD = 16;
constexpr int HALF_M = 8;
constexpr int D = 5120;
constexpr int W2_K = 2304;
constexpr int MX_GROUP = 32;
constexpr int SHARED_W2_K = 320;
constexpr int W2_N = 160;
constexpr int W2_PANELS = 32;
constexpr int W2_PACKET = 256;
constexpr int W2_PACKETS = 9;
constexpr int W2_LANE_BYTES = 10240;     // 160 * 128 / 2
constexpr int W2_EXPANDED_BYTES = 20608; // 4 * (160 * 32 + 32)
constexpr int W2_L1_SLOT = 40960;        // 160 * 256
constexpr int W2_L1_STAGES = 6;
constexpr int W2_RAW_SLOTS = 6;
constexpr int W2_RESULT_SLOT = 5120;     // 8 * 160 * 4 per AIV (DualModeSplitM)

constexpr int W13_K128 = 128;
constexpr int W13_K256 = 256;
constexpr int W13_K64 = 64;
constexpr int W13_N320 = 320;
constexpr int W13_N256 = 256;
constexpr int W13_FRACTAL_BYTES = 256;
constexpr int64_t W13_EXPERT_BYTES = 11796480LL; // 36 * 2 * 2560 * 64
constexpr int64_t W13_LANE_BYTES = W13_EXPERT_BYTES / 2;
constexpr int64_t W13_K128_ROW_BYTES = (int64_t)W2_K * (W13_K128 / 2); // 147,456
constexpr int64_t W13_KPAIR_ROW_BYTES = (int64_t)W2_K * W13_K128;      // 294,912
constexpr int64_t S13_EXPERT_STRIDE = 737280LL;  // 160 * 4608
constexpr int64_t S2_EXPERT_STRIDE = 368640LL;   // 72 * 5120
constexpr int64_t W2_EXPERT_BYTES = (int64_t)W2_PANELS * W2_PACKETS * 2 * W2_LANE_BYTES;

// Intra-block event IDs (all < 16; lane 1 adds +16 -> < 32).
constexpr int LANE_OFF = 16;
constexpr int CUBE_INIT = 14;

// Phase 1 (gate/up) intra-block events
constexpr int W13_READY = 0;      // 0..3 (+16 -> 16..19)
constexpr int W13_FREE = 4;       // 4..7 (+16 -> 20..23)
constexpr int W13_RES_READY = 8;  // 8 (+16 -> 24)
constexpr int W13_RES_FREE = 9;   // 9 (+16 -> 25)

// Phase 2 (down-projection) intra-block events (after SYNCALL<Mix>, Phase 1 events fully drained)
constexpr int W2_READY = 0;       // 0..5 (+16 -> 16..21)
constexpr int W2_FREE = 6;        // 6..11 (+16 -> 22..27)
constexpr int W2_RES_SHARED = 12; // 12 (+16 -> 28)
constexpr int W2_RES_EVEN = 13;   // 13 (+16 -> 29)
constexpr int W2_RES_ODD = 14;    // 14 (+16 -> 30)
constexpr int W2_RES_FREE = 15;   // 15 (+16 -> 31)

// AIC L1 addresses (512 KiB = 524,288 B)
constexpr uint64_t W13_L1_WEIGHT_BASE = 0;       // max 327,680 B (4*2*40960 or 2*2*65536)
constexpr uint64_t W13_L1_X = 327680;            // 81,920 B ([16, 5120] FP8)
constexpr uint64_t W13_L1_SX = 409600;           // 2,560 B  ([16, 160] MX_A_ZZ)
constexpr uint64_t W13_L1_SG = 412160;           // 51,200 B ([160, 320] MX_B_NN)
constexpr uint64_t W13_L1_SU = 463360;           // 51,200 B ([160, 320] MX_B_NN) -> end 514,560 <= 524,288

// Phase 1.5 (shared down-projection in retired Phase 1 L1, before SYNCALL<Mix>)
constexpr uint64_t SW2_L1_X = 0;                 // 5,120 B
constexpr uint64_t SW2_L1_SX = 5120;             // 160 B
constexpr uint64_t SW2_L1_W = 5632;              // 51,200 B (512B aligned)
constexpr uint64_t SW2_L1_SW = 56832;            // 1,600 B -> end 58,432

// Phase 2 (down-projection L1 addresses)
constexpr uint64_t W2_L1_WEIGHT_BASE = 0;        // 245,760 B (6 * 40,960)
constexpr uint64_t W2_L1_A_BASE = 245760;        // 2 * 36,864 = 73,728 -> end 319,488
constexpr uint64_t W2_L1_SB_BASE = 320000;       // 2 * 11,520 = 23,040 -> end 343,040 (slot0 preloaded at 320,000)
constexpr uint64_t W2_L1_SA_BASE = 343040;       // 2 * 1,152  = 2,304  -> end 345,344 <= 524,288

// AIC L0C addresses (256 KiB)
constexpr uint64_t W13_L0C_GATE = 0;             // 20,480 B (max [16, 320] FP32)
constexpr uint64_t W13_L0C_UP = 20480;           // 20,480 B
constexpr uint64_t SW2_L0C_ACC = 20480;          // 10,240 B ([16, 160] FP32 -- survives SYNCALL)
constexpr uint64_t W2_L0C_BASE = 0;              // 2 * 10,240 B (banks 0, 1: 0 and 10,240)

// AIV UB addresses (240 KiB = 245,760 B)
constexpr uint64_t LUT_HIGH_UB = 245248;         // 256 B
constexpr uint64_t LUT_LOW_UB = 245504;          // 256 B -> end 245,760

// Phase 1 AIV UB layout (K128 / N320 mode):
//   [0 .. 81,920)       : raw[0..3] (4*20480 or 2*40960) -- j=0,1 down-proj prime writes [0..20,480) after loop
//   [81,920 .. 164,480) : dec[0..1] (2*41280)
//   [164,480 .. 189,056): gate+up FIX result (2*12288)
//   [189,056 .. 225,000): epilogue scratch (never touches [0..20,480))
constexpr uint64_t W13_RAW_UB = 0;
constexpr uint64_t W13_DEC_K128_UB = 81920;
constexpr uint64_t W13_RES_K128_UB = 164480;     // 2 * 12,288 = 24,576 -> end 189,056
constexpr uint64_t W13_EPI_K128_UB = 189056;

// Phase 1 AIV UB layout (KPair N256 K256 mode):
//   [0 .. 65,536)       : raw[0..1] (2*32768) -- j=0,1 down-proj prime writes [0..20,480) after loop
//   [65,536 .. 197,120) : dec_k256[0..1] (2*65792) -- dead before epilogue
//   [197,120 .. 213,504): gate+up FIX result (2*8192)
//   [65,536 .. 95,000)  : epilogue scratch (reuses dead dec_k256, never touches [0..20,480))
constexpr uint64_t W13_DEC_K256_UB = 65536;
constexpr uint64_t W13_RES_K256_UB = 197120;
constexpr uint64_t W13_EPI_K256_UB = 65536;

// Phase 2 AIV UB layout (after SYNCALL<Mix>):
//   [0 .. 61,440)       : down-proj raw[0..5] (6*10240) -- [0..20,480) already primed
//   [61,440 .. 102,656) : down-proj dec[0..1] (2*20608)
//   [102,656 .. 118,016): partials [3, 8, 160] FP32 (shared + even/odd ping-pong = 15,360 B)
//   [118,016 .. 130,816): total (5120) + weighted (5120) + bf16 (2560)
//   [244,992 .. 245,248): preloaded coeff[0..7] (8*32 = 256 B, disjoint from Phase 1 and Phase 2 buffers)
constexpr uint64_t W2_RAW_UB = 0;
constexpr uint64_t W2_DEC_UB = 61440;
constexpr uint64_t W2_PARTIALS_UB = 102656;
constexpr uint64_t W2_TOTAL_UB = 118016;
constexpr uint64_t W2_WEIGHTED_UB = 123136;
constexpr uint64_t W2_BF16_UB = 128256;
constexpr int MaxRoutedSlots = 40;
constexpr uint64_t W2_COEFF_UB = LUT_HIGH_UB - MaxRoutedSlots * 32;
static_assert(W2_COEFF_UB >= W2_BF16_UB + HALF_M * W2_N * sizeof(BF16));

template <typename T>
__aicore__ inline __gm__ T* ptr_of(__gm__ int64_t* args, int idx) {
    auto* t = reinterpret_cast<__gm__ Tensor*>(args[idx]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}

__aicore__ inline int64_t stride0_of(__gm__ int64_t* args, int idx) {
    return reinterpret_cast<__gm__ Tensor*>(args[idx])->strides[0];
}

__aicore__ inline void panel_geometry(int used, int& panels, int& large_panels) {
    if (used == 4) {
        panels = 8;
        large_panels = 4;
    } else {
        panels = 9;
        large_panels = 0;
    }
}

// ============================================================================
// AIC SIDE
// ============================================================================
#if defined(__DAV_CUBE__)

template <int N, int Stages, int KStep>
__aicore__ inline void aic_w13_panel(
    __gm__ E8* s13_base, int expert, int col, bool has_more_jobs, uint64_t res_ub, int res_slot_bytes
) {
    constexpr int KGroups = D / MX_GROUP; // 160
    constexpr int Steps = D / KStep;      // 40 (K128) or 20 (K256)
    constexpr int Subs = KStep / W13_K64; // 2 or 4
    constexpr int WeightSlotBytes = KStep * N;

    using MatX = Tile<TileType::Mat, F8, T_PAD, D, BLayout::ColMajor, T_PAD, D, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, KGroups, BLayout::RowMajor, T_PAD, KGroups, SLayout::RowMajor, 32>;
    using MatSB = Tile<TileType::Mat, E8, KGroups, N, BLayout::ColMajor, KGroups, N, SLayout::ColMajor, 32>;
    using MatW = Tile<TileType::Mat, F8, KStep, N, BLayout::ColMajor, KStep, N, SLayout::RowMajor, 512>;
    using LeftA = Tile<TileType::Left, F8, T_PAD, W13_K64, BLayout::ColMajor, T_PAD, W13_K64, SLayout::RowMajor, 512>;
    using ScaleA = Tile<TileType::ScaleLeft, E8, T_PAD, 2, BLayout::RowMajor, T_PAD, 2, SLayout::RowMajor, 32>;
    using RightB = Tile<TileType::Right, F8, W13_K64, N, BLayout::RowMajor, W13_K64, N, SLayout::ColMajor, 512>;
    using ScaleB = Tile<TileType::ScaleRight, E8, 2, N, BLayout::ColMajor, 2, N, SLayout::ColMajor, 32>;
    using AccT = Tile<TileType::Acc, float, T_PAD, N, BLayout::ColMajor, T_PAD, N, SLayout::RowMajor, 1024>;

    MatX mat_x; TASSIGN(mat_x, W13_L1_X);
    MatSX mat_sx; TASSIGN(mat_sx, W13_L1_SX);
    MatSB mat_sg; TASSIGN(mat_sg, W13_L1_SG);
    MatSB mat_su; TASSIGN(mat_su, W13_L1_SU);

    // Load gate + up MX_B_NN scales for this expert & panel
    using GmSB = GlobalTensor<E8, TileShape2D<E8, KGroups, N, pto::Layout::MX_B_NN>,
                              BaseShape2D<E8, KGroups, N, pto::Layout::MX_B_NN>, pto::Layout::MX_B_NN>;
    GmSB gm_sg(s13_base + (int64_t)expert * S13_EXPERT_STRIDE + (int64_t)col * KGroups);
    GmSB gm_su(s13_base + (int64_t)expert * S13_EXPERT_STRIDE + (int64_t)(W2_K + col) * KGroups);
    TLOAD<TLoadL2Hint::NotAllocDrop>(mat_sg, gm_sg);
    TLOAD<TLoadL2Hint::NotAllocDrop>(mat_su, gm_su);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    AccT gate_acc; TASSIGN(gate_acc, W13_L0C_GATE);
    AccT up_acc;   TASSIGN(up_acc, W13_L0C_UP);

    // A5 MMAD_MX derives each scale address from its operand address.
    // Use the same derivation for TEXTRACT into each L0A/L0B bank.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    for (int step = 0; step < Steps; ++step) {
        const int stage = step % Stages;
        for (int sub = 0; sub < Subs; ++sub) {
            const int local_k = sub * W13_K64;
            const int k = step * KStep + local_k;
            const int sk = k / MX_GROUP;
            const int l_bank = sub & 1;
            const event_t ev_l = static_cast<event_t>(l_bank);

            LeftA a_tile;  TASSIGN(a_tile, l_bank * 1024);
            ScaleA sa_tile; TASSIGN(sa_tile, GetScaleAddr(a_tile.data()));
            wait_flag(PIPE_M, PIPE_MTE1, ev_l);
            TEXTRACT(a_tile, mat_x, 0, k);
            TEXTRACT(sa_tile, mat_sx, 0, sk);

            // Lane 0 (gate)
            {
                if (sub == 0) wait_intra_block(PIPE_MTE1, W13_READY + stage);
                MatW w_l1; TASSIGN(w_l1, W13_L1_WEIGHT_BASE + (uint64_t)stage * WeightSlotBytes);
                RightB b_tile; TASSIGN(b_tile, 0);
                ScaleB sb_tile; TASSIGN(sb_tile, GetScaleAddr(b_tile.data()));
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                TEXTRACT(b_tile, w_l1, local_k, 0);
                if (sub == Subs - 1) set_intra_block(PIPE_MTE1, W13_FREE + stage);
                TEXTRACT(sb_tile, mat_sg, sk, 0);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                if (k == 0) TMATMUL_MX(gate_acc, a_tile, sa_tile, b_tile, sb_tile);
                else        TMATMUL_MX(gate_acc, gate_acc, a_tile, sa_tile, b_tile, sb_tile);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            }
            // Lane 1 (up)
            {
                if (sub == 0) wait_intra_block(PIPE_MTE1, W13_READY + LANE_OFF + stage);
                MatW w_l1; TASSIGN(w_l1, W13_L1_WEIGHT_BASE + (uint64_t)(Stages + stage) * WeightSlotBytes);
                RightB b_tile; TASSIGN(b_tile, 20480);
                ScaleB sb_tile; TASSIGN(sb_tile, GetScaleAddr(b_tile.data()));
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                TEXTRACT(b_tile, w_l1, local_k, 0);
                if (sub == Subs - 1) set_intra_block(PIPE_MTE1, W13_FREE + LANE_OFF + stage);
                TEXTRACT(sb_tile, mat_su, sk, 0);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
                if (k == 0) TMATMUL_MX(up_acc, a_tile, sa_tile, b_tile, sb_tile);
                else        TMATMUL_MX(up_acc, up_acc, a_tile, sa_tile, b_tile, sb_tile);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                set_flag(PIPE_M, PIPE_MTE1, ev_l);
            }
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    if constexpr (N == W13_N256) {
        using VecHalf = Tile<TileType::Vec, float, T_PAD, 128, BLayout::RowMajor, T_PAD, 128, SLayout::NoneBox, 512>;
        VecHalf g0; TASSIGN(g0, res_ub);
        VecHalf u0; TASSIGN(u0, res_ub + (uint64_t)res_slot_bytes);
        TEXTRACT<VecHalf, AccT, AccToVecMode::SingleModeVec0>(g0, gate_acc, 0, 0);
        TEXTRACT<VecHalf, AccT, AccToVecMode::SingleModeVec1>(g0, gate_acc, 0, 128);
        TEXTRACT<VecHalf, AccT, AccToVecMode::SingleModeVec0>(u0, up_acc, 0, 0);
        TEXTRACT<VecHalf, AccT, AccToVecMode::SingleModeVec1>(u0, up_acc, 0, 128);
    } else {
        // N320: AIV0 gets [16, 128] (cols 0..127), AIV1 gets [16, 192] (cols 128..319) in ONE FIX!
        using Vec0 = Tile<TileType::Vec, float, T_PAD, 128, BLayout::RowMajor, T_PAD, 128, SLayout::NoneBox, 512>;
        using Vec1 = Tile<TileType::Vec, float, T_PAD, 192, BLayout::RowMajor, T_PAD, 192, SLayout::NoneBox, 512>;
        Vec0 g0; TASSIGN(g0, res_ub);
        Vec0 u0; TASSIGN(u0, res_ub + (uint64_t)res_slot_bytes);
        Vec1 g1; TASSIGN(g1, res_ub);
        Vec1 u1; TASSIGN(u1, res_ub + (uint64_t)res_slot_bytes);
        TEXTRACT<Vec0, AccT, AccToVecMode::SingleModeVec0>(g0, gate_acc, 0, 0);
        TEXTRACT<Vec1, AccT, AccToVecMode::SingleModeVec1>(g1, gate_acc, 0, 128);
        TEXTRACT<Vec0, AccT, AccToVecMode::SingleModeVec0>(u0, up_acc, 0, 0);
        TEXTRACT<Vec1, AccT, AccToVecMode::SingleModeVec1>(u1, up_acc, 0, 128);
    }
    set_intra_block(PIPE_FIX, W13_RES_READY);
    set_intra_block(PIPE_FIX, W13_RES_READY + LANE_OFF);
    if (has_more_jobs) {
        wait_intra_block(PIPE_FIX, W13_RES_FREE);
        wait_intra_block(PIPE_FIX, W13_RES_FREE + LANE_OFF);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
}

template <typename Prefetch>
__aicore__ inline void aic_compute_shared_w2_with_prefetch(__gm__ int64_t* args, int w2_col, Prefetch prefetch) {
    constexpr int G = SHARED_W2_K / MX_GROUP; // 10
    using MatX = Tile<TileType::Mat, F8, T_PAD, SHARED_W2_K, BLayout::ColMajor, T_PAD, SHARED_W2_K, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    using MatW = Tile<TileType::Mat, F8, SHARED_W2_K, W2_N, BLayout::ColMajor, SHARED_W2_K, W2_N, SLayout::RowMajor, 512>;
    using MatSW = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    using LeftA = Tile<TileType::Left, F8, T_PAD, 64, BLayout::ColMajor, T_PAD, 64, SLayout::RowMajor, 512>;
    using ScaleA = Tile<TileType::ScaleLeft, E8, T_PAD, 2, BLayout::RowMajor, T_PAD, 2, SLayout::RowMajor, 32>;
    using RightB = Tile<TileType::Right, F8, 64, W2_N, BLayout::RowMajor, 64, W2_N, SLayout::ColMajor, 512>;
    using ScaleB = Tile<TileType::ScaleRight, E8, 2, W2_N, BLayout::ColMajor, 2, W2_N, SLayout::ColMajor, 32>;
    using AccT = Tile<TileType::Acc, float, T_PAD, W2_N, BLayout::ColMajor, T_PAD, W2_N, SLayout::RowMajor, 1024>;

    MatX mx;  TASSIGN(mx, SW2_L1_X);
    MatSX msx; TASSIGN(msx, SW2_L1_SX);
    MatW mw;  TASSIGN(mw, SW2_L1_W);
    MatSW msw; TASSIGN(msw, SW2_L1_SW);

    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, SHARED_W2_K>, pto::Stride<5120, 5120, 5120, SHARED_W2_K, 1>, pto::Layout::ND>
        gx(ptr_of<F8>(args, ARG_SHARED_X));
    GlobalTensor<E8, TileShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, BaseShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, pto::Layout::MX_A_ZZ>
        gsx(ptr_of<E8>(args, ARG_SHARED_SX));
    GlobalTensor<F8, pto::Shape<1, 5, 20, 16, 32>, pto::Stride<1638400, 10240, 512, 32, 1>, pto::Layout::NZ>
        gw(ptr_of<F8>(args, ARG_SHARED_W) + (int64_t)w2_col * SHARED_W2_K);
    GlobalTensor<E8, TileShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, BaseShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, pto::Layout::MX_B_NN>
        gsw(ptr_of<E8>(args, ARG_SHARED_SW) + (int64_t)w2_col * G);

    TLOAD(mx, gx);
    TLOAD(msx, gsx);
    TLOAD<TLoadL2Hint::NotAllocKeep>(mw, gw);
    TLOAD<TLoadL2Hint::NotAllocKeep>(msw, gsw);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    prefetch();
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    AccT acc; TASSIGN(acc, SW2_L0C_ACC);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int step = 0; step < 5; ++step) {
        const int bank = step & 1;
        const event_t ev = static_cast<event_t>(bank);
        LeftA a;  TASSIGN(a, bank * 1024);
        ScaleA sa; TASSIGN(sa, GetScaleAddr(a.data()));
        RightB b; TASSIGN(b, bank * 10240);
        ScaleB sb; TASSIGN(sb, GetScaleAddr(b.data()));
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(a, mx, 0, step * 64);
        TEXTRACT(sa, msx, 0, step * 2);
        TEXTRACT(b, mw, step * 64, 0);
        TEXTRACT(sb, msw, step * 2, 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (step == 0) TMATMUL_MX(acc, a, sa, b, sb);
        else           TMATMUL_MX(acc, acc, a, sa, b, sb);
        set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
}

__aicore__ inline void aic_compute_shared_w2_preloaded(__gm__ int64_t* args, int w2_col) {
    aic_compute_shared_w2_with_prefetch(args, w2_col, []() __aicore__ {});
}

__aicore__ inline void aic_load_w2_sb(__gm__ E8* s2_base, int expert, int w2_col, int bank) {
    constexpr int G = W2_K / MX_GROUP; // 72
    using MatSB = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    MatSB sb; TASSIGN(sb, W2_L1_SB_BASE + (uint64_t)bank * 11520);
    GlobalTensor<E8, TileShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, BaseShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, pto::Layout::MX_B_NN>
        gsb(s2_base + (int64_t)expert * S2_EXPERT_STRIDE + (int64_t)w2_col * G);
    TLOAD<TLoadL2Hint::NotAllocDrop>(sb, gsb);
}

__aicore__ inline void aic_load_w2_act(__gm__ F8* payload_base, __gm__ E8* backing_base, int slot, int bank) {
    constexpr int G = W2_K / MX_GROUP; // 72
    using MatA = Tile<TileType::Mat, F8, T_PAD, W2_K, BLayout::ColMajor, T_PAD, W2_K, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    MatA ma;  TASSIGN(ma, W2_L1_A_BASE + (uint64_t)bank * 36864);
    MatSA msa; TASSIGN(msa, W2_L1_SA_BASE + (uint64_t)bank * 1152);
    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, W2_K>, pto::Stride<36864, 36864, 36864, W2_K, 1>, pto::Layout::ND>
        ga(payload_base + (int64_t)slot * T_PAD * W2_K);
    GlobalTensor<E8, TileShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, BaseShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, pto::Layout::MX_A_ZZ>
        gsa(backing_base + (int64_t)slot * T_PAD * G);
    TLOAD(ma, ga);
    TLOAD(msa, gsa);
}

template <bool KPair>
__aicore__ inline void run_aic(__gm__ int64_t* args) {
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    set_intra_block(PIPE_MTE1, CUBE_INIT);
    set_intra_block(PIPE_MTE1, CUBE_INIT + LANE_OFF);

    const int block = get_block_idx(args);
    const int workers = get_block_num(args);
    const int used = ptr_of<int32_t>(args, ARG_COUNT)[0];
    __gm__ int32_t* ids = ptr_of<int32_t>(args, ARG_IDS);
    int panels = 9, large_panels = 0;
    panel_geometry(used, panels, large_panels);
    const int total_jobs = used * panels;

    // Phase 1: gate/up projection on active clusters
    if (block < total_jobs) {
        constexpr int KGroups = D / MX_GROUP;
        using MatX = Tile<TileType::Mat, F8, T_PAD, D, BLayout::ColMajor, T_PAD, D, SLayout::RowMajor, 512>;
        using MatSX = Tile<TileType::Mat, E8, T_PAD, KGroups, BLayout::RowMajor, T_PAD, KGroups, SLayout::RowMajor, 32>;
        MatX mx;  TASSIGN(mx, W13_L1_X);
        MatSX msx; TASSIGN(msx, W13_L1_SX);
        GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, D>, pto::Stride<81920, 81920, 81920, D, 1>, pto::Layout::ND>
            gx(ptr_of<F8>(args, ARG_X));
        GlobalTensor<E8, TileShape2D<E8, T_PAD, KGroups, pto::Layout::MX_A_ZZ>,
                     BaseShape2D<E8, T_PAD, KGroups, pto::Layout::MX_A_ZZ>, pto::Layout::MX_A_ZZ>
            gsx(ptr_of<E8>(args, ARG_SX));
        TLOAD(mx, gx);
        TLOAD(msx, gsx);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        __gm__ E8* s13_base = ptr_of<E8>(args, ARG_S13);
        for (int job = block; job < total_jobs; job += workers) {
            const int slot = job / panels;
            const int panel = job % panels;
            const int expert = ids[slot];
            const bool more = (job + workers) < total_jobs;
            if (panel < large_panels) {
                aic_w13_panel<W13_N320, 4, W13_K128>(s13_base, expert, panel * W13_N320, more, W13_RES_K128_UB, 12288);
            } else {
                const int col = large_panels * W13_N320 + (panel - large_panels) * W13_N256;
                if constexpr (KPair) {
                    aic_w13_panel<W13_N256, 2, W13_K256>(s13_base, expert, col, more, W13_RES_K256_UB, 8192);
                } else {
                    aic_w13_panel<W13_N256, 4, W13_K128>(s13_base, expert, col, more, W13_RES_K128_UB, 12288);
                }
            }
        }
    }

    // Phase 1.5: Phase 1 L1 is retired; compute shared down-projection into L0C and preload slot 0 scales before SYNCALL<Mix>
    pipe_barrier(PIPE_ALL);
    const int w2_col = block * W2_N;
    aic_compute_shared_w2_preloaded(args, w2_col);
    __gm__ E8* s2_base = ptr_of<E8>(args, ARG_S2);
    if (used > 0) {
        aic_load_w2_sb(s2_base, ids[0], w2_col, 0);
    }
    pipe_barrier(PIPE_ALL);
    SYNCALL<SyncCoreType::Mix>();

    // Phase 2: down-projection (1 panel per cluster, shared_acc resident in L0C, slot 0 scales resident in L1)
    using AccW2 = Tile<TileType::Acc, float, T_PAD, W2_N, BLayout::ColMajor, T_PAD, W2_N, SLayout::RowMajor, 1024>;
    using VecW2 = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;

    AccW2 shared_acc; TASSIGN(shared_acc, SW2_L0C_ACC);
    VecW2 ub_shared;  TASSIGN(ub_shared, W2_PARTIALS_UB);
    TMOV<VecW2, AccW2, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(ub_shared, shared_acc);
    set_intra_block(PIPE_FIX, W2_RES_SHARED);
    set_intra_block(PIPE_FIX, W2_RES_SHARED + LANE_OFF);

    if (used == 0) {
        wait_intra_block(PIPE_FIX, W2_RES_FREE);
        wait_intra_block(PIPE_FIX, W2_RES_FREE + LANE_OFF);
        pipe_barrier(PIPE_ALL);
        return;
    }

    __gm__ F8* payload_base = ptr_of<F8>(args, ARG_PAYLOAD);
    __gm__ E8* backing_base = ptr_of<E8>(args, ARG_BACKING);
    constexpr int G2 = W2_K / MX_GROUP; // 72

    using MatA = Tile<TileType::Mat, F8, T_PAD, W2_K, BLayout::ColMajor, T_PAD, W2_K, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, T_PAD, G2, BLayout::RowMajor, T_PAD, G2, SLayout::RowMajor, 32>;
    using MatSB = Tile<TileType::Mat, E8, G2, W2_N, BLayout::ColMajor, G2, W2_N, SLayout::ColMajor, 32>;
    using MatWZN = Tile<TileType::Mat, F8, W2_PACKET, W2_N, BLayout::RowMajor, W2_PACKET, W2_N, SLayout::ColMajor, 512>;
    using LeftW2 = Tile<TileType::Left, F8, T_PAD, W2_PACKET, BLayout::ColMajor, T_PAD, W2_PACKET, SLayout::RowMajor, 512>;
    using ScaleAW2 = Tile<TileType::ScaleLeft, E8, T_PAD, 8, BLayout::RowMajor, T_PAD, 8, SLayout::RowMajor, 32>;
    using RightW2 = Tile<TileType::Right, F8, W2_PACKET, W2_N, BLayout::RowMajor, W2_PACKET, W2_N, SLayout::ColMajor, 512>;
    using ScaleBW2 = Tile<TileType::ScaleRight, E8, 8, W2_N, BLayout::ColMajor, 8, W2_N, SLayout::ColMajor, 32>;

    // Load slot 0 activations and scales (weight scales already loaded at bank 0)
    aic_load_w2_act(payload_base, backing_base, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

    for (int slot = 0; slot < used; ++slot) {
        const int bank = slot & 1;
        const event_t act_ev = static_cast<event_t>(EVENT_ID4 + bank);
        const event_t fix_ev = static_cast<event_t>(EVENT_ID0 + bank);

        // Prefetch slot+1 operands into alternate L1 bank while computing slot
        if (slot + 1 < used) {
            const int nbank = (slot + 1) & 1;
            const event_t nev = static_cast<event_t>(EVENT_ID4 + nbank);
            if (slot >= 1) wait_flag(PIPE_MTE1, PIPE_MTE2, nev);
            aic_load_w2_act(payload_base, backing_base, slot + 1, nbank);
            aic_load_w2_sb(s2_base, ids[slot + 1], w2_col, nbank);
            set_flag(PIPE_MTE2, PIPE_MTE1, nev);
        }

        MatA ma;   TASSIGN(ma, W2_L1_A_BASE + (uint64_t)bank * 36864);
        MatSA msa; TASSIGN(msa, W2_L1_SA_BASE + (uint64_t)bank * 1152);
        MatSB msb; TASSIGN(msb, W2_L1_SB_BASE + (uint64_t)bank * 11520);
        AccW2 acc; TASSIGN(acc, W2_L0C_BASE + (uint64_t)bank * 10240);

        wait_flag(PIPE_MTE2, PIPE_MTE1, act_ev);
        wait_flag(PIPE_FIX, PIPE_M, fix_ev);

        for (int p = 0; p < W2_PACKETS; ++p) {
            const int stage = (slot * W2_PACKETS + p) % W2_L1_STAGES;
            const int k = p * W2_PACKET;
            const int sk = k / MX_GROUP;

            LeftW2 la;   TASSIGN(la, 0);
            ScaleAW2 lsa; TASSIGN(lsa, GetScaleAddr(la.data()));
            RightW2 rb;  TASSIGN(rb, 0);
            ScaleBW2 rsb; TASSIGN(rsb, GetScaleAddr(rb.data()));
            MatWZN wz;   TASSIGN(wz, W2_L1_WEIGHT_BASE + (uint64_t)stage * W2_L1_SLOT);

            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            TEXTRACT(la, ma, 0, k);
            TEXTRACT(lsa, msa, 0, sk);
            wait_intra_block(PIPE_MTE1, W2_READY + stage);
            wait_intra_block(PIPE_MTE1, W2_READY + LANE_OFF + stage);
            TEXTRACT(rb, wz, 0, 0);
            // Early FREE immediately after TEXTRACT on PIPE_MTE1!
            set_intra_block(PIPE_MTE1, W2_FREE + stage);
            set_intra_block(PIPE_MTE1, W2_FREE + LANE_OFF + stage);
            TEXTRACT(rsb, msb, sk, 0);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            if (p == 0) TMATMUL_MX(acc, la, lsa, rb, rsb);
            else        TMATMUL_MX(acc, acc, la, lsa, rb, rsb);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        if (slot + 2 < used) set_flag(PIPE_MTE1, PIPE_MTE2, act_ev);

        set_flag(PIPE_M, PIPE_FIX, fix_ev);
        wait_flag(PIPE_M, PIPE_FIX, fix_ev);
        // Non-blocking ping-pong FIX into W2_PARTIALS_UB[1 + bank] (AIV retires slot while streaming slot+1!)
        VecW2 dst; TASSIGN(dst, W2_PARTIALS_UB + (uint64_t)(1 + bank) * W2_RESULT_SLOT);
        TMOV<VecW2, AccW2, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(dst, acc);
        set_intra_block(PIPE_FIX, W2_RES_EVEN + bank);
        set_intra_block(PIPE_FIX, W2_RES_EVEN + bank + LANE_OFF);
        set_flag(PIPE_FIX, PIPE_M, fix_ev);
    }

    wait_intra_block(PIPE_FIX, W2_RES_FREE);
    wait_intra_block(PIPE_FIX, W2_RES_FREE + LANE_OFF);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    pipe_barrier(PIPE_ALL);
}

#endif // __DAV_CUBE__

// ============================================================================
// AIV SIDE
// ============================================================================
#if defined(__DAV_VEC__)

using LutTile = Tile<TileType::Vec, uint8_t, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512>;

// Exact FP4 E2M1 -> FP8 E4M3FN dual LUT (bit-exact match to routed_expert.py, preserves -0.0 = 0x80)
__tf__ __aicore__ inline void build_dual_fp4_luts(
    typename LutTile::TileDType __out__ low_arg,
    typename LutTile::TileDType __out__ high_arg
) {
    auto* lo_ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(low_arg);
    auto* hi_ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(high_arg);
    __VEC_SCOPE__ {
        const MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<int8_t> idx_s, mag_s, shifted_s, nonzero_s, signed_tbl;
        RegTensor<uint8_t> idx_u, sign_u, lo, hi_idx, hi;
        vci(idx_s, static_cast<int8_t>(0), INC_ORDER);
        idx_u = (RegTensor<uint8_t>&)idx_s;
        RegTensor<int8_t> seven_s, one_s, zero_s, forty8_s, forty8_add, two_s;
        vdup(seven_s, static_cast<int8_t>(7), mask, MODE_ZEROING);
        vdup(one_s, static_cast<int8_t>(1), mask, MODE_ZEROING);
        vdup(zero_s, static_cast<int8_t>(0), mask, MODE_ZEROING);
        vdup(forty8_s, static_cast<int8_t>(48), mask, MODE_ZEROING);
        vdup(forty8_add, static_cast<int8_t>(48), mask, MODE_ZEROING);
        // mag = idx & 7
        RegTensor<uint8_t> seven_u, eight_u;
        vdup(seven_u, static_cast<uint8_t>(7), mask, MODE_ZEROING);
        vdup(eight_u, static_cast<uint8_t>(8), mask, MODE_ZEROING);
        RegTensor<uint8_t> mag_u, tmp_u, sign_mask_u;
        vand(mag_u, idx_u, seven_u, mask);
        // table = (mag << 2) + 48; if mag == 1 -> 48; if mag == 0 -> 0
        vshls(tmp_u, mag_u, static_cast<uint16_t>(2), mask, MODE_ZEROING);
        vadds(tmp_u, tmp_u, static_cast<uint8_t>(48), mask, MODE_ZEROING);
        MaskReg is_one, is_zero;
        vcmps_eq(is_one, (RegTensor<int8_t>&)mag_u, static_cast<int8_t>(1), mask);
        vcmps_eq(is_zero, (RegTensor<int8_t>&)mag_u, static_cast<int8_t>(0), mask);
        vsel(tmp_u, (RegTensor<uint8_t>&)forty8_s, tmp_u, is_one);
        vsel(tmp_u, (RegTensor<uint8_t>&)zero_s, tmp_u, is_zero);
        // sign = (idx & 8) << 4
        vand(sign_mask_u, idx_u, eight_u, mask);
        vshls(sign_u, sign_mask_u, static_cast<uint16_t>(4), mask, MODE_ZEROING);
        vor(lo, tmp_u, sign_u, mask);
        vshrs(hi_idx, idx_u, static_cast<uint16_t>(4), mask, MODE_ZEROING);
        vselr(hi, lo, hi_idx);
        vsts(lo, lo_ub, 0, NORM_B8, mask);
        vsts(hi, hi_ub, 0, NORM_B8, mask);
    }
}

// LoadAhead=2 register-only VSELR unpack:
//   Mode 0 (K128 contiguous raw): Panels = N/32, each raw strip = 8*256 = 2048 B -> dst strip = 16*256 + 32 = 4128 B
//   Mode 1 (K-pair half 0 or 1) : Panels = N/32, raw strip stride = 4096 B (+ half*2048) -> dst strip = 4128 B
//   Mode 2 (K-pair N256 full K256): Panels = 8, raw strip = 16*256 = 4096 B -> dst strip = 32*256 + 32 = 8224 B
//   Mode 3 (down-proj zn_v1 [160, 128]): Panels = 4, raw strip = 10*256 = 2560 B -> dst strip = 20*256 + 32 = 5152 B
template <int Panels, int CellsPerPanel, int RawPanelStride, int RawHalfOffset, int DstPanelStride,
          typename DstTile, typename SrcTile>
__tf__ __aicore__ inline void expand_fp4_nz_vf(
    typename DstTile::TileDType __out__ out_arg,
    typename SrcTile::TileDType __in__ in_arg,
    typename LutTile::TileDType __in__ lo_arg,
    typename LutTile::TileDType __in__ hi_arg
) {
    static_assert(CellsPerPanel % 2 == 0);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    auto* src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(in_arg);
    auto* lo_ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(lo_arg);
    auto* hi_ub = (__ubuf__ uint8_t*)__cce_get_tile_ptr(hi_arg);
    __VEC_SCOPE__ {
        const MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<uint8_t> lo_tbl, hi_tbl;
        vlds(lo_tbl, lo_ub, 0, NORM);
        vlds(hi_tbl, hi_ub, 0, NORM);
        for (uint16_t p = 0; p < static_cast<uint16_t>(Panels); ++p) {
            const uint32_t rb = (uint32_t)p * RawPanelStride + RawHalfOffset;
            const uint32_t db = (uint32_t)p * DstPanelStride;
#pragma unroll
            for (uint16_t c = 0; c < static_cast<uint16_t>(CellsPerPanel); c += 2) {
                RegTensor<uint8_t> p0, p1, a0, b0, a1, b1;
                vlds(p0, src, rb + (uint32_t)c * 256u, NORM);
                vlds(p1, src, rb + (uint32_t)(c + 1) * 256u, NORM);
                vselr(a0, lo_tbl, p0);
                vselr(b0, hi_tbl, p0);
                vsts(a0, dst, db + (uint32_t)c * 512u, NORM_B8, mask);
                vsts(b0, dst, db + (uint32_t)c * 512u + 256u, NORM_B8, mask);
                vselr(a1, lo_tbl, p1);
                vselr(b1, hi_tbl, p1);
                vsts(a1, dst, db + (uint32_t)(c + 1) * 512u, NORM_B8, mask);
                vsts(b1, dst, db + (uint32_t)(c + 1) * 512u + 256u, NORM_B8, mask);
            }
        }
    }
}

// Exact SwiGLU on BF16-rounded gate/up (identical to routed_expert.py)
template <int Width, typename Fp32Tile, typename Bf16Tile>
__tf__ __aicore__ inline void swiglu_bf16_to_fp32_vf(
    typename Fp32Tile::TileDType __out__ glu_arg,
    typename Bf16Tile::TileDType __in__ g_arg,
    typename Bf16Tile::TileDType __in__ u_arg
) {
    constexpr int Vecs = T_PAD * Width / 64;
    auto* glu = (__ubuf__ float*)__cce_get_tile_ptr(glu_arg);
    auto* gp  = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(g_arg);
    auto* up  = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(u_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        RegTensor<float> upper, lower, one;
        vdup(upper, 10.0f, full, MODE_ZEROING);
        vdup(lower, -10.0f, full, MODE_ZEROING);
        vdup(one, 1.0f, full, MODE_ZEROING);
        for (uint16_t v = 0; v < static_cast<uint16_t>(Vecs); ++v) {
            const uint32_t off = (uint32_t)v * 64u;
            RegTensor<bfloat16_t> gb, ub;
            RegTensor<float> g, u, neg_g, exp_g, div_g, sig, val;
            vlds(gb, gp, off, UNPK_B16);
            vlds(ub, up, off, UNPK_B16);
            vcvt(g, gb, full, PART_EVEN);
            vcvt(u, ub, full, PART_EVEN);
            vmin(g, g, upper, full);
            vmin(u, u, upper, full);
            vmax(u, u, lower, full);
            vmuls(neg_g, g, -1.0f, full, MODE_ZEROING);
            vexp(exp_g, neg_g, full, MODE_ZEROING);
            vadd(div_g, exp_g, one, full);
            vdiv(sig, one, div_g, full);
            vmul(val, g, sig, full);
            vmul(val, val, u, full);
            vsts(val, glu, off, NORM_B32, full);
        }
    }
}

template <int Width, bool PanelScales = false, bool ExportPanelScales = true>
__aicore__ inline uint64_t aiv_w13_epilogue_store(
    __gm__ F8* payload_base, __gm__ E8* backing_base,
    int slot, int col_out, uint64_t res_ub, int res_slot_bytes, uint64_t epi_ub,
    __gm__ uint8_t* panel_scales = nullptr
) {
    constexpr int Groups = Width / MX_GROUP;        // 4 (W=128) or 6 (W=192)
    constexpr int ExpCount = T_PAD * Groups;        // 64 or 96
    constexpr int Fp32Bytes = T_PAD * Width * 4;    // 8192 or 12288
    constexpr int Bf16Bytes = T_PAD * Width * 2;    // 4096 or 6144
    constexpr int Fp8Bytes = T_PAD * Width;         // 2048 or 3072

    using ResF32 = Tile<TileType::Vec, float, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using Bf16T  = Tile<TileType::Vec, BF16, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using GluT   = Tile<TileType::Vec, float, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using DstI8  = Tile<TileType::Vec, int8_t, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using DstF8  = Tile<TileType::Vec, F8, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using ExpU8  = Tile<TileType::Vec, uint8_t, 1, (ExpCount+31)/32*32, BLayout::RowMajor, 1,
                        ExpCount, SLayout::NoneBox, 32>;
    using MaxF32 = Tile<TileType::Vec, float, 1, ExpCount, BLayout::RowMajor, 1, ExpCount, SLayout::NoneBox, 512>;
    using SclF32 = Tile<TileType::Vec, float, 1, 2 * ExpCount, BLayout::RowMajor, 1, ExpCount, SLayout::NoneBox, 512>;
    using ZzTmp  = Tile<TileType::Vec, uint8_t, 1, 96, BLayout::RowMajor, 1, 96, SLayout::NoneBox, 512>;
    using ZzDst  = Tile<TileType::Vec, uint8_t, T_PAD, Groups, BLayout::RowMajor, T_PAD, Groups, SLayout::RowMajor, 32>;
    using ZzFlat = Tile<TileType::Vec, E8, 1, ExpCount, BLayout::RowMajor, 1, ExpCount, SLayout::NoneBox, 32>;

    const uint64_t g_bf16_ub = epi_ub;
    const uint64_t u_bf16_ub = g_bf16_ub + Bf16Bytes;
    const uint64_t glu_ub    = u_bf16_ub + Bf16Bytes;
    const uint64_t dst_ub    = glu_ub + Fp32Bytes;
    const uint64_t exp_ub    = dst_ub + Fp8Bytes;
    const uint64_t max_ub    = exp_ub + 512;
    const uint64_t scl_ub    = max_ub + 512;
    const uint64_t tmp_ub    = scl_ub + 1024;
    const uint64_t zz_ub     = tmp_ub + 512;

    ResF32 g_f32; TASSIGN(g_f32, res_ub);
    ResF32 u_f32; TASSIGN(u_f32, res_ub + (uint64_t)res_slot_bytes);
    Bf16T g_bf16; TASSIGN(g_bf16, g_bf16_ub);
    Bf16T u_bf16; TASSIGN(u_bf16, u_bf16_ub);

    TCVT(g_bf16, g_f32, RoundMode::CAST_RINT);
    TCVT(u_bf16, u_f32, RoundMode::CAST_RINT);

    GluT glu; TASSIGN(glu, glu_ub);
    swiglu_bf16_to_fp32_vf<Width, GluT, Bf16T>(glu.data(), g_bf16.data(), u_bf16.data());

    DstI8 dst_i8; TASSIGN(dst_i8, dst_ub);
    ExpU8 exp_u8; TASSIGN(exp_u8, exp_ub);
    MaxF32 max_f; TASSIGN(max_f, max_ub);
    SclF32 scl_f; TASSIGN(scl_f, scl_ub);
    TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>(dst_i8, glu, &exp_u8, &max_f, &scl_f);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);

    if constexpr (!PanelScales) {
        ZzTmp zz_tmp; TASSIGN(zz_tmp, tmp_ub);
        ZzDst zz_dst; TASSIGN(zz_dst, zz_ub);
        TMOV(zz_dst, exp_u8, zz_tmp);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    }

    DstF8 dst_f8; TASSIGN(dst_f8, dst_ub);
    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, Width>, pto::Stride<36864, 36864, 36864, W2_K, 1>, pto::Layout::ND>
        gm_pay(payload_base + (int64_t)slot * T_PAD * W2_K + col_out);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    TSTORE(gm_pay, dst_f8);

    if constexpr (PanelScales && ExportPanelScales) {
        constexpr int Count = (ExpCount+31)/32*32;
        using ScaleBytes = Tile<TileType::Vec, uint8_t, 1, Count, BLayout::RowMajor, 1, Count, SLayout::NoneBox, 32>;
        using ScaleGM = GlobalTensor<uint8_t, pto::Shape<1,1,1,1,Count>,
                                     pto::Stride<Count,Count,Count,Count,1>, pto::Layout::ND>;
        ScaleBytes scale_bytes; TASSIGN(scale_bytes, exp_ub);
        ScaleGM gm(panel_scales);
        TSTORE(gm, scale_bytes);
    } else if constexpr (!PanelScales) {
        ZzFlat zz_flat; TASSIGN(zz_flat, zz_ub);
        GlobalTensor<E8, pto::Shape<1, 1, 1, 1, ExpCount>, pto::Stride<1152, 1152, 1152, 1152, 1>, pto::Layout::ND>
            gm_bck(backing_base + (int64_t)slot * (T_PAD * (W2_K / MX_GROUP)) + col_out / 2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        TSTORE(gm_bck, zz_flat);
    }
    return dst_ub;
}

__aicore__ inline void aiv_prime_w2_two(
    __gm__ uint8_t* w2_base, __gm__ float* coeff_base, int expert0, int used, int block, int lane, int row
) {
    using RawW2 = Tile<TileType::Vec, uint8_t, 1, W2_LANE_BYTES, BLayout::RowMajor, 1, W2_LANE_BYTES, SLayout::NoneBox, 512>;
    using CoeffT = Tile<TileType::Vec, float, 1, HALF_M, BLayout::RowMajor, 1, HALF_M, SLayout::NoneBox, 512>;
    for (int pj = 0; pj < 2; ++pj) {
        const int64_t row_idx = (((int64_t)expert0 * W2_PANELS + block) * W2_PACKETS + pj) * 2 + lane;
        RawW2 raw; TASSIGN(raw, W2_RAW_UB + (uint64_t)pj * W2_LANE_BYTES);
        GlobalTensor<uint8_t, pto::Shape<1, 1, 1, 1, W2_LANE_BYTES>,
                     pto::Stride<W2_LANE_BYTES, W2_LANE_BYTES, W2_LANE_BYTES, W2_LANE_BYTES, 1>, pto::Layout::ND>
            gm(w2_base + row_idx * W2_LANE_BYTES);
        TLOAD<TLoadL2Hint::NotAllocDrop>(raw, gm);
    }
    for (int s = 0; s < used; ++s) {
        CoeffT cf; TASSIGN(cf, W2_COEFF_UB + (uint64_t)s * 32);
        GlobalTensor<float, pto::Shape<1, 1, 1, 1, HALF_M>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>
            gm_c(coeff_base + (int64_t)s * T_PAD + row);
        TLOAD(cf, gm_c);
    }
}

template <int RawBytes>
__aicore__ inline void aiv_load_raw_slot(__gm__ uint8_t* ptr, uint64_t ub_base, int rslot) {
    using RawT = Tile<TileType::Vec, uint8_t, 1, RawBytes, BLayout::RowMajor, 1, RawBytes, SLayout::NoneBox, 512>;
    RawT raw; TASSIGN(raw, ub_base + (uint64_t)rslot * RawBytes);
    GlobalTensor<uint8_t, pto::Shape<1, 1, 1, 1, RawBytes>,
                 pto::Stride<RawBytes, RawBytes, RawBytes, RawBytes, 1>, pto::Layout::ND> gm(ptr);
    TLOAD<TLoadL2Hint::NotAllocDrop>(raw, gm);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(rslot));
}

// Gate/up AIV streaming: KPair=false (40 K128 packets, 4 L1 stages)
template <int N>
__aicore__ inline void aiv_w13_stream_k128(
    __gm__ uint8_t* w13_base, int expert, int col, int lane, LutTile& lo_lut, LutTile& hi_lut
) {
    constexpr int Steps = D / W13_K128; // 40
    constexpr int Stages = 4;
    constexpr int RawSlots = 4;
    constexpr int RawBytes = W13_K128 * N / 2;   // 16384 or 20480
    constexpr int DecBytes = (W13_K128 + 1) * N; // 33024 or 41280
    constexpr int L1SlotBytes = W13_K128 * N;    // 32768 or 40960

    using RawT = Tile<TileType::Vec, uint8_t, 1, RawBytes, BLayout::RowMajor, 1, RawBytes, SLayout::NoneBox, 512>;
    using DecU8 = Tile<TileType::Vec, uint8_t, 1, DecBytes, BLayout::RowMajor, 1, DecBytes, SLayout::NoneBox, 512>;
    using NzBF16 = Tile<TileType::Vec, BF16, W13_K128, N / 2, BLayout::ColMajor, W13_K128, N / 2,
                        SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using L1BF16 = Tile<TileType::Mat, BF16, W13_K128, N / 2, BLayout::ColMajor, W13_K128, N / 2, SLayout::RowMajor, 512>;

    __gm__ uint8_t* base_ptr = w13_base + (int64_t)expert * W13_EXPERT_BYTES + (int64_t)lane * W13_LANE_BYTES
                               + (int64_t)col * (W13_K128 / 2);

    for (int i = 0; i < RawSlots; ++i)
        aiv_load_raw_slot<RawBytes>(base_ptr + (int64_t)i * W13_K128_ROW_BYTES, W13_RAW_UB, i);

    for (int step = 0; step < Steps; ++step) {
        const int rslot = step & 3;
        const int dslot = step & 1;
        const int stage = step & 3;
        const event_t rev = static_cast<event_t>(rslot);
        const event_t dev = static_cast<event_t>(dslot);

        RawT raw;   TASSIGN(raw, W13_RAW_UB + (uint64_t)rslot * RawBytes);
        DecU8 dec;  TASSIGN(dec, W13_DEC_K128_UB + (uint64_t)dslot * DecBytes);

        wait_flag(PIPE_MTE2, PIPE_V, rev);
        if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, dev);
        expand_fp4_nz_vf<N / 32, 8, 2048, 0, 4128, DecU8, RawT>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());

        if (step + RawSlots < Steps) {
            set_flag(PIPE_V, PIPE_MTE2, rev);
            wait_flag(PIPE_V, PIPE_MTE2, rev);
            aiv_load_raw_slot<RawBytes>(base_ptr + (int64_t)(step + RawSlots) * W13_K128_ROW_BYTES, W13_RAW_UB, rslot);
        }
        set_flag(PIPE_V, PIPE_MTE3, dev);
        wait_flag(PIPE_V, PIPE_MTE3, dev);
        if (step >= Stages) wait_intra_block(PIPE_MTE3, W13_FREE + stage);

        NzBF16 nz; TASSIGN(nz, W13_DEC_K128_UB + (uint64_t)dslot * DecBytes);
        L1BF16 l1; TASSIGN(l1, W13_L1_WEIGHT_BASE + (uint64_t)(lane * Stages + stage) * L1SlotBytes);
        TINSERT(l1, nz, 0, 0);
        set_intra_block(PIPE_MTE3, W13_READY + stage);
        set_flag(PIPE_MTE3, PIPE_V, dev);
    }
    for (int s = 0; s < Stages; ++s) wait_intra_block(PIPE_MTE3, W13_FREE + s);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

// Gate/up AIV streaming: KPair=true N256 (20 paired 32,768B TLOADs -> 20 K256 TINSERTs)
__aicore__ inline void aiv_w13_stream_kpair_n256(
    __gm__ uint8_t* w13_base, int expert, int col, int lane, LutTile& lo_lut, LutTile& hi_lut
) {
    constexpr int Pairs = D / W13_K256; // 20
    constexpr int Stages = 2;
    constexpr int PairBytes = W13_N256 * W13_K128;      // 32,768 B
    constexpr int DecBytes = (W13_K256 + 1) * W13_N256; // 65,792 B
    constexpr int L1SlotBytes = W13_K256 * W13_N256;    // 65,536 B

    using RawT = Tile<TileType::Vec, uint8_t, 1, PairBytes, BLayout::RowMajor, 1, PairBytes, SLayout::NoneBox, 512>;
    using DecU8 = Tile<TileType::Vec, uint8_t, 1, DecBytes, BLayout::RowMajor, 1, DecBytes, SLayout::NoneBox, 512>;
    using NzBF16 = Tile<TileType::Vec, BF16, W13_K256, W13_N256 / 2, BLayout::ColMajor, W13_K256, W13_N256 / 2,
                        SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using L1BF16 = Tile<TileType::Mat, BF16, W13_K256, W13_N256 / 2, BLayout::ColMajor, W13_K256, W13_N256 / 2, SLayout::RowMajor, 512>;

    __gm__ uint8_t* base_ptr = w13_base + (int64_t)expert * W13_EXPERT_BYTES + (int64_t)lane * W13_LANE_BYTES
                               + (int64_t)col * W13_K128;

    aiv_load_raw_slot<PairBytes>(base_ptr, W13_RAW_UB, 0);
    aiv_load_raw_slot<PairBytes>(base_ptr + W13_KPAIR_ROW_BYTES, W13_RAW_UB, 1);

    for (int kp = 0; kp < Pairs; ++kp) {
        const int slot = kp & 1;
        const event_t ev = static_cast<event_t>(slot);

        RawT raw;  TASSIGN(raw, W13_RAW_UB + (uint64_t)slot * PairBytes);
        DecU8 dec; TASSIGN(dec, W13_DEC_K256_UB + (uint64_t)slot * DecBytes);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (kp >= 2) wait_flag(PIPE_MTE3, PIPE_V, ev);
        expand_fp4_nz_vf<8, 16, 4096, 0, 8224, DecU8, RawT>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());

        if (kp + 2 < Pairs) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            aiv_load_raw_slot<PairBytes>(base_ptr + (int64_t)(kp + 2) * W13_KPAIR_ROW_BYTES, W13_RAW_UB, slot);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if (kp >= Stages) wait_intra_block(PIPE_MTE3, W13_FREE + slot);

        NzBF16 nz; TASSIGN(nz, W13_DEC_K256_UB + (uint64_t)slot * DecBytes);
        L1BF16 l1; TASSIGN(l1, W13_L1_WEIGHT_BASE + (uint64_t)(lane * Stages + slot) * L1SlotBytes);
        TINSERT(l1, nz, 0, 0);
        set_intra_block(PIPE_MTE3, W13_READY + slot);
        set_flag(PIPE_MTE3, PIPE_V, ev);
    }
    wait_intra_block(PIPE_MTE3, W13_FREE + 0);
    wait_intra_block(PIPE_MTE3, W13_FREE + 1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

// Gate/up AIV streaming: KPair=true N320 (20 paired 40,960B TLOADs -> 40 K128 TINSERTs across 4 L1 stages)
__aicore__ inline void aiv_w13_stream_kpair_n320(
    __gm__ uint8_t* w13_base, int expert, int col, int lane, LutTile& lo_lut, LutTile& hi_lut
) {
    constexpr int Pairs = D / W13_K256; // 20
    constexpr int Stages = 4;
    constexpr int PairBytes = W13_N320 * W13_K128;      // 40,960 B
    constexpr int DecBytes = (W13_K128 + 1) * W13_N320; // 41,280 B
    constexpr int L1SlotBytes = W13_K128 * W13_N320;    // 40,960 B

    using RawT = Tile<TileType::Vec, uint8_t, 1, PairBytes, BLayout::RowMajor, 1, PairBytes, SLayout::NoneBox, 512>;
    using DecU8 = Tile<TileType::Vec, uint8_t, 1, DecBytes, BLayout::RowMajor, 1, DecBytes, SLayout::NoneBox, 512>;
    using NzBF16 = Tile<TileType::Vec, BF16, W13_K128, W13_N320 / 2, BLayout::ColMajor, W13_K128, W13_N320 / 2,
                        SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using L1BF16 = Tile<TileType::Mat, BF16, W13_K128, W13_N320 / 2, BLayout::ColMajor, W13_K128, W13_N320 / 2, SLayout::RowMajor, 512>;

    __gm__ uint8_t* base_ptr = w13_base + (int64_t)expert * W13_EXPERT_BYTES + (int64_t)lane * W13_LANE_BYTES
                               + (int64_t)col * W13_K128;

    aiv_load_raw_slot<PairBytes>(base_ptr, W13_RAW_UB, 0);
    aiv_load_raw_slot<PairBytes>(base_ptr + W13_KPAIR_ROW_BYTES, W13_RAW_UB, 1);

    for (int kp = 0; kp < Pairs; ++kp) {
        const int rslot = kp & 1;
        const event_t rev = static_cast<event_t>(rslot);
        RawT raw; TASSIGN(raw, W13_RAW_UB + (uint64_t)rslot * PairBytes);
        wait_flag(PIPE_MTE2, PIPE_V, rev);

        // half = 0
        {
            const int step = 2 * kp;
            const int stage = step & 3;
            DecU8 dec; TASSIGN(dec, W13_DEC_K128_UB);
            if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            expand_fp4_nz_vf<10, 8, 4096, 0, 4128, DecU8, RawT>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if (step >= Stages) wait_intra_block(PIPE_MTE3, W13_FREE + stage);
            NzBF16 nz; TASSIGN(nz, W13_DEC_K128_UB);
            L1BF16 l1; TASSIGN(l1, W13_L1_WEIGHT_BASE + (uint64_t)(lane * Stages + stage) * L1SlotBytes);
            TINSERT(l1, nz, 0, 0);
            set_intra_block(PIPE_MTE3, W13_READY + stage);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        // half = 1
        {
            const int step = 2 * kp + 1;
            const int stage = step & 3;
            DecU8 dec; TASSIGN(dec, W13_DEC_K128_UB + DecBytes);
            if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            expand_fp4_nz_vf<10, 8, 4096, 2048, 4128, DecU8, RawT>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());
            if (kp + 2 < Pairs) {
                set_flag(PIPE_V, PIPE_MTE2, rev);
                wait_flag(PIPE_V, PIPE_MTE2, rev);
                aiv_load_raw_slot<PairBytes>(base_ptr + (int64_t)(kp + 2) * W13_KPAIR_ROW_BYTES, W13_RAW_UB, rslot);
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            if (step >= Stages) wait_intra_block(PIPE_MTE3, W13_FREE + stage);
            NzBF16 nz; TASSIGN(nz, W13_DEC_K128_UB + DecBytes);
            L1BF16 l1; TASSIGN(l1, W13_L1_WEIGHT_BASE + (uint64_t)(lane * Stages + stage) * L1SlotBytes);
            TINSERT(l1, nz, 0, 0);
            set_intra_block(PIPE_MTE3, W13_READY + stage);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }
    for (int s = 0; s < Stages; ++s) wait_intra_block(PIPE_MTE3, W13_FREE + s);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

__aicore__ inline void aiv_load_w2_step(
    __gm__ uint8_t* w2_base, __gm__ int32_t* ids, int block, int lane, int step, int rslot
) {
    const int ex = ids[step / W2_PACKETS];
    const int pkt = step % W2_PACKETS;
    const int64_t row_idx = (((int64_t)ex * W2_PANELS + block) * W2_PACKETS + pkt) * 2 + lane;
    aiv_load_raw_slot<W2_LANE_BYTES>(w2_base + row_idx * W2_LANE_BYTES, W2_RAW_UB, rslot);
}

__aicore__ inline void aiv_stream_w2_step(
    __gm__ uint8_t* w2_base, __gm__ int32_t* ids, int block, int lane,
    int step, int total_steps, LutTile& lo_lut, LutTile& hi_lut
) {
    using RawW2 = Tile<TileType::Vec, uint8_t, 1, W2_LANE_BYTES, BLayout::RowMajor, 1, W2_LANE_BYTES, SLayout::NoneBox, 512>;
    using DecW2 = Tile<TileType::Vec, uint8_t, 1, W2_EXPANDED_BYTES, BLayout::RowMajor, 1, W2_EXPANDED_BYTES, SLayout::NoneBox, 512>;
    using NzW2  = Tile<TileType::Vec, F8, W2_N, W2_PACKET / 2, BLayout::ColMajor, W2_N, W2_PACKET / 2,
                       SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    using L1W2  = Tile<TileType::Mat, F8, W2_N, W2_PACKET, BLayout::ColMajor, W2_N, W2_PACKET, SLayout::RowMajor, 512>;

    const int rslot = step % W2_RAW_SLOTS;
    const int dslot = step & 1;
    const int stage = step % W2_L1_STAGES;
    const event_t rev = static_cast<event_t>(rslot);
    const event_t dev = static_cast<event_t>(dslot);

    RawW2 raw; TASSIGN(raw, W2_RAW_UB + (uint64_t)rslot * W2_LANE_BYTES);
    DecW2 dec; TASSIGN(dec, W2_DEC_UB + (uint64_t)dslot * W2_EXPANDED_BYTES);

    wait_flag(PIPE_MTE2, PIPE_V, rev);
    if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, dev);
    expand_fp4_nz_vf<4, 10, 2560, 0, 5152, DecW2, RawW2>(dec.data(), raw.data(), lo_lut.data(), hi_lut.data());

    if (step + W2_RAW_SLOTS < total_steps) {
        set_flag(PIPE_V, PIPE_MTE2, rev);
        wait_flag(PIPE_V, PIPE_MTE2, rev);
        aiv_load_w2_step(w2_base, ids, block, lane, step + W2_RAW_SLOTS, rslot);
    }
    set_flag(PIPE_V, PIPE_MTE3, dev);
    wait_flag(PIPE_V, PIPE_MTE3, dev);
    if (step >= W2_L1_STAGES) wait_intra_block(PIPE_MTE3, W2_FREE + stage);

    NzW2 nz; TASSIGN(nz, W2_DEC_UB + (uint64_t)dslot * W2_EXPANDED_BYTES);
    L1W2 l1; TASSIGN(l1, W2_L1_WEIGHT_BASE + (uint64_t)stage * W2_L1_SLOT);
    TINSERT(l1, nz, 0, lane * (W2_PACKET / 2));
    set_intra_block(PIPE_MTE3, W2_READY + stage);
    set_flag(PIPE_MTE3, PIPE_V, dev);
}

__aicore__ inline void aiv_w2_combine_slot(int slot, uint64_t acc_ub) {
    using CoeffCol = Tile<TileType::Vec, float, HALF_M, 1, BLayout::ColMajor, HALF_M, 1, SLayout::NoneBox, 512>;
    using VecW2 = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;

    CoeffCol cf_col; TASSIGN(cf_col, W2_COEFF_UB + (uint64_t)slot * 32);
    VecW2 acc;      TASSIGN(acc, acc_ub);
    VecW2 weighted; TASSIGN(weighted, W2_WEIGHTED_UB);
    VecW2 total;    TASSIGN(total, W2_TOTAL_UB);
    TROWEXPANDMUL(weighted, acc, cf_col);
    TADD(total, total, weighted);
}

__aicore__ inline void aiv_w2_store_wire(__gm__ BF16* partial_base, int64_t wire_row, int row, int block, uint64_t src_fp32_ub) {
    using VecW2 = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;
    using OutBF16 = Tile<TileType::Vec, BF16, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;

    VecW2 src;   TASSIGN(src, src_fp32_ub);
    OutBF16 dst; TASSIGN(dst, W2_BF16_UB);
    TCVT(dst, src, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);

    GlobalTensor<BF16, pto::Shape<1, 1, 1, HALF_M, W2_N>, pto::Stride<D * HALF_M, D * HALF_M, D * HALF_M, D, 1>, pto::Layout::ND>
        gm_out(partial_base + (wire_row + row) * D + (int64_t)block * W2_N);
    TSTORE(gm_out, dst);
    dcci((__gm__ void*)partial_base, cache_line_t::SINGLE_CACHE_LINE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

template <bool KPair>
__aicore__ inline void run_aiv(__gm__ int64_t* args) {
    set_mask_norm();
    set_vector_mask(-1, -1);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);

    LutTile lo_lut; TASSIGN(lo_lut, LUT_LOW_UB);
    LutTile hi_lut; TASSIGN(hi_lut, LUT_HIGH_UB);
    build_dual_fp4_luts(lo_lut.data(), hi_lut.data());

    wait_intra_block(PIPE_MTE3, CUBE_INIT);

    const int block = get_block_idx(args);
    const int workers = get_block_num(args);
    const int lane = get_sub_block_id(args);
    const int row = lane * HALF_M;
    const int used = ptr_of<int32_t>(args, ARG_COUNT)[0];
    __gm__ int32_t* ids = ptr_of<int32_t>(args, ARG_IDS);
    __gm__ float* coeff_base = ptr_of<float>(args, ARG_COEFF);
    __gm__ uint8_t* w13_base = ptr_of<uint8_t>(args, ARG_W13);
    __gm__ uint8_t* w2_base  = ptr_of<uint8_t>(args, ARG_W2);
    __gm__ F8* payload_base  = ptr_of<F8>(args, ARG_PAYLOAD);
    __gm__ E8* backing_base  = ptr_of<E8>(args, ARG_BACKING);

    int panels = 9, large_panels = 0;
    panel_geometry(used, panels, large_panels);
    const int total_jobs = used * panels;

    // Phase 1: gate/up projection on active clusters + tail preload of down-projection packets and routing coefficients
    if (block < total_jobs) {
        for (int job = block; job < total_jobs; job += workers) {
            const int slot = job / panels;
            const int panel = job % panels;
            const int expert = ids[slot];
            const bool more = (job + workers) < total_jobs;
            if (panel < large_panels) {
                const int col = panel * W13_N320;
                if constexpr (KPair) aiv_w13_stream_kpair_n320(w13_base, expert, col, lane, lo_lut, hi_lut);
                else                 aiv_w13_stream_k128<W13_N320>(w13_base, expert, col, lane, lo_lut, hi_lut);
                // Overlap down-projection j=0,1 + coefficient preload on MTE2 with SwiGLU + quant + GM store
                if (!more) aiv_prime_w2_two(w2_base, coeff_base, ids[0], used, block, lane, row);
                wait_intra_block(PIPE_V, W13_RES_READY);
                if (lane == 0) {
                    aiv_w13_epilogue_store<128>(payload_base, backing_base, slot, col, W13_RES_K128_UB, 12288, W13_EPI_K128_UB);
                } else {
                    aiv_w13_epilogue_store<192>(payload_base, backing_base, slot, col + 128, W13_RES_K128_UB, 12288, W13_EPI_K128_UB);
                }
                if (more) set_intra_block(PIPE_V, W13_RES_FREE);
            } else {
                const int col = large_panels * W13_N320 + (panel - large_panels) * W13_N256;
                if constexpr (KPair) {
                    aiv_w13_stream_kpair_n256(w13_base, expert, col, lane, lo_lut, hi_lut);
                    if (!more) aiv_prime_w2_two(w2_base, coeff_base, ids[0], used, block, lane, row);
                    wait_intra_block(PIPE_V, W13_RES_READY);
                    aiv_w13_epilogue_store<128>(payload_base, backing_base, slot, col + lane * 128, W13_RES_K256_UB, 8192, W13_EPI_K256_UB);
                } else {
                    aiv_w13_stream_k128<W13_N256>(w13_base, expert, col, lane, lo_lut, hi_lut);
                    if (!more) aiv_prime_w2_two(w2_base, coeff_base, ids[0], used, block, lane, row);
                    wait_intra_block(PIPE_V, W13_RES_READY);
                    aiv_w13_epilogue_store<128>(payload_base, backing_base, slot, col + lane * 128, W13_RES_K128_UB, 12288, W13_EPI_K128_UB);
                }
                if (more) set_intra_block(PIPE_V, W13_RES_FREE);
            }
        }
    } else if (used > 0) {
        // Idle Phase 1 clusters (e.g. clusters 27..31 on E=3): prime down-projection j=0,1 + coeff ahead of SYNCALL
        aiv_prime_w2_two(w2_base, coeff_base, ids[0], used, block, lane, row);
    }

    // Drain MTE3 (Phase 1 GM stores) + MTE2 (down-projection j=0,1 + coeff preload) before global MIX sync
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    SYNCALL<SyncCoreType::Mix>();

    // Phase 2: down-projection (j=0,1 + coeff[0..used-1] already resident in UB)
    __gm__ BF16* partial_base = ptr_of<BF16>(args, ARG_PARTIAL);
    const int64_t wire_row = args[ARG_WIRE_ROW];

    if (used == 0) {
        wait_intra_block(PIPE_V, W2_RES_SHARED);
        aiv_w2_store_wire(partial_base, wire_row, row, block, W2_PARTIALS_UB);
        set_intra_block(PIPE_V, W2_RES_FREE);
        pipe_barrier(PIPE_ALL);
        return;
    }

    const int total_steps = used * W2_PACKETS;

    // j=0,1 are ALREADY in UB (drained before SYNCALL)! Mark ready and load j=2..5!
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    for (int pj = 2; pj < W2_RAW_SLOTS && pj < total_steps; ++pj)
        aiv_load_w2_step(w2_base, ids, block, lane, pj, pj);

    using VecW2 = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;

    // Unified non-blocking interleaved combine (all E=1..6!):
    // - Stream ALL packets continuously without waiting on expert boundaries;
    // - Retire shared output at step=2 (hidden behind slot 0 MTE2/Cube);
    // - Retire expert (slot-1) at step=slot*9+2 (100% hidden behind slot MTE2/Cube);
    // - Only the final expert (used-1) combine + BF16 RINT + store sits on exit tail!
    for (int step = 0; step < total_steps; ++step) {
        aiv_stream_w2_step(w2_base, ids, block, lane, step, total_steps, lo_lut, hi_lut);
        if (step == 2) {
            wait_intra_block(PIPE_V, W2_RES_SHARED);
            VecW2 shared_t; TASSIGN(shared_t, W2_PARTIALS_UB);
            VecW2 total_t;  TASSIGN(total_t, W2_TOTAL_UB);
            TMOV(total_t, shared_t);
        } else if (step >= W2_PACKETS && (step % W2_PACKETS) == 2) {
            const int prev_slot = (step / W2_PACKETS) - 1;
            const int pbank = prev_slot & 1;
            wait_intra_block(PIPE_V, W2_RES_EVEN + pbank);
            aiv_w2_combine_slot(prev_slot, W2_PARTIALS_UB + (uint64_t)(1 + pbank) * W2_RESULT_SLOT);
        }
    }
    for (int i = 0; i < W2_L1_STAGES && i < total_steps; ++i)
        wait_intra_block(PIPE_MTE3, W2_FREE + ((total_steps - 1 - i) % W2_L1_STAGES));
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    // Retire ONLY the final expert (used - 1) on exit tail + BF16 RINT + GM store!
    const int last_slot = used - 1;
    const int lbank = last_slot & 1;
    wait_intra_block(PIPE_V, W2_RES_EVEN + lbank);
    aiv_w2_combine_slot(last_slot, W2_PARTIALS_UB + (uint64_t)(1 + lbank) * W2_RESULT_SLOT);
    set_intra_block(PIPE_V, W2_RES_FREE);
    aiv_w2_store_wire(partial_base, wire_row, row, block, W2_TOTAL_UB);
    pipe_barrier(PIPE_ALL);
}

#endif // __DAV_VEC__

} // namespace mk2_fused
