// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// M5 split: shared Routed MX4 ABI and tile declarations.
#pragma once
// Copyright (c) PyPTO Contributors.
// Dedicated fused 32-cluster full-occupancy MIX Routed W13 + SYNCALL<Mix> + W2 kernel
// for DeepSeek-V4.1-Flash Low-Latency Decode on Ascend 950DT (A5).
//
// Features (100% 0B bit-exact C4 numerics, 145/145 ABI):
//   * Template parameter KPair=false: ZERO broker reload (existing routed_w13 layout)
//   * Template parameter KPair=true : Cut #2A K-pair 40->20 DMA + N256 end-to-end K256 TINSERT 40->20
//   * 4-stage W13 L1 ring (per-K128 READY on KPair=false/N320; 2-stage K256 on N256 KPair=true)
//   * LoadAhead=2 register-only VSELR FP4->FP8 NZ unpack (exact signed-zero 0x80 preservation)
//   * Single-FIX N320 lane=1 [16,192] + native hardware VCGMAX.f32 TQUANT<1, OcpMxFp8E4M3> + TX2ZZ
//   * Zero-exposed shared_w2 (4 TLOADs, exact 5xK64 MX) + W2 slot0 NN L1 preload in W13 tail
//   * W2 j=0,1 raw packets (20,480 B/lane) primed in retired W13 UB before SwiGLU + SYNCALL<Mix>
//   * Zero-TPipe direct FIX DualModeSplitM W2 batch retire for E<=4 ([5,8,160] FP32 = 25,600 B/lane)
//   * Exact ascending Shared + compact-slot add(total, mul(acc, coeff)), NO FMA, single BF16 RINT

#pragma once

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "../dsv41_k7/moe_draft_local_contract.hpp"
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;

namespace mk2_fused {

using LocalContract = dsv41_k7::TargetMoeContract;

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

constexpr int T_PAD = LocalContract::kTilePad;
constexpr int HALF_M = LocalContract::kHalfRows;
constexpr int D = LocalContract::kHidden;
constexpr int W2_K = LocalContract::kRoutedW2K;
constexpr int MX_GROUP = LocalContract::kMxGroup;
constexpr int SHARED_W2_K = LocalContract::kW2K;
constexpr int W2_N = LocalContract::kOwnerN;
constexpr int W2_PANELS = LocalContract::kW2PanelCount;
constexpr int W2_PACKET = LocalContract::kW2Packet;
constexpr int W2_PACKETS = LocalContract::kW2PacketCount;
constexpr int W2_LANE_BYTES = LocalContract::kW2LaneBytes;     // 160 * 128 / 2
constexpr int W2_EXPANDED_BYTES = LocalContract::kW2ExpandedBytes; // 4 * (160 * 32 + 32)
constexpr int W2_L1_SLOT = 40960;        // 160 * 256
constexpr int W2_L1_STAGES = LocalContract::L1::kW2RingSlots;
constexpr int W2_RAW_SLOTS = 6;
constexpr int W2_RESULT_SLOT = LocalContract::kW2ResultSlot;     // 8 * 160 * 4 per AIV (DualModeSplitM)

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
constexpr int LANE_OFF = LocalContract::kLaneOffset;
constexpr int CUBE_INIT = 14;

// Phase 1 (W13) intra-block events
constexpr int W13_READY = LocalContract::Intra::kW13Ready;      // 0..3 (+16 -> 16..19)
constexpr int W13_FREE = LocalContract::Intra::kW13Free;         // 4..7 (+16 -> 20..23)
constexpr int W13_RES_READY = LocalContract::Intra::kW13ResultReady;  // 8 (+16 -> 24)
constexpr int W13_RES_FREE = LocalContract::Intra::kW13ResultFree;   // 9 (+16 -> 25)

// Phase 2 (W2) intra-block events (after SYNCALL<Mix>, W13 events fully drained)
constexpr int W2_READY = LocalContract::Intra::kW2Ready;       // 0..5 (+16 -> 16..21)
constexpr int W2_FREE = LocalContract::Intra::kW2Free;          // 6..11 (+16 -> 22..27)
constexpr int W2_RES_SHARED = LocalContract::Intra::kW2ResultShared; // 12 (+16 -> 28)
constexpr int W2_RES_EVEN = LocalContract::Intra::kW2ResultEven;   // 13 (+16 -> 29)
constexpr int W2_RES_ODD = LocalContract::Intra::kW2ResultOdd;    // 14 (+16 -> 30)
constexpr int W2_RES_FREE = LocalContract::Intra::kW2ResultFree;   // 15 (+16 -> 31)

// AIC L1 addresses (512 KiB = 524,288 B)
constexpr uint64_t W13_L1_WEIGHT_BASE = LocalContract::L1::kW13WeightBase; // max 327,680 B (4*2*40960 or 2*2*65536)
constexpr uint64_t W13_L1_X = LocalContract::L1::kW13X;            // 81,920 B ([16, 5120] FP8)
constexpr uint64_t W13_L1_SX = LocalContract::L1::kW13SX;          // 2,560 B  ([16, 160] MX_A_ZZ)
constexpr uint64_t W13_L1_SG = LocalContract::L1::kW13SG;          // 51,200 B ([160, 320] MX_B_NN)
constexpr uint64_t W13_L1_SU = LocalContract::L1::kW13SU;          // 51,200 B ([160, 320] MX_B_NN) -> end 514,560 <= 524,288

// Phase 1.5 (shared_w2 in dead W13 L1, before SYNCALL<Mix>)
constexpr uint64_t SW2_L1_X = LocalContract::L1::kSharedX;                 // 5,120 B
constexpr uint64_t SW2_L1_SX = LocalContract::L1::kSharedSX;             // 160 B
constexpr uint64_t SW2_L1_W = LocalContract::L1::kSharedW;              // 51,200 B (512B aligned)
constexpr uint64_t SW2_L1_SW = LocalContract::L1::kSharedSW;            // 1,600 B -> end 58,432

// Phase 2 (W2 L1 addresses)
constexpr uint64_t W2_L1_WEIGHT_BASE = LocalContract::L1::kW2WeightBase;        // 245,760 B (6 * 40,960)
constexpr uint64_t W2_L1_A_BASE = LocalContract::L1::kW2ABase;        // 2 * 36,864 = 73,728 -> end 319,488
constexpr uint64_t W2_L1_SB_BASE = LocalContract::L1::kW2ScaleBBase;       // 2 * 11,520 = 23,040 -> end 343,040 (slot0 preloaded at 320,000!)
constexpr uint64_t W2_L1_SA_BASE = LocalContract::L1::kW2ScaleABase;       // 2 * 1,152  = 2,304  -> end 345,344 <= 524,288

// AIC L0C addresses (256 KiB)
constexpr uint64_t W13_L0C_GATE = 0;             // 20,480 B (max [16, 320] FP32)
constexpr uint64_t W13_L0C_UP = 20480;           // 20,480 B
constexpr uint64_t SW2_L0C_ACC = 20480;          // 10,240 B ([16, 160] FP32 — survives SYNCALL!)
constexpr uint64_t W2_L0C_BASE = 0;              // 2 * 10,240 B (banks 0, 1: 0 and 10,240)

// AIV UB addresses (240 KiB = 245,760 B)
constexpr uint64_t LUT_HIGH_UB = LocalContract::Ub::kLutHigh;         // 256 B
constexpr uint64_t LUT_LOW_UB = LocalContract::Ub::kLutLow;          // 256 B -> end 245,760

// W13 AIV UB layout (K128 / N320 mode):
//   [0 .. 81,920)       : raw[0..3] (4*20480 or 2*40960) — j=0,1 W2 prime writes [0..20,480) after loop!
//   [81,920 .. 164,480) : dec[0..1] (2*41280)
//   [164,480 .. 189,056): W13 FIX result gate+up (2*12288)
//   [189,056 .. 225,000): epilogue scratch (never touches [0..20,480)!)
constexpr uint64_t W13_RAW_UB = LocalContract::Ub::kW13Raw;
constexpr uint64_t W13_DEC_K128_UB = LocalContract::Ub::kW13DecodeK128;
constexpr uint64_t W13_RES_K128_UB = LocalContract::Ub::kW13ResultK128;     // 2 * 12,288 = 24,576 -> end 189,056
constexpr uint64_t W13_EPI_K128_UB = LocalContract::Ub::kW13EpilogueK128;

// W13 AIV UB layout (KPair N256 K256 mode):
//   [0 .. 65,536)       : raw[0..1] (2*32768) — j=0,1 W2 prime writes [0..20,480) after loop!
//   [65,536 .. 197,120) : dec_k256[0..1] (2*65792) — dead before epilogue!
//   [197,120 .. 213,504): W13 FIX result gate+up (2*8192)
//   [65,536 .. 95,000)  : epilogue scratch (reuses dead dec_k256, never touches [0..20,480)!)
constexpr uint64_t W13_DEC_K256_UB = LocalContract::Ub::kW13DecodeK256;
constexpr uint64_t W13_RES_K256_UB = LocalContract::Ub::kW13ResultK256;
constexpr uint64_t W13_EPI_K256_UB = LocalContract::Ub::kW13EpilogueK256;

// W2 AIV UB layout (after SYNCALL<Mix>):
//   [0 .. 61,440)       : w2_raw[0..5] (6*10240) — [0..20,480) ALREADY PRIMED!
//   [61,440 .. 102,656) : w2_dec[0..1] (2*20608)
//   [102,656 .. 118,016): w2_partials [3, 8, 160] FP32 (shared + even/odd ping-pong = 15,360 B)
//   [118,016 .. 130,816): total (5120) + weighted (5120) + bf16 (2560)
//   [244,992 .. 245,248): preloaded coeff[0..7] (8*32 = 256 B, disjoint from W13 & W2!)
constexpr uint64_t W2_RAW_UB = LocalContract::Ub::kW2Raw;
constexpr uint64_t W2_DEC_UB = LocalContract::Ub::kW2Decode;
constexpr uint64_t W2_PARTIALS_UB = LocalContract::Ub::kW2Partials;
constexpr uint64_t W2_TOTAL_UB = LocalContract::Ub::kW2Total;
constexpr uint64_t W2_WEIGHTED_UB = LocalContract::Ub::kW2Weighted;
constexpr uint64_t W2_BF16_UB = LocalContract::Ub::kW2Bf16;
constexpr int MaxRoutedSlots = 40;
constexpr uint64_t W2_COEFF_UB = LocalContract::Ub::kW2Coeff;
static_assert(W2_COEFF_UB >= W2_BF16_UB + HALF_M * W2_N * sizeof(BF16));

template <typename T>
__aicore__ inline __gm__ T* ptr_of(__gm__ int64_t* args, int idx) {
#if defined(DSV41_MOE_DRAFT_LEAF)
    // Draft retains its 48 descriptor/control words for HC, router
    // and receipts. The immutable byte addresses follow those words.
    return reinterpret_cast<__gm__ T*>(args[48+idx]);
#elif defined(DSV41_MOE_TARGET_LEAF)
    return reinterpret_cast<__gm__ T*>(args[idx]);
#else
    auto* t = reinterpret_cast<__gm__ Tensor*>(args[idx]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
#endif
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
