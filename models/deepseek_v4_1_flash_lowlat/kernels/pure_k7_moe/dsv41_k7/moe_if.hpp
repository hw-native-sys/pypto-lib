// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "config.hpp"
#include "moe_draft_local_contract.hpp"

namespace dsv41_k7::moe {

struct TargetRouterS8 {
    uint64_t gate;        // normalized BF16, router BF16, FP32 logits
    uint64_t select;      // logits, bias, per-row top-6 IDs and gains
    uint64_t compact;     // IDs, gains, union IDs, token masks, coefficients, U
    uint64_t union_count;
};
static_assert(sizeof(TargetRouterS8) == 32);

inline constexpr uint64_t kW2BurstLayout = 1;
inline constexpr int kW2BurstLayoutArg = 27;
inline constexpr size_t kW2BurstOwnerCols = kHiddenSize / kNumClusters;
inline constexpr size_t kW2BurstPanelPayloadBytes = kW2BurstOwnerCols * 320 / 2;
inline constexpr size_t kW2BurstPanelScaleBytes = kW2BurstOwnerCols * (320 / 32);
inline constexpr size_t kW2BurstPanelBytes = kW2BurstPanelPayloadBytes + kW2BurstPanelScaleBytes;
static_assert(kW2BurstPanelBytes == 27200);
static_assert(kW2BurstPanelBytes == TargetMoeContract::Panels::kPayloadBytes);
inline constexpr int kSharedProjectionTile = 32;
inline constexpr int kSharedProjectionOwners = 2 * kTp8ExpertInter / kSharedProjectionTile;
inline constexpr int kRouterProjectionOwners = kTargetExperts / 32;
static_assert(kSharedProjectionOwners + kRouterProjectionOwners <= kNumClusters);

// Track 3 -> Track 1 unified device-side interface for Pure TP8 S=8 Adaptive MXFP4 MoE.
// Implementation lives under csrc/ascend_kernels/moe/mk2_tp8_s8.hpp.
// Hard constraints:
//   - Real 1017 Pure TP8 weights (N=288/rank, eliminate K288->K320 padding via L1-only 10th group)
//   - AIV hot-loop text size <= 12 KiB (A5 16 KiB AIV L1I budget)
//   - Returns unique active expert count U for telemetry/Swimlane metadata.

#ifdef __CCE_AICORE__
// Draft's rank-local binder stages the original compact W2 carrier.
__aicore__ void prepare_draft_moe_token(uint64_t moe_pkt, int token);
__aicore__ uint32_t run_draft_mk2_tp8_s8(uint64_t moe_pkt, int cluster, int role);
// Requires one outstanding Draft X4 credit per Cube on C7.
__aicore__ uint32_t run_draft_w13_queued(uint64_t moe_pkt, int cluster);
__aicore__ uint32_t run_draft_w13_cube(uint64_t moe_pkt, int cluster);
__aicore__ void run_draft_w2_cube(uint64_t moe_pkt, int cluster, uint32_t count);
#endif

}  // namespace dsv41_k7::moe
