// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Compact native K7 commands and scratch inside the existing Draft MoE workspace.
#pragma once

namespace draft_ffn::direct {
using namespace pto;
using LocalContract = dsv41_k7::TargetMoeContract;
using F4 = float4_e2m1x2_t;
constexpr int Hidden = LocalContract::kHidden, N = LocalContract::kOwnerN;
constexpr int Components = 6, Tokens = 8, MaxRows = 48, ScaleStride = 32;
constexpr int DraftW2Split = LocalContract::kDraftW2Split;
constexpr int DraftW2Flag = LocalContract::kDraftW2Ffts;
constexpr int DraftW2Intra = LocalContract::kDraftW2Intra;
static_assert(DraftW2Intra > MOE_LOCAL_NORM_READY && DraftW2Intra > MOE_LOCAL_PLAN_READY);
constexpr int W2BatchRows = LocalContract::kDraftW2BatchRows;
constexpr int Ready = LocalContract::Intra::kGroupedReady;
constexpr int Free = LocalContract::Intra::kGroupedFree;
constexpr int RestoreReady = LocalContract::Intra::kSharedReady;
constexpr int RawUb = LocalContract::Ub::kDraftRaw;
constexpr int TotalUb = LocalContract::Ub::kDraftTotal, OutUb = LocalContract::Ub::kDraftOutput;
constexpr int RestoreTableUb = LocalContract::Ub::kDraftRestore;
static_assert(RawUb >= 9472 + 4 * 16 * 4 && RawUb + W2BatchRows * N * 4 <= TotalUb);
static_assert(TotalUb + Tokens * N * 4 <= OutUb && OutUb + Tokens * N * 2 <= RestoreTableUb);
static_assert(RestoreTableUb + 64 * 4 <= 240 * 1024 && RestoreReady + 16 < 32);
constexpr Field X4 = COLLAPSED;
constexpr Field XScale = static_cast<Field>(X4 + MaxRows * Hidden / 2);
constexpr Field YScale = static_cast<Field>(Y + W2BatchRows * 160);
constexpr Field DigitTable = static_cast<Field>(draft_group::DigitTable);
static_assert(XScale + MaxRows * 160 <= SQ && YScale + W2BatchRows * ScaleStride <= DigitTable);
static_assert(DigitTable + draft_group::DigitBytes <= IDS && COUNT + 128 <= LOGITS);
static_assert(COEFF + 21 * 64 <= COUNT && 32 * N == Hidden);
namespace grouped_w13 {
constexpr int GateRaw = 0, UpRaw = 36864, Epilogue = 98304, Rows = MaxRows;
using direct::Free;
using direct::Ready;
} // namespace grouped_w13

// PlanDone completes on PIPE_S before any reader gets here. Read the
// immutable command list directly from the device, including when the
// previous layer used the same scratch lines. No cached scalar refills.
struct DraftLaunch {
    __gm__ uint32_t* data;
    __aicore__ explicit inline DraftLaunch(Args args) : data(draft_ffn::data<uint32_t>(args, COUNT)) {}
#ifdef __DAV_VEC__
    // The V0 route image is disjoint from the digit LUT and W13 scratch.
    static constexpr int PlanUb = 192 * 1024;
    __aicore__ inline uint32_t word(int i) const {
        return reinterpret_cast<__ubuf__ uint32_t*>(PlanUb)[i];
    }
    __aicore__ inline uint32_t read(int slot) const { return word(4 + slot); }
#else
    __aicore__ inline uint32_t read(int slot) const { return ld_dev(data + 4 + slot, 0); }
#endif
};

// A window covers the first and last live token and is rounded to M16.
__aicore__ inline unsigned front_window(unsigned mask) {
    mask &= 255;
    if (!mask) return 0;
    const int first = __builtin_ctz(mask | 256u) * Components;
    const int last = (32 - __builtin_clz(mask | 1u)) * Components;
    const int rows = ((last - first + 15) / 16) * 16;
    const int limit = MaxRows - rows;
    return ((first < limit ? first : limit) << 8) | rows;
}

struct Job {
    int expert;
    int begin;
    int width;
};

// Fill the first wave in order of prolog cost, assigning the four HC
// owners last. Split N96 as 64+32, then as 32+32+32, before leaving
// any cluster idle. At U=11..13 a short second wave divides only the
// overflow strips and never delays the first eight experts.
__aicore__ inline Job panel(int owner, int count, int wave) {
    const int lane = (owner + 14) & 31;
    const int strips = 3 * count;
    if (strips > 32) {
        const bool split_tail = wave && count <= 13;
        const int strip = wave ? 32 + (split_tail ? lane / 3 : lane) : lane;
        if (strip >= strips) return {-1, 0, 0};
        return {strip / 3, strip % 3 * 96 + (split_tail ? lane % 3 * 32 : 0), split_tail ? 32 : 96};
    }
    if (wave) return {-1, 0, 0};
    const int whole = strips * 2 > 32 ? strips * 2 - 32 : 0;
    if (lane < whole) return {lane / 3, lane % 3 * 96, 96};
    const int pairs = strips * 3 > 32 ? strips * 3 - 32 - 2 * whole : 0;
    const int part = lane - whole;
    if (part < 2 * pairs) {
        const int strip = whole + part / 2;
        return {strip / 3, strip % 3 * 96 + part % 2 * 64, part % 2 ? 32 : 64};
    }
    const int index = part - 2 * pairs;
    const int strip = whole + pairs + index / 3;
    if (strip >= strips) return {-1, 0, 0};
    return {strip / 3, strip % 3 * 96 + index % 3 * 32, 32};
}

} // namespace draft_ffn::direct
