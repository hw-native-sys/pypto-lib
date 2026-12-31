// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Included in the binder or the FFN argument namespace after target.hpp.

constexpr int TARGET_SLOTS = dspark::WIDTH == 5 ? 40 : 48;
constexpr int ROUTE_LANES = (dspark::WIDTH + 1) * 8;
static_assert(ROUTE_LANES <= 64);
static_assert(moe_workspace::Packet % 64 == 0 && moe_workspace::PacketBytes % 64 == 0);
static_assert(moe_workspace::Compact + 6 * sizeof(uint64_t) <= moe_workspace::PacketBytes);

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

#if defined(__DAV_VEC__)
// The same static layout serves the step binder and the standalone MoE kernel.
// Only W2 restore needs a generation-specific destination, passed separately.
using Bytes = __gm__ uint8_t*;
template<class Store>
__aicore__ inline void fill_packet(Store store, Bytes base, Bytes bias, Bytes w13, Bytes s13,
                                   Bytes w2, Bytes s2, Bytes shared_w, Bytes shared_sw) {
    namespace leaf = ::expert_kernels::moe;
    auto put = [=](int i, __gm__ uint8_t* ptr) __aicore__ {
        store(i, reinterpret_cast<uint64_t>(ptr));
    };
    put(leaf::Weight, w2);
    put(leaf::WeightScale, s2);
    put(leaf::ExpertIndex, base + IDS);
    put(grouped_w13::Weight, w13);
    put(grouped_w13::WeightScale, s13);
    put(grouped_w13::Lut, base + moe_workspace::Lut);
    put(leaf::Experts, base + COUNT);
    put(leaf::RouteMask, base + moe_workspace::Masks);
    put(10, base + SHARED_X);
    put(11, base + SHARED_SX);
    put(12, shared_w);
    put(13, shared_sw);
    put(leaf::RouteWeights, base + COEFF);
    put(leaf::Activation, base + moe_workspace::Y4);
    put(leaf::ActivationScale, base + moe_workspace::YScale);
    put(grouped_w13::InputFp8, base + X);
    put(grouped_w13::InputScale, base + SX);
    put(moe_workspace::shape::PlanArg, base + moe_workspace::Plan);
    put(moe_workspace::shape::ScheduleArg, base + moe_workspace::Schedule);
    store(leaf::RunW13, 1);
    store(leaf::WireRow, 0);
    store(lowlat::moe::kW2BurstLayoutArg, lowlat::moe::kW2BurstLayout);
    store(moe_workspace::shape::RecordArg, moe_workspace::shape::Record);

    constexpr int sel = moe_workspace::Select / 8, cmp = moe_workspace::Compact / 8;
    put(sel, base + LOGITS);
    put(sel + 1, bias);
    put(sel + 2, base + ROW_IDS);
    put(sel + 3, base + ROW_WEIGHTS);
    put(cmp, base + ROW_IDS);
    put(cmp + 1, base + ROW_WEIGHTS);
    put(cmp + 2, base + IDS);
    put(cmp + 3, base + moe_workspace::Masks);
    put(cmp + 4, base + COEFF);
    put(cmp + 5, base + COUNT);
}
#endif
