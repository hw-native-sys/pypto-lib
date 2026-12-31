// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

// Expand all 48 union sizes in parallel. Each pair of (slot, band)
// occupies one UINT32 word. The last four words hold counts and padding.
namespace moe_workspace {
using namespace pto;
constexpr int OwnerBytes = sizeof(shape::OwnerSchedule);
constexpr int Stride = OwnerBytes / 4;
using Codes = Tile<TileType::Vec, uint64_t, 1, 64>;
using Rows = Tile<TileType::Vec, uint32_t, 1, shape::Slots * Stride>;
static_assert(Stride == 8 && shape::Slots == 48 && shape::MaxJobs == 8);

__tf__ __aicore__ inline void expand_rows(Codes::TileDType __in__ input, Rows::TileDType __out__ output) {
    auto src = (__ubuf__ uint32_t*)__cce_get_tile_ptr(input);
    auto dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        uint32_t lanes = shape::Slots;
        MaskReg active = CreatePredicate<uint32_t>(lanes);
        vector_u32 lane, offset, lo, hi, base, slots, mask, count, front, early, zero, pair;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vmuls(base, lane, uint32_t(Stride), active, MODE_ZEROING);
        vshls(offset, lane, 1u, active, MODE_ZEROING);
        vgather2(lo, src, offset, active);
        vadds(offset, offset, 1u, active, MODE_ZEROING);
        vgather2(hi, src, offset, active);
        vbr(slots, 3u);
        vbr(mask, 255u);
        vbr(zero, 0u);
        vbr(count, 0u);
        vbr(front, 0u);
        vbr(early, 0u);
#pragma clang loop unroll(disable)
        for (uint16_t j = 0; j < shape::MaxJobs / 2; ++j) {
#pragma unroll
            for (uint16_t side = 0; side < 2; ++side) {
                vector_u32 code, slot, part, tmp, tail_slot, tail_band;
                MaskReg live, tail, prefix;
                vand(code, lo, mask, active, MODE_ZEROING);
                vshrs(lo, lo, 8u, active, MODE_ZEROING);
                vshls(tmp, hi, 24u, active, MODE_ZEROING);
                vor(lo, lo, tmp, active, MODE_ZEROING);
                vshrs(hi, hi, 8u, active, MODE_ZEROING);
                vcmps_lt(live, code, 240u, active);
                vcmps_ge(tail, code, 192u, live);
                vshrs(slot, code, 2u, active, MODE_ZEROING);
                vand(part, code, slots, active, MODE_ZEROING);
                vadds(tail_slot, code, uint32_t(-192), active, MODE_ZEROING);
                vbr(tail_band, 4u);
                vsel(slot, tail_slot, slot, tail);
                vsel(part, tail_band, part, tail);
                vadds(tmp, count, 1u, active, MODE_ZEROING);
                vsel(count, tmp, count, live);
                vcmps_lt(prefix, slot, uint32_t(shape::EarlySlots), live);
                vadds(tmp, early, 1u, active, MODE_ZEROING);
                vsel(early, tmp, early, prefix);
                vcmps_lt(prefix, slot, 8u, live);
                vadds(tmp, front, 1u, active, MODE_ZEROING);
                vsel(front, tmp, front, prefix);
                vshls(part, part, 8u, active, MODE_ZEROING);
                vor(tmp, slot, part, active, MODE_ZEROING);
                vsel(tmp, tmp, zero, live);
                if (side == 0) pair = tmp;
                else {
                    vshls(tmp, tmp, 16u, active, MODE_ZEROING);
                    vor(pair, pair, tmp, active, MODE_ZEROING);
                }
            }
            vscatter(pair, dst + j, base, active);
        }
        vscatter(count, dst + 4, base, active);
        vscatter(early, dst + 5, base, active);
        vscatter(front, dst + 6, base, active);
    }
}
} // namespace moe_workspace
