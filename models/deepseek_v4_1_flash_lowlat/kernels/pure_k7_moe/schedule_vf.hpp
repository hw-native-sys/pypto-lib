// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

// Each active lane expands the jobs for one U. Scatter addresses are in
// uint32_t words. The packet prefix advances only for a non-empty job.
// The host reference in schedule.hpp checks the serialized layout.
namespace k7_moe {
using namespace pto;
constexpr int OwnerBytes = sizeof(shape::OwnerSchedule);
constexpr int Stride = OwnerBytes / 4;
using Codes = Tile<TileType::Vec, uint64_t, 1, 64>;
using Rows = Tile<TileType::Vec, uint32_t, 1, shape::Slots * Stride>;
static_assert(Stride == 176 && shape::Slots == 48 && shape::MaxJobs == 6);

__tf__ __aicore__ inline void expand_rows(Codes::TileDType __in__ input, Rows::TileDType __out__ output) {
    auto src = (__ubuf__ uint32_t*)__cce_get_tile_ptr(input);
    auto dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        uint32_t lanes = shape::Slots;
        MaskReg active = CreatePredicate<uint32_t>(lanes);
        vector_u32 lane, offset, lo, hi, base, slots, mask, count, packets, early, zero;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vmuls(base, lane, uint32_t(Stride), active, MODE_ZEROING);
        vshls(offset, lane, 1u, active, MODE_ZEROING);
        vgather2(lo, src, offset, active);
        vadds(offset, offset, 1u, active, MODE_ZEROING);
        vgather2(hi, src, offset, active);
        vbr(slots, 63u);
        vbr(mask, 255u);
        vbr(zero, 0u);
        vbr(count, 0u);
        vbr(packets, 0u);
        vbr(early, 0u);
#pragma clang loop unroll(disable)
        for (uint16_t j = 0; j < shape::MaxJobs; ++j) {
            vector_u32 code, slot, part, col, width, step, n, bytes, header, addr, body, tmp, a, b;
            MaskReg live, first, middle, prefix;
            vand(code, lo, mask, active, MODE_ZEROING);
            vshrs(lo, lo, 8u, active, MODE_ZEROING);
            vshls(tmp, hi, 24u, active, MODE_ZEROING);
            vor(lo, lo, tmp, active, MODE_ZEROING);
            vshrs(hi, hi, 8u, active, MODE_ZEROING);
            vand(slot, code, slots, active, MODE_ZEROING);
            vshrs(part, code, 6u, active, MODE_ZEROING);
            vcmps_gt(live, part, 0u, active);
            vcmps_eq(first, part, 1u, live);
            vcmps_eq(middle, part, 2u, live);
            vcmps_lt(prefix, slot, uint32_t(shape::EarlySlots), live);
            vadds(tmp, count, 1u, active, MODE_ZEROING);
            vsel(count, tmp, count, live);
            vadds(tmp, early, 1u, active, MODE_ZEROING);
            vsel(early, tmp, early, prefix);
            vbr(a, 96u);
            vbr(b, 224u);
            vsel(col, a, b, middle);
            vsel(col, zero, col, first);
            vbr(b, 64u);
            vsel(width, a, b, first);
            vbr(a, 128u);
            vsel(width, a, width, middle);
            vbr(a, 320u);
            vbr(b, 512u);
            vsel(step, a, b, first);
            vbr(a, 256u);
            vsel(step, a, step, middle);
            vbr(a, 8u);
            vbr(b, 5u);
            vsel(n, a, b, first);
            vbr(a, 10u);
            vsel(n, a, n, middle);
            vbr(a, 61440u);
            vbr(b, 65536u);
            vsel(bytes, a, b, first);
            vscatter(slot, dst + j * 8, base, live);
            vscatter(col, dst + j * 8 + 1, base, live);
            vscatter(width, dst + j * 8 + 2, base, live);
            vscatter(step, dst + j * 8 + 3, base, live);
            vscatter(packets, dst + j * 8 + 6, base, live);
            vshls(header, slot, 16u, active, MODE_ZEROING);
            vshrs(tmp, bytes, 5u, active, MODE_ZEROING);
            vor(header, header, tmp, active, MODE_ZEROING);
            vmuls(body, col, 5120u, active, MODE_ZEROING);
            vshls(addr, packets, 1u, active, MODE_ZEROING);
            vadd(addr, addr, base, active, MODE_ZEROING);
#pragma clang loop unroll(disable)
            for (uint16_t p = 0; p < 10; ++p) {
                MaskReg present;
                vcmps_gt(present, n, uint32_t(p), live);
                vscatter(body, dst + 48 + p * 2, addr, present);
                vscatter(header, dst + 49 + p * 2, addr, present);
                vadd(body, body, bytes, active, MODE_ZEROING);
            }
            vadd(tmp, packets, n, active, MODE_ZEROING);
            vsel(packets, tmp, packets, live);
        }
        vscatter(count, dst + 160, base, active);
        vscatter(packets, dst + 161, base, active);
        vscatter(early, dst + 162, base, active);
    }
}
} // namespace k7_moe
