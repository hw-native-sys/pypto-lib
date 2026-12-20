// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#if defined(__DAV_VEC__)
namespace pto {
template <class Row, class Ids, class Weights>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void routeRowVF(typename Ids::TileDType __out__ ids, typename Weights::TileDType __out__ weights,
                typename Row::TileDType __out__ scores, typename Row::TileDType __in__ raw,
                typename Row::TileDType __in__ bias) {
    auto index = (__ubuf__ uint32_t*)__cce_get_tile_ptr(ids);
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(weights);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(raw);
    auto b = (__ubuf__ float*)__cce_get_tile_ptr(bias);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(scores);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        vector_f32 zero, one;
        vbr(zero, 0.0f);
        vbr(one, 1.0f);
#pragma unroll 2
        for (uint16_t i = 0; i < 6; ++i) {
            vector_f32 value, halfExp, t, p, c, negative, positive, score;
            MaskReg above;
            vlds(value, x, i * 64, NORM);
            vcmps_gt(above, value, 0.0f, all);
            vabs(halfExp, value, all);
            vmuls(halfExp, halfExp, -0.5f, all, MODE_ZEROING);
            vexp(halfExp, halfExp, all, MODE_ZEROING);
            vmul(t, halfExp, halfExp, all, MODE_ZEROING);
            vsub(t, one, t, all, MODE_ZEROING);
            vbr(p, 0.000471802573883906f);
            vbr(c, -0.0004226923920214176f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, -8.536428504157811e-05f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.002192076062783599f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.000292900949716568f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.004986039828509092f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.011144610121846199f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.03287079185247421f);
            vmula(c, p, t, all, MODE_ZEROING);
            vbr(p, 0.11599518358707428f);
            vmula(p, c, t, all, MODE_ZEROING);
            vbr(c, 0.8325546383857727f);
            vmula(c, p, t, all, MODE_ZEROING);
            vmul(negative, halfExp, c, all, MODE_ZEROING);
            vmax(positive, value, zero, all, MODE_ZEROING);
            vmula(positive, negative, negative, all, MODE_ZEROING);
            vsqrt(positive, positive, all, MODE_ZEROING);
            vsel(score, positive, negative, above);
            vsts(score, s, i * 64, NORM_B32, all);
        }

        // Keep all biased chunks in registers and gather the unmodified scores once.
        vector_f32 biased[6];
        vector_u32 lane, expert[6];
        vci((vector_s32&)lane, 0, INC_ORDER);
        mem_bar(VST_VLD);
#pragma unroll
        for (uint16_t i = 0; i < 6; ++i) {
            vector_f32 score, correction;
            vlds(score, s, i * 64, NORM);
            vlds(correction, b, i * 64, NORM);
            vadd(biased[i], score, correction, all, MODE_ZEROING);
            vadds(expert[i], lane, uint32_t(i * 64), all, MODE_ZEROING);
        }

        MaskReg full = pset_b32(PAT_VL8), selected, positive;
        vector_u32 winners;
        vector_f32 removed;
        vbr(winners, 0u);
        vbr((vector_u32&)removed, 0xff800000u);  // FP32 negative infinity.
        for (uint16_t rank = 0; rank < 6; ++rank) {
            // Strict comparisons preserve the earliest chunk at each lane.
            vector_f32 best = biased[0];
            vector_u32 bestId = expert[0];
#pragma unroll
            for (uint16_t i = 1; i < 6; ++i) {
                MaskReg better;
                vcmp_gt(better, biased[i], best, all);
                vsel(best, biased[i], best, better);
                vsel(bestId, expert[i], bestId, better);
            }
            // Across lanes, take the smallest absolute expert ID tied for the maximum.
            vector_f32 maximum;
            vector_u32 winner;
            MaskReg tied, dest;
            vcmax(maximum, best, all, MODE_ZEROING);
            vdup(maximum, maximum, all, POS_LOWEST, MODE_ZEROING);
            vcmp_eq(tied, best, maximum, all);
            vcmin(winner, bestId, tied, MODE_ZEROING);
            vdup(winner, winner, all, POS_LOWEST, MODE_ZEROING);
            vcmps_eq(dest, lane, uint32_t(rank), full);
            vsel(winners, winner, winners, dest);
#pragma unroll
            for (uint16_t i = 0; i < 6; ++i) {
                MaskReg hit;
                vcmp_eq(hit, expert[i], winner, all);
                vsel(biased[i], removed, biased[i], hit);
            }
        }

        vsts(winners, index, 0, NORM_B32, full);
        vcmps_lt(selected, lane, 6u, full);
        vector_f32 value, total;
        vgather2(value, s, winners, selected);
        vsel(value, value, zero, selected);
        // Preserve the eight-lane XOR reduction order with two zero lanes.
        total = value;
#pragma unroll
        for (uint16_t i = 0; i < 3; ++i) {
            vector_u32 bit, perm;
            vector_f32 other;
            vbr(bit, uint32_t(4 >> i));
            vxor(perm, lane, bit, full);
            vselr((vector_u32&)other, (vector_u32&)total, perm);
            vadd(total, total, other, full, MODE_ZEROING);
        }
        vcmps_gt(positive, total, 0.0f, full);
        vsel(total, total, one, positive);
        vmuls(value, value, 1.5f, full, MODE_ZEROING);
        vdiv(value, value, total, full, MODE_ZEROING);
        vsts(value, out, 0, NORM_B32, full);
    }
}

// Each expert's earliest lane owns its slot in the row-major Top6 traversal.
template <class Ids, class Weights, class First, class Active, class Coeff, class Count>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void compactVF(typename Active::TileDType __out__ ids, typename Coeff::TileDType __out__ coeff,
               typename Count::TileDType __out__ count, typename First::TileDType __out__ first,
               typename Ids::TileDType __in__ rowIds, typename Weights::TileDType __in__ rowWeights,
               uint32_t lanes) {
    auto index = (__ubuf__ uint32_t*)__cce_get_tile_ptr(ids);
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(coeff);
    auto size = (__ubuf__ uint32_t*)__cce_get_tile_ptr(count);
    auto map = (__ubuf__ uint32_t*)__cce_get_tile_ptr(first);
    auto ix = (__ubuf__ uint32_t*)__cce_get_tile_ptr(rowIds);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(rowWeights);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), valid = CreatePredicate<float>(lanes), live, unique;
        vector_u32 lane, token, low, col, expert, earliest;
        vector_f32 value;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshrs(token, lane, 3, all, MODE_ZEROING);
        vbr(low, 7u);
        vand(col, lane, low, all, MODE_ZEROING);
        vcmps_lt(live, col, 6u, valid);
        vgather2(expert, ix, lane, live);
        vgather2(value, weights, lane, live);
#pragma unroll
        for (uint16_t i = 0; i < Ids::Cols / 8; ++i) {
            MaskReg row;
            vcmps_eq(row, token, uint32_t(Ids::Cols / 8 - 1 - i), live);
            vscatter(lane, map, expert, row);
            mem_bar(VST_VST);
        }
        mem_bar(VST_VLD);
        vgather2(earliest, map, expert, live);
        vcmp_eq(unique, earliest, lane, live);

        // Exclusive scan of the first occurrences. Lane 63 holds the final count.
        vector_u32 prefix, owner, offset;
        vbr(prefix, 0u);
        vusqz(prefix, unique);
        vselr(owner, prefix, earliest);
        vshls(offset, owner, 4, live, MODE_ZEROING);
        vadd(offset, offset, token, live, MODE_ZEROING);
        if constexpr (Active::Cols == 16) {
            vcmps_lt(unique, prefix, 16u, unique);
            vcmps_lt(live, owner, 16u, live);
        }
        vscatter(expert, index, prefix, unique);
        vscatter(value, out, offset, live);
        vector_u32 last;
        vbr(last, 63u);
        vselr(prefix, prefix, last);
        if constexpr (Active::Cols == 16) {
            vector_u32 limit;
            vbr(limit, 16u);
            vmin(prefix, prefix, limit, all, MODE_ZEROING);
        }
        vsts(prefix, size, 0, NORM_B32, all);
    }
}
} // namespace pto
#endif
