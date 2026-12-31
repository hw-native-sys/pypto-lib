// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Included inside draft::fast on AIV. The complete route stays in one UB.
#pragma once

using RouteVec = Tile<TileType::Vec, uint32_t, 1, 64>;
static_assert(kDraftK == 3 && kDraftRows * kDraftK == 21 && kDraftExp == 128);

// A full-width head-to-head maximum covers both halves of a token.
// Recover the smallest global ID on an exact tie, then clear just that
// lane. We normalize the three original, unbiased scores in rank order.
__tf__ __aicore__ inline void seven_rows(DraftPartTile::TileDType __in__ score_arg,
                                         DraftBiasTile::TileDType __in__ bias_arg,
                                         RouteVec::TileDType __out__ ids_arg,
                                         RouteVec::TileDType __out__ gains_arg, float scale) {
    auto *scores = (__ubuf__ float *)__cce_get_tile_ptr(score_arg);
    auto *bias = (__ubuf__ float *)__cce_get_tile_ptr(bias_arg);
    auto *out = (__ubuf__ uint32_t *)__cce_get_tile_ptr(ids_arg);
    auto *gains = (__ubuf__ float *)__cce_get_tile_ptr(gains_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL), single = pset_b32(PAT_VL1);
        vector_f32 low_bias, high_bias, minus, one;
        vector_s32 low_id, high_id, invalid;
        vlds(low_bias, bias, 0, NORM);
        vlds(high_bias, bias, 64, NORM);
        vci(low_id, 0, INC_ORDER);
        vci(high_id, 64, INC_ORDER);
        vbr(minus, -3.402823e38f);
        vbr(invalid, 128);
        vbr(one, 1.0f);
        for (uint16_t row = 0; row < 7; ++row) {
            vector_f32 low, high, lo, hi, sum, values[3];
            vlds(lo, scores, row * 128, NORM);
            vlds(hi, scores, row * 128 + 64, NORM);
            vadd(low, lo, low_bias, full, MODE_ZEROING);
            vadd(high, hi, high_bias, full, MODE_ZEROING);
#pragma unroll
            for (uint16_t k = 0; k < 3; ++k) {
                vector_f32 peak, each, value;
                vector_s32 id, winner;
                MaskReg l, h;
                vmax(each, low, high, full, MODE_ZEROING);
                vcmax(peak, each, full);
                vdup(peak, peak, full, POS_LOWEST, MODE_ZEROING);
                vcmp_eq(l, low, peak, full);
                vcmp_eq(h, high, peak, full);
                vsel(id, high_id, invalid, h);
                vsel(id, low_id, id, l);
                vcmin(winner, id, full, MODE_ZEROING);
                vsts((vector_u32 &)winner, out, row * 8 + k, ONEPT_B32, single);
                vdup(winner, winner, full, POS_LOWEST, MODE_ZEROING);
                vcmp_eq(l, low_id, winner, full);
                vcmp_eq(h, high_id, winner, full);
                vsel(low, minus, low, l);
                vsel(high, minus, high, h);
                vsel(value, lo, hi, l);
                vector_u32 position, mask;
                vbr(mask, 63u);
                vand(position, (vector_u32 &)winner, mask, full, MODE_ZEROING);
                vselr((vector_u32 &)values[k], (vector_u32 &)value, position);
            }
            // The padded eight-lane XOR fold adds lanes zero and two first.
            vadd(sum, values[0], values[2], full, MODE_ZEROING);
            vadd(sum, sum, values[1], full, MODE_ZEROING);
            MaskReg positive;
            vcmps_gt(positive, sum, 0.0f, full);
            vsel(sum, sum, one, positive);
#pragma unroll
            for (uint16_t k = 0; k < 3; ++k) {
                vector_f32 normalized;
                vmuls(normalized, values[k], scale, full, MODE_ZEROING);
                vdiv(normalized, normalized, sum, full, MODE_ZEROING);
                vsts(normalized, gains, row * 8 + k, ONEPT_B32, single);
            }
        }
    }
}

using RouteTable = RouteVec;

// Rank each expert by its earliest live row-major lane. Preserve the
// original W2 restore order, including a route whose coefficient is zero.
__tf__ __aicore__ inline void compact_edges(
    RouteVec::TileDType __in__ ids_arg, RouteVec::TileDType __in__ gains_arg,
    RouteTable::TileDType __out__ restore_arg,
    RouteVec::TileDType __out__ header_arg) {
    auto *ids = (__ubuf__ uint32_t *)__cce_get_tile_ptr(ids_arg);
    auto *gains = (__ubuf__ uint32_t *)__cce_get_tile_ptr(gains_arg);
    auto *restore = (__ubuf__ uint32_t *)__cce_get_tile_ptr(restore_arg);
    auto *header = (__ubuf__ uint32_t *)__cce_get_tile_ptr(header_arg);
    __VEC_SCOPE__ {
        auto full = pset_b32(PAT_ALL);
        auto onept = pset_b32(PAT_VL1);
        vector_u32 lane, col, token, seven, one, zero, id, gain, invalid, limit;
        vci((vector_s32 &)lane, 0, INC_ORDER);
        vbr(seven, 7u); vbr(one, 1u); vbr(zero, 0u); vbr(invalid, 0xffffffffu);
        vand(col, lane, seven, full, MODE_ZEROING);
        vshrs(token, lane, 3u, full, MODE_ZEROING);
        MaskReg live, available;
        vcmps_lt(available, token, 7u, full);
        vcmps_lt(live, col, 3u, available);
        vlds(id, ids, 0, NORM);
        vlds(gain, gains, 0, NORM);
        vector_u32 flags, exp;
        vbr(limit, 0x7f800000u);
        vand(exp, gain, limit, full, MODE_ZEROING);
        MaskReg legal, finite;
        vcmps_lt(legal, id, 128u, live);
        vcmp_gt(finite, limit, exp, legal);
        vsel(flags, zero, one, finite);
        vsel(flags, flags, zero, live);
        vector_u32 count, earlier, mask;
        vector_u32 first = invalid;
        count = zero; earlier = zero; mask = zero;
#pragma clang loop unroll(disable)
        for (uint16_t row = 0; row < 7; ++row) {
            vector_u32 matches = zero;
#pragma unroll
            for (uint16_t j = 0; j < 3; ++j) {
                vector_u32 e, inc;
                vlds(e, ids, row * 8 + j, BRC_B32);
                MaskReg eq;
                vcmp_eq(eq, id, e, live);
                vector_u32 pos;
                vbr(pos, static_cast<uint32_t>(row * 8 + j));
                vsel(pos, pos, invalid, eq);
                vmin(first, first, pos, full, MODE_ZEROING);
                vsel(inc, one, zero, eq);
                vadd(matches, matches, inc, full, MODE_ZEROING);
            }
            MaskReg prev, duplicate;
            vcmps_gt(duplicate, matches, 1u, live);
            vsel(flags, one, flags, duplicate);
            vcmps_gt(prev, token, (uint32_t)row, live);
            vector_u32 before, bit;
            vsel(before, matches, zero, prev);
            vadd(earlier, earlier, before, full, MODE_ZEROING);
            vadd(count, count, matches, full, MODE_ZEROING);
            vshls(bit, matches, (uint32_t)row, full, MODE_ZEROING);
            vor(mask, mask, bit, full, MODE_ZEROING);
        }
        vector_u32 bad;
        vcmax(bad, flags, full, MODE_ZEROING);
        vdup(bad, bad, full, POS_LOWEST, MODE_ZEROING);
        MaskReg healthy, head;
        vcmps_eq(healthy, bad, 0u, full);
        pand(live, live, healthy, full);
        vcmps_eq(head, earlier, 0u, live);
        vector_u32 size, leader, probe, slot, offset;
        vmuls(size, count, 6u, head, MODE_ZEROING);
        vadds(size, size, 15u, head, MODE_ZEROING);
        vshrs(size, size, 4u, full, MODE_ZEROING);
        vshls(size, size, 4u, full, MODE_ZEROING);
        // Prefix-scan the 64 route lanes in six vector stages. A
        // follower reads its head's exclusive offsets. Inactive lane
        // 63 reads the total even when the last live expert is unique.
        vsel(leader, one, zero, head);
        slot = leader;
        offset = size;
        vector_u32 wrap;
        vbr(wrap, 63u);
#pragma clang loop unroll(disable)
        for (uint16_t stage = 0; stage < 6; ++stage) {
            const uint32_t distance = 1u << stage;
            vector_u32 index, ranks, lengths;
            vadds(index, lane, 64u - distance, full, MODE_ZEROING);
            vand(index, index, wrap, full, MODE_ZEROING);
            vselr(ranks, slot, index);
            vselr(lengths, offset, index);
            MaskReg low;
            vcmps_lt(low, lane, distance, full);
            vsel(ranks, zero, ranks, low);
            vsel(lengths, zero, lengths, low);
            vadd(slot, slot, ranks, full, MODE_ZEROING);
            vadd(offset, offset, lengths, full, MODE_ZEROING);
        }
        vector_u32 prefix, base_offset;
        vsub(prefix, slot, leader, full, MODE_ZEROING);
        vsub(base_offset, offset, size, full, MODE_ZEROING);
        vsel(probe, first, lane, live);
        vselr(slot, prefix, probe);
        vselr(offset, base_offset, probe);
        vector_u32 u, rows, jobs;
        vdup(u, slot, full, POS_HIGHEST, MODE_ZEROING);
        vdup(rows, offset, full, POS_HIGHEST, MODE_ZEROING);
        vbr(jobs, 21u);
        vsts(u, header, 0, ONEPT_B32, onept);
        vsts(rows, header, 1, ONEPT_B32, onept);
        vsts(jobs, header, 2, ONEPT_B32, onept);
        vsts(zero, header, 3, ONEPT_B32, onept);
        // Transpose the restore plan into seven 32-byte records. Each
        // token ranks its three edges by the first-occurrence expert
        // order. Indices name absolute rows in V1's padded FIX image.
        vector_u32 dst, next, base, order, position, prior, inc;
        vshls(base, token, 3u, full, MODE_ZEROING);
        order = zero;
#pragma unroll
        for (uint16_t j = 0; j < 3; ++j) {
            vadds(position, base, static_cast<uint32_t>(j), full, MODE_ZEROING);
            vselr(prior, first, position);
            MaskReg less;
            vcmp_gt(less, first, prior, live);
            vsel(inc, one, zero, less);
            vadd(order, order, inc, full, MODE_ZEROING);
        }
        vshls(dst, order, 1u, live, MODE_ZEROING);
        vadd(dst, base, dst, full, MODE_ZEROING);
        vadds(next, dst, 1u, full, MODE_ZEROING);
        vmuls(position, earlier, 6u, full, MODE_ZEROING);
        vadd(position, offset, position, full, MODE_ZEROING);
        vscatter(position, restore, dst, live);
        vscatter(gain, restore, next, live);

        // Four header words precede the contiguous command array.
        vector_u32 word, moved;
        vshls(word, offset, 20u, full, MODE_ZEROING);
        vshls(moved, size, 14u, full, MODE_ZEROING);
        vor(word, word, moved, full);
        vshls(moved, mask, 7u, full, MODE_ZEROING);
        vor(word, word, moved, full);
        vor(word, word, id, full);
        vadds(dst, slot, 4u, full, MODE_ZEROING);
        vscatter(word, header, dst, head);
    }
}
