// Included inside draft::fast on AIV. The complete route stays in one UB.
#pragma once
#include <dsv41_k7/moe_draft_local_contract.hpp>


using RouteVec = Tile<TileType::Vec, uint32_t, 1, 64>;
using RouteTable = Tile<TileType::Vec, uint32_t, 1, 24 * 16>;
static_assert(kDraftK == 3 && kDraftRows * kDraftK == 21 && kDraftExp == 128);

// A full-width head-to-head maximum covers both halves of a token.
// Recover the smallest global ID on an exact tie, then clear just that
// lane. We normalize the three original, unbiased scores in rank order.
__tf__ __aicore__ inline void seven_rows(DraftPartTile::TileDType __in__ score_arg,
                                         DraftBiasTile::TileDType __in__ bias_arg,
                                         RouteVec::TileDType __out__ ids_arg,
                                         RouteVec::TileDType __out__ gains_arg, float scale)
{
    auto* scores=(__ubuf__ float*)__cce_get_tile_ptr(score_arg);
    auto* bias=(__ubuf__ float*)__cce_get_tile_ptr(bias_arg);
    auto* out=(__ubuf__ uint32_t*)__cce_get_tile_ptr(ids_arg);
    auto* gains=(__ubuf__ float*)__cce_get_tile_ptr(gains_arg);
    __VEC_SCOPE__ {
        const auto full=pset_b32(PAT_ALL), single=pset_b32(PAT_VL1);
        vector_f32 low_bias,high_bias,minus,one;
        vector_s32 low_id,high_id,invalid;
        vlds(low_bias,bias,0,NORM);
        vlds(high_bias,bias,64,NORM);
        vci(low_id,0,INC_ORDER);
        vci(high_id,64,INC_ORDER);
        vbr(minus,-3.402823e38f);
        vbr(invalid,128);
        vbr(one,1.0f);
        for(uint16_t row=0;row<7;++row) {
            vector_f32 low,high,lo,hi,sum,values[3];
            vlds(lo,scores,row*128,NORM);
            vlds(hi,scores,row*128+64,NORM);
            vadd(low,lo,low_bias,full,MODE_ZEROING);
            vadd(high,hi,high_bias,full,MODE_ZEROING);
            vbr(sum,0.0f);
#pragma unroll
            for(uint16_t k=0;k<3;++k) {
                vector_f32 peak,each,value;
                vector_s32 id,winner;
                MaskReg l,h;
                vmax(each,low,high,full,MODE_ZEROING);
                vcmax(peak,each,full);
                vdup(peak,peak,full,POS_LOWEST,MODE_ZEROING);
                vcmp_eq(l,low,peak,full);
                vcmp_eq(h,high,peak,full);
                vsel(id,high_id,invalid,h);
                vsel(id,low_id,id,l);
                vcmin(winner,id,full,MODE_ZEROING);
                vsts((vector_u32&)winner,out,row*8+k,ONEPT_B32,single);
                vdup(winner,winner,full,POS_LOWEST,MODE_ZEROING);
                vcmp_eq(l,low_id,winner,full);
                vcmp_eq(h,high_id,winner,full);
                vsel(low,minus,low,l);
                vsel(high,minus,high,h);
                vsel(value,lo,hi,l);
                vector_u32 position,mask;
                vbr(mask,63u);
                vand(position,(vector_u32&)winner,mask,full,MODE_ZEROING);
                vselr((vector_u32&)values[k],(vector_u32&)value,position);
                vadd(sum,sum,values[k],full,MODE_ZEROING);
            }
            vdiv(sum,one,sum,full);
#pragma unroll
            for(uint16_t k=0;k<3;++k) {
                vector_f32 normalized;
                vmul(normalized,values[k],sum,full,MODE_ZEROING);
                vmuls(normalized,normalized,scale,full,MODE_ZEROING);
                vsts(normalized,gains,row*8+k,ONEPT_B32,single);
            }
        }
    }
}

// Every live lane owns an (expert, token) key. Comparison against the
// other 21 keys replaces the scalar linked lists. An expert's first token
// is its only metadata writer. Slot and offset are counts of lesser IDs
// and sums of their padded lengths, so expert order is exactly ascending.
__tf__ __aicore__ inline void compact_edges(
    RouteVec::TileDType __in__ ids_arg, RouteVec::TileDType __in__ gains_arg,
    RouteVec::TileDType __out__ experts_arg, RouteVec::TileDType __out__ masks_arg,
    RouteTable::TileDType __out__ restore_arg, RouteTable::TileDType __out__ geom_arg,
    RouteVec::TileDType __out__ header_arg) {
    auto *ids = (__ubuf__ uint32_t *)__cce_get_tile_ptr(ids_arg);
    auto *gains = (__ubuf__ uint32_t *)__cce_get_tile_ptr(gains_arg);
    auto *experts = (__ubuf__ uint32_t *)__cce_get_tile_ptr(experts_arg);
    auto *masks = (__ubuf__ uint32_t *)__cce_get_tile_ptr(masks_arg);
    auto *restore = (__ubuf__ uint32_t *)__cce_get_tile_ptr(restore_arg);
    auto *geom = (__ubuf__ uint32_t *)__cce_get_tile_ptr(geom_arg);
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
        vsel(leader, id, invalid, head);
        // Non-live lane 63 probes above every real ID and receives totals.
        vsel(probe, id, invalid, live);
        slot = zero; offset = zero;
#pragma clang loop unroll(disable)
        for (uint16_t row = 0; row < 7; ++row) {
#pragma unroll
            for (uint16_t j = 0; j < 3; ++j) {
                vector_u32 pos, e, len, inc;
                vbr(pos, (uint32_t)(8 * row + j));
                vselr(e, leader, pos);
                vselr(len, size, pos);
                MaskReg less;
                vcmp_gt(less, probe, e, full);
                vsel(inc, one, zero, less);
                vadd(slot, slot, inc, full, MODE_ZEROING);
                vsel(len, len, zero, less);
                vadd(offset, offset, len, full, MODE_ZEROING);
            }
        }
        vector_u32 u, rows, jobs;
        vdup(u, slot, full, POS_HIGHEST, MODE_ZEROING);
        vdup(rows, offset, full, POS_HIGHEST, MODE_ZEROING);
        vbr(jobs, 21u);
        vsts(u, header, 0, ONEPT_B32, onept);
        vsts(rows, header, 1, ONEPT_B32, onept);
        vsts(jobs, header, 2, ONEPT_B32, onept);
        vsts(zero, header, 3, ONEPT_B32, onept);
        vector_u32 dst, next, base;
        vsel(slot, slot, zero, live);
        vscatter(id, experts, slot, head);
        vscatter(mask, masks, slot, head);
        vshls(base, slot, 4u, full, MODE_ZEROING);
        vadds(next, base, 1u, full, MODE_ZEROING);
        vscatter(size, geom, base, head);
        vscatter(offset, geom, next, head);
        vsts(rows, geom, 2, ONEPT_B32, onept);
        vsts(jobs, geom, 3, ONEPT_B32, onept);
        vshls(dst, earlier, 1u, live, MODE_ZEROING);
        vadd(dst, base, dst, full, MODE_ZEROING);
        vadds(next, dst, 1u, full, MODE_ZEROING);
        vscatter(token, restore, dst, live);
        vscatter(gain, restore, next, live);
        vshls(dst, count, 1u, head, MODE_ZEROING);
        vadd(dst, base, dst, full, MODE_ZEROING);
        vadds(next, dst, 1u, full, MODE_ZEROING);
        vscatter(invalid, restore, dst, head);
        vscatter(zero, restore, next, head);

        // A dense 21-command issue program in unused geometry words.
        // Preserve words 0..3 and 16..17, including both size pairs.
        vector_u32 word, moved;
        vshls(word, offset, 20u, full, MODE_ZEROING);
        vshls(moved, size, 14u, full, MODE_ZEROING);
        vor(word, word, moved, full);
        vshls(moved, mask, 7u, full, MODE_ZEROING);
        vor(word, word, moved, full);
        vor(word, word, id, full);
        MaskReg high;
        vcmps_gt(high, slot, 11u, full);
        vadds(dst, slot, 4u, full, MODE_ZEROING);
        vadds(next, slot, 6u, full, MODE_ZEROING);
        // The direct launch packet is contiguous. The geometry record
        // retains the original instruction placement for inspection.
        vscatter(word,header,dst,head);
        vsel(dst, next, dst, high);
        vscatter(word, geom, dst, head);
    }
}
