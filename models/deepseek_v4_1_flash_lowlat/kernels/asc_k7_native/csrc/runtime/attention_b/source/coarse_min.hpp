#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
// Included in Source exchange on AIV. The admitted dense rows have
// 2049..2056 valid maxima. Keep the old logical tie, including +/-0.
constexpr int DenseWords = Pool + 64;
using CompactKeys = WordTile<DenseWords>;
using Coverage = WordTile<8>;
static_assert(DenseWords <= ScoreWords && CoarseDrop <= 64);

__tf__ __aicore__ inline void exclude_eight(ScoreRecords::TileDType __in__ records, CompactKeys::TileDType __out__ keys,
                                            Holes::TileDType __out__ result, Coverage::TileDType __out__ missing,
                                            int row, int count, bool rotated) {
    auto *src = reinterpret_cast<__ubuf__ uint32_t *>(__cce_get_tile_ptr(records));
    auto *code = reinterpret_cast<__ubuf__ int32_t *>(__cce_get_tile_ptr(keys));
    auto *ids = reinterpret_cast<__ubuf__ int32_t *>(__cce_get_tile_ptr(result));
    auto *bad = reinterpret_cast<__ubuf__ int32_t *>(__cce_get_tile_ptr(missing));
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL), one = pset_b32(PAT_VL1);
        vector_s32 lane, invalid, absent;
        vector_u32 stripe_mask, low, sign_bit, last_id;
        vci(lane, 0, INC_ORDER);
        vbr(invalid, 0x7fffffff);
        vbr(absent, 0);
        vbr(stripe_mask, 7u);
        vbr(low, 0xffffu);
        vbr(sign_bit, 0x8000u);
        vbr(last_id, 32767u);
        for (uint16_t off = 0; off < DenseWords; off += 64) {
            vector_s32 id, stripe;
            vector_u32 ordinal, index, item, seen;
            vadds(id, lane, off, all, MODE_ZEROING);
            vadds(stripe, id, MaxRanks - row, all, MODE_ZEROING);
            vshrs(ordinal, (vector_u32 &)id, 3, all, MODE_ZEROING);
            if (rotated)
                vsub(stripe, stripe, (vector_s32 &)ordinal, all, MODE_ZEROING);
            vand((vector_u32 &)stripe, (vector_u32 &)stripe, stripe_mask, all, MODE_ZEROING);
            vmuls(stripe, stripe, LongPoolPrefix, all, MODE_ZEROING);
            vshrs(ordinal, (vector_u32 &)id, 3, all, MODE_ZEROING);
            vadd(index, (vector_u32 &)stripe, ordinal, all, MODE_ZEROING);
            MaskReg live, mismatch;
            vcmps_lt(live, id, count, all);
            vgather2(item, src, index, live);
            vshrs(seen, item, 16, live, MODE_ZEROING);
            vcmp_ne(mismatch, seen, (vector_u32 &)id, live);
            vdup(absent, 1, mismatch, MODE_MERGING);

            vector_u32 raw, sign, magnitude, pos, neg, ordered, tie;
            MaskReg positive, zero;
            vand(raw, item, low, all, MODE_ZEROING);
            vand(sign, raw, sign_bit, all, MODE_ZEROING);
            vxor(magnitude, raw, sign, all, MODE_ZEROING);
            vcmps_eq(positive, sign, 0u, all);
            vcmps_eq(zero, magnitude, 0u, all);
            por(positive, positive, zero, all);
            vadd(pos, magnitude, sign_bit, all, MODE_ZEROING);
            vsub(neg, low, raw, all, MODE_ZEROING);
            vsel(ordered, pos, neg, positive);
            vshls(ordered, ordered, 15, all, MODE_ZEROING);
            vsub(tie, last_id, (vector_u32 &)id, all, MODE_ZEROING);
            vor(ordered, ordered, tie, all, MODE_ZEROING);
            vsel((vector_s32 &)ordered, (vector_s32 &)ordered, invalid, live);
            vsts((vector_s32 &)ordered, code, off, NORM_B32, all);
        }
        vcmax(absent, absent, all);
        vsts(absent, bad, 0, ONEPT_B32, one);
        mem_bar(VST_VLD);
        // The logical ID makes every key unique. The next strict
        // successor of the previous minimum is the next exclusion.
        vector_s32 previous;
        vbr(previous, -1);
        for (uint16_t k = 0; k < CoarseDrop; ++k) {
            vector_s32 best, next, picked;
            vbr(best, 0x7fffffff);
            for (uint16_t off = 0; off < DenseWords; off += 64) {
                MaskReg later;
                vlds(next, code, off, NORM);
                vcmp_gt(later, next, previous, all);
                vmin(best, best, next, later, MODE_MERGING);
            }
            vcmin(picked, best, all);
            vdup(previous, picked, all, POS_LOWEST, MODE_ZEROING);
            vector_u32 suffix, logical;
            vand(suffix, (vector_u32 &)previous, last_id, all, MODE_ZEROING);
            vsub(logical, last_id, suffix, all, MODE_ZEROING);
            vsts((vector_s32 &)logical, ids, k, ONEPT_B32, one);
        }
    }
}
