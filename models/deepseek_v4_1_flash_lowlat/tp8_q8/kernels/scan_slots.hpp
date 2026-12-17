// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One 64-lane VF represents eight token rows. Experts within a row are
// unique. Scatter rows in reverse time order to obtain the first reference
// to each expert, then scan a bit for each such first occurrence. This
// preserves exactly the token-major list and the W2 summation order.
#include "core.hpp"
namespace fast::select {
#ifdef __DAV_VEC__
constexpr int Reverse = 1024, Names = 3072, Coeff = 3328, Count = 6656;
template <int N, int K>
__aicore__ inline void scan(__ubuf__ uint32_t *pairs, __ubuf__ uint32_t *first, __ubuf__ uint32_t *ids,
                            __ubuf__ uint32_t *weights, __ubuf__ int32_t *count, int rows) {
    __VEC_SCOPE__ {
        auto full = pset_b32(PAT_ALL);
        auto single = pset_b32(PAT_VL1);
        vector_s32 lane, row_id, col, offset, mask, ones, zeros, empty;
        vci(lane, 0, INC_ORDER);
        vbr(ones, 1);
        vbr(zeros, 0);
        vbr(empty, -1);
        vbr(mask, 7);
        vand(col, lane, mask, full, MODE_ZEROING);
        vshrs(row_id, lane, (uint16_t)3, full, MODE_ZEROING);
        vshls(offset, row_id, (uint16_t)4, full, MODE_ZEROING);
        vadd(offset, offset, col, full, MODE_ZEROING);
        MaskReg take, live;
        vcmps_lt(take, col, K, full);
        vcmps_lt(live, row_id, rows, take);
        vector_u32 expert, coef;
        vgather2(expert, pairs, (vector_u32 &)offset, live);
        vgather2(coef, pairs + 8, (vector_u32 &)offset, live);
        vcmps_lt(take, expert, (uint32_t)N, live);
        vsts((vector_u32 &)empty, ids, 0, NORM_B32, full);
        for (uint16_t j = 0; j < (8 * K) / 4; ++j)
            vsts((vector_u32 &)zeros, weights, j * 64, NORM_B32, full);
        for (uint16_t t = 0; t < 8; t++) {
            MaskReg here;
            vcmps_eq(here, row_id, 7 - (int32_t)t, take);
            vscatter((vector_u32 &)lane, first, expert, here);
            mem_bar(VST_VST);
        }
        mem_bar(VST_VLD);
        vector_u32 earliest;
        vgather2(earliest, first, expert, take);
        MaskReg head;
        vcmp_eq(head, earliest, (vector_u32 &)lane, take);
        vector_s32 prefix, total;
        vsel(prefix, ones, zeros, head);
        vcadd(total, prefix, full, MODE_ZEROING);
        vsts(total, count, 0, ONEPT_B32, single);
#ifdef BOUND_LAYER_VIEWS
        // A nonempty row starts with a valid top-k ID. That ID owns
        // slot zero. Exclude its contribution only after recording
        // the total. Index zero now supplies the additive identity to
        // every short prefix without a per-round predicate and select.
        vsel(prefix, zeros, prefix, single);
#endif
#pragma unroll
        for (uint16_t t = 0; t < 6; t++) {
            vector_s32 idx, prev;
#ifndef BOUND_LAYER_VIEWS
            MaskReg valid;
#endif
            int step = 1 << t;
            vadds(idx, lane, -step, full, MODE_ZEROING);
#ifndef BOUND_LAYER_VIEWS
            vcmps_ge(valid, idx, 0, full);
#endif
            vmaxs(idx, idx, 0, full, MODE_ZEROING);
            vselr((vector_u32 &)prev, (vector_u32 &)prefix, (vector_u32 &)idx);
#ifndef BOUND_LAYER_VIEWS
            vsel(prev, prev, zeros, valid);
#endif
            vadd(prefix, prefix, prev, full, MODE_ZEROING);
        }
#ifndef BOUND_LAYER_VIEWS
        vadds(prefix, prefix, -1, full, MODE_ZEROING);
#endif
        vector_s32 location;
        vselr((vector_u32 &)location, (vector_u32 &)prefix, earliest);
        vscatter(expert, ids, (vector_u32 &)prefix, head);
        vshls(location, location, (uint16_t)4, full, MODE_ZEROING);
        vadd(location, location, row_id, full, MODE_ZEROING);
        vscatter(coef, weights, (vector_u32 &)location, take);
    }
}
template <int N, int K> __aicore__ inline void compute(args_t args) {
    constexpr int slots = K * 8;
    int n = (int)args[4];
    // The producer always materializes the eight rows including padding.
    to_ub(0, (bytes)arg<int32_t>(args, 0), 8 * 64);
    order<PIPE_MTE2, PIPE_V>();
    scan<N, K>((__ubuf__ uint32_t *)0, (__ubuf__ uint32_t *)Reverse, (__ubuf__ uint32_t *)Names,
               (__ubuf__ uint32_t *)Coeff, (__ubuf__ int32_t *)Count, n);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)arg<int32_t>(args, 1), Names, 1, 4 * slots, 4 * slots);
    to_gm((bytes)arg<float>(args, 2), Coeff, 1, 64 * slots, 64 * slots);
    to_gm((bytes)arg<int32_t>(args, 3), Count, 1, 4, 4);
}
#endif
} // namespace fast::select
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    if (args[5] == 384)
        fast::select::compute<384, 6>(args);
    else
        fast::select::compute<128, 3>(args);
    pipe_barrier(PIPE_ALL);
#endif
}
