// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The two embedding lookups share one copy of the complete input table
// on each rank. Output projection weights remain vocabulary-sharded.
#include "core.hpp"
namespace fast::embedding {
#ifdef __DAV_VEC__
constexpr int Hidden = 5120, Vocab = 129280, Strip = Hidden / 8;
constexpr int Data = 0, Rows = 2048, Empty = Rows + 4 * Strip * 4, Mix = Empty + 4 * Strip * 4;
__aicore__ inline void expand(__ubuf__ bfloat16_t *in, __ubuf__ float *out) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t k = 0; k < Strip / 64; ++k) {
            vector_bf16 x;
            vector_f32 v;
            vlds(x, in, k * 64, UNPK_B16);
            vcvt(v, x, all, PART_EVEN);
            // Preserve the signed-zero behavior of the TP sum.
            vadds(v, v, 0.f, all, MODE_ZEROING);
#pragma unroll
            for (uint16_t j = 0; j < 4; ++j)
                vsts(v, out, j * Strip + k * 64, NORM_B32, all);
        }
    }
}
__aicore__ inline void padding() {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 z, one;
        vbr(z, 0.f);
        vbr(one, 1.f);
        for (uint16_t i = 0; i < 4 * Strip / 64; ++i)
            vsts(z, (__ubuf__ float *)Empty, i * 64, NORM_B32, all);
        vector_s32 index, mask, offset;
        vci(index, 0, INC_ORDER);
        vbr(mask, 3);
        vand(offset, index, mask, all, MODE_ZEROING);
        MaskReg first;
        vcmps_eq(first, offset, 0, all);
        vsel(one, one, z, first);
        vsts(one, (__ubuf__ float *)Mix, 0, NORM_B32, all);
    }
}
#endif
} // namespace fast::embedding
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
#ifdef __DAV_VEC__
    using namespace fast;
    using namespace fast::embedding;
    const int worker = get_block_idx(a), token = worker / 8, col = (worker & 7) * Strip;
    const uint64_t id = ld_dev(arg<uint64_t>(a, 0) + token, 0);
    const bool live = token < (int)a[4] && id < Vocab;
    if (live)
        to_ub(Data, (bytes)(arg<bfloat16_t>(a, 1) + id * Hidden + col), Strip * 2);
    padding();
    if (live) {
        order<PIPE_MTE2, PIPE_V>();
        expand((__ubuf__ bfloat16_t *)Data, (__ubuf__ float *)Rows);
    }
    order<PIPE_V, PIPE_MTE3>();
    auto dst = (bytes)(arg<float>(a, 2) + token * 4 * Hidden + col);
    to_gm(dst, live ? Rows : Empty, 4, Strip * 4, Hidden * 4);
    to_gm(dst + 8 * 4 * Hidden * 4, Empty, 4, Strip * 4, Hidden * 4);
    if (!worker)
        to_gm(arg(a, 3), Mix, 1, 256, 256);
    pipe_barrier(PIPE_ALL);
#endif
}
