// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "core.hpp"

namespace fast::proposals {
#ifdef __DAV_VEC__
constexpr int Hidden = 5120, K = 256, V = 129280, W = V / 8;
constexpr int Weight = 16384, Into = Weight + (Hidden + K) * 4;
__aicore__ inline void zero_row(__ubuf__ float *out) {
    __VEC_SCOPE__ {
        auto alle = pset_b32(PAT_ALL);
        vector_f32 zero;
        vbr(zero, 0.f);
        for (uint16_t i = 0; i < (W + 63) / 64; i++)
            vsts(zero, out, 64 * i, NORM_B32, alle);
    }
}
__aicore__ inline void confidence(__ubuf__ bfloat16_t *row0, __ubuf__ float *weight, __ubuf__ float *out) {
    __VEC_SCOPE__ {
        auto mask = pset_b32(PAT_ALL);
        vector_f32 sum, fp, w, term, total, one;
        vbr(sum, 0.f);
        for (uint16_t i = 0; i < 84; i++) {
            vector_bf16 frag;
            vlds(frag, row0, i * 64, UNPK_B16);
            vcvt(fp, frag, mask, PART_EVEN);
            vlds(w, weight, i * 64, NORM);
            vmul(term, fp, w, mask, MODE_ZEROING);
            vadd(sum, sum, term, mask, MODE_ZEROING);
        }
        vcadd(total, sum, mask, MODE_ZEROING);
        vmuls(total, total, -1.f, mask, MODE_ZEROING);
        vexp(total, total, mask, MODE_ZEROING);
        vadds(total, total, 1.f, mask, MODE_ZEROING);
        vbr(one, 1.f);
        vdiv(total, one, total, mask, MODE_ZEROING);
        vsts(total, out, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}
__aicore__ inline void materialize(args_t args) {
    int block = get_block_idx(args);
    auto tokens = arg<int32_t>(args, 0);
    if (block < 56) {
        int step = block / 8, col = (block % 8) * W;
        zero_row((__ubuf__ float *)0);
        int word = fresh_count(tokens + step * 8) - col;
        order<PIPE_V, PIPE_S>();
        if ((unsigned)word < W)
            *((__ubuf__ float *)(uintptr_t)(word * 4)) = 1.f;
        order<PIPE_S, PIPE_MTE3>();
        to_gm((bytes)(arg<float>(args, 7) + step * V + col), 0, 1, 4 * W, 4 * W);
    } else if (block < 63) {
        int step = block - 56;
        int prior = 0;
        if (!step) {
            auto anchor = arg<int64_t>(args, 1);
            dcci((__gm__ void *)anchor, cache_line_t::SINGLE_CACHE_LINE);
            prior = (int)*anchor;
        } else
            prior = fresh_count(tokens + 8 * (step - 1));
        if ((unsigned)prior >= V)
            prior = 0;
        to_ub(0, (bytes)(arg<bfloat16_t>(args, 2) + step * Hidden), Hidden * 2);
        to_ub(Hidden * 2, (bytes)(arg<bfloat16_t>(args, 3) + prior * K), K * 2);
        to_ub(Weight, (bytes)arg<float>(args, 4), (Hidden + K) * 4);
        order<PIPE_MTE2, PIPE_V>();
        confidence((__ubuf__ bfloat16_t *)0, (__ubuf__ float *)Weight, (__ubuf__ float *)Into);
        order<PIPE_V, PIPE_MTE3>();
        to_gm((bytes)(arg<float>(args, 6) + step), Into, 1, 4, 4);
        st_dev((uint32_t)fresh_count(tokens + 8 * step), (__gm__ uint32_t *)(arg<int32_t>(args, 5) + step),
               0);
        dsb(DSB_DDR);
    }
}
#endif
} // namespace fast::proposals
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    fast::proposals::materialize(args);
    pipe_barrier(PIPE_ALL);
#endif
}
