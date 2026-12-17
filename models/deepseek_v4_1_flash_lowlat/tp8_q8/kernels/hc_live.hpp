// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Fixed B=1 target. A register holds eight independent 4-vectors.
// The 4x4 Sinkhorn matrix stays in four registers for all twenty iterations.
#include "core.hpp"
namespace fast::live_hc {
#ifdef __DAV_VEC__
constexpr int Parts = 0, Inv = 4096, Bias = 4224, Scale = 4352, Pre = 4416, Post = 4544, Matrix = 4672;
__aicore__ inline void balance(__ubuf__ uint32_t *parts, __ubuf__ uint32_t *inverse, __ubuf__ uint32_t *bias,
                               __ubuf__ float *scales, __ubuf__ float *pre, __ubuf__ float *post,
                               __ubuf__ uint32_t *matrix) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_VL32);
        vector_s32 index;
        vector_u32 lane, token, col, ix, step, flip1, flip2, cell;
        vci(index, 0, INC_ORDER);
        lane = (vector_u32 &)index;
        vbr(step, 3U);
        vand(col, lane, step, p, MODE_ZEROING);
        vshrs(token, lane, (uint16_t)2, p, MODE_ZEROING);
        vshls(ix, token, (uint16_t)5, p, MODE_ZEROING);
        vadd(ix, ix, col, p, MODE_ZEROING);
        vshls(cell, token, (uint16_t)4, p, MODE_ZEROING);
        vadd(cell, cell, col, p, MODE_ZEROING);
        vbr(step, 1U);
        vxor(flip1, lane, step, p, MODE_ZEROING);
        vbr(step, 2U);
        vxor(flip2, lane, step, p, MODE_ZEROING);
        vector_f32 one, rms, m[4];
        vgather2((vector_u32 &)rms, inverse, token, p);
        vbr(one, 1.f);
#pragma unroll
        for (uint16_t k = 0; k < 6; ++k) {
            vector_f32 v, b, s, other, reduced;
            vgather2((vector_u32 &)v, parts + 4 * k, ix, p);
#pragma unroll
            for (uint16_t j = 1; j < 4; ++j) {
                vgather2((vector_u32 &)other, parts + 256 * j + 4 * k, ix, p);
                vadd(v, v, other, p, MODE_ZEROING);
            }
            vlds(s, scales, k < 2 ? k : 2, BRC_B32);
            vgather2((vector_u32 &)b, bias + 4 * k, col, p);
            vmul(v, v, rms, p, MODE_ZEROING);
            vmul(v, v, s, p, MODE_ZEROING);
            vadd(v, v, b, p, MODE_ZEROING);
            if (k < 2) {
                vmuls(v, v, -1.f, p, MODE_ZEROING);
                vexp(v, v, p, MODE_ZEROING);
                vadds(v, v, 1.f, p, MODE_ZEROING);
                vdiv(v, one, v, p, MODE_ZEROING);
                if (!k) {
                    vadds(v, v, 1.e-6f, p, MODE_ZEROING);
                    vsts(v, pre, 0, NORM_B32, p);
                } else {
                    vmuls(v, v, 2.f, p, MODE_ZEROING);
                    vsts(v, post, 0, NORM_B32, p);
                }
            } else {
                vselr((vector_u32 &)other, (vector_u32 &)v, flip1);
                vmax(reduced, v, other, p, MODE_ZEROING);
                vselr((vector_u32 &)other, (vector_u32 &)reduced, flip2);
                vmax(reduced, reduced, other, p, MODE_ZEROING);
                vsub(v, v, reduced, p, MODE_ZEROING);
                vexp(v, v, p, MODE_ZEROING);
                vselr((vector_u32 &)other, (vector_u32 &)v, flip1);
                vadd(reduced, v, other, p, MODE_ZEROING);
                vselr((vector_u32 &)other, (vector_u32 &)reduced, flip2);
                vadd(reduced, reduced, other, p, MODE_ZEROING);
                vdiv(v, v, reduced, p, MODE_ZEROING);
                vadds(m[k - 2], v, 1.e-6f, p, MODE_ZEROING);
            }
        }
        // Normalize the columns once before the first row update.
        for (uint16_t round = 0; round < 20; ++round) {
            vector_f32 total;
            vadd(total, m[0], m[1], p, MODE_ZEROING);
            vadd(total, total, m[2], p, MODE_ZEROING);
            vadd(total, total, m[3], p, MODE_ZEROING);
            vadds(total, total, 1.e-6f, p, MODE_ZEROING);
#pragma unroll
            for (uint16_t i = 0; i < 4; ++i) {
                vector_f32 other, reduced;
                vdiv(m[i], m[i], total, p, MODE_ZEROING);
                if (round < 19) {
                    vselr((vector_u32 &)other, (vector_u32 &)m[i], flip1);
                    vadd(reduced, m[i], other, p, MODE_ZEROING);
                    vselr((vector_u32 &)other, (vector_u32 &)reduced, flip2);
                    vadd(reduced, reduced, other, p, MODE_ZEROING);
                    vadds(reduced, reduced, 1.e-6f, p, MODE_ZEROING);
                    vdiv(m[i], m[i], reduced, p, MODE_ZEROING);
                }
            }
        }
#pragma unroll
        for (uint16_t i = 0; i < 4; ++i)
            vscatter((vector_u32 &)m[i], matrix + 4 * i, cell, p);
    }
}

__aicore__ inline void run(args_t args) {
    copy_gm_to_ubuf_align_v2((row)Parts, (bytes)arg<float>(args, 0), 0, 4, 1024, 0, 0, false, 0, 2048, 1024);
    to_ub(Inv, (bytes)arg<float>(args, 1), 32);
    to_ub(Bias, (bytes)arg<float>(args, 2), 96);
    to_ub(Scale, (bytes)arg<float>(args, 3), 12);
    order<PIPE_MTE2, PIPE_V>();
    balance((__ubuf__ uint32_t *)Parts, (__ubuf__ uint32_t *)Inv, (__ubuf__ uint32_t *)Bias,
            (__ubuf__ float *)Scale, (__ubuf__ float *)Pre, (__ubuf__ float *)Post,
            (__ubuf__ uint32_t *)Matrix);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)arg<float>(args, 4), Pre, 1, 128, 128);
    to_gm((bytes)arg<float>(args, 5), Post, 1, 128, 128);
    to_gm((bytes)arg<float>(args, 6), Matrix, 1, 512, 512);
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace fast::live_hc
