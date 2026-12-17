// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "core.hpp"
namespace fast::route {
#ifdef __DAV_VEC__
constexpr int Bias = 2048, Selected = 4096, Raw = 8192;
template <int Experts, int Terms>
__aicore__ inline void rank_row(__ubuf__ float *logits, __ubuf__ float *bias, __ubuf__ int32_t *out,
                                __ubuf__ float *raw) {
    constexpr int Panels = Experts / 64;
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto eight = pset_b32(PAT_VL8);
        vector_f32 zero, one, bottom;
        vbr(zero, 0.f);
        vbr(one, 1.f);
        vbr(bottom, -3.402823466e+38f);
        vector_s32 lane, ids[Panels], chosen;
        vector_f32 values[Panels];
        vci(lane, 0, INC_ORDER);
        vbr(chosen, 0);
        // Match the backend's rounding of sqrt(softplus(x)). Horner
        // coefficients are part of the reference gate's numerical recipe.
        for (uint16_t j = 0; j < Panels; ++j) {
            vector_f32 x, h, u, a, t, y, v, g, adjustment;
            vlds(x, logits, j * 64, NORM);
            vlds(adjustment, bias, j * 64, NORM);
            vabs(a, x, all, MODE_ZEROING);
            vmuls(u, a, -.5f, all, MODE_ZEROING);
            vexp(h, u, all, MODE_ZEROING);
            vmul(v, h, h, all, MODE_ZEROING);
            vsub(t, one, v, all, MODE_ZEROING);
#define TERM(dst, src, num)                                                                                  \
    vbr(dst, num);                                                                                           \
    vmula(dst, src, t, all)
            vbr(y, 0.000471802573883906f);
            TERM(v, y, -0.0004226923920214176f);
            TERM(y, v, -8.536428504157811e-05f);
            TERM(v, y, 0.002192076062783599f);
            TERM(y, v, 0.000292900949716568f);
            TERM(v, y, 0.004986039828509092f);
            TERM(y, v, 0.011144610121846199f);
            TERM(v, y, 0.03287079185247421f);
            TERM(y, v, 0.11599518358707428f);
            TERM(v, y, 0.8325546383857727f);
#undef TERM
            vmul(y, h, v, all, MODE_ZEROING);
            vmax(g, x, zero, all, MODE_ZEROING);
            vmula(g, y, y, all);
            vsqrt(g, g, all, MODE_ZEROING);
            MaskReg pos;
            vcmps_gt(pos, x, 0.f, all);
            vsel(v, g, y, pos);
            vsts(v, raw, j * 64, NORM_B32, all);
        }
        mem_bar(VST_VLD);
#pragma unroll
        for (uint16_t j = 0; j < Panels; ++j) {
            vector_f32 p, q;
            vlds(p, raw, j * 64, NORM);
            vlds(q, bias, j * 64, NORM);
            vadd(values[j], p, q, all, MODE_ZEROING);
            vci(ids[j], int32_t(64 * j), INC_ORDER);
        }
        // Reduce only the strongest three/six values. Resolve ties by the
        // lowest vocabulary-independent expert ID. No full sort is needed.
        for (uint16_t k = 0; k < Terms; ++k) {
            vector_f32 mx, level, top;
            vbr(mx, -3.402823466e+38f);
#pragma unroll
            for (uint16_t j = 0; j < Panels; ++j)
                vmax(mx, mx, values[j], all, MODE_ZEROING);
            vcmax(level, mx, all, MODE_ZEROING);
            vdup(top, level, all, POS_LOWEST, MODE_ZEROING);
            vector_s32 index, red, id;
            vbr(index, Experts);
#pragma unroll
            for (uint16_t q = 0; q < Panels; ++q) {
                int j = Panels - 1 - q;
                MaskReg match;
                vcmp_eq(match, values[j], top, all);
                vsel(index, ids[j], index, match);
            }
            vcmin(red, index, all, MODE_ZEROING);
            vdup(id, red, all, POS_LOWEST, MODE_ZEROING);
            MaskReg spot;
            vcmps_eq(spot, lane, int32_t(k), all);
            vsel(chosen, id, chosen, spot);
#pragma unroll
            for (uint16_t j = 0; j < Panels; ++j) {
                MaskReg hit;
                vcmp_eq(hit, ids[j], id, all);
                vsel(values[j], bottom, values[j], hit);
            }
        }
        MaskReg valid;
        vcmps_lt(valid, lane, Terms, all);
        vsts(chosen, out, 0, NORM_B32, eight);
        vector_f32 selected, sum, ratio;
        vgather2((vector_u32 &)selected, (__ubuf__ uint32_t *)raw, (vector_u32 &)chosen, valid);
        vsel(selected, selected, zero, valid);
        vsel(sum, selected, zero, valid);
#pragma unroll
        for (uint16_t j = 0; j < 3; ++j) {
            vector_u32 flip, dest;
            vector_f32 other;
            vbr(flip, uint32_t(4 >> j));
            vxor(dest, flip, (vector_u32 &)lane, all, MODE_ZEROING);
            vselr((vector_u32 &)other, (vector_u32 &)sum, dest);
            vadd(sum, sum, other, all, MODE_ZEROING);
        }
        vadds(sum, sum, 1e-20f, all, MODE_ZEROING);
        vdiv(ratio, selected, sum, all, MODE_ZEROING);
        vmuls(ratio, ratio, 1.5f, all, MODE_ZEROING);
        vsts((vector_s32 &)ratio, out, 8, NORM_B32, eight);
    }
}
template <int Experts, int Terms> __aicore__ inline void use(args_t args, int token) {
    to_ub(0, (bytes)(arg<float>(args, 0) + token * Experts), 4 * Experts);
    to_ub(Bias, (bytes)arg<float>(args, 1), 4 * Experts);
    order<PIPE_MTE2, PIPE_V>();
    rank_row<Experts, Terms>((__ubuf__ float *)0, (__ubuf__ float *)Bias, (__ubuf__ int32_t *)Selected,
                             (__ubuf__ float *)Raw);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<int32_t>(args, 2) + token * 16), Selected, 1, 64, 64);
}
#endif
} // namespace fast::route
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    int token = get_block_idx(args);
    if (args[3] == 384)
        fast::route::use<384, 6>(args, token);
    else
        fast::route::use<128, 3>(args, token);
    pipe_barrier(PIPE_ALL);
#endif
}
