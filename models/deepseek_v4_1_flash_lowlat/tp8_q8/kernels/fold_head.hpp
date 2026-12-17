// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// One vector worker owns the eight channel strips of a single head.
// The PV producers retain the same five prefix corrections in GM.
namespace fast::fold {
#ifdef __DAV_VEC__
__aicore__ inline void head_sum(__ubuf__ float *terms, __ubuf__ float *state, __ubuf__ float *bias,
                                __ubuf__ uint32_t *cos, __ubuf__ uint32_t *sin, row out,
                                __ubuf__ uint16_t *codes, int h) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_f32 mass, old, coef[4], peak, sink, cap, w, extra;
        vlds(mass, state, h + 16, BRC_B32);
#pragma unroll
        for (uint16_t j = 0; j < 4; ++j) {
            vector_f32 next;
            vlds(next, state, (j + 1) * 64 + 16 + h, BRC_B32);
            vlds(coef[j], state, (j + 1) * 64 + 32 + h, BRC_B32);
            vmul(old, mass, coef[j], p, MODE_ZEROING);
            vadd(mass, old, next, p, MODE_ZEROING);
        }
        vlds(peak, state, 4 * 64 + h, BRC_B32);
        vlds(sink, bias, h, BRC_B32);
        vmax(cap, peak, sink, p, MODE_ZEROING);
        vsub(w, peak, cap, p, MODE_ZEROING);
        vsub(extra, sink, cap, p, MODE_ZEROING);
        vexp(w, w, p, MODE_ZEROING);
        vexp(extra, extra, p, MODE_ZEROING);
        vmul(mass, mass, w, p, MODE_ZEROING);
        vadd(mass, mass, extra, p, MODE_ZEROING);
        vdiv(w, w, mass, p, MODE_ZEROING);
        vector_s32 row_ids, packed_rows;
        vci(row_ids, 0, INC_ORDER);
        vbr(packed_rows, 0);
        for (uint16_t u = 0; u < 8; ++u) {
            vector_f32 value;
            vlds(value, terms, u * 64, NORM);
#pragma unroll
            for (uint16_t j = 0; j < 4; ++j) {
                vector_f32 next;
                vlds(next, terms, (j + 1) * 512 + u * 64, NORM);
                vmul(value, value, coef[j], p, MODE_ZEROING);
                vadd(value, value, next, p, MODE_ZEROING);
            }
            vmul(value, value, w, p, MODE_ZEROING);
            vector_bf16 rounded;
            vcvt(rounded, value, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(value, rounded, p, PART_EVEN);
            if (u == 7) {
                vector_u32 flip, other, idx;
                MaskReg even;
                vbr(flip, 1U);
                vxor(other, (vector_u32 &)row_ids, flip, p, MODE_ZEROING);
                vshrs(idx, (vector_u32 &)row_ids, (uint16_t)1, p, MODE_ZEROING);
                vcmp_lt(even, (vector_u32 &)row_ids, other, p);
                vector_f32 a, b, c, rad, rot, real, imag;
                vgather2((vector_u32 &)a, cos, idx, p);
                vgather2((vector_u32 &)b, sin, idx, p);
                vselr((vector_u32 &)c, (vector_u32 &)value, other);
                vmul(rad, value, a, p, MODE_ZEROING);
                vmul(rot, c, b, p, MODE_ZEROING);
                vadd(real, rad, rot, p, MODE_ZEROING);
                vsub(imag, rad, rot, p, MODE_ZEROING);
                vsel(value, real, imag, even);
                vcvt(rounded, value, p, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, rounded, p, PART_EVEN);
            }
            QUANT_AND_MAP(value, out, u, u)
        }
        vsts((vector_u16 &)packed_rows, codes, 0, PK_B32, pset_b32(PAT_VL8));
    }
}

__aicore__ inline void head(args_t args, int token, int h) {
    auto src = arg<float>(args, 13) + token * 5 * Pitch;
    copy_gm_to_ubuf_align_v2((row)0, (bytes)(src + h * 512), 0, 5, 2048, 0, 0, false, 0, Pitch * 4, 2048);
    copy_gm_to_ubuf_align_v2((row)Stats, (bytes)(src + 4096), 0, 5, 192, 0, 0, false, 0, Pitch * 4, 256);
    to_ub(Sink, (bytes)arg<float>(args, 5), 32);
    to_ub(Cos, (bytes)(arg<float>(args, 6) + token * 32), 128);
    to_ub(Sin, (bytes)(arg<float>(args, 7) + token * 32), 128);
    order<PIPE_MTE2, PIPE_V>();
    head_sum((__ubuf__ float *)0, (__ubuf__ float *)Stats, (__ubuf__ float *)Sink, (__ubuf__ uint32_t *)Cos,
             (__ubuf__ uint32_t *)Sin, (row)Data, (__ubuf__ uint16_t *)Scale, h);
    order<PIPE_V, PIPE_MTE3>();
    const int id = token * 8 + h;
    to_gm(arg(args, 14) + id * 512, Data, 1, 512, 512);
    to_gm(arg(args, 15) + id * 16, Scale, 1, 16, 16);
}
#endif
} // namespace fast::fold
