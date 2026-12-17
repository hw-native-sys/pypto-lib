// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// 1017 BF16 activations. A worker writes a 64-column stripe and both
// scale codes for every live row. The physical width of the scale plane
// always has a 16-row pitch, even at the K=3 primer or a 7-row draft.
#define MX_UPWARD
#include "ocp.hpp"
namespace fast::mx {
#ifdef __DAV_VEC__
constexpr int X = 0, Y = 2048, Other = 4096, Stat = 6144, W = 8192, Latent = 9216, Codes = 11264;
__aicore__ inline void rows(uint64_t dst, __gm__ bfloat16_t *x, int col, int width, int n) {
    copy_gm_to_ubuf_align_v2((row)dst, (bytes)(x + 64 * col), 0, n, 128, 0, 0, false, 0, width * 2, 128);
}
template <bool Tail>
__aicore__ inline void run(__ubuf__ bfloat16_t *x, __ubuf__ bfloat16_t *u, __ubuf__ float *ss,
                           __ubuf__ bfloat16_t *w, __ubuf__ bfloat16_t *latent, row data,
                           __ubuf__ uint16_t *sf, uint16_t n) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_s32 packed_rows, row_ids;
        vbr(packed_rows, 0);
        vci(row_ids, 0, INC_ORDER);
#ifdef MX_QNORM
        vector_s32 off;
        vshls(off, row_ids, (uint16_t)4, all, MODE_ZEROING);
        MaskReg live;
        vcmps_lt(live, row_ids, 20, all);
        vector_bf16 weight;
        vector_f32 one, gain;
        vbr(one, 1.f);
        vlds(weight, w, 0, UNPK_B16);
        vcvt(gain, weight, all, PART_EVEN);
#endif
#ifdef MX_ROPE
        vector_u32 flip, idx, pair;
        vbr(flip, 1U);
        vxor(idx, (vector_u32 &)row_ids, flip, all, MODE_ZEROING);
        vshrs(pair, (vector_u32 &)row_ids, (uint16_t)1, all, MODE_ZEROING);
        MaskReg real;
        vcmp_lt(real, (vector_u32 &)row_ids, idx, all);
#endif
#ifdef MX_SHARED
        vector_f32 one, blank;
        vbr(one, 1.f);
        vbr(blank, 0.f);
#endif
        for (uint16_t t = 0; t < n; ++t) {
            vector_bf16 b;
            vector_f32 xrow;
            vlds(b, x, t * 64, UNPK_B16);
            vcvt(xrow, b, all, PART_EVEN);
#ifdef MX_QNORM
            vector_f32 sum, total, inv;
            vgather2((vector_u32 &)sum, (__ubuf__ uint32_t *)(ss + t), (vector_u32 &)off, live);
            vcadd(sum, sum, live, MODE_ZEROING);
            vdup(total, sum, all, POS_LOWEST, MODE_ZEROING);
            vmuls(total, total, 1.f / 1280.f, all, MODE_ZEROING);
            vadds(total, total, 1.e-20f, all, MODE_ZEROING);
            vdiv(inv, one, total, all, MODE_ZEROING);
            vsqrt(inv, inv, all, MODE_ZEROING);
            vmul(xrow, xrow, inv, all, MODE_ZEROING);
            vmul(xrow, xrow, gain, all, MODE_ZEROING);
            vcvt(b, xrow, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b, latent, t * 64, PK_B32, all);
            vcvt(xrow, b, all, PART_EVEN);
#endif
#ifdef MX_ROPE
            if constexpr (Tail) {
                vector_f32 cs, sn, other, prod, a, re, im;
                vgather2((vector_u32 &)cs, (__ubuf__ uint32_t *)u + t * 32, pair, all);
                vgather2((vector_u32 &)sn, (__ubuf__ uint32_t *)ss + t * 32, pair, all);
                vselr((vector_u32 &)other, (vector_u32 &)xrow, idx);
                vmul(prod, xrow, cs, all, MODE_ZEROING);
                vmul(a, other, sn, all, MODE_ZEROING);
                vadd(re, prod, a, all, MODE_ZEROING);
                vsub(im, prod, a, all, MODE_ZEROING);
                vsel(xrow, re, im, real);
                vcvt(b, xrow, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(xrow, b, all, PART_EVEN);
            }
#endif
#ifdef MX_SHARED
            vector_f32 up, z;
            vlds(b, u, t * 64, UNPK_B16);
            vcvt(up, b, all, PART_EVEN);
            vmaxs(up, up, -10.f, all, MODE_ZEROING);
            vmins(up, up, 10.f, all, MODE_ZEROING);
            vmins(xrow, xrow, 10.f, all, MODE_ZEROING);
            vmuls(z, xrow, -1.f, all, MODE_ZEROING);
            vexp(z, z, all, MODE_ZEROING);
            vadd(z, z, one, all, MODE_ZEROING);
            vdiv(z, one, z, all, MODE_ZEROING);
            vmul(xrow, xrow, z, all, MODE_ZEROING);
            vmul(xrow, xrow, up, all, MODE_ZEROING);
            vcvt(b, xrow, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(xrow, b, all, PART_EVEN);
            if constexpr (Tail)
                vsel(xrow, xrow, blank, pset_b32(PAT_VL32));
#endif
            QUANT_AND_MAP(xrow, data, t, t)
        }
        vsts((vector_u16 &)packed_rows, sf, 0, PK_B32, pset_b32(PAT_VL16));
    }
}
template <bool Tail> __aicore__ inline void compute(args_t args, int col) {
#if defined(MX_QNORM)
#ifdef QUERY_CHAIN
    constexpr int NP = 8, D = 1280;
    int n = (int)args[11];
#else
    constexpr int NP = 4, D = 1280;
    int n = (int)args[6];
#endif
#elif defined(MX_ROPE)
    constexpr int NP = 3, D = 4096;
    int n = (int)args[5];
#elif defined(MX_SHARED)
    constexpr int NP = 2, D = 320;
    int n = 8;
#else
    constexpr int NP = 1;
    int D = (int)args[3], n = (int)args[4];
#endif
    n = n < 8 ? n : 8;
    if (n <= 0)
        return;
    rows(X, arg<bfloat16_t>(args, 0), col, D, n);
#ifdef MX_QNORM
    to_ub(Stat, (bytes)arg<float>(args, 1), 20 * 16 * 4);
    to_ub(W, (bytes)(arg<bfloat16_t>(args, 2) + col * 64), 128);
#endif
#ifdef MX_ROPE
    if constexpr (Tail) {
        to_ub(Other, (bytes)arg<float>(args, 1), n * 128);
        to_ub(Stat, (bytes)arg<float>(args, 2), n * 128);
    }
#endif
#ifdef MX_SHARED
    rows(Other, arg<bfloat16_t>(args, 1), col, D, n);
#endif
    order<PIPE_MTE2, PIPE_V>();
    run<Tail>((__ubuf__ bfloat16_t *)X, (__ubuf__ bfloat16_t *)Other, (__ubuf__ float *)Stat,
              (__ubuf__ bfloat16_t *)W, (__ubuf__ bfloat16_t *)Latent, (row)Y, (__ubuf__ uint16_t *)Codes, n);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(arg(args, NP) + col * 64, Y, n, 64, D);
    to_gm(arg(args, NP + 1) + col * 32, Codes, 1, 32, 32);
#ifdef MX_QNORM
    to_gm((bytes)(arg<bfloat16_t>(args, NP - 1) + col * 64), Latent, n, 128, D * 2);
#endif
}
#endif
} // namespace fast::mx
#ifndef QUERY_CHAIN
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    using namespace fast;
    auto ctrl = get_ctrl();
    set_ctrl(sbitset1(ctrl, 60));
    int i = get_block_idx(args);
#if defined(MX_QNORM)
    mx::compute<false>(args, i);
#elif defined(MX_ROPE)
    if (i % 8 == 7)
        mx::compute<true>(args, i);
    else
        mx::compute<false>(args, i);
#elif defined(MX_SHARED)
    if (i == 4)
        mx::compute<true>(args, i);
    else
        mx::compute<false>(args, i);
#else
    for (; i < (int)args[3] / 64; i += 64) {
        mx::compute<false>(args, i);
        if (i + 64 < (int)args[3] / 64)
            order<PIPE_MTE3, PIPE_MTE2>();
    }
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
#endif
}
#endif
