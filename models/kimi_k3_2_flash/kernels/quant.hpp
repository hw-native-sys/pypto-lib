// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "cce.hpp"

// OCP MXFP8. Each half of the register has its own group-32 exponent.
__simd_callee__ inline void encode(vector_f32 value, __ubuf__ uint8_t *dst, __ubuf__ uint16_t *scales,
                                   uint16_t i, uint16_t pair) {
    auto all = pset_b32(PAT_ALL);
    auto low = pset_b32(PAT_VL32);
    vector_bool high;
    pnot(high, low, all);
    vector_bf16 rounded;
    vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
    vcvt(value, rounded, all, PART_EVEN);
    vector_f32 mag, lo, hi, mx;
    vabs(mag, value, all);
    vcmax(lo, mag, low, MODE_ZEROING);
    vcmax(hi, mag, high, MODE_ZEROING);
    vdup(lo, lo, all, POS_LOWEST, MODE_ZEROING);
    vdup(hi, hi, all, POS_LOWEST, MODE_ZEROING);
    vsel(mx, lo, hi, low);
    vector_s32 raw, code, inv, zero, shift, top;
    vbr(zero, 0);
    vbr(shift, 8);
    vbr(top, 254);
    vshrs(raw, (vector_s32 &)mx, 23, all, MODE_ZEROING);
    vsub(code, raw, shift, all);
    vsub(inv, top, code, all);
    vshls(inv, inv, 23, all);
    vector_bool empty;
    vcmps_le(empty, raw, 8, all);
    vsel(code, zero, code, empty);
    vsel(inv, zero, inv, empty);
    vector_f32 scaled;
    vmul(scaled, value, (vector_f32 &)inv, all, MODE_ZEROING);
    vmins(scaled, scaled, 448.f, all, MODE_ZEROING);
    vmaxs(scaled, scaled, -448.f, all, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, scaled, all, ROUND_R, RS_ENABLE, PART_P0);
    vsts((vector_u8 &)fp8, dst, i * 64, PK4_B32, all);
    vector_u32 a, b;
    vdup(a, (vector_u32 &)code, all, POS_LOWEST, MODE_ZEROING);
    vdup(b, (vector_u32 &)code, all, POS_HIGHEST, MODE_ZEROING);
    vshls(b, b, 8u, all, MODE_ZEROING);
    vor(a, a, b, all);
    vsts((vector_u16 &)a, scales, pair, ONEPT_B16, pset_b16(PAT_VL1));
}

__aicore__ inline void normalize_latent(__gm__ BF *c, __gm__ BF *gain, __gm__ uint8_t *payload,
                                        __gm__ uint8_t *scales, int rows, float eps) {
    auto w = ub<BF>(0);
    auto x = ub<BF>(2048);
    auto y = ub<uint8_t>(4096);
    auto codes = ub<uint16_t>(5120);
    load(w, gain, 1, Latent, Latent);
    int lane = get_block_idx() * 2 + get_subblockid();
    for (int row = lane; row < rows; row += get_block_num() * 2) {
        load(x, c + row * Latent, 1, Latent, Latent);
        sync<PIPE_MTE2, PIPE_V>();
        __VEC_SCOPE__ {
            auto all = pset_b32(PAT_ALL);
            vector_f32 ss, total, inv, one;
            vbr(ss, 0.f);
            vbr(one, 1.f);
            for (uint16_t i = 0; i < static_cast<uint16_t>(Latent / 64); ++i) {
                vector_bf16 val;
                vector_f32 a;
                vlds(val, x, i * 64, UNPK_B16);
                vcvt(a, val, all, PART_EVEN);
                vmula(ss, a, a, all);
            }
            vcadd(total, ss, all, MODE_ZEROING);
            vdup(inv, total, all, POS_LOWEST, MODE_ZEROING);
            vmuls(inv, inv, 1.f / Latent, all, MODE_ZEROING);
            vadds(inv, inv, eps, all, MODE_ZEROING);
            vsqrt(inv, inv, all, MODE_ZEROING);
            vdiv(inv, one, inv, all, MODE_ZEROING);
            for (uint16_t i = 0; i < static_cast<uint16_t>(Latent / 64); ++i) {
                vector_bf16 val, gamma, rounded;
                vector_f32 a, b;
                vlds(val, x, i * 64, UNPK_B16);
                vlds(gamma, w, i * 64, UNPK_B16);
                vcvt(a, val, all, PART_EVEN);
                vcvt(b, gamma, all, PART_EVEN);
                vmul(a, a, inv, all, MODE_ZEROING);
                vmul(a, a, b, all, MODE_ZEROING);
                vcvt(rounded, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, x, i * 64, PK_B32, all);
                encode(a, y, codes, i, i);
            }
        }
        sync<PIPE_V, PIPE_MTE3>();
        store(c + row * Latent, x, 1, Latent, Latent);
        store(payload + row * Latent, y, 1, Latent, Latent);
        store(scales + row * (Latent / 32), (__ubuf__ uint8_t *)codes, 1, Latent / 32, Latent / 32);
        pipe_barrier(PIPE_ALL);
    }
}
