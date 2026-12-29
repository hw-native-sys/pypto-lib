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
__simd_callee__ inline void encode(vector_f32 value, __ubuf__ uint8_t *dst, __ubuf__ uint16_t *scales, uint16_t i,
                                   uint16_t pair) {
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

__aicore__ inline void normalize_latent(Grid grid, __gm__ float *projected, int stride, __gm__ BF *c, __gm__ BF *gain,
                                        __gm__ uint8_t *payload, __gm__ uint8_t *scales, int rows, float eps) {
    // Stage contiguous rows in UB and issue one DMA per tensor and chunk.
    // The 30-byte exponent rows have a padded stride in UB only.
    constexpr int Rows = 32;
    constexpr int ScaleStride = 32;
    constexpr int Norm = 2048, Payload = Norm + Rows * Latent * sizeof(BF);
    constexpr int Codes = Payload + Rows * Latent, Raw = Codes + Rows * ScaleStride;
    static_assert(Raw + Rows * Latent * sizeof(float) <= 248 * 1024);
    auto w = ub<BF>(0);
    int lane = grid.id * 2 + grid.lane, workers = grid.workers * 2;
    int begin = lane * rows / workers, end = (lane + 1) * rows / workers;
    if (begin < end)
        load(w, gain, 1, Latent, Latent);
    for (int first = begin; first < end; first += Rows) {
        int count = end - first < Rows ? end - first : Rows;
        load(ub<float>(Raw), projected + first * stride, count, Latent, stride);
        sync<PIPE_MTE2, PIPE_V>();
        for (int row = 0; row < count; ++row) {
            auto raw = ub<float>(Raw) + row * Latent;
            auto x = ub<BF>(Norm) + row * Latent;
            auto y = ub<uint8_t>(Payload) + row * Latent;
            auto codes = ub<uint16_t>(Codes + row * ScaleStride);
            __VEC_SCOPE__ {
                auto all = pset_b32(PAT_ALL);
                vector_f32 ss, total, inv, one;
                vbr(ss, 0.f);
                vbr(one, 1.f);
                for (uint16_t i = 0; i < static_cast<uint16_t>(Latent / 64); ++i) {
                    vector_f32 a;
                    vlds(a, raw, i * 64, NORM);
                    vmula(ss, a, a, all);
                }
                vcadd(total, ss, all, MODE_ZEROING);
                vdup(inv, total, all, POS_LOWEST, MODE_ZEROING);
                vmuls(inv, inv, 1.f / Latent, all, MODE_ZEROING);
                vadds(inv, inv, eps, all, MODE_ZEROING);
                vsqrt(inv, inv, all, MODE_ZEROING);
                vdiv(inv, one, inv, all, MODE_ZEROING);
                for (uint16_t i = 0; i < static_cast<uint16_t>(Latent / 64); ++i) {
                    vector_bf16 gamma, rounded;
                    vector_f32 a, b;
                    vlds(a, raw, i * 64, NORM);
                    vlds(gamma, w, i * 64, UNPK_B16);
                    vcvt(b, gamma, all, PART_EVEN);
                    vmul(a, a, inv, all, MODE_ZEROING);
                    vmul(a, a, b, all, MODE_ZEROING);
                    vcvt(rounded, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(rounded, x, i * 64, PK_B32, all);
                    encode(a, y, codes, i, i);
                }
            }
        }
        sync<PIPE_V, PIPE_MTE3>();
        store(c + first * Latent, ub<BF>(Norm), count, Latent, Latent);
        store(payload + first * Latent, ub<uint8_t>(Payload), count, Latent, Latent);
        copy_ubuf_to_gm_align_v2(scales + first * (Latent / 32), ub<uint8_t>(Codes), 0, count, Latent / 32, 0,
                                 Latent / 32, ScaleStride);
        pipe_barrier(PIPE_ALL);
    }
}
