// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#if defined(__DAV_VEC__)
namespace pto {
template <class Projection, class Sums>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void querySquaresVF(typename Sums::TileDType __out__ sums, typename Projection::TileDType __in__ rounded,
                    uint16_t rows) {
    auto src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(rounded);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(sums);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t row = 0; row < rows; ++row) {
            vector_bf16 raw;
            vector_f32 x, sum;
            vlds(raw, src, row * 64, UNPK_B16);
            vcvt(x, raw, all, PART_EVEN);
            vmul(x, x, x, all, MODE_ZEROING);
            vcadd(sum, x, all, MODE_ZEROING);
            vsts(sum, dst, row, ONEPT_B32, all);
        }
        vector_f32 zero;
        vbr(zero, 0.0f);
        for (uint16_t row = rows; row < 16; ++row)
            vsts(zero, dst, row, ONEPT_B32, all);
    }
}

template <class Strip, class Sums, class Gamma>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void queryNormVF(typename Strip::TileDType __out__ normalized, typename Strip::TileDType __in__ projection,
                 typename Sums::TileDType __in__ sums, typename Gamma::TileDType __in__ gamma, uint16_t rows) {
    auto src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(projection);
    auto dst = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized);
    auto sq = (__ubuf__ float*)__cce_get_tile_ptr(sums);
    auto gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gamma);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        uint32_t strips = 20;
        MaskReg used = CreatePredicate<float>(strips);
        vector_u32 lane, offsets, first;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshls(offsets, lane, 4, all, MODE_ZEROING);
        vbr(first, 0u);
        vector_f32 one;
        vbr(one, 1.0f);
        for (uint16_t row = 0; row < rows; ++row) {
            vector_f32 values, total, rms;
            vgather2(values, sq + row, offsets, used);
            vcadd(total, values, used, MODE_ZEROING);
            vselr((vector_u32&)total, (vector_u32&)total, first);
            vmuls(total, total, 1.0f / 1280, all, MODE_ZEROING);
            vadds(total, total, 1.e-6f, all, MODE_ZEROING);
            vdiv(rms, one, total, all, MODE_ZEROING);
            vsqrt(rms, rms, all, MODE_ZEROING);
#pragma unroll
            for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(Strip::Cols / 64); ++chunk) {
                vector_bf16 x, g, rounded;
                vector_f32 value, weight;
                uint32_t off = row * Strip::Cols + chunk * 64;
                vlds(x, src, off, UNPK_B16);
                vlds(g, gain, chunk * 64, UNPK_B16);
                vcvt(value, x, all, PART_EVEN);
                vcvt(weight, g, all, PART_EVEN);
                vmul(value, value, rms, all, MODE_ZEROING);
                vmul(value, value, weight, all, MODE_ZEROING);
                vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, dst, off, PK_B32, all);
            }
        }
        vector_bf16 zero;
        vbr(zero, bfloat16_t(0));
        MaskReg pad = Strip::Cols == 64 ? pset_b16(PAT_VL64) : pset_b16(PAT_ALL);
        for (uint16_t row = rows; row < Strip::Rows; ++row)
            vsts(zero, dst, row * Strip::Cols, NORM_B16, pad);
    }
}

__simd_callee__ inline void rotateTail(vector_f32& x0, vector_f32& x1, vector_f32 c, vector_f32 s,
                                      MaskReg mask) {
    vector_f32 even, odd, ec, os, es, oc, real, imag;
    vdintlv(even, odd, x0, x1);
    vmul(ec, even, c, mask, MODE_ZEROING);
    vmul(os, odd, s, mask, MODE_ZEROING);
    vmul(es, even, s, mask, MODE_ZEROING);
    vmul(oc, odd, c, mask, MODE_ZEROING);
    vsub(real, ec, os, mask, MODE_ZEROING);
    vadd(imag, es, oc, mask, MODE_ZEROING);
    vintlv(x0, x1, real, imag);
}

template <class Projection, class Trig, class Tail>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void queryRopeVF(typename Tail::TileDType __out__ rotated, typename Projection::TileDType __in__ rounded,
                 typename Trig::TileDType __in__ cosine,
                 typename Trig::TileDType __in__ sine) {
    auto q = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(rounded);
    auto dst = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(rotated);
    auto cos = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto sin = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t pair = 0; pair < Projection::Rows / 2; ++pair) {
            vector_f32 c, s, x0, x1;
            vector_bf16 b0, b1;
            vlds(c, cos, pair * 64, NORM);
            vlds(s, sin, pair * 64, NORM);
            vlds(b0, q, pair * 256 + 64, UNPK_B16);
            vlds(b1, q, pair * 256 + 192, UNPK_B16);
            vcvt(x0, b0, all, PART_EVEN);
            vcvt(x1, b1, all, PART_EVEN);
            rotateTail(x0, x1, c, s, all);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b0, dst, pair * 128, PK_B32, all);
            vsts(b1, dst, pair * 128 + 64, PK_B32, all);
        }
    }
}

// Refine sqrt(1 / variance) with the reciprocal and inverse-square residuals.
__simd_callee__ inline void windowInverse(vector_f32& inverse, vector_f32 variance, MaskReg all) {
    vector_f32 one, reciprocal, root, product, factor, negative, correction, error, half;
    vbr(one, 1.0f);
    vdiv(reciprocal, one, variance, all, MODE_ZEROING);
    vsqrt(root, reciprocal, all, MODE_ZEROING);
    vmuls(product, variance, -0.5f, all, MODE_ZEROING);
    vmul(product, product, root, all, MODE_ZEROING);
    vbr(factor, 1.5f);
    vmula(factor, product, root, all, MODE_ZEROING);
    vmul(inverse, root, factor, all, MODE_ZEROING);
    vmuls(negative, variance, -1.0f, all, MODE_ZEROING);
    vbr(correction, 1.0f);
    vmula(correction, negative, reciprocal, all, MODE_ZEROING);
    vmuls(negative, inverse, -1.0f, all, MODE_ZEROING);
    error = reciprocal;
    vmula(error, negative, inverse, all, MODE_ZEROING);
    vmula(correction, variance, error, all, MODE_ZEROING);
    vmul(correction, correction, inverse, all, MODE_ZEROING);
    vbr(half, 0.5f);
    vmula(inverse, correction, half, all, MODE_ZEROING);
    MaskReg inf, zero;
    vcmps_eq(inf, (vector_u32&)variance, 0x7f800000u, all);
    vcmps_eq(zero, (vector_u32&)variance, 0u, all);
    vector_f32 zeros, infinity;
    vbr(zeros, 0.0f);
    vbr((vector_u32&)infinity, 0x7f800000u);
    vsel(inverse, zeros, inverse, inf);
    vsel(inverse, infinity, inverse, zero);
}

__simd_callee__ inline void windowEncode(__ubuf__ uint8_t* dst, uint16_t segment, vector_f32 x,
                                        MaskReg all, MaskReg low, MaskReg high, vector_u32 first) {
    vector_f32 magnitude, lo, hi, scale;
    vabs(magnitude, x, all);
    vcmax(lo, magnitude, low, MODE_ZEROING);
    vcmax(hi, magnitude, high, MODE_ZEROING);
    vselr((vector_u32&)lo, (vector_u32&)lo, first);
    vselr((vector_u32&)hi, (vector_u32&)hi, first);
    vsel(scale, lo, hi, low);
    vmaxs(scale, scale, 1.e-4f, all, MODE_ZEROING);
    vmuls(scale, scale, 1.0f / 448, all, MODE_ZEROING);
    vector_u32 bits;
    vadds(bits, (vector_u32&)scale, 0x7fffffu, all, MODE_ZEROING);
    vshrs(bits, bits, 23, all, MODE_ZEROING);
    vshls(bits, bits, 23, all, MODE_ZEROING);
    vdiv(x, x, (vector_f32&)bits, all, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, x, all, ROUND_R, RS_DISABLE, PART_P0);
    vsts((vector_u8&)fp8, dst, segment * 64, PK4_B32, all);

    // The payload is followed by eight pairs of BF16 scale codes.
    vector_u32 last, upper, codes;
    vbr(last, 63u);
    vselr(upper, bits, last);
    vshrs(codes, bits, 16, all, MODE_ZEROING);
    vor(codes, codes, upper, all, MODE_ZEROING);
    vsts(codes, (__ubuf__ uint32_t*)(dst + 512), segment, ONEPT_B32, all);
}

template <class Cache, class Projection, class Gamma, class Trig>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void windowVF(typename Cache::TileDType __out__ packed, typename Projection::TileDType __in__ projection,
              typename Gamma::TileDType __in__ gamma, typename Trig::TileDType __in__ cosine,
              typename Trig::TileDType __in__ sine, uint16_t rows) {
    auto src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(projection);
    auto gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gamma);
    auto cos = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto sin = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(packed);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), low = pset_b32(PAT_VL32), high;
        pxor(high, all, low, all);
        MaskReg four = pset_b32(PAT_VL4);
        vector_u32 first, lane;
        vbr(first, 0u);
        vci((vector_s32&)lane, 0, INC_ORDER);
        for (uint16_t row = 0; row < rows; ++row) {
            vector_f32 partials, total, inverse;
            vbr(partials, 0.0f);
            for (uint16_t i = 0; i < 4; ++i) {
                vector_bf16 a, b;
                vector_f32 left, right, sum;
                vlds(a, src, row * 512 + i * 64, UNPK_B16);
                vlds(b, src, row * 512 + 256 + i * 64, UNPK_B16);
                vcvt(left, a, all, PART_EVEN);
                vcvt(right, b, all, PART_EVEN);
                vmul(left, left, left, all, MODE_ZEROING);
                vmul(right, right, right, all, MODE_ZEROING);
                vadd(left, left, right, all, MODE_ZEROING);
                vcadd(sum, left, all, MODE_ZEROING);
                vselr((vector_u32&)sum, (vector_u32&)sum, first);
                MaskReg slot;
                vcmps_eq(slot, lane, uint32_t(i), all);
                vsel(partials, sum, partials, slot);
            }
            vcadd(total, partials, four, MODE_ZEROING);
            vselr((vector_u32&)total, (vector_u32&)total, first);
            vmuls(total, total, 1.0f / 512, all, MODE_ZEROING);
            vadds(total, total, 1.e-6f, all, MODE_ZEROING);
            windowInverse(inverse, total, all);
            for (uint16_t segment = 0; segment < 8; ++segment) {
                vector_bf16 raw, weight, rounded;
                vector_f32 value, g;
                vlds(raw, src, row * 512 + segment * 64, UNPK_B16);
                vlds(weight, gain, segment * 64, UNPK_B16);
                vcvt(value, raw, all, PART_EVEN);
                vcvt(g, weight, all, PART_EVEN);
                vmul(value, value, inverse, all, MODE_ZEROING);
                vmul(value, value, g, all, MODE_ZEROING);
                vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, rounded, all, PART_EVEN);
                if (segment == 7) {
                    vector_f32 c, s, other;
                    vlds(c, cos, row * 32, NORM);
                    vlds(s, sin, row * 32, NORM);
                    other = value;
                    rotateTail(value, other, c, s, low);
                    vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(value, rounded, all, PART_EVEN);
                }
                windowEncode(dst + row * 544, segment, value, all, low, high, first);
            }
        }
    }
}
} // namespace pto
#endif
