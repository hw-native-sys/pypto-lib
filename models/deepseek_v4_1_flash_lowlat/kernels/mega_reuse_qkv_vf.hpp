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

__simd_callee__ inline void qnorm_pair_max(vector_f32& value, vector_f32& mx, __ubuf__ bfloat16_t* src,
                                           __ubuf__ bfloat16_t* gain, vector_f32 inverse, uint16_t i,
                                           MaskReg all, MaskReg low, MaskReg high) {
    vector_bf16 bf, g;
    vector_f32 weight, mag, lo, hi;
    vlds(bf, src, i * 64, UNPK_B16);
    vlds(g, gain, i * 64, UNPK_B16);
    vcvt(value, bf, all, PART_EVEN);
    vcvt(weight, g, all, PART_EVEN);
    vmul(value, value, inverse, all, MODE_ZEROING);
    vmul(value, value, weight, all, MODE_ZEROING);
    vcvt(bf, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
    vcvt(value, bf, all, PART_EVEN);
    vabs(mag, value, all);
    vcmax(lo, mag, low);
    vcmax(hi, mag, high);
    vdup(lo, lo, all, POS_LOWEST, MODE_ZEROING);
    vdup(hi, hi, all, POS_LOWEST, MODE_ZEROING);
    vsel(mx, lo, hi, low);
}

__simd_callee__ inline void qnorm_pair_pack_ocp(__ubuf__ uint8_t* dst, __ubuf__ uint16_t* scale, vector_f32 value,
                                                vector_f32 mx, vector_s32 exp_mask, vector_s32 emax8,
                                                vector_s32 exp_max254, vector_s32 zero_i32, vector_s32 min_recip,
                                                uint16_t i, MaskReg all, MaskReg one16) {
    vector_s32 exp_raw, sh_exp, recip;
    MaskReg is_zero;
    vand(exp_raw, (vector_s32&)mx, exp_mask, all, MODE_ZEROING);
    vshrs(exp_raw, exp_raw, 23, all, MODE_ZEROING);
    vsub(sh_exp, exp_raw, emax8, all);
    vsub(recip, exp_max254, sh_exp, all);
    vshls(recip, recip, 23, all);
    vcmps_le(is_zero, exp_raw, 8, all);
    vsel(sh_exp, zero_i32, sh_exp, is_zero);
    vsel(recip, min_recip, recip, is_zero);
    vmul(value, value, (vector_f32&)recip, all, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, value, all, ROUND_R, RS_ENABLE, PART_P0);
    vsts((vector_u8&)fp8, dst, i * 64, PK4_B32, all);
    vector_u32 e0, e1;
    vdup(e0, (vector_u32&)sh_exp, all, POS_LOWEST, MODE_ZEROING);
    vdup(e1, (vector_u32&)sh_exp, all, POS_HIGHEST, MODE_ZEROING);
    vshls(e1, e1, 8u, all, MODE_ZEROING);
    vor(e0, e0, e1, all);
    vsts((RegTensor<uint16_t>&)e0, scale, i, ONEPT_B16, one16);
}

template <class Input, class Payload, class Codes>
__tf__ __aicore__ inline void queryRowOcpVF(typename Input::TileDType __in__ projection,
                                            typename Input::TileDType __in__ gamma,
                                            typename Payload::TileDType __out__ payload,
                                            typename Codes::TileDType __out__ codes) {
    auto* src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(projection);
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gamma);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload);
    auto* scale = (__ubuf__ uint16_t*)__cce_get_tile_ptr(codes);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg low = pset_b32(PAT_VL32);
        const MaskReg one16 = pset_b16(PAT_VL1);
        MaskReg high;
        pnot(high, low, all);
        vector_f32 partials, total, one, inverse;
        vbr(partials, 0.0f);
        vector_u32 lane;
        vci((vector_s32&)lane, 0, INC_ORDER);
        // Preserve the 20-strip square-sum order matching querySquaresVF + queryNormVF.
        for (uint16_t s = 0; s < 20; s += 4) {
            vector_bf16 b0, b1, b2, b3;
            vector_f32 x0, x1, x2, x3, s0, s1, s2, s3;
            vlds(b0, src + s * 64, 0, UNPK_B16);
            vlds(b1, src + s * 64, 64, UNPK_B16);
            vlds(b2, src + s * 64, 128, UNPK_B16);
            vlds(b3, src + s * 64, 192, UNPK_B16);
            vcvt(x0, b0, all, PART_EVEN);
            vcvt(x1, b1, all, PART_EVEN);
            vcvt(x2, b2, all, PART_EVEN);
            vcvt(x3, b3, all, PART_EVEN);
            vmul(x0, x0, x0, all, MODE_ZEROING);
            vmul(x1, x1, x1, all, MODE_ZEROING);
            vmul(x2, x2, x2, all, MODE_ZEROING);
            vmul(x3, x3, x3, all, MODE_ZEROING);
            vcadd(s0, x0, all, MODE_ZEROING);
            vcadd(s1, x1, all, MODE_ZEROING);
            vcadd(s2, x2, all, MODE_ZEROING);
            vcadd(s3, x3, all, MODE_ZEROING);
            vdup(s0, s0, all, POS_LOWEST, MODE_ZEROING);
            vdup(s1, s1, all, POS_LOWEST, MODE_ZEROING);
            vdup(s2, s2, all, POS_LOWEST, MODE_ZEROING);
            vdup(s3, s3, all, POS_LOWEST, MODE_ZEROING);
            MaskReg m0, m1, m2, m3;
            vcmps_eq(m0, lane, uint32_t(s + 0), all);
            vcmps_eq(m1, lane, uint32_t(s + 1), all);
            vcmps_eq(m2, lane, uint32_t(s + 2), all);
            vcmps_eq(m3, lane, uint32_t(s + 3), all);
            vsel(partials, s0, partials, m0);
            vsel(partials, s1, partials, m1);
            vsel(partials, s2, partials, m2);
            vsel(partials, s3, partials, m3);
        }
        uint32_t strips = 20;
        MaskReg used = CreatePredicate<float>(strips);
        vcadd(total, partials, used, MODE_ZEROING);
        vdup(total, total, all, POS_LOWEST, MODE_ZEROING);
        vmuls(total, total, 1.0f / 1280.0f, all, MODE_ZEROING);
        vadds(total, total, 1.e-6f, all, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(inverse, one, total, all, MODE_ZEROING);
        vsqrt(inverse, inverse, all, MODE_ZEROING);

        vector_s32 exp_mask, emax8, exp_max254, zero_i32, min_recip;
        vbr(exp_mask, 0x7F800000);
        vbr(emax8, 8);
        vbr(exp_max254, 254);
        vbr(zero_i32, 0);
        vbr(min_recip, 0x7F000000);
        for (uint16_t i = 0; i < 20; i += 4) {
            vector_f32 x0, x1, x2, x3, m0, m1, m2, m3;
            qnorm_pair_max(x0, m0, src, gain, inverse, i + 0, all, low, high);
            qnorm_pair_max(x1, m1, src, gain, inverse, i + 1, all, low, high);
            qnorm_pair_max(x2, m2, src, gain, inverse, i + 2, all, low, high);
            qnorm_pair_max(x3, m3, src, gain, inverse, i + 3, all, low, high);
            qnorm_pair_pack_ocp(dst, scale, x0, m0, exp_mask, emax8, exp_max254, zero_i32, min_recip, i + 0, all, one16);
            qnorm_pair_pack_ocp(dst, scale, x1, m1, exp_mask, emax8, exp_max254, zero_i32, min_recip, i + 1, all, one16);
            qnorm_pair_pack_ocp(dst, scale, x2, m2, exp_mask, emax8, exp_max254, zero_i32, min_recip, i + 2, all, one16);
            qnorm_pair_pack_ocp(dst, scale, x3, m3, exp_mask, emax8, exp_max254, zero_i32, min_recip, i + 3, all, one16);
        }
    }
}

template <class Streams, class Mix, class Row, bool WriteBf16 = false, class BfRow = Row>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void collapseStreamsVF(typename Row::TileDType __out__ collapsed, typename Streams::TileDType __in__ streams,
                       typename Mix::TileDType __in__ pre, typename BfRow::TileDType __out__ col_bf = {}) {
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(streams);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(pre);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(collapsed);
    auto bf_dst = WriteBf16 ? (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(col_bf) : nullptr;
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        vector_f32 weight[4];
#pragma unroll
        for (uint16_t h = 0; h < 4; ++h)
            vlds(weight[h], weights, h, BRC_B32);
        for (uint16_t chunk = 0; chunk < 80; ++chunk) {
            vector_f32 combined;
#pragma unroll
            for (uint16_t h = 0; h < 4; ++h) {
                vector_f32 value, product;
                vlds(value, x, h * 5120 + chunk * 64, NORM);
                vmul(product, value, weight[h], all, MODE_ZEROING);
                if (h == 0)
                    combined = product;
                else
                    vadd(combined, combined, product, all, MODE_ZEROING);
            }
            vector_bf16 rounded;
            vcvt(rounded, combined, all, ROUND_R, RS_DISABLE, PART_EVEN);
            if constexpr (WriteBf16)
                vsts(rounded, bf_dst, chunk * 64, PK_B32, all);
            vcvt(combined, rounded, all, PART_EVEN);
            vsts(combined, dst, chunk * 64, NORM_B32, all);
        }
    }
}

template <class Row, class Output, bool FoldInReg = false>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void rowRmsNorm5120VF(typename Output::TileDType __out__ normalized, typename Row::TileDType __in__ collapsed,
                      typename Row::TileDType __in__ squares, typename Output::TileDType __in__ gamma) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(collapsed);
    auto folded = (__ubuf__ float*)__cce_get_tile_ptr(squares);
    auto gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gamma);
    auto dst = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        vector_u32 lane;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vector_f32 partials, total, inverse;
        vbr(partials, 0.0f);
        for (uint16_t chunk = 0; chunk < 64; ++chunk) {
            vector_f32 square, partial;
            MaskReg slot;
            if constexpr (FoldInReg) {
                const uint32_t off = chunk * 64u;
                vector_f32 v;
                vlds(v, src, off, NORM);
                vmul(square, v, v, all, MODE_ZEROING);
                if (chunk < 16) {
                    vector_f32 vr, sqr;
                    vlds(vr, src, 4096u + off, NORM);
                    vmul(sqr, vr, vr, all, MODE_ZEROING);
                    vadd(square, square, sqr, all, MODE_ZEROING);
                }
            } else {
                vlds(square, folded, chunk * 64, NORM);
            }
            vcadd(partial, square, all, MODE_ZEROING);
            vdup(partial, partial, all, POS_LOWEST, MODE_ZEROING);
            vcmps_eq(slot, lane, uint32_t(chunk), all);
            vsel(partials, partial, partials, slot);
        }
        vcadd(total, partials, all, MODE_ZEROING);
        vdup(total, total, all, POS_LOWEST, MODE_ZEROING);
        vmuls(total, total, 1.0f / 5120.0f, all, MODE_ZEROING);
        vadds(total, total, 1.e-6f, all, MODE_ZEROING);
        windowInverse(inverse, total, all);
        for (uint16_t chunk = 0; chunk < 80; ++chunk) {
            vector_f32 value, g;
            vector_bf16 weight, rounded;
            vlds(value, src, chunk * 64, NORM);
            vlds(weight, gain, chunk * 64, UNPK_B16);
            vcvt(g, weight, all, PART_EVEN);
            vmul(value, value, inverse, all, MODE_ZEROING);
            vmul(value, value, g, all, MODE_ZEROING);
            vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, dst, chunk * 64, PK_B32, all);
        }
    }
}

template <class Sums, class Variance>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void hcVarianceVF(typename Variance::TileDType __out__ variance, typename Sums::TileDType __in__ sums) {
    auto src = (__ubuf__ float*)__cce_get_tile_ptr(sums);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(variance);
    __VEC_SCOPE__ {
        MaskReg rows = pset_b32(PAT_VL8);
        vector_f32 total;
        vbr(total, 0.0f);
        for (uint16_t kb = 0; kb < 20; ++kb) {
            vector_f32 part;
            vlds(part, src, kb * 8, NORM);
            vadd(total, total, part, rows, MODE_ZEROING);
        }
        vmuls(total, total, 1.0f / 20480, rows, MODE_ZEROING);
        vadds(total, total, 1.e-6f, rows, MODE_ZEROING);
        vsts(total, dst, 0, NORM_B32, rows);
    }
}

template <bool Rope, class StripT, class Input, class Trig>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void attnStripVF(typename StripT::TileDType __out__ result, typename Input::TileDType __in__ input,
                 typename Trig::TileDType __in__ cosine, typename Trig::TileDType __in__ sine, uint16_t rows) {
    auto x = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto y = (__ubuf__ float*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), even;
        vector_u32 lane, partner, pair, one;
        if constexpr (Rope) {
            vci((vector_s32&)lane, 0, INC_ORDER);
            vbr(one, 1u);
            vxor(partner, lane, one, all);
            vshrs(pair, lane, 1, all, MODE_ZEROING);
            vcmp_gt(even, partner, lane, all);
        }
        for (uint16_t t = 0; t < rows; ++t) {
            vector_bf16 rounded;
            vector_f32 acc;
            vlds(rounded, x, t * 64, UNPK_B16);
            vcvt(acc, rounded, all, PART_EVEN);
            if constexpr (Rope) {
                vector_f32 cosv, sinv, swapped, real, imag;
                vgather2(cosv, c + t * 32, pair, all);
                vgather2(sinv, s + t * 32, pair, all);
                vmuls(sinv, sinv, -1.0f, all, MODE_ZEROING);
                vselr((vector_u32&)swapped, (vector_u32&)acc, partner);
                vmul(acc, acc, cosv, all, MODE_ZEROING);
                vmul(swapped, swapped, sinv, all, MODE_ZEROING);
                vsub(real, acc, swapped, all, MODE_ZEROING);
                vadd(imag, swapped, acc, all, MODE_ZEROING);
                vsel(acc, real, imag, even);
            }
            vsts(acc, y, t * 64, NORM_B32, all);
        }
        vector_f32 zero;
        vbr(zero, 0.0f);
        for (uint16_t t = rows; t < 16; ++t)
            vsts(zero, y, t * 64, NORM_B32, all);
    }
}

// Rank-ordered BF16 mesh all-reduce + HC post (+ optional HC pre-mix collapse).
template <bool Collapse, class StripsT, class StreamsT, class MixT, class CombT, class ColT>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void meshHcPostCollapseVF(typename StreamsT::TileDType __out__ hidden_arg,
                          typename ColT::TileDType __out__ col_arg,
                          typename StripsT::TileDType __in__ strips_arg,
                          typename StreamsT::TileDType __in__ res_arg,
                          typename MixT::TileDType __in__ post_arg,
                          typename CombT::TileDType __in__ comb_arg,
                          typename MixT::TileDType __in__ pre_arg) {
    auto src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(strips_arg);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(res_arg);
    auto p = (__ubuf__ float*)__cce_get_tile_ptr(post_arg);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(comb_arg);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(pre_arg);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(hidden_arg);
    auto out = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(col_arg);
    constexpr uint16_t Rows = CombT::Rows;
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
#pragma unroll
        for (uint16_t row = 0; row < Rows; ++row) {
            for (uint16_t segment = 0; segment < 4u; ++segment) {
                const uint32_t off = row * 256u + segment * 64u;
                vector_f32 total, attention;
                vbr(total, 0.0f);
#pragma unroll
                for (uint16_t r = 0; r < 8u; ++r) {
                    vector_bf16 part;
                    vector_f32 wide;
                    vlds(part, src, r * (Rows * 256u) + off, UNPK_B16);
                    vcvt(wide, part, all, PART_EVEN);
                    vadd(total, total, wide, all, MODE_ZEROING);
                }
                vector_bf16 rounded;
                vcvt(rounded, total, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(attention, rounded, all, PART_EVEN);

                const uint32_t base = row * 1024u + segment * 64u;
                vector_f32 r0, r1, r2, r3, combined;
                vlds(r0, x, base, NORM);
                vlds(r1, x, base + 256u, NORM);
                vlds(r2, x, base + 512u, NORM);
                vlds(r3, x, base + 768u, NORM);
                if constexpr (Collapse)
                    vbr(combined, 0.0f);
#pragma unroll
                for (uint16_t h = 0; h < 4u; ++h) {
                    vector_f32 gain, c0, c1, c2, c3, value;
                    vlds(gain, p, row * 8u + h, BRC_B32);
                    vlds(c0, c, row * 16u + h, BRC_B32);
                    vlds(c1, c, row * 16u + 4u + h, BRC_B32);
                    vlds(c2, c, row * 16u + 8u + h, BRC_B32);
                    vlds(c3, c, row * 16u + 12u + h, BRC_B32);
                    vmul(value, attention, gain, all, MODE_ZEROING);
                    vmula(value, r0, c0, all, MODE_ZEROING);
                    vmula(value, r1, c1, all, MODE_ZEROING);
                    vmula(value, r2, c2, all, MODE_ZEROING);
                    vmula(value, r3, c3, all, MODE_ZEROING);
                    vsts(value, dst, base + h * 256u, NORM_B32, all);
                    if constexpr (Collapse) {
                        vector_f32 weight, product;
                        vlds(weight, weights, row * 8u + h, BRC_B32);
                        vmul(product, value, weight, all, MODE_ZEROING);
                        vadd(combined, combined, product, all, MODE_ZEROING);
                    }
                }
                if constexpr (Collapse) {
                    vcvt(rounded, combined, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(rounded, out, off, PK_B32, all);
                }
            }
        }
    }
}

template <int Rows, bool Collapse, bool WriteXhc, bool StoreCollapsed>
__aicore__ inline void mesh_hc_post_strip(__gm__ float* mix, __gm__ bfloat16_t* window, __gm__ float* residual_gm,
                                          __gm__ float* x_hc_gm, __gm__ bfloat16_t* ws_col_gm,
                                          __gm__ bfloat16_t* col_out_gm, int start, int col, int laneRow) {
    constexpr int D = 5120;
    using BF = bfloat16_t;
    Tile<TileType::Vec, float, Rows * 4, 256> residual, hidden;
    Tile<TileType::Vec, float, Rows, 8, BLayout::RowMajor, Rows, 4> post, pre;
    Tile<TileType::Vec, float, Rows, 16> comb;
    Tile<TileType::Vec, BF, 8 * Rows, 256> strips;
    Tile<TileType::Vec, BF, Rows, 256> collapsed;
    constexpr int RES_UB = 0;
    constexpr int POST_UB = 12288;
    constexpr int COMB_UB = 12800;
    constexpr int PRE_UB = 13312;
    constexpr int STRIPS_UB = 13824;
    constexpr int HID_UB = 26624;
    constexpr int COL_UB = 39424;
    static_assert(Rows <= 3 && COL_UB + 3 * 256 * 2 <= 240 * 1024);

    TASSIGN(residual, RES_UB);
    TASSIGN(post, POST_UB);
    TASSIGN(comb, COMB_UB);
    TASSIGN(pre, PRE_UB);
    TASSIGN(strips, STRIPS_UB);
    TASSIGN(hidden, HID_UB);
    TASSIGN(collapsed, Collapse ? COL_UB : HID_UB);

    mega_sync::load_vec<float, Rows * 4, 256, D>(residual, RES_UB, residual_gm + start * 20480 + col);
    mega_sync::load_vec<float, Rows, 4>(post, POST_UB, mix + 64 + start * 4);
    mega_sync::load_vec<float, Rows, 16>(comb, COMB_UB, mix + 128 + start * 16);
    if constexpr (Collapse)
        mega_sync::load_vec<float, Rows, 4>(pre, PRE_UB, mix + start * 4);
    GlobalTensor<BF, Shape<1, 1, 8, Rows, 256>, pto::Stride<655360, 655360, 81920, D, 1>> ranks(
        window + (laneRow + start) * D + col);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(strips, ranks);
    mega_sync::loaded();
    meshHcPostCollapseVF<Collapse, decltype(strips), decltype(hidden), decltype(post), decltype(comb),
                         decltype(collapsed)>(
        hidden.data(), collapsed.data(), strips.data(), residual.data(), post.data(), comb.data(),
        Collapse ? pre.data() : post.data());
    mega_sync::computed();

    if constexpr (WriteXhc)
        mega_sync::store_vec<float, Rows * 4, 256, D>(x_hc_gm + start * 20480 + col, hidden);
    if constexpr (Collapse) {
        mega_sync::store_vec<BF, Rows, 256, D>(ws_col_gm + start * D + col, collapsed);
        if constexpr (StoreCollapsed)
            mega_sync::store_vec<BF, Rows, 256, D>(col_out_gm + start * D + col, collapsed);
    }
    mega_sync::drain_mte3<EVENT_ID7>();
}

__simd_callee__ inline void rotatePair64(vector_f32& z, __ubuf__ float* c, __ubuf__ float* s,
                                         uint32_t off, MaskReg lo) {
    vector_f32 even, odd, cv, sv, ra, rb, ia, ib, real, imag, unused;
    vlds(cv, c, off, NORM);
    vlds(sv, s, off, NORM);
    vdintlv(even, odd, z, z);
    vmul(ra, even, cv, lo, MODE_ZEROING);
    vmul(rb, odd, sv, lo, MODE_ZEROING);
    vsub(real, ra, rb, lo, MODE_ZEROING);
    vmul(ia, even, sv, lo, MODE_ZEROING);
    vmul(ib, odd, cv, lo, MODE_ZEROING);
    vadd(imag, ia, ib, lo, MODE_ZEROING);
    vintlv(z, unused, real, imag);
}

template <bool RoundEven>
__simd_callee__ inline void quantizeMxfp4Pack64(vector_f32 norm, __ubuf__ uint8_t* payload, uint32_t out_off,
                                                MaskReg full, MaskReg lo) {
    vector_f32 amag;
    vector_s32 codes, c1, c2, c3, c4, c5, c6, c7, sign, smask, even_c, odd_c, packed;
    MaskReg sel;
    vabs(amag, norm, full, MODE_ZEROING);
    vbr(codes, 0);
    vbr(c1, 1); vbr(c2, 2); vbr(c3, 3); vbr(c4, 4); vbr(c5, 5); vbr(c6, 6); vbr(c7, 7);
    vcmps_gt(sel, amag, 0.25f, full); vsel(codes, c1, codes, sel);
    if constexpr (RoundEven) { vcmps_ge(sel, amag, 0.75f, full); } else { vcmps_gt(sel, amag, 0.75f, full); }
    vsel(codes, c2, codes, sel);
    vcmps_gt(sel, amag, 1.25f, full); vsel(codes, c3, codes, sel);
    if constexpr (RoundEven) { vcmps_ge(sel, amag, 1.75f, full); } else { vcmps_gt(sel, amag, 1.75f, full); }
    vsel(codes, c4, codes, sel);
    vcmps_gt(sel, amag, 2.5f, full); vsel(codes, c5, codes, sel);
    if constexpr (RoundEven) { vcmps_ge(sel, amag, 3.5f, full); } else { vcmps_gt(sel, amag, 3.5f, full); }
    vsel(codes, c6, codes, sel);
    vcmps_gt(sel, amag, 5.0f, full); vsel(codes, c7, codes, sel);
    vshrs(sign, (vector_s32&)norm, (uint16_t)28, full, MODE_ZEROING);
    vbr(smask, 8);
    vand(sign, sign, smask, full, MODE_ZEROING);
    vor(codes, codes, sign, full, MODE_ZEROING);
    vdintlv(even_c, odd_c, codes, codes);
    vshls(odd_c, odd_c, (uint16_t)4, lo, MODE_ZEROING);
    vor(packed, even_c, odd_c, lo, MODE_ZEROING);
    vsts((vector_u8&)packed, payload, out_off, PK4_B32, lo);
}
} // namespace pto

#ifdef MEGA_HC_MESH_LOADED
namespace {
template <int N, class Pipe>
__aicore__ inline void pop_projection(Vec<BF, 8, N>& rounded) {
    Pipe pipe(nullptr, 0, 0);
    Vec<float, 8, N> acc;
    TPOP<Pipe, decltype(acc), ONE>(pipe, acc);
    TASSIGN(rounded, 16384);
    TCVT(rounded, acc, RoundMode::CAST_RINT, SaturationMode::OFF);
    TFREE<Pipe, ONE>(pipe);
}

template <int LocalQaFlag>
__aicore__ inline void query_norm_quant_row(__gm__ BF* q_norm, __gm__ BF* q_proj, __gm__ int8_t* qb_x,
                                            __gm__ uint8_t* qb_sx, int row, int active) {
    Vec<BF, 1, 1280> x, gain;
    Vec<int8_t, 1, 1280> packed;
    Vec<uint8_t, 1, 64> codes;
    TASSIGN(packed, 13312);
    TASSIGN(codes, 14592);
    TEXPANDS(codes, uint8_t{0});
    if (row < active) {
        load_vec<BF, 1, 1280>(gain, 10752, q_norm);
        wait_intra_block(PIPE_MTE2, LocalQaFlag);
        load_vec<BF, 1, 1280>(x, 8192, q_proj + row * 1280);
        loaded();
        const auto saved = get_ctrl();
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(static_cast<uint64_t>(1) << 50);
        queryRowOcpVF<decltype(x), decltype(packed), decltype(codes)>(x.data(), gain.data(), packed.data(), codes.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(saved);
    } else {
        wait_intra_block(PIPE_MTE3, LocalQaFlag);
        TEXPANDS(packed, int8_t{0});
    }
    computed();
    store_vec<int8_t, 1, 1280>(qb_x + row * 1280, packed);
    store_vec<uint8_t, 1, 64>(qb_sx + row * 64, codes);
}

__aicore__ inline void publish_window_row_gm(__gm__ int64_t* slots_gm, __gm__ BF* kv_proj, __gm__ BF* kv_norm,
                                             __gm__ float* cos_gm, __gm__ float* sin_gm, __gm__ uint8_t* window_gm,
                                             int row, int active) {
    Vec<int64_t, 1, 8> slots;
    load_vec<int64_t, 1, 8>(slots, 3584, slots_gm);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t slot = slots.GetValue(row);
    if (slot < 0)
        return;
    for (int r = row + 1; r < active; ++r) {
        if (slots.GetValue(r) == slot)
            return;
    }
    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<BF, 1, 512>(kv, 0, kv_proj + row * 512);
    load_vec<BF, 1, 512>(gamma, 1024, kv_norm);
    load_vec<float, 1, 32>(cos, 2048, cos_gm + row * 32);
    load_vec<float, 1, 32>(sin, 2304, sin_gm + row * 32);
    TASSIGN(packed, 2560);
    loaded();
    windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(
        packed.data(), kv.data(), gamma.data(), cos.data(), sin.data(), 1);
    computed();
    store_vec<uint8_t, 1, 544>(window_gm + slot * 544, packed);
}

template <class Pipe, bool CheckTail = true>
__aicore__ inline void query_rope_row(__gm__ float* cos_gm, __gm__ float* sin_gm, __gm__ BF* query_gm, int worker) {
    Vec<BF, 8, 128> rounded;
    pop_projection<128, Pipe>(rounded);
    if (!CheckTail || worker % 4 == 3) {
        Vec<float, 8, 32> cos, sin;
        Vec<BF, 8, 64> tail;
        load_vec<float, 8, 32>(cos, 20480, cos_gm);
        load_vec<float, 8, 32>(sin, 22528, sin_gm);
        TASSIGN(tail, 24576);
        loaded();
        queryRopeVF<decltype(rounded), decltype(cos), decltype(tail)>(
            tail.data(), rounded.data(), cos.data(), sin.data());
        TINSERT(rounded, tail, 0, 64);
    }
    computed();
    store_vec<BF, 8, 128, 4096>(query_gm + worker * 128, rounded);
}

__aicore__ inline void hc_head_norm_row(__gm__ float* x_hc_src, __gm__ float* pre_src, __gm__ BF* norm_w,
                                        __gm__ BF* out_dst, int row) {
    Vec<float, 4, 5120> streams;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 4> mix;
    Vec<BF, 1, 5120> gamma, normalized;
    Vec<float, 1, 5120> collapsed, squares;
    Vec<float, 1, 1024> leading, trailing;
    constexpr int gammaBase = 4 * 5120 * 4;
    constexpr int rowBase = gammaBase + 5120 * 2;
    constexpr int squareBase = rowBase + 5120 * 4;
    constexpr int normBase = squareBase + 5120 * 4;
    constexpr int mixBase = normBase + 5120 * 2;
    static_assert(mixBase + 8 * 4 <= 240 * 1024);
    load_vec<float, 4, 5120>(streams, 0, x_hc_src + row * 20480);
    load_vec<float, 1, 4>(mix, mixBase, pre_src + row * 4);
    load_vec<BF, 1, 5120>(gamma, gammaBase, norm_w);
    TASSIGN(collapsed, rowBase);
    TASSIGN(squares, squareBase);
    TASSIGN(leading, squareBase);
    TASSIGN(trailing, squareBase + 4096 * 4);
    TASSIGN(normalized, normBase);
    loaded();
    collapseStreamsVF<decltype(streams), decltype(mix), decltype(collapsed)>(
        collapsed.data(), streams.data(), mix.data());
    TMUL(squares, collapsed, collapsed);
    TADD(leading, leading, trailing);
    rowRmsNorm5120VF<decltype(collapsed), decltype(normalized)>(
        normalized.data(), collapsed.data(), squares.data(), gamma.data());
    computed();
    store_vec<BF, 1, 5120>(out_dst + row * 5120, normalized);
}

__aicore__ inline void hc_sq_tile(__gm__ float* x_hc_src, __gm__ float* sq_dst, int tile) {
    const int offset = tile * 1024;
    Vec<float, 8, 1024> streams, squares, tmp;
    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor> sums;
    Vec<float, 1, 8> flat;
    constexpr int bytes = 8 * 1024 * 4;
    static_assert(3 * bytes + 8 * 4 <= 240 * 1024);
    load_vec<float, 8, 1024, 20480>(streams, 0, x_hc_src + offset);
    TASSIGN(squares, bytes);
    TASSIGN(tmp, 2 * bytes);
    TASSIGN(sums, 3 * bytes);
    TASSIGN(flat, 3 * bytes);
    loaded();
    TMUL(squares, streams, streams);
    TROWSUM(sums, squares, tmp);
    computed();
    store_vec<float, 1, 8>(sq_dst + tile * 8, flat);
}

__aicore__ inline void hc_inv_rms_rows(__gm__ float* sq_src, __gm__ float* inv_dst, int active) {
    Vec<float, 20, 8> sums;
    Vec<float, 1, 8> variance, tmp;
    Vec<float, 1, 16> padded;
    static_assert((19 * 8 + 64) * 4 <= 1024 && 1536 + 16 * 4 <= 240 * 1024);
    TASSIGN(padded, 1536);
    TEXPANDS(padded, 1000.0f);
    if (active > 0) {
        load_vec<float, 20, 8>(sums, 0, sq_src);
        TASSIGN(variance, 1024);
        TASSIGN(tmp, 1280);
        loaded();
        hcVarianceVF<decltype(sums), decltype(variance)>(variance.data(), sums.data());
        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, -1> live(active), inverse(active);
        TASSIGN(live, 1024);
        TASSIGN(inverse, 1536);
        TRSQRT<RsqrtAlgorithm::HIGH_PRECISION>(inverse, live, tmp);
    }
    computed();
    store_vec<float, 1, 16>(inv_dst, padded);
}

#ifndef MEGA_PROLOG_ONLY
template <bool Rope>
__aicore__ inline void quantize_attention_strip(__gm__ BF* attn_out, __gm__ float* cos_gm, __gm__ float* sin_gm,
                                                __gm__ int8_t* payload, __gm__ uint8_t* scales, int w, int active) {
    Vec<BF, 16, 64> input;
    Vec<float, 16, 32> cosine, sine;
    Strip merged;
    TASSIGN(input, NUM_BASE);
    TASSIGN(cosine, COS_BASE);
    TASSIGN(sine, SIN_BASE);
    TASSIGN(merged, MERGED_BASE);
    if (active > 0) {
        load_rows<BF, 64, 4096>(input, attn_out + w * 64, active);
        if constexpr (Rope) {
            load_rows<float, 32, 32>(cosine, cos_gm, active);
            load_rows<float, 32, 32>(sine, sin_gm, active);
        }
    }
    loaded();
    attnStripVF<Rope, Strip, decltype(input), decltype(cosine)>(
        merged.data(), input.data(), cosine.data(), sine.data(), active);
    quantize<4096>(merged, payload, scales, w);
}

__aicore__ inline void quantize_latent_row(Strip& acc, __gm__ int8_t* quant_gm, __gm__ uint8_t* scales_b_gm,
                                           int worker) {
    Vec<BF, 16, 64> rounded;
    Vec<BF, 1, 32> maximum;
    Tile<TileType::Vec, BF, 1, 128, BLayout::RowMajor, 1, 32> scale;
    Vec<int8_t, 16, 64> packed;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
    static_assert(ROUND_BASE + 16 * 64 * 2 <= ABS_BASE && INV_BASE + 128 * 2 <= PACK_BASE);
    TASSIGN(rounded, ROUND_BASE);
    TASSIGN(maximum, ABS_BASE);
    TASSIGN(scale, INV_BASE);
    TASSIGN(packed, PACK_BASE);
    TASSIGN(exponents, EXP_BASE);
    TCVT(rounded, acc, RoundMode::CAST_RINT, SaturationMode::OFF);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, rounded, &exponents, &maximum, &scale);
    computed();
    store_vec<int8_t, 16, 64, 1024>(quant_gm + worker * 64, packed);
    store_vec<uint8_t, 1, 32>(scales_b_gm + worker * 32, exponents);
}
#endif

template <int SqStart, bool ZeroPadTo16, int LocalHcReady, int LocalNormReady, bool FlushNormWait>
__aicore__ inline void fresh_hc_normalize(Args args, int v, int active, __gm__ float* x_hc_src,
                                          __gm__ float* pre_src, Field col_field) {
    if (v < active) {
        hc_head_norm_row(x_hc_src, pre_src, data<BF>(args, NORM_WEIGHT), data<BF>(args, col_field), v);
    } else if (ZeroPadTo16 && v < 16) {
        Vec<BF, 1, 5120> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, BF(0));
        computed();
        store_vec<BF, 1, 5120>(data<BF>(args, col_field) + v * 5120, zero);
    } else if (v >= SqStart && v < SqStart + 20) {
        hc_sq_tile(x_hc_src, data<float>(args, SQ), v - SqStart);
    } else if (v >= 60) {
        Vec<float, 16, 32> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, 0.0f);
        computed();
        store_vec<float, 16, 32>(data<float>(args, MIXES) + (v - 60) * 512, zero);
    }
    mega_sync::aiv_signal<mega_sync::AIV_MESH_DONE>();
    const int worker = v >> 1;
    const int lane = v & 1;
    const bool fwd_hc = lane == 0 && worker >= 28 && worker < 32;
    if (fwd_hc) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, LocalHcReady);
    } else if (v <= 40) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE2>();
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
    }

    if (v < 40) {
        const int col = v * 128;
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, -1, 128> source(active);
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, 16, 128, SLayout::NoneBox, 512,
             PadValue::Zero> padded;
        static_assert(16 * 128 * 2 <= 29696);
        TASSIGN(source, 0);
        TASSIGN(padded, 0);
        if (active > 0)
            load_rows<BF, 128, 5120>(source, data<BF>(args, col_field) + col, active);
        loaded();
        TFILLPAD<TFillPadMode::InPlace>(padded, source);
        quantize_norm<5120, 0>(args, col, X, SX);
    } else if (v == 40) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        hc_inv_rms_rows(data<float>(args, SQ), data<float>(args, INV_RMS), active);
    }
    mega_sync::aiv_signal<mega_sync::AIV_NORM_DONE>();
    const bool fwd_norm = lane == 0 && worker < 28;
    if (fwd_norm) {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, LocalNormReady);
        if constexpr (FlushNormWait) {
            if (v <= 40) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            }
        }
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE2>();
    }
}

#ifndef MEGA_PROLOG_ONLY
template <class QBPipeT, int LocalQaReady, int LocalKvReady, int LocalQbNormReady, int LocalRopeDone,
          bool ClampRow, bool FlushAfterRope>
__attribute__((always_inline)) __aicore__ inline void qkv_prolog_vector_tail(Args args, int worker, int lane, int active) {
    // Query ownership follows token rows. The other lane publishes KV.
    if (lane == 0 && worker < 8) {
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        query_norm_quant_row<LocalQaReady>(data<BF>(args, Q_NORM), data<BF>(args, Q_PROJ),
                                           data<int8_t>(args, QB_X), data<uint8_t>(args, QB_SX), worker, active);
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    } else {
        mega_sync::aiv_signal<ATTN_AIV_QBNORM_DONE>();
        if (lane == 1) {
            wait_intra_block(PIPE_MTE2, LocalKvReady);
            if (worker < active) {
                publish_window_row_gm(data<int64_t>(args, WINDOW_SLOTS), data<BF>(args, KV_PROJ),
                                      data<BF>(args, KV_NORM), data<float>(args, COSINE),
                                      data<float>(args, SINE), data<uint8_t>(args, WINDOW), worker, active);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            }
        }
        mega_sync::aiv_signal<ATTN_AIV_WINDOW_DONE>();
    }
    mega_sync::aiv_forward_to_aic<ATTN_AIV_QBNORM_DONE, LocalQbNormReady>(lane == 0);

    // Only the 8 RoPE tail clusters (worker % 4 == 3) pop QBPipe and signal their Cube.
    if (lane == 0 && (worker & 3) == 3) {
        query_rope_row<QBPipeT, ClampRow>(data<float>(args, COSINE), data<float>(args, SINE),
                                          data<BF>(args, QUERY), worker);
        set_intra_block(PIPE_MTE3, LocalRopeDone);
        if constexpr (FlushAfterRope) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        }
    }
}

template <uint16_t AivAttnDone, uint16_t AivPayDone, uint16_t AivOaDone,
          int LocalPayReady, int LocalOaReady, int LocalHcReady>
__attribute__((always_inline)) __aicore__ inline void remapped_oa_ob_vector(Args args, int worker, int lane, int active, __gm__ BF* attn_out) {
    const int v = worker * 2 + lane;
    if (worker >= active && v >= 60 && v < 64) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_intra_block(PIPE_MTE2, LocalHcReady);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        const auto saved = get_ctrl();
        set_ctrl(sbitset0(saved, 60));
        packed_sinkhorn<4>(args, (v - 60) * 4);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_ctrl(saved);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
    mega_sync::aiv_wait<AivAttnDone, PIPE_MTE2>();

    if (v % 8 == 7)
        quantize_attention_strip<true>(attn_out, data<float>(args, COSINE),
                                       data<float>(args, SINE), data<int8_t>(args, PAYLOAD),
                                       data<uint8_t>(args, SCALES), v, active);
    else
        quantize_attention_strip<false>(attn_out, data<float>(args, COSINE),
                                        data<float>(args, SINE), data<int8_t>(args, PAYLOAD),
                                        data<uint8_t>(args, SCALES), v, active);
    mega_sync::aiv_signal<AivPayDone>();
    mega_sync::aiv_forward_to_aic<AivPayDone, LocalPayReady>(lane == 0);

    OAPipe pipe(nullptr, 0, 0);
    wait_intra_block(PIPE_MTE3, 14);
    if (lane == 0) {
        if (worker >= 16) {
            Strip acc;
            TPOP<OAPipe, Strip, ONE>(pipe, acc);
            quantize_latent_row(acc, data<int8_t>(args, QUANT), data<uint8_t>(args, SCALES_B), worker - 16);
            TFREE<OAPipe, ONE>(pipe);
        }
        mega_sync::aiv_signal<AivOaDone>();
        mega_sync::aiv_forward_to_aic<AivOaDone, LocalOaReady>(true);
    } else {
        mega_sync::aiv_signal<AivOaDone>();
        mega_sync::aiv_wait<AivOaDone, PIPE_MTE3>();
    }
    if (v < 60)
        wait_intra_block(PIPE_MTE3, LocalHcReady);
}
#endif
} // namespace
#endif
#elif defined(__DAV_CUBE__) && defined(MEGA_HC_MESH_LOADED)
namespace {
template <int N>
__aicore__ inline void send_heads(int ub, int l0c) {
    using Live = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    Live src;
    Vec<float, 4, N> dst;
    TASSIGN(src, l0c);
    TASSIGN(dst, ub);
    TINSERT<decltype(dst), Live, AccToVecMode::DualModeSplitM>(dst, src, 0, 0);
}

template <class QBPipeT, int WqbBase, int SqbBase, int QbxBase>
__aicore__ inline void qkv_prolog_qb_tail(Args args, int worker, bool rope_tail) {
    Mat<1280, 128> wqb;
    ScaleB<1280, 128> sqb;
    TASSIGN(wqb, WqbBase);
    TASSIGN(sqb, SqbBase);
    Mat<16, 1280> qbx;
    ScaleA<1280> qbsx;
    load_qb_activation<QbxBase>(data<F8>(args, QB_X), data<E8>(args, QB_SX), worker, qbx, qbsx);
    Acc<128> qb_acc;
    project_resident<1280, 256, 128>(qbx, qbsx, wqb, sqb, qb_acc);
    using LiveAcc128 = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, 8, 128, SLayout::RowMajor, 1024>;
    LiveAcc128 live128;
    TASSIGN(live128, 0);
    if (rope_tail) {
        QBPipeT pipe(nullptr, 0, 0);
        TPUSH<QBPipeT, LiveAcc128, ONE>(pipe, live128);
    } else {
        ND<BF, 8, 128, 4096> out(data<BF>(args, QUERY) + worker * 128);
        TSTORE(out, live128);
    }
}

template <class QBPipeT, uint16_t KvDone, uint16_t QueryDone, int LocalQaReady, int LocalKvReady,
          int LocalNormReady, int LocalQbNormReady, int LocalResReady, int LocalHcReady,
          int LocalRopeDone, int LocalQbL1Free = -1>
__aicore__ inline void qkv_prolog_cube(Args args, int worker, int active, __gm__ float* hc_src) {
    constexpr int QKV_X_BASE = 337920;
    constexpr int QKV_SX_BASE = QKV_X_BASE + 16 * 5120;
    constexpr int QB_X_BASE = 172032;
    constexpr int SQB_HI_BASE = 513024;
    constexpr int WQB_HC_BASE = HC_WEIGHT_BASE + 4 * HC_WEIGHT_BYTES;
    constexpr int QB_X_HC_BASE = WQB_HC_BASE + 172032;
    static_assert(5120 * 64 + 160 * 64 == QKV_X_BASE && QKV_SX_BASE + 16 * 160 <= SQB_HI_BASE);
    static_assert(SQB_HI_BASE + 40 * 128 <= 512 * 1024);
    static_assert(1280 * 128 + 40 * 128 <= QB_X_BASE && QB_X_BASE + 16 * (1280 + 40) <= SQB_HI_BASE);
    static_assert(2 * HC_BANK_BYTES <= WQB_HC_BASE);
    static_assert(WQB_HC_BASE + (1280 + 40) * 128 <= QB_X_HC_BASE);
    static_assert(QB_X_HC_BASE + 16 * (1280 + 40) <= 512 * 1024);

    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    HcAcc acc(active);
    TASSIGN(acc, 0);
    const bool rope_tail = (worker & 3) == 3;
    if (worker < 28) {
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        {
            ScaleB<1280, 128> sqb;
            TASSIGN(sqb, SQB_HI_BASE);
            Scale<40, 128, Layout::MX_B_NN> gsqb(data<E8>(args, SQB) + worker * 40 * 128);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sqb, gsqb);
        }
        if (worker < 20) {
            mega_sync::aic_signal<KvDone>();
            preload<5120, 64, 1280>(args, WQA, SQA, worker);
        } else {
            preload<5120, 64, 512>(args, WKV, SKV, worker - 20);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        stage_rhs_nz<5120, 512, 64, 0, 5120 * 64>();
        mega_sync::aic_wait_aiv0<LocalNormReady, PIPE_MTE2>();
        Mat<5120, 64> w;
        ScaleB<5120, 64> sw;
        TASSIGN(w, 0);
        TASSIGN(sw, 5120 * 64);
        Mat<16, 5120> x;
        ScaleA<5120> sx;
        load_activation_split_5120<QKV_X_BASE, QKV_SX_BASE>(x, sx, data<F8>(args, X), data<E8>(args, SX),
                                                            (worker & 1) != 0);
        Acc<64> qkv_acc;
        project_wqa_split<QKV_SX_BASE>(x, w, sw, qkv_acc);
        using LiveAcc64 = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 1024>;
        LiveAcc64 live64;
        TASSIGN(live64, 0);
        if (worker < 20) {
            ND<BF, 8, 64, 1280> out(data<BF>(args, Q_PROJ) + worker * 64);
            TSTORE(out, live64);
            mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        } else {
            mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
            ND<BF, 8, 64, 512> out(data<BF>(args, KV_PROJ) + (worker - 20) * 64);
            TSTORE(out, live64);
            mega_sync::aic_signal<KvDone>();
        }
        if (worker < 8)
            mega_sync::aic_forward_to_aiv<ATTN_AIC_QB_DONE, LocalQaReady, true, false>();
        else
            mega_sync::aic_wait<ATTN_AIC_QB_DONE, PIPE_FIX>();
        mega_sync::aic_forward_to_aiv<KvDone, LocalKvReady, false, true>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        auto* wqb_panel = data<F8>(args, WQB) + worker * 1280 * 128;
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        raw_panel<81920>(wqb_panel, 0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        raw_panel<81920>(wqb_panel + 81920, 81920);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        stage_rhs_nz<1280, 256, 128, 0, SQB_HI_BASE>();
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        mega_sync::aic_wait_aiv0<LocalQbNormReady, PIPE_MTE2>();
        qkv_prolog_qb_tail<QBPipeT, 0, SQB_HI_BASE, QB_X_BASE>(args, worker, rope_tail);
    } else {
        mega_sync::aic_signal<KvDone>();
        mega_sync::aic_signal<ATTN_AIC_QB_DONE>();
        mega_sync::aic_wait<ATTN_AIC_QB_DONE, PIPE_FIX>();
        preload<1280, 128, 4096, WQB_HC_BASE>(args, WQB, SQB, worker);
        if (active > 0)
            preload_hc<0, 4>(args, worker - 28);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        mega_sync::aic_wait_aiv0<LocalResReady, PIPE_MTE2>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        if (active > 0) {
            hc_slice<HC_WEIGHT_BASE>(args, worker - 28, active, acc, 0, 4, false, hc_src);
            hc_slice(args, worker - 28, active, acc, 4, 10, true, hc_src);
        }
        mega_sync::aic_signal<ATTN_AIC_HC_DONE>();
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, LocalHcReady, true, true>();
        mega_sync::aic_forward_to_aiv<KvDone, LocalKvReady, false, true>();
        if (active > 0) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        }
        stage_rhs_nz<1280, 256, 128, WQB_HC_BASE, WQB_HC_BASE + 1280 * 128>();
        mega_sync::aic_wait_aiv0<LocalQbNormReady, PIPE_MTE2>();
        qkv_prolog_qb_tail<QBPipeT, WQB_HC_BASE, WQB_HC_BASE + 1280 * 128, QB_X_HC_BASE>(args, worker, rope_tail);
    }
    if constexpr (LocalQbL1Free >= 0) {
        if (worker < active)
            mega_sync::aic_signal_both<LocalQbL1Free, PIPE_MTE1>();
    }
    if (rope_tail)
        mega_sync::aic_wait_aiv0<LocalRopeDone, PIPE_FIX>();
    mega_sync::aic_signal<QueryDone, PIPE_FIX>();
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    set_ctrl(saved);
}

#ifndef MEGA_PROLOG_ONLY
template <int Panels, bool LoadFromGm, int KeyL1, int QueryL1, int ProbL1, int ScoreUb, int ValueUb,
          int L0Bank, int PvBase, int ScoreReady, int ProbReady, int ValueReady, int LocalKvReady = -1>
__attribute__((always_inline)) __aicore__ inline void window_attention_cube(__gm__ BF* kv_stage = nullptr) {
    gather::Mat<16, 512> padded;
    TASSIGN(padded, QueryL1);
    gather::KVTile kv[Panels];
    if constexpr (LoadFromGm) {
        for (int j = 0; j < Panels; ++j) {
            TASSIGN(kv[j], KeyL1 + j * 65536);
            ND<BF, 64, 512> panel(kv_stage + j * 64 * 512);
            TLOAD(kv[j], panel);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(j));
        }
    } else {
        (void)kv_stage;
        for (int j = 0; j < Panels; ++j)
            TASSIGN(kv[j], KeyL1 + j * 65536);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        mega_sync::aic_wait_both<LocalKvReady, PIPE_MTE1>();
    }

    gather::Left<16, 256> q[2];
    for (int b = 0; b < 2; ++b) {
        TASSIGN(q[b], b * 8192);
        TEXTRACT(q[b], padded, 0, b * 256);
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(b));
    }
    for (int j = 0; j < Panels; ++j) {
        if constexpr (LoadFromGm)
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(j));
        gather::KVTranspose key;
        gather::Acc<16, 64> score;
        TASSIGN(key, KeyL1 + j * 65536);
        TASSIGN(score, j * 4096);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const auto event = static_cast<event_t>(b);
            gather::Right<256, 64> k;
            TASSIGN(k, b * L0Bank);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(k, key, b * 256, 0);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            if (b == 0)
                TMATMUL(score, q[b], k);
            else
                TMATMUL_ACC(score, score, q[b], k);
            set_flag(PIPE_M, PIPE_MTE1, event);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    for (int j = 0; j < Panels; ++j)
        send_heads<64>(ScoreUb + j * 1024, j * 4096);
    gather::signal_both<PIPE_FIX>(ScoreReady);

    gather::wait_both<PIPE_MTE1>(ProbReady);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int j = 0; j < Panels; ++j) {
        gather::Mat<16, 64> prob;
        gather::Left<16, 64> p;
        TASSIGN(prob, ProbL1 + j * 2048);
        TASSIGN(p, j * 2048);
        TEXTRACT(p, prob, 0, 0);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const auto event = static_cast<event_t>(b);
            gather::Right<64, 256> value;
            gather::Acc<16, 256> pv;
            TASSIGN(value, b * L0Bank);
            TASSIGN(pv, PvBase + j * 32768 + b * 16384);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(value, kv[j], 0, b * 256);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            TMATMUL(pv, p, value);
            set_flag(PIPE_M, PIPE_MTE1, event);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    for (int j = 0; j < Panels; ++j)
        send_heads<512>(ValueUb + j * 8192, PvBase + j * 32768);
    gather::signal_both<PIPE_FIX>(ValueReady);
}

template <int Panels, bool LoadFromGm, int LiveRows, int KeyL1, int QueryL1, int ProbL1, int ScoreUb, int ValueUb,
          int L0Bank, int PvBase, int ScoreReady, int ProbReady, int ValueReady, uint16_t QueryDone,
          int LocalKvReady, int LocalPayReady, int LocalOaReady, int LocalHcReady,
          bool UseHcOutput = false, Field KvStage = QUERY>
__attribute__((always_inline)) __aicore__ inline void remapped_oa_ob_cube(Args args, int worker, int active) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    Mat<4096, 64> wa;
    ScaleB<4096, 64> sa;
    Mat<1024, 160> wb;
    ScaleB<1024, 160> sb;
    TASSIGN(wa, WOA_BASE);
    TASSIGN(sa, SWA_BASE);
    TASSIGN(wb, WOB_BASE_LO);
    TASSIGN(sb, SWB_BASE_LO);
    // Remap O-A from workers 0..15 to workers 16..31 so ALL 16 O-A Cubes preload both
    // WOA (264 KiB) and WOB (165 KiB) and pre-stage L0B banks completely overlapped with attention.
    if (worker < active) {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        mega_sync::aic_wait<QueryDone, PIPE_MTE2>();
        gather::QLoad<512> query(8);
        TASSIGN(query, QueryL1);
        load_rows<BF, 512, 512>(query, data<BF>(args, QUERY) + worker * 4096, 8);
        __gm__ BF* kv_stage = nullptr;
        if constexpr (LoadFromGm) {
            kv_stage = data<BF>(args, KvStage);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            mega_sync::aic_wait_aiv0<LocalKvReady, PIPE_MTE2>();
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }
        set_ctrl(sbitset0(get_ctrl(), 51));
        window_attention_cube<Panels, LoadFromGm, KeyL1, QueryL1, ProbL1, ScoreUb, ValueUb,
                              L0Bank, PvBase, ScoreReady, ProbReady, ValueReady, LocalKvReady>(kv_stage);
        set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
    } else if (worker >= 16) {
        load_panel<4096, 64, 1024>(wa, sa, data<F8>(args, WOA), data<E8>(args, SWA), worker - 16);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        stage_rhs_nz<4096, 512, 64, WOA_BASE, SWA_BASE>();
        mega_sync::aic_wait<QueryDone, PIPE_FIX>();
        if constexpr (LoadFromGm)
            mega_sync::aic_wait_aiv0<LocalKvReady, PIPE_FIX>();
    } else {
        load_panel<1024, 160, 5120>(wb, sb, data<F8>(args, WOB), data<E8>(args, SWB), worker);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        mega_sync::aic_wait<QueryDone, PIPE_FIX>();
        if constexpr (LoadFromGm)
            mega_sync::aic_wait_aiv0<LocalKvReady, PIPE_FIX>();
    }

    mega_sync::aic_wait_aiv0<LocalPayReady, PIPE_MTE2>();
    OAPipe pipe(nullptr, 0, 0);
    set_intra_block(PIPE_MTE1, 14);
    set_intra_block(PIPE_MTE1, 30);
    if (worker >= 16) {
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        load_activation<4096, ACT_BASE, SACT_BASE, LiveRows>(
            x, sx, data<F8>(args, PAYLOAD), data<E8>(args, SCALES), (worker & 1) != 0);
        Acc<64> acc;
        project_resident<4096, 512, 64>(x, sx, wa, sa, acc);
        TPUSH<OAPipe, Acc<64>, ONE>(pipe, acc);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        stage_rhs_nz<1024, 128, 160, WOB_BASE_LO, SWB_BASE_LO>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7);
    }

    mega_sync::aic_wait_aiv0<LocalOaReady, PIPE_MTE2>();
    Mat<16, 1024> x;
    ScaleA<1024> sx;
    load_activation<1024, ACT_BASE, SACT_BASE, LiveRows>(
        x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B), (worker & 1) != 0);
    Acc<160> acc;
    project_resident<1024, 128, 160>(x, sx, wb, sb, acc);
    __gm__ BF* out_ptr;
    if constexpr (UseHcOutput)
        out_ptr = hc_output(args);
    else
        out_ptr = data<BF>(args, OUT);
    ND<BF, 16, 160, 5120> out(out_ptr + worker * 160);
    TSTORE(out, acc);
    if (worker < 28)
        mega_sync::aic_forward_to_aiv<ATTN_AIC_HC_DONE, LocalHcReady, true, true>();
    set_ctrl(saved);
}
#endif
} // namespace
#endif
