// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include <dsv41_k7/mla_local_contract.hpp>

#if defined(__DAV_VEC__)
namespace pto {
// KV normalization retains the original K64 order. Only Q uses the tree below.
template <int Width>
__simd_callee__ inline void normInverse(vector_f32 &inverse, __ubuf__ bfloat16_t *input, MaskReg all) {
    vector_f32 sums, one;
    vbr(sums, 0.0f);
    vbr(one, 1.0f);
#pragma unroll(4)
    for (uint16_t k = 0; k < Width; k += 64) {
        vector_bf16 bf;
        vector_f32 x, sq;
        vlds(bf, input, k, UNPK_B16);
        vcvt(x, bf, all, PART_EVEN);
        vmul(sq, x, x, all, MODE_ZEROING);
        vadd(sums, sums, sq, all, MODE_ZEROING);
    }
    vcadd(sums, sums, all, MODE_ZEROING);
    vmuls(sums, sums, 1.f / Width, all, MODE_ZEROING);
    vadds(sums, sums, 1.e-20f, all, MODE_ZEROING);
    vsqrt(sums, sums, all, MODE_ZEROING);
    vdiv(inverse, one, sums, all, MODE_ZEROING);
    vdup(inverse, inverse, all, POS_LOWEST, MODE_ZEROING);
}

// Four stripes of five K64 squares. The only horizontal reduction is
// after the two pairwise adds and the root. Keep the inverse in a VF register.
__simd_callee__ inline void queryInverse(vector_f32 &inverse, __ubuf__ bfloat16_t *input, MaskReg all) {
    vector_f32 sums[4], one;
#pragma unroll
    for (uint16_t j = 0; j < 4; ++j) vbr(sums[j], 0.f);
    for (uint16_t k = 0; k < 1280; k += 256) {
#pragma unroll
        for (uint16_t j = 0; j < 4; ++j) {
            vector_bf16 bf;
            vector_f32 x;
            vlds(bf, input + k, j * 64, UNPK_B16);
            vcvt(x, bf, all, PART_EVEN);
            vmul(x, x, x, all, MODE_ZEROING);
            vadd(sums[j], sums[j], x, all, MODE_ZEROING);
        }
    }
    vadd(sums[0], sums[0], sums[1], all, MODE_ZEROING);
    vadd(sums[2], sums[2], sums[3], all, MODE_ZEROING);
    vadd(sums[0], sums[0], sums[2], all, MODE_ZEROING);
    vcadd(sums[0], sums[0], all, MODE_ZEROING);
    vmuls(sums[0], sums[0], 1.f/1280, all, MODE_ZEROING);
    vadds(sums[0], sums[0], 1.e-20f, all, MODE_ZEROING);
    vsqrt(sums[0], sums[0], all, MODE_ZEROING);
    vbr(one, 1.f);
    vdiv(inverse, one, sums[0], all, MODE_ZEROING);
    vdup(inverse, inverse, all, POS_LOWEST, MODE_ZEROING);
}

template <class Strip, class Projection, class Gamma>
__tf__ PTO_INTERNAL OP_NAME(TCVT)
    OP_TYPE(element_wise) void queryNormVF(typename Strip::TileDType __out__ normalized,
                                           typename Projection::TileDType __in__ projection,
                                           typename Gamma::TileDType __in__ gamma, uint16_t col) {
    auto src = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(projection);
    auto dst = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(normalized);
    auto gain = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(gamma);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t row = 0; row < 8; ++row) {
            vector_f32 rms;
            queryInverse(rms, src + row * 1280, all);
#pragma unroll
            for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(Strip::Cols / 64); ++chunk) {
                vector_bf16 x, g, rounded;
                vector_f32 value, weight;
                // Two consecutive [8,128] slabs feed full contiguous MX records.
                uint32_t off = (chunk / 2) * 1024 + row * 128 + (chunk % 2) * 64;
                vlds(x, src + row * 1280 + col, chunk * 64, UNPK_B16);
                vlds(g, gain, chunk * 64, UNPK_B16);
                vcvt(value, x, all, PART_EVEN);
                vcvt(weight, g, all, PART_EVEN);
                vmul(value, value, rms, all, MODE_ZEROING);
                vmul(value, value, weight, all, MODE_ZEROING);
                vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, dst, off, PK_B32, all);
            }
        }
    }
}

// The C310 VF pass retains one serial 20-trip loop for partial unroll
// pragmas. Name the four independent pairs so all maxima can be issued
// before the code conversion chain consumes the first of them.
__simd_callee__ inline void queryPairMax(vector_f32 &value, vector_f32 &mx, __ubuf__ bfloat16_t *src,
                                         __ubuf__ bfloat16_t *gain, vector_f32 inverse, uint16_t i,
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

__simd_callee__ inline void queryPairPack(__ubuf__ uint8_t *dst, __ubuf__ uint16_t *scale,
                                          vector_f32 value, vector_f32 mx, vector_s32 bias,
                                          uint16_t i, MaskReg all, MaskReg one) {
    vmaxs(mx, mx, 1.0e-4f, all, MODE_ZEROING);
    vmuls(mx, mx, 1.0f / 448.0f, all, MODE_ZEROING);
    vector_s32 exponent, reciprocal;
    vadds(exponent, (vector_s32&)mx, 8388607, all, MODE_ZEROING);
    vshrs(exponent, exponent, 23, all, MODE_ZEROING);
    vsub(reciprocal, bias, exponent, all);
    vshls(reciprocal, reciprocal, 23, all);
    MaskReg positive;
    vcmps_gt(positive, exponent, 0, all);
    vmul(value, value, (vector_f32&)reciprocal, positive, MODE_ZEROING);
    vmaxs(value, value, -448.0f, all, MODE_ZEROING);
    vmins(value, value, 448.0f, all, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, value, all, ROUND_R, RS_ENABLE, PART_P0);
    vsts((vector_u8&)fp8, dst, i * 64, PK4_B32, all);
    vector_u32 first, second;
    vdup(first, (vector_u32&)exponent, all, POS_LOWEST, MODE_ZEROING);
    vdup(second, (vector_u32&)exponent, all, POS_HIGHEST, MODE_ZEROING);
    vshls(second, second, 8u, all, MODE_ZEROING);
    vor(first, first, second, all);
    vsts((RegTensor<uint16_t>&)first, scale, i, ONEPT_B16, one);
}

// One vector owns an entire row through the four FP32 reduction
// stripes, BF16 round and 20 exponent pairs. There is no cross-worker
// inverse buffer and the normalized BF16 never leaves registers.
template <class Input, class Payload, class Codes>
__tf__ __aicore__ inline void queryRow(typename Input::TileDType __in__ projection,
                                      typename Input::TileDType __in__ gamma,
                                      typename Payload::TileDType __out__ payload,
                                      typename Codes::TileDType __out__ codes) {
    auto *src = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(projection);
    auto *gain = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(gamma);
    auto *dst = (__ubuf__ uint8_t *)__cce_get_tile_ptr(payload);
    auto *scale = (__ubuf__ uint16_t *)__cce_get_tile_ptr(codes);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        const auto low = pset_b32(PAT_VL32);
        const auto one = pset_b16(PAT_VL1);
        MaskReg high;
        pnot(high, low, all);
        vector_f32 inverse;
        queryInverse(inverse, src, all);
        vector_s32 bias;
        vbr(bias, 254);
        for (uint16_t i = 0; i < 20; i += 4) {
            vector_f32 x0, x1, x2, x3, m0, m1, m2, m3;
            queryPairMax(x0, m0, src, gain, inverse, i + 0, all, low, high);
            queryPairMax(x1, m1, src, gain, inverse, i + 1, all, low, high);
            queryPairMax(x2, m2, src, gain, inverse, i + 2, all, low, high);
            queryPairMax(x3, m3, src, gain, inverse, i + 3, all, low, high);
            queryPairPack(dst, scale, x0, m0, bias, i + 0, all, one);
            queryPairPack(dst, scale, x1, m1, bias, i + 1, all, one);
            queryPairPack(dst, scale, x2, m2, bias, i + 2, all, one);
            queryPairPack(dst, scale, x3, m3, bias, i + 3, all, one);
        }
    }
}

__simd_callee__ inline void rotateTail(vector_f32 &x0, vector_f32 &x1, vector_f32 c, vector_f32 s, MaskReg mask) {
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
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise) void queryRopeVF(typename Tail::TileDType __out__ rotated,
                                                                         typename Projection::TileDType __in__ raw,
                                                                         typename Trig::TileDType __in__ cosine,
                                                                         typename Trig::TileDType __in__ sine) {
    auto q = (__ubuf__ float *)__cce_get_tile_ptr(raw);
    auto dst = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(rotated);
    auto cos = (__ubuf__ float *)__cce_get_tile_ptr(cosine);
    auto sin = (__ubuf__ float *)__cce_get_tile_ptr(sine);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t pair = 0; pair < Projection::Rows / 2; ++pair) {
            vector_f32 c, s, x0, x1;
            vector_bf16 b0, b1;
            vlds(c, cos, pair * 64, NORM);
            vlds(s, sin, pair * 64, NORM);
            // The first 64 columns pass through. Round the rotary
            // columns to BF16 before rotation as in the original C2V.
            vlds(x0, q, pair * 256, NORM);
            vlds(x1, q, pair * 256 + 128, NORM);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b0, dst, pair * 256, PK_B32, all);
            vsts(b1, dst, pair * 256 + 128, PK_B32, all);
            vlds(x0, q, pair * 256 + 64, NORM);
            vlds(x1, q, pair * 256 + 192, NORM);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(x0, b0, all, PART_EVEN);
            vcvt(x1, b1, all, PART_EVEN);
            rotateTail(x0, x1, c, s, all);
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(b0, dst, pair * 256 + 64, PK_B32, all);
            vsts(b1, dst, pair * 256 + 192, PK_B32, all);
        }
    }
}

__simd_callee__ inline void windowEncode(__ubuf__ uint8_t *dst, uint16_t segment, vector_f32 x, MaskReg all,
                                         MaskReg low, MaskReg high, vector_u32 first) {
    vector_f32 magnitude, lo, hi, scale;
    vabs(magnitude, x, all);
    vcmax(lo, magnitude, low, MODE_ZEROING);
    vcmax(hi, magnitude, high, MODE_ZEROING);
    vselr((vector_u32 &)lo, (vector_u32 &)lo, first);
    vselr((vector_u32 &)hi, (vector_u32 &)hi, first);
    vsel(scale, lo, hi, low);
    vmaxs(scale, scale, 1.e-4f, all, MODE_ZEROING);
    vmuls(scale, scale, 1.0f / 448, all, MODE_ZEROING);
    vector_u32 bits;
    vadds(bits, (vector_u32 &)scale, 0x7fffffu, all, MODE_ZEROING);
    vshrs(bits, bits, 23, all, MODE_ZEROING);
    vshls(bits, bits, 23, all, MODE_ZEROING);
    vdiv(x, x, (vector_f32 &)bits, all, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, x, all, ROUND_R, RS_DISABLE, PART_P0);
    vsts((vector_u8 &)fp8, dst, segment * 64, PK4_B32, all);

    // The payload is followed by eight pairs of BF16 scale codes.
    vector_u32 last, upper, codes;
    vbr(last, 63u);
    vselr(upper, bits, last);
    vshrs(codes, bits, 16, all, MODE_ZEROING);
    vor(codes, codes, upper, all, MODE_ZEROING);
    vsts(codes, (__ubuf__ uint32_t *)(dst + 512), segment, ONEPT_B32, all);
}

template <class Cache, class Projection, class Gamma, class Trig>
__tf__ PTO_INTERNAL OP_NAME(TCVT)
    OP_TYPE(element_wise) void windowVF(typename Cache::TileDType __out__ packed,
                                        typename Projection::TileDType __in__ projection,
                                        typename Gamma::TileDType __in__ gamma, typename Trig::TileDType __in__ cosine,
                                        typename Trig::TileDType __in__ sine, uint16_t rows) {
    auto src = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(projection);
    auto gain = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(gamma);
    auto cos = (__ubuf__ float *)__cce_get_tile_ptr(cosine);
    auto sin = (__ubuf__ float *)__cce_get_tile_ptr(sine);
    auto dst = (__ubuf__ uint8_t *)__cce_get_tile_ptr(packed);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), low = pset_b32(PAT_VL32), high;
        pxor(high, all, low, all);
        vector_u32 first;
        vbr(first, 0u);
        for (uint16_t row = 0; row < rows; ++row) {
            vector_f32 inverse;
            normInverse<512>(inverse, src + row * 512, all);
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
