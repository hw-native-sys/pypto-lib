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
#include "attention_b/online.hpp"

template<class Result, class Trig>
__tf__ __aicore__ inline void invertRope(typename Result::TileDType __in__ result,
                                        typename Trig::TileDType __in__ cosine, typename Trig::TileDType __in__ sine) {
    auto c = (__ubuf__ float *)__cce_get_tile_ptr(cosine);
    auto s = (__ubuf__ float *)__cce_get_tile_ptr(sine);
    auto y = (__ubuf__ float *)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), even;
        vector_u32 lane, partner, pair, one;
        vci((vector_s32 &)lane, 0, INC_ORDER);
        vbr(one, 1u);
        vxor(partner, lane, one, all);
        vshrs(pair, lane, 1, all, MODE_ZEROING);
        vcmp_gt(even, partner, lane, all);
        vector_f32 last;
        mem_bar(VST_VLD);
        vlds(last, y, 448, NORM);
        {
            vector_bf16 rounded;
            vector_f32 cosv, sinv, swapped, real, imag;
            vcvt(rounded, last, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(last, rounded, all, PART_EVEN);
            vgather2(cosv, c, pair, all);
            vgather2(sinv, s, pair, all);
            vmuls(sinv, sinv, -1.0f, all, MODE_ZEROING);
            vselr((vector_u32 &)swapped, (vector_u32 &)last, partner);
            vmul(last, last, cosv, all, MODE_ZEROING);
            vmul(swapped, swapped, sinv, all, MODE_ZEROING);
            vsub(real, last, swapped, all, MODE_ZEROING);
            vadd(imag, swapped, last, all, MODE_ZEROING);
            vsel(last, real, imag, even);
        }
        vsts(last, y, 448, NORM_B32, all);
    }
}

// Q-B input and the O-A latent use the 1017 ceil(max/448) exponent.
// Merge uses the distinct OCP rule below. Keep both scales of a K64
// pair adjacent and all 16 rows of one pair before the next pair.
template <bool FromBf16, class I, class Q, class E>
__tf__ __aicore__ inline void encode1017(typename I::TileDType __in__ input, typename Q::TileDType __out__ out,
                                         typename E::TileDType __out__ codes) {
    auto payload = (__ubuf__ uint8_t *)__cce_get_tile_ptr(out);
    auto scale = (__ubuf__ uint16_t *)__cce_get_tile_ptr(codes);
    auto src = __cce_get_tile_ptr(input);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL), lower = pset_b32(PAT_VL32), upper;
        pnot(upper, lower, full);
        const auto one_code = pset_b16(PAT_VL1);
        RegTensor<int32_t> max_code;
        vbr(max_code, 254);
        static_assert(I::Cols == 128);
        constexpr uint16_t strips = FromBf16 ? 2 : 1;
        for (uint16_t i = 0; i < 8 * strips; ++i) {
            RegTensor<float> value;
            RegTensor<bfloat16_t> bf;
            if constexpr (FromBf16)
                vlds(bf, (__ubuf__ bfloat16_t *)src, i * 64, UNPK_B16);
            else {
                RegTensor<float> upper_sum;
                vlds(value, (__ubuf__ float *)src, i * 128, NORM);
                vlds(upper_sum, (__ubuf__ float *)src, i * 128 + 64, NORM);
                vadd(value, value, upper_sum, full, MODE_ZEROING);
                vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            }
            vcvt(value, bf, full, PART_EVEN);
            RegTensor<float> abs_value, lo, hi, max_value, scale_input;
            vabs(abs_value, value, full);
            vcmax(lo, abs_value, lower);
            vcmax(hi, abs_value, upper);
            vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
            vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
            vsel(max_value, lo, hi, lower);
            vmaxs(scale_input, max_value, 1.0e-4f, full, MODE_ZEROING);
            vmuls(scale_input, scale_input, 1.0f / 448.0f, full, MODE_ZEROING);
            RegTensor<int32_t> exponent, reciprocal;
            vadds(exponent, (RegTensor<int32_t> &)scale_input, 8388607, full, MODE_ZEROING);
            vshrs(exponent, exponent, 23, full, MODE_ZEROING);
            vsub(reciprocal, max_code, exponent, full);
            vshls(reciprocal, reciprocal, 23, full);
            MaskReg positive;
            vcmps_gt(positive, exponent, 0, full);
            vmul(value, value, (RegTensor<float> &)reciprocal, positive, MODE_ZEROING);
            vmaxs(value, value, -448.0f, full, MODE_ZEROING);
            vmins(value, value, 448.0f, full, MODE_ZEROING);
            vector_f8e4m3 fp8;
            vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8 &)fp8, payload, i * 64, PK4_B32, full);
            RegTensor<uint32_t> first, second;
            vdup(first, (RegTensor<uint32_t> &)exponent, full, POS_LOWEST, MODE_ZEROING);
            vdup(second, (RegTensor<uint32_t> &)exponent, full, POS_HIGHEST, MODE_ZEROING);
            vshls(second, second, 8u, full, MODE_ZEROING);
            vor(first, first, second, full);
            vsts((RegTensor<uint16_t> &)first, scale, (i % strips) * 16 + i / strips, ONEPT_B16, one_code);
        }
    }
}

// A single pair of group-32 exponents per row is already in MX_A_ZZ order.
template <class I, class M, class Q, class E>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise) void quantizeStripVF(typename I::TileDType __in__ input,
                                                                             typename I::TileDType __out__ scratch,
                                                                             typename M::TileDType __out__ maximum,
                                                                             typename M::TileDType __out__ inverse,
                                                                             typename Q::TileDType __out__ packed,
                                                                             typename E::TileDType __out__ exponent) {
    constexpr uint16_t rows = I::Rows;
    static_assert((rows == 8 || rows == 16) && I::Cols == 64);
    auto x = (__ubuf__ float *)__cce_get_tile_ptr(input);
    auto y = (__ubuf__ float *)__cce_get_tile_ptr(scratch);
    auto m = (__ubuf__ float *)__cce_get_tile_ptr(maximum);
    auto r = (__ubuf__ float *)__cce_get_tile_ptr(inverse);
    auto q = (__ubuf__ uint8_t *)__cce_get_tile_ptr(packed);
    auto e = (__ubuf__ uint8_t *)__cce_get_tile_ptr(exponent);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), low = pset_b32(PAT_VL32), high;
        pxor(high, all, low, all);
        for (uint16_t i = 0; i < rows; ++i) {
            vector_f32 value, magnitude, lo, hi;
            vector_bf16 rounded;
            vlds(value, x, i * 64, NORM);
            vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(value, rounded, all, PART_EVEN);
            vsts(value, y, i * 64, NORM_B32, all);
            vabs(magnitude, value, all);
            vcmax(lo, magnitude, low);
            vcmax(hi, magnitude, high);
            vsts(lo, m, 2 * i, ONEPT_B32, all);
            vsts(hi, m + 1, 2 * i, ONEPT_B32, all);
        }
        mem_bar(VST_VLD);
        TQuant_MXFP8_F32_Quantize<QuantScaleAlg::OCP, rows, 64>(y, e, q, m, r, rows, 1, rows * 2, 64, rows * 64, low,
                                                                high);
        mem_bar(VST_VLD);

        // Broadcast each exponent mask over eight words. Code zero keeps only the four sign bits.
        vector_u8 codes;
        vector_u32 scale, keep, sign, masks, group;
        MaskReg nonzero;
        vlds(codes, e, 0, UNPK4_B8);
        vcvt(scale, codes, all, PART_P0);
        vcmps_ne(nonzero, scale, 0u, low);
        vbr(keep, 0xffffffffu);
        vbr(sign, 0x80808080u);
        vsel(masks, keep, sign, nonzero);
        vci((vector_s32 &)group, 0, INC_ORDER);
        vshrs(group, group, 3, all, MODE_ZEROING);
        for (uint16_t block = 0; block < rows / 4; ++block) {
            vector_u32 index, mask, words;
            vadds(index, group, static_cast<uint32_t>(block * 8), all, MODE_ZEROING);
            vselr(mask, masks, index);
            vlds(words, (__ubuf__ uint32_t *)q, block * 64, NORM);
            vand(words, words, mask, all, MODE_ZEROING);
            vsts(words, (__ubuf__ uint32_t *)q, block * 64, NORM_B32, all);
        }
    }
}

template <class I, class M, class Q, class E>
static __aicore__ inline void quantizeStrip(I &x, I &y, M &m, M &r, Q &q, E &e) {
    const uint64_t saved = get_ctrl();
    set_ctrl(static_cast<uint64_t>(1) << 50);
    quantizeStripVF<I, M, Q, E>(x.data(), y.data(), m.data(), r.data(), q.data(), e.data());
    set_ctrl(saved);
}
} // namespace pto
#endif
