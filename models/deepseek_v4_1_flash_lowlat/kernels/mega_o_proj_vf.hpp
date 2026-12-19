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
// Gather five statistics from the same head, then broadcast one weight per 64-column contribution.
template <bool Rope, class Stats, class Sink, class Values, class Trig, class Result>
__tf__ PTO_INTERNAL OP_NAME(TADD)
    OP_TYPE(element_wise) void mergeStripVF(typename Stats::TileDType __in__ maxima,
                                            typename Stats::TileDType __in__ sums,
                                            typename Sink::TileDType __in__ sinks,
                                            typename Values::TileDType __in__ numerators,
                                            typename Trig::TileDType __in__ cosine,
                                            typename Trig::TileDType __in__ sine,
                                            typename Result::TileDType __out__ result, uint16_t head, uint16_t rows) {
    auto m = (__ubuf__ float*)__cce_get_tile_ptr(maxima) + head;
    auto l = (__ubuf__ float*)__cce_get_tile_ptr(sums) + head;
    auto sk = (__ubuf__ float*)__cce_get_tile_ptr(sinks);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(numerators);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto y = (__ubuf__ float*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        uint32_t parts = 5;
        MaskReg all = pset_b32(PAT_ALL), active = CreatePredicate<float>(parts), even;
        vector_u32 lane, offsets, first, partner, pair;
        vector_f32 zero, sink;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshls(offsets, lane, 3, all, MODE_ZEROING);
        vbr(first, 0u);
        vbr(zero, 0.0f);
        vlds(sink, sk, head, BRC_B32);
        if constexpr (Rope) {
            vector_u32 one;
            vbr(one, 1u);
            vxor(partner, lane, one, all);
            vshrs(pair, lane, 1, all, MODE_ZEROING);
            vcmp_gt(even, partner, lane, all);
        }
        for (uint16_t t = 0; t < rows; ++t) {
            vector_f32 maximum, sum, peak, alpha, total, mass, weight, acc;
            MaskReg nonempty;
            vgather2(maximum, m + t * 40, offsets, active);
            vgather2(sum, l + t * 40, offsets, active);
            vcmps_gt(nonempty, sum, 0.0f, active);
            vsel(maximum, maximum, sink, nonempty);
            vcmax(peak, maximum, active, MODE_ZEROING);
            vselr((vector_u32&)peak, (vector_u32&)peak, first);
            vmax(peak, peak, sink, all, MODE_ZEROING);
            vsub(alpha, maximum, peak, active, MODE_ZEROING);
            vexp(alpha, alpha, active, MODE_ZEROING);
            vsel(alpha, alpha, zero, nonempty);
            vmul(sum, sum, alpha, active, MODE_ZEROING);
            vcadd(total, sum, active, MODE_ZEROING);
            vselr((vector_u32&)total, (vector_u32&)total, first);
            vsub(mass, sink, peak, all, MODE_ZEROING);
            vexp(mass, mass, all, MODE_ZEROING);
            vadd(total, total, mass, all, MODE_ZEROING);
            vdiv(weight, alpha, total, active, MODE_ZEROING);

            vbr(acc, 0.0f);
#pragma unroll
            for (uint16_t p = 0; p < 5; ++p) {
                vector_u32 index;
                vector_f32 factor, value;
                vbr(index, static_cast<uint32_t>(p));
                vselr((vector_u32&)factor, (vector_u32&)weight, index);
                vlds(value, x, (t * 5 + p) * 64, NORM);
                vmul(value, value, factor, all, MODE_ZEROING);
                vadd(acc, acc, value, all, MODE_ZEROING);
            }
            // The inverse rotation consumes the rounded merge. Both paths round before quantization.
            if constexpr (Rope) {
                vector_bf16 rounded;
                vector_f32 cosv, sinv, swapped, real, imag;
                vcvt(rounded, acc, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(acc, rounded, all, PART_EVEN);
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
        for (uint16_t t = rows; t < 16; ++t)
            vsts(zero, y, t * 64, NORM_B32, all);
    }
}

// A single pair of group-32 exponents per row is already in MX_A_ZZ order.
template <class I, class M, class Q, class E>
__tf__ PTO_INTERNAL OP_NAME(TCVT)
    OP_TYPE(element_wise) void quantizeStripVF(typename I::TileDType __in__ input,
                                               typename I::TileDType __out__ scratch,
                                               typename M::TileDType __out__ maximum,
                                               typename M::TileDType __out__ inverse,
                                               typename Q::TileDType __out__ packed,
                                               typename E::TileDType __out__ exponent) {
    constexpr uint16_t rows = I::Rows;
    static_assert((rows == 8 || rows == 16) && I::Cols == 64);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(input);
    auto y = (__ubuf__ float*)__cce_get_tile_ptr(scratch);
    auto m = (__ubuf__ float*)__cce_get_tile_ptr(maximum);
    auto r = (__ubuf__ float*)__cce_get_tile_ptr(inverse);
    auto q = (__ubuf__ uint8_t*)__cce_get_tile_ptr(packed);
    auto e = (__ubuf__ uint8_t*)__cce_get_tile_ptr(exponent);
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
        TQuant_MXFP8_F32_Quantize<QuantScaleAlg::OCP, rows, 64>(
            y, e, q, m, r, rows, 1, rows * 2, 64, rows * 64, low, high);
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
        vci((vector_s32&)group, 0, INC_ORDER);
        vshrs(group, group, 3, all, MODE_ZEROING);
        for (uint16_t block = 0; block < rows / 4; ++block) {
            vector_u32 index, mask, words;
            vadds(index, group, static_cast<uint32_t>(block * 8), all, MODE_ZEROING);
            vselr(mask, masks, index);
            vlds(words, (__ubuf__ uint32_t*)q, block * 64, NORM);
            vand(words, words, mask, all, MODE_ZEROING);
            vsts(words, (__ubuf__ uint32_t*)q, block * 64, NORM_B32, all);
        }
    }
}

template <class I, class M, class Q, class E>
static __aicore__ inline void quantizeStrip(I& x, I& y, M& m, M& r, Q& q, E& e) {
    const uint64_t saved = get_ctrl();
    set_ctrl(static_cast<uint64_t>(1) << 50);
    quantizeStripVF<I, M, Q, E>(x.data(), y.data(), m.data(), r.data(), q.data(), e.data());
    set_ctrl(saved);
}
} // namespace pto
#endif
