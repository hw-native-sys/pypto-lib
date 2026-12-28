// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Joint sink-inclusive exponent frame for the five non-overlapping PV results.
template <class Stats, class Sink, class Factors>
__tf__ __aicore__ inline void jointFactors(typename Stats::TileDType __in__ stats,
                                          typename Sink::TileDType __in__ sinks,
                                          typename Factors::TileDType __out__ factors, uint16_t head) {
    auto m = (__ubuf__ float *)__cce_get_tile_ptr(stats) + head;
    auto l = m + 8;
    auto sk = (__ubuf__ float *)__cce_get_tile_ptr(sinks);
    auto f = (__ubuf__ float *)__cce_get_tile_ptr(factors);
    __VEC_SCOPE__ {
        uint32_t parts = Stats::Rows;
        MaskReg all = pset_b32(PAT_ALL), active = CreatePredicate<float>(parts), nonempty;
        vector_u32 lane, offsets, first;
        vector_f32 zero, sink, maximum, sum, peak, alpha, total;
        vci((vector_s32 &)lane, 0, INC_ORDER);
        vshls(offsets, lane, 4, all, MODE_ZEROING);
        vbr(first, 0u);
        vbr(zero, 0.0f);
        vlds(sink, sk, head, BRC_B32);
        vgather2(maximum, m, offsets, active);
        vgather2(sum, l, offsets, active);
        vcmps_gt(nonempty, sum, 0.0f, active);
        vsel(maximum, maximum, sink, nonempty);
        vcmax(peak, maximum, active, MODE_ZEROING);
        vselr((vector_u32 &)peak, (vector_u32 &)peak, first);
        vmax(peak, peak, sink, all, MODE_ZEROING);
        vsub(alpha, maximum, peak, active, MODE_ZEROING);
        vexp(alpha, alpha, active, MODE_ZEROING);
        vsel(alpha, alpha, zero, nonempty);
        vmul(sum, sum, alpha, active, MODE_ZEROING);
        vcadd(total, sum, active, MODE_ZEROING);
        vselr((vector_u32 &)total, (vector_u32 &)total, first);
        vsts(alpha, f, 0, NORM_B32, all);
        vector_f32 mass, weight;
        vsub(mass, sink, peak, all, MODE_ZEROING);
        vexp(mass, mass, all, MODE_ZEROING);
        vadd(total, total, mass, all, MODE_ZEROING);
        vbr(weight, 1.0f);
        vdiv(weight, weight, total, all, MODE_ZEROING);
        vsts(weight, f, 64, NORM_B32, all);
    }
}

// Round each final K64 before OCP exponent extraction. A zero exponent
// stores signed zeros, as in the sign-only mask of the generic encoder.
__simd_callee__ inline void store_head_pair(vector_f32 x, __ubuf__ uint8_t *payload,
                                            __ubuf__ uint16_t *codes, uint16_t pair, MaskReg all,
                                            MaskReg low, MaskReg high, MaskReg one) {
    vector_bf16 bf;
    vector_f32 mag, lo, hi;
    vcvt(bf, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
    vcvt(x, bf, all, PART_EVEN);
    vabs(mag, x, all);
    vcmax(lo, mag, low, MODE_ZEROING);
    vcmax(hi, mag, high, MODE_ZEROING);
    vdup(lo, lo, all, POS_LOWEST, MODE_ZEROING);
    vdup(hi, hi, all, POS_LOWEST, MODE_ZEROING);
    vsel(mag, lo, hi, low);
    vector_s32 e, inv, bias, z;
    vshrs(e, (vector_s32 &)mag, 23, all, MODE_ZEROING);
    vadds(e, e, -8, all, MODE_ZEROING);
    vbr(z, 0);
    vmax(e, e, z, all, MODE_ZEROING);
    vbr(bias, 254);
    vsub(inv, bias, e, all);
    vshls(inv, inv, 23, all);
    MaskReg live;
    vcmps_gt(live, e, 0, all);
    vsel(inv, inv, z, live);
    vmul(x, x, (vector_f32 &)inv, all, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, x, all, ROUND_R, RS_ENABLE, PART_P0);
    vsts((vector_u8 &)fp8, payload, pair * 64, PK4_B32, all);
    vector_u32 lower, upper;
    vdup(lower, (vector_u32 &)e, all, POS_LOWEST, MODE_ZEROING);
    vdup(upper, (vector_u32 &)e, all, POS_HIGHEST, MODE_ZEROING);
    vshls(upper, upper, 8u, all);
    vor(lower, lower, upper, all);
    vsts((vector_u16 &)lower, codes, pair, ONEPT_B16, one);
}

// JointStats supplies the five rescalings and the sink-inclusive reciprocal. Once
// AllParts has released PV, keep eight parallel columns live through encoding.
// No 512-element materialization between the sum and the BF16 boundary.
template<class Factors, class Values, class Trig, class Payload, class Codes>
__tf__ __aicore__ inline void reduce_head(typename Factors::TileDType __in__ factors,
                                         typename Values::TileDType __in__ numerators,
                                         typename Trig::TileDType __in__ cosine,
                                         typename Trig::TileDType __in__ sine,
                                         typename Payload::TileDType __out__ payload,
                                         typename Codes::TileDType __out__ codes) {
    auto *f = (__ubuf__ float *)__cce_get_tile_ptr(factors);
    auto *x = (__ubuf__ float *)__cce_get_tile_ptr(numerators);
    auto *c = (__ubuf__ float *)__cce_get_tile_ptr(cosine);
    auto *s = (__ubuf__ float *)__cce_get_tile_ptr(sine);
    auto *dst = (__ubuf__ uint8_t *)__cce_get_tile_ptr(payload);
    auto *exp = (__ubuf__ uint16_t *)__cce_get_tile_ptr(codes);
    static_assert(Values::Rows == 5 && Values::Cols == 512);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto low = pset_b32(PAT_VL32);
        auto one_code = pset_b16(PAT_VL1);
        MaskReg high;
        pnot(high, low, all);
        vector_f32 acc[8], inverse;
        mem_bar(VST_VLD);
        vlds(inverse, f, 64, NORM);
#pragma unroll
        for (uint16_t t = 0; t < 8; ++t) vbr(acc[t], 0.f);
        for (uint16_t p = 0; p < Values::Rows; ++p) {
            vector_f32 scale;
            vlds(scale, f, p, BRC_B32);
#pragma unroll
            for (uint16_t t = 0; t < 8; ++t) {
                vector_f32 value;
                vlds(value, x, p * 512 + t * 64, NORM);
                vmul(value, value, scale, all, MODE_ZEROING);
                vadd(acc[t], acc[t], value, all, MODE_ZEROING);
            }
        }
        // The rotary tail is rounded both before rotation and at the
        // common output conversion. The other seven strips round once.
        vector_u32 lane, partner, pair, one;
        MaskReg even;
        vci((vector_s32 &)lane, 0, INC_ORDER);
        vbr(one, 1u);
        vxor(partner, lane, one, all);
        vshrs(pair, lane, 1, all, MODE_ZEROING);
        vcmp_gt(even, partner, lane, all);
        vector_f32 last, cosv, sinv, swapped, real, imag;
        vector_bf16 rounded;
        vmul(last, acc[7], inverse, all, MODE_ZEROING);
        vcvt(rounded, last, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(last, rounded, all, PART_EVEN);
        vgather2(cosv, c, pair, all);
        vgather2(sinv, s, pair, all);
        vmuls(sinv, sinv, -1.f, all, MODE_ZEROING);
        vselr((vector_u32 &)swapped, (vector_u32 &)last, partner);
        vmul(last, last, cosv, all, MODE_ZEROING);
        vmul(swapped, swapped, sinv, all, MODE_ZEROING);
        vsub(real, last, swapped, all, MODE_ZEROING);
        vadd(imag, swapped, last, all, MODE_ZEROING);
        vsel(last, real, imag, even);
        store_head_pair(last, dst, exp, 7, all, low, high, one_code);
#pragma unroll
        for (uint16_t t = 0; t < 7; ++t) {
            vmul(acc[t], acc[t], inverse, all, MODE_ZEROING);
            store_head_pair(acc[t], dst, exp, t, all, low, high, one_code);
        }
    }
}
