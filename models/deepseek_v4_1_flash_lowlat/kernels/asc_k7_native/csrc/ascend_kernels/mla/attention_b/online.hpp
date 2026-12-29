// Copyright (c) PyPTO Contributors.
#pragma once

// Included in namespace pto. A single joint exponent frame keeps the
// canonical split order even for outputs close to a BF16 midpoint.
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

template <class Factors, class Values, class Result>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise) void jointNumerator(
    typename Factors::TileDType __in__ factors, typename Values::TileDType __in__ numerators,
    typename Result::TileDType __out__ result) {
    auto f = (__ubuf__ float *)__cce_get_tile_ptr(factors);
    auto x = (__ubuf__ float *)__cce_get_tile_ptr(numerators);
    auto y = (__ubuf__ float *)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        vector_f32 acc[8], reciprocal;
        mem_bar(VST_VLD);
        vlds(reciprocal, f, 64, NORM);
#pragma unroll
        for (uint16_t t = 0; t < 8; ++t) vbr(acc[t], 0.f);
        constexpr uint16_t parts = Values::Rows;
        for (uint16_t p = 0; p < parts; ++p) {
            vector_f32 factor;
            vlds(factor, f, p, BRC_B32);
#pragma unroll
            for (uint16_t t = 0; t < 8; ++t) {
                vector_f32 value;
                vlds(value, x, p * 512 + t * 64, NORM);
                vmul(value, value, factor, all, MODE_ZEROING);
                vadd(acc[t], acc[t], value, all, MODE_ZEROING);
            }
        }
#pragma unroll
        for (uint16_t t = 0; t < 8; ++t) {
            vmul(acc[t], acc[t], reciprocal, all, MODE_ZEROING);
            vsts(acc[t], y, t * 64, NORM_B32, all);
        }
    }
}
