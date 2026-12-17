// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "core.hpp"
namespace fast {
#ifdef __DAV_VEC__
// Two group-32 scales per register. The checkpoint recipe first rounds
// max/448 as FP32, then takes the exact ceiling of its base-2 logarithm.
// Adding 2^23-1 leaves powers of two unchanged after the shift.
// For a BF16 magnitude x = 2^a * m rounded before this step, the
// normalized threshold 448 / 256 is exactly 1.75. A carry to the next
// exponent occurs iff the 23-bit mantissa exceeds 0x600000. The nearest
// BF16 neighbours on either side are much further than one float ulp.
// Only use on finite BF16-rounded inputs. Keep the original floor.
#define MX_ROUNDED_CODE(dst, peak, mask)                                                                     \
    vmaxs(peak, peak, 1.e-4f, mask, MODE_ZEROING);                                                           \
    vadds(dst, (vector_s32 &)peak, 0x1fffff - (8 << 23), mask, MODE_ZEROING);                                \
    vshrs(dst, dst, (uint16_t)23, mask, MODE_ZEROING);
#if defined(MX_UPWARD) && defined(MX_BF16_PEAK)
#define MX_CODE(dst, peak, mask) MX_ROUNDED_CODE(dst, peak, mask)
#elif defined(MX_UPWARD)
#define MX_CODE(dst, peak, mask)                                                                             \
    vmaxs(peak, peak, 1.e-4f, mask, MODE_ZEROING);                                                           \
    vmuls(peak, peak, 1.f / 448.f, mask, MODE_ZEROING);                                                      \
    vadds(dst, (vector_s32 &)peak, 8388607, mask, MODE_ZEROING);                                             \
    vshrs(dst, dst, (uint16_t)23, mask, MODE_ZEROING);
#else
#define MX_CODE(dst, peak, mask)                                                                             \
    vshrs(dst, (vector_s32 &)peak, (uint16_t)23, mask, MODE_ZEROING);                                        \
    vmaxs(dst, dst, 8, mask, MODE_ZEROING);                                                                  \
    vadds(dst, dst, -8, mask, MODE_ZEROING);
#endif
#define QUANT_TWO_GROUPS(source, data_out, scale_out, index) QUANT_AND_MAP(source, data_out, index, index)
// The HC path places the two maxima in elements zero and one.
// Use one exponent calculation and repeat bytes 0,4,2,3 of the result.
// Bytes two and three are zero because the first code fits in one byte.
#define QUANT_AND_MAP(source, data_out, index, scale_slot)                                                   \
    QUANT_GROUPS(source, data_out, index, scale_slot, false)
#define QUANT_GROUPS(source, data_out, index, scale_slot, paired)                                            \
    {                                                                                                        \
        const auto p = pset_b32(PAT_ALL);                                                                    \
        auto left = pset_b32(PAT_VL32);                                                                      \
        MaskReg select_row;                                                                                  \
        MaskReg right;                                                                                       \
        pnot(right, left, p);                                                                                \
        vector_f32 magnitude, ml, mr, v;                                                                     \
        vector_s32 e0, e1, elo, ehi, e, inv, bias, packed;                                                   \
        vector_f8e4m3 q;                                                                                     \
        vabs(magnitude, source, p, MODE_ZEROING);                                                            \
        vcmax(ml, magnitude, left, MODE_ZEROING);                                                            \
        vcmax(mr, magnitude, right, MODE_ZEROING);                                                           \
        if constexpr (paired) {                                                                              \
            vector_f32 peaks, unused;                                                                        \
            vector_s32 codes;                                                                                \
            vector_u32 which, bytesel;                                                                       \
            vintlv(peaks, unused, ml, mr);                                                                   \
            MX_CODE(codes, peaks, p)                                                                         \
            vci((vector_s32 &)which, 0, INC_ORDER);                                                          \
            vshrs(which, which, (uint16_t)5, p, MODE_ZEROING);                                               \
            vselr((vector_u32 &)e, (vector_u32 &)codes, which);                                              \
            vbr(bytesel, 0x03020400u);                                                                       \
            vselr((vector_u8 &)packed, (vector_u8 &)codes, (vector_u8 &)bytesel);                            \
        } else {                                                                                             \
            MX_CODE(e0, ml, p)                                                                               \
            MX_CODE(e1, mr, p)                                                                               \
            vdup(elo, e0, p, POS_LOWEST, MODE_ZEROING);                                                      \
            vdup(ehi, e1, p, POS_LOWEST, MODE_ZEROING);                                                      \
            vsel(e, elo, ehi, left);                                                                         \
        }                                                                                                    \
        vbr(bias, 254);                                                                                      \
        vsub(inv, bias, e, p, MODE_ZEROING);                                                                 \
        vshls(inv, inv, (uint16_t)23, p, MODE_ZEROING);                                                      \
        vmul(v, source, (vector_f32 &)inv, p, MODE_ZEROING);                                                 \
        vmins(v, v, 448.f, p, MODE_ZEROING);                                                                 \
        vmaxs(v, v, -448.f, p, MODE_ZEROING);                                                                \
        vcvt(q, v, p, ROUND_R, RS_ENABLE, PART_P0);                                                          \
        vsts((vector_u8 &)q, (data_out), 64 * (index), PK4_B32, p);                                          \
        if constexpr (!paired) {                                                                             \
            vshls(e1, e1, (uint16_t)8, p, MODE_ZEROING);                                                     \
            vor(packed, e0, e1, p, MODE_ZEROING);                                                            \
            vdup(packed, packed, p, POS_LOWEST, MODE_ZEROING);                                               \
        }                                                                                                    \
        vcmps_eq(select_row, row_ids, (int32_t)(scale_slot), p);                                             \
        vsel(packed_rows, packed, packed_rows, select_row);                                                  \
    }
#endif
} // namespace fast
