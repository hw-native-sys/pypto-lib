// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "mxfp8_projection_m16.hpp"

namespace dsv41 {
#ifdef __DAV_VEC__
template <typename T>
using Vec64 = Tile<TileType::Vec, T, M, KTile>;

using ScalePair = Tile<TileType::Vec, uint8_t, 1, M * Groups>;

__aicore__ inline void swiglu(RegTensor<float>& value, RegTensor<float> u, RegTensor<float> w, MaskReg full)
{
    RegTensor<float> denominator;
    vmins(value, value, 10.0f, full, MODE_ZEROING);
    vmins(u, u, 10.0f, full, MODE_ZEROING);
    vmaxs(u, u, -10.0f, full, MODE_ZEROING);
    vmuls(denominator, value, -1.0f, full, MODE_ZEROING);
    vexp(denominator, denominator, full, MODE_ZEROING);
    vadds(denominator, denominator, 1.0f, full, MODE_ZEROING);
    vdiv(value, value, denominator, full, MODE_ZEROING);
    vmul(value, value, u, full, MODE_ZEROING);
    vmul(value, value, w, full, MODE_ZEROING);
}

__aicore__ inline void encode_activation_group(
    RegTensor<float> value, __ubuf__ uint8_t* payload, __ubuf__ uint16_t* codes,
    int payload_offset, int code_offset, int columns, bool padded,
    MaskReg full, MaskReg lower, MaskReg upper, MaskReg one,
    RegTensor<int32_t> scale_one, RegTensor<int32_t> max_recip_exponent)
{
    if (columns < KTile) {
        RegTensor<float> clear;
        vdup(clear, 0.0f, full, MODE_ZEROING);
        if (columns <= 0) value = clear;
        else vsel(value, value, clear, lower);
    }
    RegTensor<float> magnitude, lo, hi, maximum, reciprocal;
    vabs(magnitude, value, full);
    vcmax(lo, magnitude, lower);
    vcmax(hi, magnitude, upper);
    vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
    vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
    vsel(maximum, lo, hi, lower);
    RegTensor<int32_t> exponent, reciprocal_code;
    // Match the checkpoint's upward E8M0 scaling.
    vmaxs(maximum, maximum, 1e-4f, full, MODE_ZEROING);
    vmuls(maximum, maximum, 1.0f / 448.0f, full, MODE_ZEROING);
    vadds(exponent, (RegTensor<int32_t>&)maximum, 8388607, full, MODE_ZEROING);
    vshrs(exponent, exponent, 23, full, MODE_ZEROING);
    if (padded || columns <= 0) exponent = scale_one;
    else if (columns < KTile) vsel(exponent, exponent, scale_one, lower);
    vsub(reciprocal_code, max_recip_exponent, exponent, full);
    vshls(reciprocal_code, reciprocal_code, 23, full);
    reciprocal = (RegTensor<float>&)reciprocal_code;
    // A zero code has no normal FP32 reciprocal.
    MaskReg positive;
    vcmps_gt(positive, exponent, 0, full);
    vmul(value, value, reciprocal, positive, MODE_ZEROING);
    vmaxs(value, value, -448.0f, full, MODE_ZEROING);
    vmins(value, value, 448.0f, full, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
    vsts((vector_u8&)fp8, payload, payload_offset, PK4_B32, full);
    RegTensor<uint32_t> first, second;
    vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
    vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
    vshls(second, second, 8u, full, MODE_ZEROING);
    vor(first, first, second, full);
    vsts((RegTensor<uint16_t>&)first, codes, code_offset, ONEPT_B16, one);
}

template <bool SwiGLU, bool LiveRowsOnly = false>
__tf__ __aicore__ inline void quantize_panel(
    typename Vec64<F>::TileDType __out__ output, typename ScalePair::TileDType __out__ scale,
    typename Vec64<bfloat16_t>::TileDType __in__ gate_arg, typename Vec64<bfloat16_t>::TileDType __in__ up_arg,
    typename Tile<TileType::Vec, float, 1, M>::TileDType __in__ weights_arg, uint16_t rows, uint16_t columns)
{
    auto* gate = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gate_arg);
    auto* up = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(up_arg);
    auto* weights = (__ubuf__ float*)__cce_get_tile_ptr(weights_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(output);
    auto* codes = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scale);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg lower = pset_b32(PAT_VL32), upper;
        pnot(upper, lower, full);
        MaskReg one = pset_b16(PAT_VL1);
        RegTensor<int32_t> scale_one, max_recip_exponent;
        vdup(scale_one, ScaleOne, full, MODE_ZEROING);
        vdup(max_recip_exponent, 254, full, MODE_ZEROING);
        for (uint16_t row = 0; row < (LiveRowsOnly ? rows : M); ++row) {
            RegTensor<float> value;
            vdup(value, 0.0f, full, MODE_ZEROING);
            if (row < rows) {
                RegTensor<bfloat16_t> input;
                vlds(input, gate, row * KTile, UNPK_B16);
                vcvt(value, input, full, PART_EVEN);
                if constexpr (SwiGLU) {
                    RegTensor<float> u, w;
                    vlds(input, up, row * KTile, UNPK_B16);
                    vcvt(u, input, full, PART_EVEN);
                    vlds(w, weights, row, BRC_B32);
                    swiglu(value, u, w, full);
                }
            }
            encode_activation_group(value, payload, codes, row * KTile, row,
                                    columns, row >= rows, full, lower, upper, one,
                                    scale_one, max_recip_exponent);
        }
    }
}
#endif

}  // namespace dsv41
