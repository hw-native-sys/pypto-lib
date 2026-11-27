// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr uint16_t Width = 1280;
constexpr int Panels = Width / KTile;
using BfRow = Tile<TileType::Vec, bfloat16_t, 1, Width>;
using PayloadRow = Tile<TileType::Vec, F, 1, Width>;
using CodeRows = Tile<TileType::Vec, uint8_t, Panels, 32>;

__tf__ __aicore__ void normalize_query(
    BfRow::TileDType __in__ gain_arg, BfRow::TileDType __in__ input_arg,
    BfRow::TileDType __out__ normalized_arg, PayloadRow::TileDType __out__ payload_arg,
    CodeRows::TileDType __out__ scale_arg, bool active, float eps)
{
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gain_arg);
    auto* input = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input_arg);
    auto* normalized = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* scale = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scale_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg lower = pset_b32(PAT_VL32), upper;
        pnot(upper, lower, full);
        const MaskReg one_code = pset_b16(PAT_VL1);
        RegTensor<float> sums, inverse;
        RegTensor<int32_t> zero, max_code;
        vbr(zero, 0);
        vbr(max_code, 254);
        vbr(sums, 0.0f);
        #pragma unroll(4)
        for (uint16_t col = 0; col < Width; col += KTile) {
            RegTensor<float> value, squared;
            RegTensor<bfloat16_t> bf;
            vlds(bf, input, col, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vmul(squared, value, value, full, MODE_ZEROING);
            vadd(sums, sums, squared, full, MODE_ZEROING);
        }
        vcadd(sums, sums, full, MODE_ZEROING);
        vmuls(sums, sums, 1.0f / Width, full, MODE_ZEROING);
        vadds(sums, sums, eps, full, MODE_ZEROING);
        vsqrt(sums, sums, full, MODE_ZEROING);
        RegTensor<float> one;
        vbr(one, 1.0f);
        vdiv(inverse, one, sums, full, MODE_ZEROING);
        vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
        for (uint16_t col = 0; col < Width; col += KTile) {
            RegTensor<float> value, weight;
            RegTensor<bfloat16_t> bf;
            vlds(bf, input, col, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vlds(bf, gain, col, UNPK_B16);
            vcvt(weight, bf, full, PART_EVEN);
            vmul(value, value, inverse, full, MODE_ZEROING);
            vmul(value, value, weight, full, MODE_ZEROING);
            vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, normalized, col, PK_B32, full);
            RegTensor<int32_t> exponent;
            vbr(exponent, ScaleOne);
            if (active) {
                vcvt(value, bf, full, PART_EVEN);
                RegTensor<float> abs_value, lo, hi, max_value;
                vabs(abs_value, value, full);
                vcmax(lo, abs_value, lower);
                vcmax(hi, abs_value, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(max_value, lo, hi, lower);
                vshrs(exponent, (RegTensor<int32_t>&)max_value, 23, full, MODE_ZEROING);
                vadds(exponent, exponent, -8, full, MODE_ZEROING);
                vmax(exponent, exponent, zero, full, MODE_ZEROING);
                RegTensor<int32_t> reciprocal;
                vsub(reciprocal, max_code, exponent, full);
                vshls(reciprocal, reciprocal, 23, full);
                MaskReg positive;
                vcmps_gt(positive, exponent, 0, full);
                vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
                vmaxs(value, value, -448.0f, full, MODE_ZEROING);
                vmins(value, value, 448.0f, full, MODE_ZEROING);
            } else {
                vbr(value, 0.0f);
            }
            vector_f8e4m3 fp8;
            vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8&)fp8, payload, col, PK4_B32, full);
            RegTensor<uint32_t> first, second;
            vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
            vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
            vshls(second, second, 8u, full, MODE_ZEROING);
            vor(first, first, second, full);
            vsts((RegTensor<uint16_t>&)first, scale, col / KTile * 16, ONEPT_B16, one_code);
        }
    }
}

}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    const int row = get_block_idx(args);
    const int rows = args[6];
    const float eps = *reinterpret_cast<__gm__ float*>(&args[7]);
    auto* counts = data<int32_t>(args, 2);
    dcci(counts, SINGLE_CACHE_LINE);
    const bool active = row < counts[0];
    constexpr int GainUb = 0;
    constexpr int InputUb = GainUb + Width * sizeof(bfloat16_t);
    constexpr int OutputUb = InputUb + Width * sizeof(bfloat16_t);
    constexpr int PayloadUb = OutputUb + Width * sizeof(bfloat16_t);
    constexpr int CodeUb = PayloadUb + Width * sizeof(F);
    using Row = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, Width>, BaseShape2D<bfloat16_t, 1, Width>>;
    using Packed = GlobalTensor<F, TileShape2D<F, 1, Width>, BaseShape2D<F, 1, Width>>;
    BfRow source, gain, result;
    PayloadRow payload;
    CodeRows codes;
    TASSIGN(source, InputUb);
    TASSIGN(gain, GainUb);
    TASSIGN(result, OutputUb);
    TASSIGN(payload, PayloadUb);
    TASSIGN(codes, CodeUb);
    if (row < rows) {
        Row x(data<bfloat16_t>(args, 0) + row * Width);
        Row gamma(data<bfloat16_t>(args, 1));
        TLOAD(source, x);
        TLOAD(gain, gamma);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        normalize_query(gain.data(), source.data(), result.data(), payload.data(), codes.data(), active, eps);
    } else {
        Tile<TileType::Vec, uint8_t, 1, Width> zero;
        TASSIGN(zero, PayloadUb);
        TEXPANDS(result, static_cast<bfloat16_t>(0.0f));
        TEXPANDS(zero, static_cast<uint8_t>(0));
        TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Row dst(data<bfloat16_t>(args, 3) + row * Width);
    Packed fp8(data<F>(args, 4) + row * Width);
    TSTORE(dst, result);
    TSTORE(fp8, payload);
    pto_copy_ubuf_to_gm_align_v2(data<uint8_t>(args, 5) + 2 * row, (__ubuf__ uint8_t*)codes.data(),
                                 0, Panels, 2, 0, 2 * M, 32);
    pipe_barrier(PIPE_ALL);
#endif
}
