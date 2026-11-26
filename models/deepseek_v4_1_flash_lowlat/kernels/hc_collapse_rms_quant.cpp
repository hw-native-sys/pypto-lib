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

template <int Width, bool Collapse, bool Emit>
__tf__ __aicore__ void normalize_row(
    typename Tile<TileType::Vec, float, 4, Width>::TileDType __in__ streams_arg,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __in__ gain_arg,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __in__ input_arg,
    typename Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 4>::TileDType __in__ mix_arg,
    typename Tile<TileType::Vec, float, 1, Width>::TileDType __out__ scratch_arg,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __out__ normalized_arg,
    typename Tile<TileType::Vec, F, 1, Width>::TileDType __out__ payload_arg,
    typename Tile<TileType::Vec, uint8_t, Width / KTile, 32>::TileDType __out__ scale_arg,
    bool live, bool active, float eps)
{
    auto* streams = (__ubuf__ float*)__cce_get_tile_ptr(streams_arg);
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gain_arg);
    auto* input = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input_arg);
    auto* mix = (__ubuf__ float*)__cce_get_tile_ptr(mix_arg);
    auto* scratch = (__ubuf__ float*)__cce_get_tile_ptr(scratch_arg);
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
        vbr(inverse, 0.0f);
        if (live) {
            RegTensor<float> m0, m1, m2, m3;
            if constexpr (Collapse) {
                vlds(m0, mix, 0, BRC_B32);
                vlds(m1, mix, 1, BRC_B32);
                vlds(m2, mix, 2, BRC_B32);
                vlds(m3, mix, 3, BRC_B32);
            }
            for (uint16_t col = 0; col < Width; col += KTile) {
                RegTensor<float> value, squared;
                if constexpr (Collapse) {
                    RegTensor<float> x0, x1, x2, x3;
                    vlds(x0, streams, col, NORM);
                    vlds(x1, streams, Width + col, NORM);
                    vlds(x2, streams, 2 * Width + col, NORM);
                    vlds(x3, streams, 3 * Width + col, NORM);
                    vmul(x0, x0, m0, full, MODE_ZEROING);
                    vmul(x1, x1, m1, full, MODE_ZEROING);
                    vmul(x2, x2, m2, full, MODE_ZEROING);
                    vmul(x3, x3, m3, full, MODE_ZEROING);
                    vadd(x0, x0, x1, full, MODE_ZEROING);
                    vadd(x2, x2, x3, full, MODE_ZEROING);
                    vadd(value, x0, x2, full, MODE_ZEROING);
                } else {
                    RegTensor<bfloat16_t> bf;
                    vlds(bf, input, col, UNPK_B16);
                    vcvt(value, bf, full, PART_EVEN);
                }
                vsts(value, scratch, col, NORM_B32, full);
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
        }
        mem_bar(VST_VLD);
        for (uint16_t col = 0; col < Width; col += KTile) {
            RegTensor<float> value;
            RegTensor<bfloat16_t> bf;
            vbr(value, 0.0f);
            if (live) {
                RegTensor<float> weight;
                vlds(value, scratch, col, NORM);
                vlds(bf, gain, col, UNPK_B16);
                vcvt(weight, bf, full, PART_EVEN);
                vmul(value, value, inverse, full, MODE_ZEROING);
                vmul(value, value, weight, full, MODE_ZEROING);
            }
            vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, normalized, col, PK_B32, full);
            if constexpr (Emit) {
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
}

template <int Width, bool Collapse, bool Emit>
__aicore__ void run(__gm__ int64_t* args)
{
    constexpr int GroupsPerRow = Width / KTile;
    constexpr int StreamBytes = 4 * Width * sizeof(float);
    constexpr int GainOffset = StreamBytes;
    constexpr int InputOffset = GainOffset + Width * sizeof(bfloat16_t);
    constexpr int MixOffset = InputOffset + Width * sizeof(bfloat16_t);
    constexpr int ScratchOffset = MixOffset + 32;
    constexpr int NormOffset = ScratchOffset + Width * sizeof(float);
    constexpr int PayloadOffset = NormOffset + Width * sizeof(bfloat16_t);
    constexpr int ScaleOffset = PayloadOffset + Width * sizeof(F);
    static_assert(ScaleOffset + GroupsPerRow * 32 <= 256 * 1024);

    auto* source = data<uint8_t>(args, 0);
    auto* incoming = data<float>(args, 1);
    auto* norm = data<bfloat16_t>(args, 2);
    auto* counts = data<int32_t>(args, 3);
    auto* norm_out = data<bfloat16_t>(args, 4);
    auto* payload_out = data<F>(args, 5);
    auto* scales_out = data<uint8_t>(args, 6);
    const int rows = args[8];
    const float eps = *reinterpret_cast<__gm__ float*>(&args[11]);
    int count = rows;
    if constexpr (Emit) {
        dcci(counts, SINGLE_CACHE_LINE);
        count = counts[0];
    }
    Tile<TileType::Vec, float, 4, Width> streams;
    Tile<TileType::Vec, bfloat16_t, 1, Width> gain, input, normalized;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 4> mix;
    Tile<TileType::Vec, float, 1, Width> scratch;
    Tile<TileType::Vec, F, 1, Width> payload;
    Tile<TileType::Vec, uint8_t, GroupsPerRow, 32> scales;
    TASSIGN(streams, 0);
    TASSIGN(gain, GainOffset);
    TASSIGN(input, InputOffset);
    TASSIGN(mix, MixOffset);
    TASSIGN(scratch, ScratchOffset);
    TASSIGN(normalized, NormOffset);
    TASSIGN(payload, PayloadOffset);
    TASSIGN(scales, ScaleOffset);
    using Row = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, Width>, pto::Stride<Width, Width, Width, Width, 1>>;
    using Payload = GlobalTensor<F, Shape<1, 1, 1, 1, Width>, pto::Stride<Width, Width, Width, Width, 1>>;
    using Streams = GlobalTensor<float, Shape<1, 1, 1, 4, Width>, pto::Stride<4 * Width, 4 * Width, 4 * Width, Width, 1>>;
    using Mix = GlobalTensor<float, Shape<1, 1, 1, 1, 4>, pto::Stride<4, 4, 4, 4, 1>>;
    Row gamma(norm);
    TLOAD(gain, gamma);
    for (int row = get_block_idx(args); row < M; row += get_block_num(args)) {
        const bool live = row < rows;
        if (live) {
            if constexpr (Collapse) {
                Streams x(reinterpret_cast<__gm__ float*>(source) + row * 4 * Width);
                Mix coef(incoming + row * 4);
                TLOAD(streams, x);
                TLOAD(mix, coef);
            } else {
                Row x(reinterpret_cast<__gm__ bfloat16_t*>(source) + row * Width);
                TLOAD(input, x);
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        normalize_row<Width, Collapse, Emit>(streams.data(), gain.data(), input.data(), mix.data(), scratch.data(),
                                              normalized.data(), payload.data(), scales.data(), live,
                                              live && row < count, eps);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Row norm_row(norm_out + row * Width);
        TSTORE(norm_row, normalized);
        if constexpr (Emit) {
            Payload dst(payload_out + row * Width);
            TSTORE(dst, payload);
            // Each burst writes exactly two scale bytes in one MX_A_ZZ panel.
            pto_copy_ubuf_to_gm_align_v2(scales_out + 2 * row, (__ubuf__ uint8_t*)scales.data(),
                                         0, GroupsPerRow, 2, 0, 2 * M, 32);
        }
        pipe_barrier(PIPE_ALL);
    }
}

}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    if (args[9] == 0) run<1280, false, true>(args);
    else if (args[10] != 0) run<5120, true, true>(args);
    else run<5120, true, false>(args);
#endif
}
