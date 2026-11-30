// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "mk1_stage_args.hpp"
#include "mxfp8_projection_m16.hpp"

namespace mk1_stage_qnorm {
using namespace ::dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr uint16_t Width = 1280;
constexpr int Panels = Width / KTile;
using GainTile = Tile<TileType::Vec, bfloat16_t, 1, KTile>;
using InputRows = Tile<TileType::Vec, bfloat16_t, M, Width, BLayout::RowMajor, DYNAMIC, Width>;
using InputBuf = Tile<TileType::Vec, bfloat16_t, M, Width>;
using NormTile = Tile<TileType::Vec, bfloat16_t, M, KTile>;
using PayloadTile = Tile<TileType::Vec, F, M, KTile>;
using PayloadBytes = Tile<TileType::Vec, uint8_t, M, KTile>;
using CodeTile = Tile<TileType::Vec, uint8_t, 1, 2 * M>;

constexpr int GainUb = 0;
constexpr int InputUb = 256;
constexpr int NormUb = InputUb + M * Width * sizeof(bfloat16_t);
constexpr int PayloadUb = NormUb + M * KTile * sizeof(bfloat16_t);
constexpr int CodeUb = PayloadUb + M * KTile * sizeof(F);
static_assert(CodeUb + 2 * M <= 192 * 1024);

__tf__ __aicore__ void normalize_panel64(
    GainTile::TileDType __in__ gain_arg, InputBuf::TileDType __in__ input_arg,
    NormTile::TileDType __out__ normalized_arg, PayloadTile::TileDType __out__ payload_arg,
    CodeTile::TileDType __out__ scale_arg, uint16_t rows, uint16_t active, float eps,
    uint16_t start, bool store_bf16)
{
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gain_arg);
    auto* input = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input_arg);
    auto* normalized = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* scale = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scale_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const MaskReg one_code = pset_b16(PAT_VL1);
        RegTensor<int32_t> max_code;
        vbr(max_code, 254);
        RegTensor<float> one, weight;
        vbr(one, 1.0f);
        {
            RegTensor<bfloat16_t> gbf;
            vlds(gbf, gain, 0, UNPK_B16);
            vcvt(weight, gbf, full, PART_EVEN);
        }
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<float> sums, inverse;
            vbr(sums, 0.0f);
            auto* row_in = input + row * Width;
            #pragma unroll(4)
            for (uint16_t col = 0; col < Width; col += KTile) {
                RegTensor<float> value, squared;
                RegTensor<bfloat16_t> bf;
                vlds(bf, row_in, col, UNPK_B16);
                vcvt(value, bf, full, PART_EVEN);
                vmul(squared, value, value, full, MODE_ZEROING);
                vadd(sums, sums, squared, full, MODE_ZEROING);
            }
            vcadd(sums, sums, full, MODE_ZEROING);
            vmuls(sums, sums, 1.0f / Width, full, MODE_ZEROING);
            vadds(sums, sums, eps, full, MODE_ZEROING);
            vsqrt(sums, sums, full, MODE_ZEROING);
            vdiv(inverse, one, sums, full, MODE_ZEROING);
            vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);

            RegTensor<bfloat16_t> bf;
            RegTensor<float> value;
            vlds(bf, row_in + start, 0, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vmul(value, value, inverse, full, MODE_ZEROING);
            vmul(value, value, weight, full, MODE_ZEROING);
            vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            if (store_bf16) vsts(bf, normalized, row * KTile, PK_B32, full);

            if (row < active) {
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
                vadds(exponent, (RegTensor<int32_t>&)scale_input, 8388607, full, MODE_ZEROING);
                vshrs(exponent, exponent, 23, full, MODE_ZEROING);
                vsub(reciprocal, max_code, exponent, full);
                vshls(reciprocal, reciprocal, 23, full);
                MaskReg positive;
                vcmps_gt(positive, exponent, 0, full);
                vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
                vmaxs(value, value, -448.0f, full, MODE_ZEROING);
                vmins(value, value, 448.0f, full, MODE_ZEROING);
                vector_f8e4m3 fp8;
                vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
                vsts((vector_u8&)fp8, payload, row * KTile, PK4_B32, full);
                RegTensor<uint32_t> first, second;
                vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
                vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
                vshls(second, second, 8u, full, MODE_ZEROING);
                vor(first, first, second, full);
                vsts((RegTensor<uint16_t>&)first, scale, row, ONEPT_B16, one_code);
            }
        }
    }
}

}  // namespace
#endif

#if defined(__DAV_VEC__)
__aicore__ inline void pad_rows(__gm__ bfloat16_t*, __gm__ F*, __gm__ uint8_t*,
                                int, int, bool = true)
{
    // All 16 rows (live + padding) are written contiguously per 64-col panel in run().
}

__aicore__ inline void stage_gain(mk1::StageArgs args)
{
    const int worker = get_block_idx(args);
    if (worker >= Panels) return;
    const int start = worker * KTile;
    using GainGM = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, KTile>,
                                BaseShape2D<bfloat16_t, 1, KTile>>;
    GainTile gain;
    TASSIGN(gain, GainUb);
    GainGM source(mk1::data<bfloat16_t>(args, 1) + start);
    TLOAD(gain, source);
}
#endif

__aicore__ inline void run(mk1::StageArgs args, bool gain_ready = false, bool store_bf16 = true)
{
#ifdef __DAV_VEC__
    const int rows = args[6];
    const float eps = mk1::float_arg(args[7]);
    auto* counts = mk1::data<int32_t>(args, 2);
    dcci(counts, SINGLE_CACHE_LINE);
    const int active = counts[0] < rows ? counts[0] : rows;
    const int worker = get_block_idx(args);
    const int workers = get_block_num(args);
    if (worker >= Panels) return;

    auto* src_ptr = mk1::data<bfloat16_t>(args, 0);
    auto* gamma_ptr = mk1::data<bfloat16_t>(args, 1);
    auto* norm = mk1::data<bfloat16_t>(args, 3);
    auto* fp8 = mk1::data<F>(args, 4);
    auto* scale = mk1::data<uint8_t>(args, 5);

    InputRows input_rows(rows);
    InputBuf input_buf;
    GainTile gain;
    NormTile norm_tile;
    PayloadTile payload_tile;
    PayloadBytes payload_bytes;
    CodeTile code_tile;
    TASSIGN(input_rows, InputUb);
    TASSIGN(input_buf, InputUb);
    TASSIGN(gain, GainUb);
    TASSIGN(norm_tile, NormUb);
    TASSIGN(payload_tile, PayloadUb);
    TASSIGN(payload_bytes, PayloadUb);
    TASSIGN(code_tile, CodeUb);

    using InShape = TileShape2D<bfloat16_t, DYNAMIC, Width>;
    using InStride = BaseShape2D<bfloat16_t, DYNAMIC, Width>;
    GlobalTensor<bfloat16_t, InShape, InStride> x_gm(src_ptr, InShape(rows, Width), InStride(rows, Width));
    TLOAD(input_rows, x_gm);

    for (int panel = worker; panel < Panels; panel += workers) {
        const int start = panel * KTile;
        if (!gain_ready || panel != worker) {
            using GainGM = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, KTile>,
                                        BaseShape2D<bfloat16_t, 1, KTile>>;
            GainGM gamma_gm(gamma_ptr + start);
            TLOAD(gain, gamma_gm);
        }
        if (store_bf16) TEXPANDS(norm_tile, static_cast<bfloat16_t>(0.0f));
        TEXPANDS(payload_bytes, static_cast<uint8_t>(0));
        TEXPANDS(code_tile, static_cast<uint8_t>(ScaleOne));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        normalize_panel64(gain.data(), input_buf.data(), norm_tile.data(), payload_tile.data(),
                          code_tile.data(), static_cast<uint16_t>(rows), static_cast<uint16_t>(active),
                          eps, static_cast<uint16_t>(start), store_bf16);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (store_bf16) {
            using OutBf = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, M, KTile>,
                                       BaseShape2D<bfloat16_t, M, Width>>;
            OutBf dst_bf(norm + start, {M, KTile}, {M, Width});
            TSTORE(dst_bf, norm_tile);
        }
        using OutF = GlobalTensor<F, TileShape2D<F, M, KTile>, BaseShape2D<F, M, Width>>;
        OutF dst_f(fp8 + start, {M, KTile}, {M, Width});
        TSTORE(dst_f, payload_tile);
        using OutS = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, 2 * M>, BaseShape2D<uint8_t, 1, 2 * M>>;
        OutS dst_s(scale + panel * 2 * M);
        TSTORE(dst_s, code_tile);
        if (panel + workers < Panels) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
#endif
}

}
