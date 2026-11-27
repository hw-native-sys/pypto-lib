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

template <bool SwiGLU, bool Upward, bool LiveRowsOnly = false>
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
        RegTensor<int32_t> zero, scale_one, max_recip_exponent;
        vdup(zero, 0, full, MODE_ZEROING);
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
                    RegTensor<float> u, w, denominator;
                    vlds(input, up, row * KTile, UNPK_B16);
                    vcvt(u, input, full, PART_EVEN);
                    vlds(w, weights, row, BRC_B32);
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
            }
            if (columns < KTile) {
                RegTensor<float> clear;
                vdup(clear, 0.0f, full, MODE_ZEROING);
                if (columns == 0) value = clear;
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
            if constexpr (Upward) {
                vmaxs(maximum, maximum, 1e-4f, full, MODE_ZEROING);
                vmuls(maximum, maximum, 1.0f / 448.0f, full, MODE_ZEROING);
                vadds(exponent, (RegTensor<int32_t>&)maximum, 8388607, full, MODE_ZEROING);
                vshrs(exponent, exponent, 23, full, MODE_ZEROING);
            } else {
                vshrs(exponent, (RegTensor<int32_t>&)maximum, 23, full, MODE_ZEROING);
                vadds(exponent, exponent, -8, full, MODE_ZEROING);
                vmax(exponent, exponent, zero, full, MODE_ZEROING);
            }
            if (row >= rows || columns == 0) exponent = scale_one;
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
            vsts((vector_u8&)fp8, payload, row * KTile, PK4_B32, full);
            RegTensor<uint32_t> first, second;
            vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
            vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
            vshls(second, second, 8u, full, MODE_ZEROING);
            vor(first, first, second, full);
            vsts((RegTensor<uint16_t>&)first, codes, row, ONEPT_B16, one);
        }
    }
}
#endif

constexpr int SwiGLUGateUb = 132096;
constexpr int SwiGLUUpUb = SwiGLUGateUb + M * 128 * sizeof(float);
constexpr int SwiGLUGateReady = 6;
constexpr int SwiGLUUpReady = 7;
constexpr int SwiGLUDone = 8;

#ifdef __DAV_CUBE__
template <int NT>
__aicore__ inline void deliver_swiglu(Acc<NT>& acc, int addr, int ready)
{
    using Dst = Tile<TileType::Vec, float, M, NT == KTile ? NT : NT / 2>;
    Dst dst;
    TASSIGN(dst, addr);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    if constexpr (NT == KTile) {
        TINSERT<Dst, Acc<NT>, AccToVecMode::SingleModeVec0>(dst, acc, 0, 0);
    } else {
        TINSERT<Dst, Acc<NT>, AccToVecMode::DualModeSplitN>(dst, acc, 0, 0);
        set_intra_block(PIPE_FIX, ready + LaneEventOffset);
    }
    set_intra_block(PIPE_FIX, ready);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}
#endif

#ifdef __DAV_VEC__
template <int Cols>
__aicore__ inline void write_swiglu(__gm__ float* weights, __gm__ int32_t* tokens,
                                   __gm__ F* payload, __gm__ uint8_t* scales,
                                   int rows, int width, int col, int valid)
{
    using Weights = Tile<TileType::Vec, float, 1, M>;
    using TokenRows = Tile<TileType::Vec, int32_t, 1, M>;
    using Source = Tile<TileType::Vec, float, 1, KTile>;
    using Row = Tile<TileType::Vec, bfloat16_t, 1, KTile>;
    using Padding = Tile<TileType::Vec, uint8_t, M, KTile, BLayout::RowMajor, DYNAMIC, KTile>;
    using WeightsGM = GlobalTensor<float, Shape<1, 1, 1, 1, M>, pto::Stride<1, 1, 1, 1, 1>>;
    using TokensGM = GlobalTensor<int32_t, Shape<1, 1, 1, 1, M>, pto::Stride<1, 1, 1, 1, 1>>;
    constexpr int Gate = SwiGLUUpUb + M * 128 * sizeof(float);
    constexpr int Up = Gate + M * KTile * sizeof(bfloat16_t);
    constexpr int WeightsUb = Up + M * KTile * sizeof(bfloat16_t);
    constexpr int TokensUb = WeightsUb + M * sizeof(float);
    constexpr int PayloadUb = TokensUb + M * sizeof(int32_t);
    constexpr int ScaleUb = PayloadUb + M * KTile;
    Weights route;
    TokenRows token_rows;
    TASSIGN(route, WeightsUb);
    TASSIGN(token_rows, TokensUb);
    WeightsGM weight_src(weights);
    TLOAD(route, weight_src);
    TokensGM token_src(tokens);
    TLOAD(token_rows, token_src);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Vec64<bfloat16_t> gate, up;
    Vec64<F> quant;
    ScalePair codes;
    TASSIGN(gate, Gate);
    TASSIGN(up, Up);
    TASSIGN(quant, PayloadUb);
    TASSIGN(codes, ScaleUb);
    for (int local = 0; local < Cols; local += KTile) {
        for (int row = 0; row < rows; ++row) {
            const int token = token_rows.GetValue(row);
            const int from = (token * Cols + local) * sizeof(float);
            const int to = row * KTile * sizeof(bfloat16_t);
            Source g, u;
            Row gd, ud;
            TASSIGN(g, SwiGLUGateUb + from);
            TASSIGN(u, SwiGLUUpUb + from);
            TASSIGN(gd, Gate + to);
            TASSIGN(ud, Up + to);
            TCVT(gd, g, RoundMode::CAST_RINT);
            TCVT(ud, u, RoundMode::CAST_RINT);
        }
        const int columns = valid - col - local;
        if (rows < M || columns <= 0) {
            const int live = columns <= 0 ? 0 : rows;
            Padding zeros(M - live);
            TASSIGN(zeros, PayloadUb + live * KTile);
            TEXPANDS(zeros, static_cast<uint8_t>(0));
            TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
        }
        if (columns > 0) {
            quantize_panel<true, true, true>(quant.data(), codes.data(), gate.data(), up.data(), route.data(), rows,
                                             columns < KTile ? columns : KTile);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GM<F, M, KTile> data_dst(payload + col + local, {M, KTile}, {M, width});
        GlobalTensor<uint8_t, Shape<1, 1, 1, 1, M * Groups>, pto::Stride<1, 1, 1, 1, 1>>
            scale_dst(scales + (col + local) / Group * M);
        TSTORE(data_dst, quant);
        TSTORE(scale_dst, codes);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    // The next work item can overwrite the C2V buffers only after the epilogue reads them.
    set_intra_block(PIPE_MTE3, SwiGLUDone);
}
#endif
}  // namespace dsv41
