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

namespace dsv41::mesh_prenorm {

#ifdef __DAV_VEC__
// Keep each worker's writes aligned to an MX_A_ZZ scale pair.
template <typename Emit64, typename Emit128>
__aicore__ inline void emit_next_input(int block, int vector_lane, Emit64 emit64, Emit128 emit128)
{
    const int panel = (block / 2) * 320 + (block % 2) * 128;
    if (vector_lane == 0) {
        emit64(panel);
    } else if (block % 2 == 0) {
        emit64(panel + 64);
    } else {
        emit128(panel + 64);
    }
}

constexpr int Columns = 5120;
constexpr int RowSquares = 32;
constexpr int InverseStride = 8;
using Squares = pto::Tile<pto::TileType::Vec, float, 1, RowSquares>;
using Reciprocal = pto::Tile<pto::TileType::Vec, float, 1, InverseStride>;

__tf__ __aicore__ inline void inverse_rms(
    Reciprocal::TileDType __out__ inverse_tile, Squares::TileDType __in__ squares_tile, float eps)
{
    auto* input = (__ubuf__ float*)__cce_get_tile_ptr(squares_tile);
    auto* output = (__ubuf__ float*)__cce_get_tile_ptr(inverse_tile);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        uint32_t count = RowSquares;
        const auto valid = plt_b32(count, POST_UPDATE);
        RegTensor<float> sum, one;
        vlds(sum, input, 0, NORM);
        vcadd(sum, sum, valid, MODE_ZEROING);
        vmuls(sum, sum, 1.0f / Columns, full, MODE_ZEROING);
        vadds(sum, sum, eps, full, MODE_ZEROING);
        vsqrt(sum, sum, full, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(sum, one, sum, full, MODE_ZEROING);
        vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
        vsts(sum, output, 0, NORM_B32, pset_b32(PAT_VL8));
    }
}

// A single vector owner reduces the 32 column-panel square sums for a row.
__aicore__ inline void publish_inverse(__gm__ float* statistics, __gm__ float* output, int row, float eps)
{
    using namespace pto;
    Squares squares;
    Reciprocal inverse;
    TASSIGN(squares, 0);
    TASSIGN(inverse, RowSquares * sizeof(float));
    GM<float, 1, RowSquares> source(statistics + RowSquares * row, {1, RowSquares}, {1, RowSquares});
    TLOAD(squares, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    inverse_rms(inverse.data(), squares.data(), eps);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    GM<float, 1, InverseStride> target(output + InverseStride * row, {1, InverseStride}, {1, InverseStride});
    TSTORE(target, inverse);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
namespace resident {

using namespace pto;

constexpr int Width = 5120;
constexpr int ArrivalSlots = 64;
constexpr int MaxRows = 6;

template <typename T, int Columns>
using RmsRow = Tile<TileType::Vec, T, 1, Columns>;
template <typename T, int Columns>
using RowGM = GlobalTensor<T, TileShape2D<T, 1, Columns>, BaseShape2D<T, 1, Columns>>;
template <typename T, int H, int W>
using Rows = Tile<TileType::Vec, T, H, W, BLayout::RowMajor, DYNAMIC, W>;
template <typename T, int W>
using RowsGM = GlobalTensor<T, TileShape2D<T, DYNAMIC, W>, BaseShape2D<T, DYNAMIC, DYNAMIC>>;
template <int Columns>
using ScalePanel = RmsRow<uint8_t, Columns / KTile * M * Groups>;

template <int Columns>
__tf__ __aicore__ void normalize_rows(
    typename RmsRow<bfloat16_t, Columns>::TileDType __in__ gain_arg,
    typename RmsRow<float, Columns>::TileDType __in__ collapsed_arg,
    RmsRow<float, ArrivalSlots>::TileDType __in__ partial_arg,
    typename RmsRow<bfloat16_t, Columns>::TileDType __out__ normalized_arg,
    typename RmsRow<F, Columns>::TileDType __out__ payload_arg,
    typename ScalePanel<Columns>::TileDType __out__ scale_arg, uint16_t active,
    float eps)
{
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gain_arg);
    auto* collapsed = (__ubuf__ float*)__cce_get_tile_ptr(collapsed_arg);
    auto* partials = (__ubuf__ float*)__cce_get_tile_ptr(partial_arg);
    auto* normalized = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* scale = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scale_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const MaskReg one_code = pset_b16(PAT_VL1);
        for (uint16_t row = 0; row < MaxRows; ++row) {
            RegTensor<float> sum, one, inverse;
            const MaskReg valid = pset_b32(PAT_ALL);
            vlds(sum, partials, row * ArrivalSlots, NORM);
            vcadd(sum, sum, valid, MODE_ZEROING);
            vmuls(sum, sum, 1.0f / Width, full, MODE_ZEROING);
            vadds(sum, sum, eps, full, MODE_ZEROING);
            vsqrt(sum, sum, full, MODE_ZEROING);
            vbr(one, 1.0f);
            vdiv(inverse, one, sum, full, MODE_ZEROING);
            vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
            RegTensor<int32_t> zero, max_code;
            vbr(zero, 0);
            vbr(max_code, 254);
            for (uint16_t col = 0; col < Columns; col += KTile) {
                RegTensor<float> value, weight;
                RegTensor<bfloat16_t> bf;
                vlds(value, collapsed, row * Columns + col, NORM);
                vlds(bf, gain, col, UNPK_B16);
                vcvt(weight, bf, full, PART_EVEN);
                vmul(value, value, inverse, full, MODE_ZEROING);
                vmul(value, value, weight, full, MODE_ZEROING);
                vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(bf, normalized, row * Columns + col, PK_B32, full);
                {
                    RegTensor<int32_t> exponent;
                    vbr(exponent, ScaleOne);
                    if (row < active) {
                        vcvt(value, bf, full, PART_EVEN);
                        RegTensor<float> abs_value, lo, hi, max_value;
                        vabs(abs_value, value, full);
                        vcmax(lo, abs_value, lower);
                        vcmax(hi, abs_value, upper);
                        vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                        vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                        vsel(max_value, lo, hi, lower);
                        RegTensor<float> scale_input;
                        vmaxs(scale_input, max_value, 1.0e-4f, full, MODE_ZEROING);
                        vmuls(scale_input, scale_input, 1.0f / 448.0f, full, MODE_ZEROING);
                        vadds(exponent, (RegTensor<int32_t>&)scale_input, 8388607, full, MODE_ZEROING);
                        vshrs(exponent, exponent, 23, full, MODE_ZEROING);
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
                    vsts((vector_u8&)fp8, payload, row * Columns + col, PK4_B32, full);
                    RegTensor<uint32_t> first, second;
                    vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
                    vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
                    vshls(second, second, 8u, full);
                    vor(first, first, second, full);
                    vsts((RegTensor<uint16_t>&)first, scale, col / KTile * M + row, ONEPT_B16, one_code);
                }
            }
        }
    }
}



struct ResidentRms {
    __gm__ float* squares;
    __gm__ bfloat16_t* gamma;
    __gm__ bfloat16_t* normalized;
    __gm__ F* payload;
    __gm__ uint8_t* scales;
    uint16_t active;
    float epsilon;
};

// The contracted columns remain in the original UB allocation after the
// square-partial join. No contracted tensor is written to global memory.
template <int Columns>
__aicore__ inline void emit_resident(
    const ResidentRms& rms, int column, int contracted, int scratch)
{
    constexpr int Gain = 0;
    constexpr int Statistics = Columns * sizeof(bfloat16_t);
    constexpr int Norm = Statistics + MaxRows * ArrivalSlots * sizeof(float);
    constexpr int Payload = Norm + M * Columns * sizeof(bfloat16_t);
    constexpr int Scales = Payload + M * Columns;
    constexpr int ScaleBytes = Columns / KTile * M * Groups;
    RmsRow<bfloat16_t, Columns> gain;
    TASSIGN(gain, scratch + Gain);
    RowGM<bfloat16_t, Columns> gain_source(rms.gamma + column);
    TLOAD(gain, gain_source);
    Rows<float, MaxRows, ArrivalSlots> sums(MaxRows);
    TASSIGN(sums, scratch + Statistics);
    RowsGM<float, ArrivalSlots> statistics(rms.squares, {MaxRows, ArrivalSlots}, {MaxRows, ArrivalSlots});
    TLOAD(sums, statistics);
    ScalePanel<Columns> codes;
    TASSIGN(codes, scratch + Scales);
    TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RmsRow<float, Columns> input;
    RmsRow<float, ArrivalSlots> partial;
    RmsRow<bfloat16_t, Columns> norm_ptr;
    RmsRow<F, Columns> quant_ptr;
    TASSIGN(input, contracted);
    TASSIGN(partial, scratch + Statistics);
    TASSIGN(norm_ptr, scratch + Norm);
    TASSIGN(quant_ptr, scratch + Payload);
    normalize_rows<Columns>(gain.data(), input.data(), partial.data(), norm_ptr.data(),
        quant_ptr.data(), codes.data(), rms.active, rms.epsilon);
    Rows<bfloat16_t, M, Columns> norm_pad(M - MaxRows);
    TASSIGN(norm_pad, scratch + Norm + MaxRows * Columns * sizeof(bfloat16_t));
    TEXPANDS(norm_pad, static_cast<bfloat16_t>(0));
    Rows<uint8_t, M, Columns> payload_pad(M - MaxRows);
    TASSIGN(payload_pad, scratch + Payload + MaxRows * Columns);
    TEXPANDS(payload_pad, static_cast<uint8_t>(0));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Rows<bfloat16_t, M, Columns> normalized(M);
    Rows<F, M, Columns> quantized(M);
    TASSIGN(normalized, scratch + Norm);
    TASSIGN(quantized, scratch + Payload);
    RowsGM<bfloat16_t, Columns> destination(rms.normalized + column, {M, Columns}, {M, Width});
    RowsGM<F, Columns> payload(rms.payload + column, {M, Columns}, {M, Width});
    RowGM<uint8_t, ScaleBytes> scales(rms.scales + (column / KTile) * M * Groups);
    TSTORE(destination, normalized);
    TSTORE(payload, quantized);
    TSTORE(scales, codes);
}

}  // namespace resident

#endif

}  // namespace dsv41::mesh_prenorm


namespace dsv41::mesh_publication {

inline constexpr int RmsPublished = 14;

#ifdef __DAV_VEC__
// Each vector lane calls once after issuing this layer's payload and scale stores.
__aicore__ inline void publish_rms()
{
    // Publish in order with the BF16, payload and scale stores.
    set_intra_block(PIPE_MTE3, RmsPublished);
}
#endif

#ifdef __DAV_CUBE__
// The 32 Cubes call once before consuming the published RMS operands.
// Independent weight loads can stay in flight during this rendezvous.
__aicore__ inline void acquire_rms()
{
    wait_intra_block(PIPE_S, RmsPublished);
    wait_intra_block(PIPE_S, RmsPublished + 16);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
    wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
}
#endif

}  // namespace dsv41::mesh_publication
