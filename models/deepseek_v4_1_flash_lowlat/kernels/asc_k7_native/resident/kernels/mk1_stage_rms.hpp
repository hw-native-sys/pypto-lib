// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "../resident_target_geometry.hpp"
#include "mk1_stage_args.hpp"
#include "mxfp8_projection_m16.hpp"

namespace mk1_stage_rms {

inline constexpr int CarryZFirst = 0;
inline constexpr int CarryStatsFirst = 4;
using namespace ::dsv41;


#ifdef __DAV_VEC__
namespace dsv41 {
namespace {

constexpr int Width = 5120;
constexpr int ArrivalSlots = 32;
constexpr int MaxRows = ::resident::TargetRows;

template <typename T, int Columns>
using Row = Tile<TileType::Vec, T, 1, Columns>;
template <typename T, int Columns>
using RowGM = GlobalTensor<T, TileShape2D<T, 1, Columns>, BaseShape2D<T, 1, Columns>>;
template <typename T, int H, int W>
using Rows = Tile<TileType::Vec, T, H, W, BLayout::RowMajor, DYNAMIC, W>;
template <typename T, int W>
using RowsGM = GlobalTensor<T, TileShape2D<T, DYNAMIC, W>, BaseShape2D<T, DYNAMIC, DYNAMIC>>;
template <int Columns>
using ScalePanel = Row<uint8_t, Columns / KTile * M * Groups>;

template <int Columns, bool Emit>
__tf__ __aicore__ void normalize_panel(
    typename Row<bfloat16_t, Columns>::TileDType __in__ gain_arg,
    typename Row<float, Columns>::TileDType __in__ collapsed_arg,
    Row<float, ArrivalSlots>::TileDType __in__ partial_arg,
    typename Row<bfloat16_t, Columns>::TileDType __out__ normalized_arg,
    typename Row<F, Columns>::TileDType __out__ payload_arg,
    typename ScalePanel<Columns>::TileDType __out__ scale_arg, uint16_t row, bool active,
    uint32_t workers, float eps)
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
        RegTensor<float> sum, one, inverse;
        const MaskReg valid = plt_b32(workers, POST_UPDATE);
        vlds(sum, partials, 0, NORM);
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
            vlds(value, collapsed, col, NORM);
            vlds(bf, gain, col, UNPK_B16);
            vcvt(weight, bf, full, PART_EVEN);
            vmul(value, value, inverse, full, MODE_ZEROING);
            vmul(value, value, weight, full, MODE_ZEROING);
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
                vsts((vector_u8&)fp8, payload, col, PK4_B32, full);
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

template <int Columns, bool Emit, bool Carry = false>
__aicore__ __attribute__((noinline)) void finish(mk1::StageArgs args, int col, int reduced_pair = -1)
{
    // Keep the H1 post and row reducer's independently live UB intact.
    constexpr int Gain = Carry ? 96 * 1024 : 0;
    constexpr int Z = Gain + Columns * sizeof(bfloat16_t);
    constexpr int Statistics = Z + MaxRows * Columns * sizeof(float);
    constexpr int Norm = Statistics + MaxRows * ArrivalSlots * sizeof(float);
    constexpr int Payload = Norm + M * Columns * sizeof(bfloat16_t);
    constexpr int Scales = Payload + M * Columns;
    constexpr int ScaleBytes = Columns / KTile * M * Groups;
    auto* collapsed = mk1::data<float>(args, 0);
    auto* stats = mk1::data<float>(args, 1);
    auto* norm = mk1::data<bfloat16_t>(args, 2);
    auto* active = mk1::data<int32_t>(args, 3);
    auto* out = mk1::data<bfloat16_t>(args, 4);
    auto* payload = mk1::data<F>(args, 5);
    auto* scales = mk1::data<uint8_t>(args, 6);
    const int rows = args[7];
    const float eps = mk1::float_arg(args[9]);
    int count = rows;
    if constexpr (Emit) {
        dcci(active, SINGLE_CACHE_LINE);
        count = active[0];
    }
    Row<bfloat16_t, Columns> gain;
    TASSIGN(gain, Gain);
    RowGM<bfloat16_t, Columns> gain_source(norm + col);
    TLOAD(gain, gain_source);
    ScalePanel<Columns> codes;
    TASSIGN(codes, Scales);
    const auto normalize = [&](int row) __aicore__ {
        Row<float, Columns> value;
        Row<float, ArrivalSlots> partial;
        Row<bfloat16_t, Columns> normalized;
        Row<F, Columns> quantized;
        TASSIGN(value, Z + row * Columns * sizeof(float));
        TASSIGN(partial, Statistics + row * ArrivalSlots * sizeof(float));
        TASSIGN(normalized, Norm + row * Columns * sizeof(bfloat16_t));
        TASSIGN(quantized, Payload + row * Columns);
        normalize_panel<Columns, Emit>(gain.data(), value.data(), partial.data(), normalized.data(),
                                       quantized.data(), codes.data(), row, row < count, ArrivalSlots, eps);
    };
    if constexpr (Carry) {
        if constexpr (Emit) TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
        constexpr int pair_rows = 2;
        static_assert(MaxRows == 8 && Scales + ScaleBytes <= 128 * 1024);
        for (int pair = 0; pair < MaxRows / pair_rows; ++pair) {
            const int row = pair * pair_rows;
            Rows<float, pair_rows, Columns> z(pair_rows);
            Rows<float, pair_rows, ArrivalSlots> partials(pair_rows);
            TASSIGN(z, Z + row * Columns * sizeof(float));
            TASSIGN(partials, Statistics + row * ArrivalSlots * sizeof(float));
            RowsGM<float, Columns> input(collapsed + row * Width + col,
                                        {pair_rows, Columns}, {pair_rows, Width});
            RowsGM<float, ArrivalSlots> stats_ready(stats + row * ArrivalSlots,
                                        {pair_rows, ArrivalSlots}, {pair_rows, ArrivalSlots});
            if (pair != reduced_pair) wait_flag_dev(PIPE_MTE2, CarryZFirst + pair);
            TLOAD(z, input);
            wait_flag_dev(PIPE_MTE2, CarryStatsFirst + pair);
            TLOAD(partials, stats_ready);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            normalize(row);
            normalize(row + 1);
        }
    } else
    {
        Rows<float, MaxRows, Columns> z(rows);
        TASSIGN(z, Z);
        RowsGM<float, Columns> input(collapsed + col, {rows, Columns}, {rows, Width});
        TLOAD(z, input);
        Rows<float, MaxRows, ArrivalSlots> sums(rows);
        TASSIGN(sums, Statistics);
        RowsGM<float, ArrivalSlots> statistics(stats, {rows, ArrivalSlots}, {rows, ArrivalSlots});
        TLOAD(sums, statistics);
        if constexpr (Emit) TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (int row = 0; row < rows; ++row) normalize(row);
    }
    const int pad = M - rows;
    Rows<bfloat16_t, M, Columns> norm_pad(pad);
    TASSIGN(norm_pad, Norm + rows * Columns * sizeof(bfloat16_t));
    TEXPANDS(norm_pad, static_cast<bfloat16_t>(0));
    if constexpr (Emit) {
        Rows<uint8_t, M, Columns> payload_pad(pad);
        TASSIGN(payload_pad, Payload + rows * Columns);
        TEXPANDS(payload_pad, static_cast<uint8_t>(0));
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Rows<bfloat16_t, M, Columns> normalized(M);
    TASSIGN(normalized, Norm);
    RowsGM<bfloat16_t, Columns> destination(out + col, {M, Columns}, {M, Width});
    TSTORE(destination, normalized);
    if constexpr (Emit) {
        Rows<F, M, Columns> quantized(M);
        TASSIGN(quantized, Payload);
        RowsGM<F, Columns> output(payload + col, {M, Columns}, {M, Width});
        TSTORE(output, quantized);
        RowGM<uint8_t, ScaleBytes> scale_target(scales + (col / KTile) * M * Groups);
        TSTORE(scale_target, codes);
    }
    pipe_barrier(PIPE_MTE3);
}

}  // namespace
}  // namespace dsv41
#endif

__aicore__ inline void run(mk1::StageArgs args)
{
#ifdef __DAV_VEC__
    const int worker = get_block_idx(args);
    const bool emit = args[8] != 0;
    if (worker < 16) {
        if (emit) dsv41::finish<128, true>(args, worker * 128);
        else dsv41::finish<128, false>(args, worker * 128);
    } else {
        const int col = 2048 + (worker - 16) * 64;
        if (emit) dsv41::finish<64, true>(args, col);
        else dsv41::finish<64, false>(args, col);
    }
#endif
}

#if defined(__DAV_VEC__)
__aicore__ inline void run_carry(mk1::StageArgs args, int reduced_pair)
{
    const int worker = get_block_idx(args);
    if (worker < 16)
        dsv41::finish<128, true, true>(args, worker * 128, reduced_pair);
    else
        dsv41::finish<64, true, true>(args, 2048 + (worker - 16) * 64, reduced_pair);
}
#endif

}
