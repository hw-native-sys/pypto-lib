// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#ifdef __DAV_VEC__
namespace resident_prepare {
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#define kernel_entry resident_stock_collapse_rms_quant
#include "kernels/hc_collapse_rms_quant.cpp"
#undef kernel_entry
#undef get_block_num
#undef get_block_idx

using Reduced = Tile<TileType::Vec, float, 1, 32>;

__tf__ __aicore__ inline void reduce_squares(LaneSums::TileDType __in__ source, Reduced::TileDType __out__ output)
{
    auto *squares = (__ubuf__ float *)__cce_get_tile_ptr(source);
    auto *result = (__ubuf__ float *)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg first = pset_b32(PAT_VL1);
        MaskReg valid = pset_b32(PAT_VL32);
        RegTensor<float> sums, zeros;
        vbr(zeros, 0.0f);
        vlds(sums, squares, 0, NORM);
        vcadd(sums, sums, full, MODE_ZEROING);
        vsel(sums, sums, zeros, first);
        vsts(sums, result, 0, NORM_B32, valid);
    }
}

using CollapsedRow = Tile<TileType::Vec, float, 1, 5120>;

__tf__ __aicore__ inline void square_collapsed(CollapsedRow::TileDType __in__ source,
    LaneSums::TileDType __out__ output)
{
    auto* input = (__ubuf__ float*)__cce_get_tile_ptr(source);
    auto* target = (__ubuf__ float*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        RegTensor<float> sums;
        vbr(sums, 0.0f);
        for (uint16_t col = 0; col < 5120; col += KTile) {
            RegTensor<float> value, square;
            vlds(value, input, col, NORM);
            vmul(square, value, value, full, MODE_ZEROING);
            vadd(sums, sums, square, full, MODE_ZEROING);
        }
        vsts(sums, target, 0, NORM_B32, full);
        mem_bar(VST_VLD);
    }
}

__aicore__ __attribute__((noinline)) void finish_collapsed(
    __gm__ float* z, __gm__ float* statistics, int row)
{
    constexpr int width = 5120;
    // The prior H1 residual, tap and partial stores may still be reading
    // the lower UB. Its next-layer join retires those reads before Front.
    constexpr int scratch = 64 * 1024;
    using Input = GlobalTensor<float, Shape<1, 1, 1, 1, width>, pto::Stride<width, width, width, width, 1>>;
    using Output = GlobalTensor<float, Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>>;
    CollapsedRow values;
    LaneSums lane_sums;
    Reduced sums;
    TASSIGN(values, scratch);
    TASSIGN(lane_sums, scratch + width * sizeof(float));
    TASSIGN(sums, scratch + (width + KTile) * sizeof(float));
    Input input(z + row * width);
    Output output(statistics + row * 32);
    TLOAD(values, input);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    square_collapsed(values.data(), lane_sums.data());
    reduce_squares(lane_sums.data(), sums.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(output, sums);
}

__aicore__ inline void run(__gm__ const uint64_t *packet, int row)
{
    constexpr int Width = 5120;
    constexpr int Chunks = Width / Chunk;
    constexpr int Input = 0;
    constexpr int Mix = Input + Streams * Width * sizeof(float);
    constexpr int Collapsed = Mix + 32;
    constexpr int Sums = Collapsed + Width * sizeof(float);
    constexpr int ReducedSums = Sums + KTile * sizeof(float);
    auto *x = reinterpret_cast<__gm__ float *>(packet[0]) + row * Streams * Width;
    auto *pre = reinterpret_cast<__gm__ float *>(packet[1]) + row * Streams;
    auto *z = reinterpret_cast<__gm__ float *>(packet[2]) + row * Width;
    auto *statistics = reinterpret_cast<__gm__ float *>(packet[3]) + row * 32;
    using StreamsView = GlobalTensor<float, Shape<1, 1, 1, Streams, Chunk>, pto::Stride<1, 1, 1, Width, 1>>;
    using CoeffView = GlobalTensor<float, Shape<1, 1, 1, 1, Streams>, pto::Stride<4, 4, 4, 4, 1>>;
    using OutputView = GlobalTensor<float, Shape<1, 1, 1, 1, Width>, pto::Stride<Width, Width, Width, Width, 1>>;
    using SquareView = GlobalTensor<float, Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>>;
    HcMix coefficients;
    LaneSums sums;
    Reduced reduced;
    TASSIGN(coefficients, Mix);
    TASSIGN(sums, Sums);
    TASSIGN(reduced, ReducedSums);
    CoeffView coeff_view(pre);
    TLOAD(coefficients, coeff_view);
    for (int i = 0; i < Chunks; ++i) {
        HcChunk stream;
        TASSIGN(stream, Input + i * Streams * Chunk * sizeof(float));
        StreamsView in(x + i * Chunk);
        TLOAD(stream, in);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(i));
    }
    for (int i = 0; i < Chunks; ++i) {
        HcChunk stream;
        ChunkOutput out;
        TASSIGN(stream, Input + i * Streams * Chunk * sizeof(float));
        TASSIGN(out, Collapsed + i * Chunk * sizeof(float));
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(i));
        collapse_chunk(stream.data(), coefficients.data(), out.data(), sums.data(), sums.data(), i == 0);
    }
    reduce_squares(sums.data(), reduced.data());
    Tile<TileType::Vec, float, 1, Width> collapsed;
    TASSIGN(collapsed, Collapsed);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    OutputView collapsed_view(z);
    SquareView squares_view(statistics);
    TSTORE(collapsed_view, collapsed);
    TSTORE(squares_view, reduced);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
}  // namespace resident_prepare
#endif
