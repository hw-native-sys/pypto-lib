// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "expert_routed_kernels_m16.hpp"
#include "mk2_nz_stream.hpp"

namespace dsv41::mk2 {
namespace {
constexpr int RouteStride = 8;
constexpr int MaxRows = 6;
constexpr int MaxRoutes = 36;
constexpr int PackedPanel = 256;
constexpr int PartialsUb = RawSlots * StreamK * PackedPanel / 4 + 2 * (StreamK / 2 + 1) * PackedPanel;
constexpr int PartialsReady = 6;
constexpr int OutputWritten = 8;

struct DownProjection {
    __gm__ F* input;
    __gm__ S* input_scale;
    __gm__ uint8_t* weight;
    __gm__ S* weight_scale;
    __gm__ int32_t* ids;
    __gm__ int32_t* counts;
    __gm__ int32_t* reverse;
    __gm__ float* shared;
    __gm__ float* out;
    int k;
    int width;
    int rows;
    int topk;
    int active;
    bool bf16_wire;
};

#ifdef __DAV_VEC__
__aicore__ inline __gm__ uint8_t* expert_panel(const DownProjection& p, int slot, int col)
{
    return p.weight + (p.ids[slot] * p.width + col) * (p.k / 2);
}

template <int NT>
__aicore__ inline void stream_experts(const DownProjection& p, int col)
{
    const int steps = p.k / StreamK;
    const int total = steps * p.active;
    if (total == 0) return;
    for (int slot = 0; slot < RawSlots; ++slot)
        load_down_panel<NT, NT>(expert_panel(p, 0, col), slot * StreamK, slot);
    for (int step = 0; step < total; ++step) {
        const int next = step + RawSlots;
        auto* panel = next < total ? expert_panel(p, next / steps, col) : nullptr;
        nz_down_insert<NT>(panel, (next % steps) * StreamK, step, step + 1 == total);
    }
    nz_down_retire(total);
}
#endif

template <int NT>
__aicore__ inline void project_panel(const DownProjection& p, int col, const int* row_offsets)
{
    constexpr int Cols = NT == KTile ? NT : NT / 2;
    constexpr int RowBytes = Cols * sizeof(float);
#ifdef __DAV_CUBE__
    using Result = Tile<TileType::Vec, float, M, Cols>;
    Acc<NT> acc;
    TASSIGN(acc, 0);
    for (int slot = 0; slot < p.active; ++slot) {
        const int expert = p.ids[slot];
        auto* input = p.input + slot * M * p.k;
        auto* input_scale = p.input_scale + slot * M * (p.k / Group);
        auto* weight_scale = p.weight_scale + expert * (p.k / Group) * p.width;
        const int first_step = slot * (p.k / StreamK);
        const bool final = slot + 1 == p.active;
        stream_projection_acc(acc, input, input_scale, weight_scale, p.k, p.width, col,
                              false, false, first_step, final);
        // Retire L1 operand reads before the next expert reloads activation and scales.
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        Result result;
        TASSIGN(result, PartialsUb + row_offsets[slot] * RowBytes);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TEXTRACT<Result, Acc<NT>, AccToVecMode::SingleModeVec0>(result, acc, 0, 0);
        if constexpr (NT > KTile)
            TEXTRACT<Result, Acc<NT>, AccToVecMode::SingleModeVec1>(result, acc, 0, Cols);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }
    set_intra_block(PIPE_FIX, PartialsReady);
    if constexpr (NT > KTile) set_intra_block(PIPE_FIX, PartialsReady + LaneEventOffset);
    wait_intra_block(PIPE_FIX, OutputWritten);
    if constexpr (NT > KTile) wait_intra_block(PIPE_FIX, OutputWritten + LaneEventOffset);
    pipe_barrier(PIPE_ALL);
#elif defined(__DAV_VEC__)
    constexpr int SharedUb = PartialsUb + (MaxRoutes + M) * RowBytes;
    constexpr int PackedUb = SharedUb + MaxRows * RowBytes;
    static_assert(PackedUb + MaxRows * Cols * sizeof(bfloat16_t) <= 192 * 1024);
    using Row = Tile<TileType::Vec, float, 1, Cols>;
    using Output = Tile<TileType::Vec, float, MaxRows, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    using Packed = Tile<TileType::Vec, bfloat16_t, MaxRows, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
    stream_experts<NT>(p, col);
    const int lane = get_subblockid();
    if (NT == KTile && lane != 0) return;

    const int offset = col + lane * Cols;
    Output tile(p.rows);
    TASSIGN(tile, SharedUb);
    GM<float, DYNAMIC, Cols> shared(p.shared + offset, {p.rows, Cols}, {p.rows, p.width});
    TLOAD(tile, shared);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_intra_block(PIPE_V, PartialsReady);
    for (int row = 0; row < p.rows; ++row) {
        Row acc;
        TASSIGN(acc, SharedUb + row * RowBytes);
        // W13 applies route weights. Accumulate the resulting W2 rows in token top-k order.
        for (int choice = 0; choice < p.topk; ++choice) {
            const int index = p.reverse[row * RouteStride + choice];
            if (index >= 0) {
                const int part_row = row_offsets[index / M] + index % M;
                Row part;
                TASSIGN(part, PartialsUb + part_row * RowBytes);
                TADD(acc, acc, part);
            }
        }
    }
    Packed narrowed(p.rows);
    TASSIGN(narrowed, PackedUb);
    if (p.bf16_wire) TCVT(narrowed, tile, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (p.bf16_wire) {
        GM<bfloat16_t, DYNAMIC, Cols> out(reinterpret_cast<__gm__ bfloat16_t*>(p.out) + offset,
                                          {p.rows, Cols}, {p.rows, p.width});
        TSTORE(out, narrowed);
    } else {
        GM<float, DYNAMIC, Cols> out(p.out + offset, {p.rows, Cols}, {p.rows, p.width});
        TSTORE(out, tile);
    }
    set_intra_block(PIPE_MTE3, OutputWritten);
    pipe_barrier(PIPE_ALL);
#endif
}
}  // namespace

__aicore__ inline void w2_continuous_entry(__gm__ int64_t* args)
{
    auto* counts = data<int32_t>(args, 5);
    const int slots = args[11], packed_width = args[12];
    dcci(counts + slots, SINGLE_CACHE_LINE);
    DownProjection p{
        data<F>(args, 0), data<S>(args, 1), data<uint8_t>(args, 2), data<S>(args, 3),
        data<int32_t>(args, 4), counts, data<int32_t>(args, 6), data<float>(args, 7), data<float>(args, 8),
        static_cast<int>(args[9]), static_cast<int>(args[10]), static_cast<int>(args[13]),
        static_cast<int>(args[14]), counts[slots], args[15] != 0,
    };
    acquire_route_ids(p.ids, p.active);
    acquire_route_ids(p.counts, p.active);
#ifdef __DAV_VEC__
    acquire_route_ids(p.reverse, p.rows * RouteStride);
#endif
    // FIX writes an M16 tile. The next expert overwrites only the preceding tile's padding.
    int row_offsets[MaxRoutes];
    int live_rows = 0;
    for (int slot = 0; slot < p.active; ++slot) {
        row_offsets[slot] = live_rows;
        live_rows += p.counts[slot];
    }

    if (packed_width == 160) {
        project_panel<160>(p, get_block_idx(args) * packed_width, row_offsets);
        return;
    }

    const int band_panels = (packed_width + 255) / 256 + (packed_width % 256 == 192);
    const int panels = (p.width / packed_width) * band_panels;
    for (int panel = get_block_idx(args); panel < panels; panel += get_block_num(args)) {
        const int band = panel / band_panels;
        const int raw_col = (panel % band_panels) * 256;
        const int col = raw_col < packed_width ? raw_col : packed_width - 64;
        const int output_col = band * packed_width + col;
        const int width = panel_width(packed_width - col);
        if (width == 256) project_panel<256>(p, output_col, row_offsets);
        else if (width == 128) project_panel<128>(p, output_col, row_offsets);
    }
}
}  // namespace dsv41::mk2
