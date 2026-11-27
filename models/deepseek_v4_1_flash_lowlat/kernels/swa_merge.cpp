// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace pto;
using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr int Width = 512;
constexpr int StatsWidth = 16;
constexpr int WindowParts = 5;
constexpr int MaxParts = 32;

using StatTile = Tile<TileType::Vec, float, MaxParts, StatsWidth>;
using Scalars = Tile<TileType::Vec, float, 1, MaxParts>;
using FloatRow = Tile<TileType::Vec, float, 1, Width>;
using Output = Tile<TileType::Vec, bfloat16_t, 1, Width>;

template <typename T, int Cols>
using GlobalRow = GlobalTensor<T, TileShape2D<T, 1, Cols>, BaseShape2D<T, 1, Cols>>;

__aicore__ inline void load_stats(__gm__ float* base, int part_count, int stride, int local_offset)
{
    Tile<TileType::Vec, float, 1, StatsWidth> dst;
    for (int part = 0; part < part_count; ++part) {
        TASSIGN(dst, (local_offset + part) * StatsWidth * sizeof(float));
        GlobalRow<float, StatsWidth> src(base + part * stride);
        TLOAD(dst, src);
    }
}

__aicore__ inline __gm__ float* part_address(__gm__ float* window, __gm__ float* compressed, int part, int stride)
{
    return part < WindowParts ? window + part * stride : compressed + (part - WindowParts) * stride;
}

__aicore__ inline void merge_row(__gm__ int64_t* args, int item, int heads, int padded, int extra)
{
    const int row = item / heads, head = item % heads;
    auto* window = phase2_data<float>(args, 0) + (row * WindowParts * padded + head) * Width;
    auto* ws = phase2_data<float>(args, 1) + (row * WindowParts * padded + head) * StatsWidth;
    auto* compressed = phase2_data<float>(args, 2) + (row * extra * padded + head) * Width;
    auto* cs = phase2_data<float>(args, 3) + (row * extra * padded + head) * StatsWidth;
    auto* sink = phase2_data<float>(args, 4);
    auto* output = phase2_data<bfloat16_t>(args, 5) + item * Width;

    constexpr int ScalarUb = MaxParts * StatsWidth * sizeof(float);
    constexpr int PartUb = ScalarUb + 2 * MaxParts * sizeof(float);
    StatTile raw;
    Scalars factors, denom;
    FloatRow acc, parts[2];
    Output out;
    TASSIGN(raw, 0);
    TASSIGN(factors, ScalarUb);
    TASSIGN(denom, ScalarUb + MaxParts * sizeof(float));
    TASSIGN(acc, PartUb);
    TASSIGN(parts[0], PartUb + Width * sizeof(float));
    TASSIGN(parts[1], PartUb + 2 * Width * sizeof(float));
    TASSIGN(out, PartUb + 3 * Width * sizeof(float));
    load_stats(ws, WindowParts, padded * StatsWidth, 0);
    load_stats(cs, extra, padded * StatsWidth, WindowParts);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    int live[MaxParts];
    int count = 0;
    const float sink_score = sink[head];
    float common = sink_score;
    for (int part = 0; part < WindowParts + extra; ++part) {
        if (raw.GetValue(part * StatsWidth + 1) <= 0.0f) continue;
        const float maximum = raw.GetValue(part * StatsWidth);
        if (maximum > common) common = maximum;
        live[count++] = part;
    }
    for (int part = 0; part < MaxParts; ++part) factors.SetValue(part, 0.0f);
    factors.SetValue(0, sink_score - common);
    for (int i = 0; i < count; ++i)
        factors.SetValue(i + 1, raw.GetValue(live[i] * StatsWidth) - common);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    TEXP(factors, factors);
    TEXPANDS(acc, 0.0f);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    float total = factors.GetValue(0);
    for (int i = 0; i < count; ++i)
        total += factors.GetValue(i + 1) * raw.GetValue(live[i] * StatsWidth + 1);

    for (int slot = 0; slot < 2 && slot < count; ++slot) {
        GlobalRow<float, Width> gm(part_address(window, compressed, live[slot], padded * Width));
        TLOAD(parts[slot], gm);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
    }
    for (int step = 0; step < count; ++step) {
        const int slot = step % 2;
        const auto event = static_cast<event_t>(slot);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        TMULS(parts[slot], parts[slot], factors.GetValue(step + 1));
        TADD(acc, acc, parts[slot]);
        if (step + 2 < count) {
            set_flag(PIPE_V, PIPE_MTE2, event);
            wait_flag(PIPE_V, PIPE_MTE2, event);
            GlobalRow<float, Width> gm(part_address(window, compressed, live[step + 2], padded * Width));
            TLOAD(parts[slot], gm);
            set_flag(PIPE_MTE2, PIPE_V, event);
        }
    }
    TEXPANDS(denom, total);
    TRECIP(denom, denom);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    TMULS(acc, acc, denom.GetValue(0));
    TCVT(out, acc, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    GlobalRow<bfloat16_t, Width> result(output);
    TSTORE(result, out);
    pipe_barrier(PIPE_MTE3);
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    const int rows = args[6], heads = args[7], padded = args[8], extra = args[9];
    const int workers = get_block_num(args);
    for (int item = get_block_idx(args); item < rows * heads; item += workers)
        merge_row(args, item, heads, padded, extra);
#endif
}
