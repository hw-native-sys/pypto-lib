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

namespace mk1_stage_rope {
using namespace ::dsv41;


using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr int Dim = 512;
constexpr int Rope = 64;
template <typename T, int Width>
using Row = Tile<TileType::Vec, T, 1, Width>;

__tf__ __aicore__ inline void rotate(
    Row<bfloat16_t, Dim>::TileDType __out__ out, Row<bfloat16_t, Dim>::TileDType __in__ row,
    Row<float, Rope / 2>::TileDType __in__ cos_arg, Row<float, Rope / 2>::TileDType __in__ sin_arg,
    bool inverse)
{
    auto* data = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(row);
    auto* dst = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(out);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(cos_arg);
    auto* s = (__ubuf__ float*)__cce_get_tile_ptr(sin_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        uint32_t count = Rope / 2;
        MaskReg half = plt_b32(count, POST_UPDATE);
        RegTensor<bfloat16_t> raw;
        RegTensor<float> values, even, odd, cosv, sinv, a, b, real, imag, rotated, unused;
        vlds(raw, data, Dim - Rope, UNPK_B16);
        vcvt(values, raw, full, PART_EVEN);
        vlds(cosv, c, 0, NORM);
        vlds(sinv, s, 0, NORM);
        if (inverse) vmuls(sinv, sinv, -1.0f, half, MODE_ZEROING);
        vdintlv(even, odd, values, values);
        vmul(a, even, cosv, half, MODE_ZEROING);
        vmul(b, odd, sinv, half, MODE_ZEROING);
        vsub(real, a, b, half);
        vmul(a, even, sinv, half, MODE_ZEROING);
        vmul(b, odd, cosv, half, MODE_ZEROING);
        vadd(imag, a, b, half, MODE_ZEROING);
        vintlv(rotated, unused, real, imag);
        vcvt(raw, rotated, full, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(raw, dst, Dim - Rope, PK_B32, full);
    }
}
constexpr int RowBytes = Dim * sizeof(bfloat16_t);
constexpr int TableBytes = (Rope / 2) * sizeof(float);
constexpr int SlotBytes = RowBytes + 2 * TableBytes;
using GRow = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, Dim>, pto::Stride<1, 1, 1, 1, 1>>;
using GTable = GlobalTensor<float, Shape<1, 1, 1, 1, Rope / 2>, pto::Stride<1, 1, 1, 1, 1>>;

struct RopeSlot {
    Row<bfloat16_t, Dim> row;
    Row<float, Rope / 2> cosine, sine;

    __aicore__ void bind(int slot)
    {
        const int base = slot * SlotBytes;
        TASSIGN(row, base);
        TASSIGN(cosine, base + RowBytes);
        TASSIGN(sine, base + RowBytes + TableBytes);
    }

    __aicore__ void load(__gm__ bfloat16_t* source, __gm__ float* c, __gm__ float* s,
                         int item, int token, event_t event)
    {
        GRow input(source + item * Dim);
        GTable cos(c + token * (Rope / 2)), sin(s + token * (Rope / 2));
        TLOAD(row, input);
        TLOAD(cosine, cos);
        TLOAD(sine, sin);
        set_flag(PIPE_MTE2, PIPE_V, event);
    }
};
}  // namespace
#endif

__aicore__ inline void run(mk1::StageArgs args)
{
#ifdef __DAV_VEC__
    auto* source = mk1::data<bfloat16_t>(args, 0);
    auto* cosine = mk1::data<float>(args, 1);
    auto* sine = mk1::data<float>(args, 2);
    auto* output = mk1::data<bfloat16_t>(args, 3);
    int heads = args[4], rows = args[5];
    const int jobs = M * heads;
    const int first = get_block_idx(args);
    const int stride = get_block_num(args);
    const bool inverse = args[6] != 0;
    RopeSlot slot;
    for (int buffer = 0; buffer < 2; ++buffer) {
        const int item = first + buffer * stride;
        if (item < rows * heads) {
            slot.bind(buffer);
            slot.load(source, cosine, sine, item, item / heads, static_cast<event_t>(buffer));
        }
    }
    int iteration = 0;
    for (int item = first; item < jobs; item += stride, ++iteration) {
        const int buffer = iteration % 2;
        const auto event = static_cast<event_t>(buffer);
        slot.bind(buffer);
        if (item < rows * heads) {
            wait_flag(PIPE_MTE2, PIPE_V, event);
            rotate(slot.row.data(), slot.row.data(), slot.cosine.data(), slot.sine.data(), inverse);
        } else {
            if (iteration >= 2) wait_flag(PIPE_MTE3, PIPE_V, event);
            TEXPANDS(slot.row, static_cast<bfloat16_t>(0.0f));
        }
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        GRow dst(output + item * Dim);
        TSTORE(dst, slot.row);
        const int next = item + 2 * stride;
        if (next < rows * heads) {
            set_flag(PIPE_MTE3, PIPE_MTE2, event);
            wait_flag(PIPE_MTE3, PIPE_MTE2, event);
            slot.load(source, cosine, sine, next, next / heads, event);
        } else if (next < jobs) {
            set_flag(PIPE_MTE3, PIPE_V, event);
        }
    }
    pipe_barrier(PIPE_ALL);
#endif
}

}
