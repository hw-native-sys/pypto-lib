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
constexpr int Width = 20480;
constexpr int PanelColumns = 1024;
constexpr int Panels = Width / PanelColumns;
constexpr int PanelBytes = PanelColumns * sizeof(float);
using Panel = Tile<TileType::Vec, float, 1, PanelColumns>;
using Scalar = Tile<TileType::Vec, float, 1, 8>;
using Input = GlobalTensor<float, TileShape2D<float, 1, PanelColumns>, BaseShape2D<float, 1, Width>>;

__tf__ __aicore__ void square_sum(Scalar::TileDType __out__ dst, Panel::TileDType __in__ src)
{
    auto* input = (__ubuf__ float*)__cce_get_tile_ptr(src);
    auto* output = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        RegTensor<float> sum, alternate;
        vbr(sum, 0.0f);
        vbr(alternate, 0.0f);
        for (uint16_t offset = 0; offset < PanelColumns; offset += 128) {
            RegTensor<float> left, right;
            vlds(left, input, offset, NORM);
            vlds(right, input, offset + 64, NORM);
            vmula(sum, left, left, full, MODE_ZEROING);
            vmula(alternate, right, right, full, MODE_ZEROING);
        }
        vadd(sum, sum, alternate, full, MODE_ZEROING);
        vcadd(sum, sum, full, MODE_ZEROING);
        vsts(sum, output, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}

template <event_t Event>
__aicore__ inline void reduce_panel(Scalar& sum, Panel& panel, __gm__ float* output)
{
    wait_flag(PIPE_MTE2, PIPE_V, Event);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    ::pypto_direct::hc_stream_squares((__ubuf__ float*)panel.data(), (__ubuf__ float*)sum.data());
#else
    square_sum(sum.data(), panel.data());
#endif
    set_flag(PIPE_V, PIPE_MTE3, Event);
    wait_flag(PIPE_V, PIPE_MTE3, Event);
    pto_copy_ubuf_to_gm_align_v2(output, (__ubuf__ float*)sum.data(), 0, 1, sizeof(float), 0, 0, 32);
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* x = data<float>(args, 0);
    auto* squares = data<float>(args, 1);
    const int items = args[2] * Panels;
    const int workers = get_block_num(args);
    Panel first, second;
    Scalar sum0, sum1;
    TASSIGN(first, 0);
    TASSIGN(second, PanelBytes);
    TASSIGN(sum0, 2 * PanelBytes);
    TASSIGN(sum1, 2 * PanelBytes + 32);
    for (int item = get_block_idx(args); item < items; item += 2 * workers) {
        const int next = item + workers;
        Input first_gm(x + item * PanelColumns);
        TLOAD(first, first_gm);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (next < items) {
            Input second_gm(x + next * PanelColumns);
            TLOAD(second, second_gm);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        reduce_panel<EVENT_ID0>(sum0, first, squares + item);
        if (next < items) {
            reduce_panel<EVENT_ID1>(sum1, second, squares + next);
        }
        pipe_barrier(PIPE_ALL);
    }
#endif
}
