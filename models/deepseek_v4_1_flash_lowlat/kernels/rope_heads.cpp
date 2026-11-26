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
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* source = data<bfloat16_t>(args, 0);
    auto* cosine = data<float>(args, 1);
    auto* sine = data<float>(args, 2);
    auto* output = data<bfloat16_t>(args, 3);
    int heads = args[4], rows = args[5];
    Row<bfloat16_t, Dim> row;
    Row<float, Rope / 2> c, s;
    TASSIGN(row, 0);
    TASSIGN(c, 1024);
    TASSIGN(s, 1152);
    using GRow = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, Dim>, pto::Stride<1, 1, 1, 1, 1>>;
    using GTable = GlobalTensor<float, Shape<1, 1, 1, 1, Rope / 2>, pto::Stride<1, 1, 1, 1, 1>>;
    for (int item = get_block_idx(args); item < M * heads; item += get_block_num(args)) {
        int token = item / heads;
        if (token < rows) {
            GRow src(source + item * Dim);
            GTable cos(cosine + token * (Rope / 2)), sin(sine + token * (Rope / 2));
            TLOAD(row, src);
            TLOAD(c, cos);
            TLOAD(s, sin);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            rotate(row.data(), row.data(), c.data(), s.data(), args[6] != 0);
        } else {
            TEXPANDS(row, static_cast<bfloat16_t>(0.0f));
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GRow dst(output + item * Dim);
        TSTORE(dst, row);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
