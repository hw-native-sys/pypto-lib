// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "activation_mxfp8_m16.hpp"

using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
using Split = Tile<TileType::Vec, float, M, KTile, BLayout::RowMajor, DYNAMIC, KTile>;

__tf__ __aicore__ void finish(
    Split::TileDType __in__ low_arg, Split::TileDType __in__ high_arg,
    Vec64<F>::TileDType __out__ payload_arg, ScalePair::TileDType __out__ codes_arg, uint16_t rows)
{
    auto* low = (__ubuf__ float*)__cce_get_tile_ptr(low_arg);
    auto* high = (__ubuf__ float*)__cce_get_tile_ptr(high_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* codes = (__ubuf__ uint16_t*)__cce_get_tile_ptr(codes_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        const MaskReg one = pset_b16(PAT_VL1);
        MaskReg upper;
        pnot(upper, lower, full);
        RegTensor<int32_t> ceiling;
        vbr(ceiling, 254);
        for (uint16_t row = 0; row < M; ++row) {
            RegTensor<float> value;
            RegTensor<int32_t> exponent;
            vbr(value, 0.0f);
            vbr(exponent, ScaleOne);
            if (row < rows) {
                RegTensor<float> extra, magnitude, lo, hi, maximum;
                RegTensor<bfloat16_t> rounded;
                vlds(value, low, row * KTile, NORM);
                vlds(extra, high, row * KTile, NORM);
                vadd(value, value, extra, full, MODE_ZEROING);
                vcvt(rounded, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, rounded, full, PART_EVEN);
                vabs(magnitude, value, full);
                vcmax(lo, magnitude, lower);
                vcmax(hi, magnitude, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(maximum, lo, hi, lower);
                vshrs(exponent, (RegTensor<int32_t>&)maximum, 23, full, MODE_ZEROING);
                vadds(exponent, exponent, -8, full, MODE_ZEROING);
                vmaxs(exponent, exponent, 0, full, MODE_ZEROING);
                RegTensor<int32_t> reciprocal;
                vsub(reciprocal, ceiling, exponent, full);
                vshls(reciprocal, reciprocal, 23, full);
                MaskReg positive;
                vcmps_gt(positive, exponent, 0, full);
                vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
                vmaxs(value, value, -448.0f, full, MODE_ZEROING);
                vmins(value, value, 448.0f, full, MODE_ZEROING);
            }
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
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* partials = data<float>(args, 0);
    auto* active = data<int32_t>(args, 1);
    auto* output = data<F>(args, 2);
    auto* scales = data<uint8_t>(args, 3);
    const int n = args[4];
    dcci(active, SINGLE_CACHE_LINE);
    const int rows = active[0] < M ? active[0] : M;
    Split first(rows), second(rows);
    Vec64<F> fp;
    ScalePair code;
    TASSIGN(first, 0);
    TASSIGN(second, 4096);
    TASSIGN(fp, 8192);
    TASSIGN(code, 9216);
    using PartialShape = TileShape2D<float, DYNAMIC, KTile>;
    using PartialStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    using Partial = GlobalTensor<float, PartialShape, PartialStride>;
    using Output = GM<F, M, KTile>;
    for (int item = get_block_idx(args); item < n / KTile; item += get_block_num(args)) {
        const int col = item * KTile;
        if (rows > 0) {
            const PartialShape shape(rows, KTile);
            const PartialStride stride(1, 1, 1, n, 1);
            Partial low(partials + col, shape, stride);
            Partial high(partials + M * n + col, shape, stride);
            TLOAD(first, low);
            TLOAD(second, high);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        finish(first.data(), second.data(), fp.data(), code.data(), rows);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Output dst(output + col, typename Output::Shape(M, KTile), typename Output::Stride(M, n));
        GM<uint8_t, 1, M * Groups> code_dst(scales + col / Group * M);
        TSTORE(dst, fp);
        TSTORE(code_dst, code);
        if (item + get_block_num(args) < n / KTile) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
#endif
}
