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

namespace mk1_stage_qnorm {
using namespace ::dsv41;



using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr uint16_t Width = 1280;
constexpr int PanelsPerBlock = Width / (KTile * 4);
constexpr int ChunkWidth = PanelsPerBlock * KTile;
constexpr int Chunks = Width / ChunkWidth;
using BfRow = Tile<TileType::Vec, bfloat16_t, 1, Width>;
using BfChunk = Tile<TileType::Vec, bfloat16_t, 1, ChunkWidth>;
using PayloadChunk = Tile<TileType::Vec, F, 1, ChunkWidth>;
using CodeRows = Tile<TileType::Vec, uint8_t, PanelsPerBlock, 32>;

__tf__ __aicore__ void normalize_query(
    BfChunk::TileDType __in__ gain_arg, BfRow::TileDType __in__ input_arg,
    BfChunk::TileDType __out__ normalized_arg, PayloadChunk::TileDType __out__ payload_arg,
    CodeRows::TileDType __out__ scale_arg, bool active, float eps, int start, bool store_bf16)
{
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gain_arg);
    auto* input = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input_arg);
    auto* normalized = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* scale = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scale_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg lower = pset_b32(PAT_VL32), upper;
        pnot(upper, lower, full);
        const MaskReg one_code = pset_b16(PAT_VL1);
        RegTensor<float> sums, inverse;
        RegTensor<int32_t> zero, max_code;
        vbr(zero, 0);
        vbr(max_code, 254);
        vbr(sums, 0.0f);
        #pragma unroll(4)
        for (uint16_t col = 0; col < Width; col += KTile) {
            RegTensor<float> value, squared;
            RegTensor<bfloat16_t> bf;
            vlds(bf, input, col, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vmul(squared, value, value, full, MODE_ZEROING);
            vadd(sums, sums, squared, full, MODE_ZEROING);
        }
        vcadd(sums, sums, full, MODE_ZEROING);
        vmuls(sums, sums, 1.0f / Width, full, MODE_ZEROING);
        vadds(sums, sums, eps, full, MODE_ZEROING);
        vsqrt(sums, sums, full, MODE_ZEROING);
        RegTensor<float> one;
        vbr(one, 1.0f);
        vdiv(inverse, one, sums, full, MODE_ZEROING);
        vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
#pragma unroll
        for (uint16_t col = 0; col < ChunkWidth; col += KTile) {
            RegTensor<float> value, weight;
            RegTensor<bfloat16_t> bf;
            vlds(bf, input + start, col, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vlds(bf, gain, col, UNPK_B16);
            vcvt(weight, bf, full, PART_EVEN);
            vmul(value, value, inverse, full, MODE_ZEROING);
            vmul(value, value, weight, full, MODE_ZEROING);
            vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            if (store_bf16) vsts(bf, normalized, col, PK_B32, full);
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
            vshls(second, second, 8u, full, MODE_ZEROING);
            vor(first, first, second, full);
            vsts((RegTensor<uint16_t>&)first, scale, col / KTile * 16, ONEPT_B16, one_code);
        }
    }
}

__aicore__ inline void pad_rows(__gm__ bfloat16_t* normalized, __gm__ F* payload, __gm__ uint8_t* scale,
                                int rows, int part, bool store_bf16 = true)
{
    constexpr int Parts = 2;
    constexpr int Panels = Width / KTile / Parts;
    const int first = rows + part * (M - rows) / Parts;
    const int end = rows + (part + 1) * (M - rows) / Parts;
    if (rows == M) return;
    constexpr int ScaleUb = M * Width * (sizeof(bfloat16_t) + sizeof(uint8_t));
    using Codes = Tile<TileType::Vec, uint8_t, Panels, 32>;
    Codes codes;
    TASSIGN(codes, ScaleUb);
    TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
    if (first < end) {
        using Bf = Tile<TileType::Vec, bfloat16_t, M, Width, BLayout::RowMajor, DYNAMIC, Width>;
        using Byte = Tile<TileType::Vec, uint8_t, M, Width, BLayout::RowMajor, DYNAMIC, Width>;
        using HShape = TileShape2D<bfloat16_t, DYNAMIC, Width>;
        using BShape = TileShape2D<uint8_t, DYNAMIC, Width>;
        Bf h(end - first);
        Byte bytes(end - first);
        TASSIGN(h, 0);
        TASSIGN(bytes, M * Width * sizeof(bfloat16_t));
        if (store_bf16) TEXPANDS(h, static_cast<bfloat16_t>(0.0f));
        TEXPANDS(bytes, static_cast<uint8_t>(0));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GlobalTensor<bfloat16_t, HShape, BaseShape2D<bfloat16_t, M, Width>> dst(
            normalized + first * Width, HShape(end - first, Width));
        GlobalTensor<uint8_t, BShape, BaseShape2D<uint8_t, M, Width>> fp8(
            reinterpret_cast<__gm__ uint8_t*>(payload) + first * Width, BShape(end - first, Width));
        if (store_bf16) TSTORE(dst, h);
        TSTORE(fp8, bytes);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    pto_copy_ubuf_to_gm_align_v2(scale + 2 * rows + part * Panels * 2 * M, (__ubuf__ uint8_t*)codes.data(),
                                 0, Panels, 2 * (M - rows), 0, 2 * M, 32);
}

}  // namespace
#endif

#if defined(__DAV_VEC__)
__aicore__ inline void stage_gain(mk1::StageArgs args)
{
    const int worker = get_block_idx(args);
    if (worker >= args[6] * Chunks) return;
    const int start = (worker % Chunks) * ChunkWidth;
    using Chunk = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, ChunkWidth>,
                               BaseShape2D<bfloat16_t, 1, ChunkWidth>>;
    BfChunk gain;
    TASSIGN(gain, Width * sizeof(bfloat16_t));
    Chunk source(mk1::data<bfloat16_t>(args, 1) + start);
    TLOAD(gain, source);
}
#endif

__aicore__ inline void run(mk1::StageArgs args, bool gain_ready = false, bool store_bf16 = true)
{
#ifdef __DAV_VEC__
    const int rows = args[6];
    const float eps = mk1::float_arg(args[7]);
    auto* counts = mk1::data<int32_t>(args, 2);
    dcci(counts, SINGLE_CACHE_LINE);
    const int active = counts[0];
    constexpr int InputUb = 0;
    constexpr int GainUb = InputUb + Width * sizeof(bfloat16_t);
    constexpr int OutputUb = GainUb + ChunkWidth * sizeof(bfloat16_t);
    constexpr int PayloadUb = OutputUb + Width * sizeof(bfloat16_t);
    constexpr int CodeUb = PayloadUb + Width * sizeof(F);
    using Row = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, Width>, BaseShape2D<bfloat16_t, 1, Width>>;
    using Chunk = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, ChunkWidth>,
                               BaseShape2D<bfloat16_t, 1, ChunkWidth>>;
    using Packed = GlobalTensor<F, TileShape2D<F, 1, ChunkWidth>, BaseShape2D<F, 1, ChunkWidth>>;
    BfRow source;
    BfChunk gain, result;
    PayloadChunk payload;
    CodeRows codes;
    TASSIGN(source, InputUb);
    TASSIGN(gain, GainUb);
    TASSIGN(result, OutputUb);
    TASSIGN(payload, PayloadUb);
    TASSIGN(codes, CodeUb);
    auto* norm = mk1::data<bfloat16_t>(args, 3);
    auto* fp8 = mk1::data<F>(args, 4);
    auto* scale = mk1::data<uint8_t>(args, 5);
    const int jobs = rows * Chunks;
    const int workers = get_block_num(args);
    for (int job = get_block_idx(args); job < jobs; job += workers) {
        if (job < rows * Chunks) {
            const int row = job / Chunks;
            const int start = job % Chunks * ChunkWidth;
            Row x(mk1::data<bfloat16_t>(args, 0) + row * Width);
            Chunk gamma(mk1::data<bfloat16_t>(args, 1) + start);
            TLOAD(source, x);
            if (!gain_ready || job != get_block_idx(args)) TLOAD(gain, gamma);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            normalize_query(gain.data(), source.data(), result.data(), payload.data(), codes.data(), row < active, eps,
                            start, store_bf16);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            Chunk dst(norm + row * Width + start);
            Packed encoded(fp8 + row * Width + start);
            if (store_bf16) TSTORE(dst, result);
            TSTORE(encoded, payload);
            pto_copy_ubuf_to_gm_align_v2(scale + start / KTile * 2 * M + 2 * row, (__ubuf__ uint8_t*)codes.data(),
                                         0, PanelsPerBlock, 2, 0, 2 * M, 32);
        } else {
            pad_rows(norm, fp8, scale, rows, job - rows * Chunks, store_bf16);
        }
        if (job + workers < rows * Chunks) {
            // The next active panel reuses its input and gain storage.
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        } else if (job + workers < jobs) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
#endif
}

}
