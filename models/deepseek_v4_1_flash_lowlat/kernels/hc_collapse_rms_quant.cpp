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

constexpr int Streams = 4;
constexpr int Chunk = 1280;
using HcChunk = Tile<TileType::Vec, float, Streams, Chunk>;
using HcMix = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, Streams>;
using ChunkOutput = Tile<TileType::Vec, float, 1, Chunk>;
using LaneSums = Tile<TileType::Vec, float, 1, KTile>;

__tf__ __aicore__ void collapse_chunk(
    HcChunk::TileDType __in__ streams_arg, HcMix::TileDType __in__ mix_arg,
    ChunkOutput::TileDType __out__ out_arg, LaneSums::TileDType __in__ prior_arg,
    LaneSums::TileDType __out__ sum_arg, bool first)
{
    auto* streams = (__ubuf__ float*)__cce_get_tile_ptr(streams_arg);
    auto* mix = (__ubuf__ float*)__cce_get_tile_ptr(mix_arg);
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    auto* prior = (__ubuf__ float*)__cce_get_tile_ptr(prior_arg);
    auto* partial = (__ubuf__ float*)__cce_get_tile_ptr(sum_arg);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        RegTensor<float> m0, m1, m2, m3, sums;
        vlds(m0, mix, 0, BRC_B32);
        vlds(m1, mix, 1, BRC_B32);
        vlds(m2, mix, 2, BRC_B32);
        vlds(m3, mix, 3, BRC_B32);
        if (first) vbr(sums, 0.0f);
        else vlds(sums, prior, 0, NORM);
        for (uint16_t col = 0; col < Chunk; col += KTile) {
            RegTensor<float> x0, x1, x2, x3, value, squared;
            vlds(x0, streams, col, NORM);
            vlds(x1, streams, Chunk + col, NORM);
            vlds(x2, streams, 2 * Chunk + col, NORM);
            vlds(x3, streams, 3 * Chunk + col, NORM);
            vmul(x0, x0, m0, full, MODE_ZEROING);
            vmul(x1, x1, m1, full, MODE_ZEROING);
            vmul(x2, x2, m2, full, MODE_ZEROING);
            vmul(x3, x3, m3, full, MODE_ZEROING);
            vadd(x0, x0, x1, full, MODE_ZEROING);
            vadd(x2, x2, x3, full, MODE_ZEROING);
            vadd(value, x0, x2, full, MODE_ZEROING);
            vsts(value, out, col, NORM_B32, full);
            vmul(squared, value, value, full, MODE_ZEROING);
            vadd(sums, sums, squared, full, MODE_ZEROING);
        }
        vsts(sums, partial, 0, NORM_B32, full);
        mem_bar(VST_VLD);
    }
}

template <int Width, bool Collapse, bool Emit>
__tf__ __aicore__ void normalize_row(
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __in__ gain_arg,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __in__ input_arg,
    typename Tile<TileType::Vec, float, 1, Width>::TileDType __in__ collapsed_arg,
    typename Tile<TileType::Vec, float, 1, Width>::TileDType __out__ scratch_arg,
    LaneSums::TileDType __in__ lane_sums,
    typename Tile<TileType::Vec, bfloat16_t, 1, Width>::TileDType __out__ normalized_arg,
    typename Tile<TileType::Vec, F, 1, Width>::TileDType __out__ payload_arg,
    typename Tile<TileType::Vec, uint8_t, Width / KTile, 32>::TileDType __out__ scale_arg,
    bool active, float eps)
{
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gain_arg);
    auto* input = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input_arg);
    auto* collapsed = (__ubuf__ float*)__cce_get_tile_ptr(collapsed_arg);
    auto* scratch = (__ubuf__ float*)__cce_get_tile_ptr(scratch_arg);
    auto* partial = (__ubuf__ float*)__cce_get_tile_ptr(lane_sums);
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
        if constexpr (Collapse) {
            vlds(sums, partial, 0, NORM);
        } else {
            vbr(sums, 0.0f);
            for (uint16_t col = 0; col < Width; col += KTile) {
                RegTensor<float> value, squared;
                RegTensor<bfloat16_t> bf;
                vlds(bf, input, col, UNPK_B16);
                vcvt(value, bf, full, PART_EVEN);
                vsts(value, scratch, col, NORM_B32, full);
                vmul(squared, value, value, full, MODE_ZEROING);
                vadd(sums, sums, squared, full, MODE_ZEROING);
            }
            mem_bar(VST_VLD);
        }
        vcadd(sums, sums, full, MODE_ZEROING);
        vmuls(sums, sums, 1.0f / Width, full, MODE_ZEROING);
        vadds(sums, sums, eps, full, MODE_ZEROING);
        vsqrt(sums, sums, full, MODE_ZEROING);
        RegTensor<float> one;
        vbr(one, 1.0f);
        vdiv(inverse, one, sums, full, MODE_ZEROING);
        vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
        for (uint16_t col = 0; col < Width; col += KTile) {
            RegTensor<float> value, weight;
            RegTensor<bfloat16_t> bf;
            if constexpr (Collapse) vlds(value, collapsed, col, NORM);
            else vlds(value, scratch, col, NORM);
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
                vshls(second, second, 8u, full, MODE_ZEROING);
                vor(first, first, second, full);
                vsts((RegTensor<uint16_t>&)first, scale, col / KTile * 16, ONEPT_B16, one_code);
            }
        }
    }
}

template <int Width, bool Collapse, bool Emit>
__aicore__ void run(__gm__ int64_t* args)
{
    constexpr int GroupsPerRow = Width / KTile;
    constexpr int StreamBytes = 4 * Width * sizeof(float);
    constexpr int GainOffset = StreamBytes;
    constexpr int InputOffset = GainOffset + Width * sizeof(bfloat16_t);
    constexpr int MixOffset = InputOffset + Width * sizeof(bfloat16_t);
    constexpr int SumOffset = MixOffset + 32;
    constexpr int ScratchOffset = SumOffset + KTile * sizeof(float);
    constexpr int NormOffset = ScratchOffset + Width * sizeof(float);
    constexpr int PayloadOffset = NormOffset + Width * sizeof(bfloat16_t);
    constexpr int ScaleOffset = PayloadOffset + Width * sizeof(F);
    static_assert(ScaleOffset + GroupsPerRow * 32 <= 256 * 1024);

    auto* source = data<uint8_t>(args, 0);
    auto* incoming = data<float>(args, 1);
    auto* norm = data<bfloat16_t>(args, 2);
    auto* counts = data<int32_t>(args, 3);
    auto* norm_out = data<bfloat16_t>(args, 4);
    auto* payload_out = data<F>(args, 5);
    auto* scales_out = data<uint8_t>(args, 6);
    const int rows = args[8];
    const float eps = *reinterpret_cast<__gm__ float*>(&args[11]);
    int count = rows;
    if constexpr (Emit) {
        dcci(counts, SINGLE_CACHE_LINE);
        count = counts[0];
    }
    Tile<TileType::Vec, bfloat16_t, 1, Width> gain, input, normalized;
    HcMix mix;
    LaneSums sum;
    Tile<TileType::Vec, float, 1, Width> scratch;
    Tile<TileType::Vec, F, 1, Width> payload;
    Tile<TileType::Vec, uint8_t, GroupsPerRow, 32> scales;
    TASSIGN(gain, GainOffset);
    TASSIGN(input, InputOffset);
    TASSIGN(mix, MixOffset);
    TASSIGN(sum, SumOffset);
    TASSIGN(scratch, ScratchOffset);
    TASSIGN(normalized, NormOffset);
    TASSIGN(payload, PayloadOffset);
    TASSIGN(scales, ScaleOffset);
    using Row = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, Width>, pto::Stride<Width, Width, Width, Width, 1>>;
    using Payload = GlobalTensor<F, Shape<1, 1, 1, 1, Width>, pto::Stride<Width, Width, Width, Width, 1>>;
    using HcSource = GlobalTensor<float, Shape<1, 1, 1, Streams, Chunk>, pto::Stride<1, 1, 1, Width, 1>>;
    using Mix = GlobalTensor<float, Shape<1, 1, 1, 1, 4>, pto::Stride<4, 4, 4, 4, 1>>;
    for (int row = get_block_idx(args); row < M; row += get_block_num(args)) {
        if (row < rows) {
            Row gamma(norm);
            if constexpr (Collapse) {
                constexpr int Chunks = Width / Chunk;
                constexpr int ChunkBytes = Streams * Chunk * sizeof(float);
                auto* row_start = reinterpret_cast<__gm__ float*>(source) + row * Streams * Width;
                Mix coef(incoming + row * Streams);
                TLOAD(mix, coef);
                for (int chunk = 0; chunk < Chunks; ++chunk) {
                    HcChunk tile;
                    TASSIGN(tile, chunk * ChunkBytes);
                    HcSource x(row_start + chunk * Chunk);
                    TLOAD(tile, x);
                    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(chunk));
                }
                TLOAD(gain, gamma);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                for (int chunk = 0; chunk < Chunks; ++chunk) {
                    HcChunk tile;
                    ChunkOutput collapsed;
                    TASSIGN(tile, chunk * ChunkBytes);
                    TASSIGN(collapsed, ScratchOffset + chunk * Chunk * sizeof(float));
                    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(chunk));
                    collapse_chunk(tile.data(), mix.data(), collapsed.data(), sum.data(), sum.data(), chunk == 0);
#if defined(DSPARK_RESIDENT_PYPTO_LEAVES) && defined(DSPARK_RESIDENT_LM_RMS)
                    if constexpr (!Emit && Width == 5120) {
                        // The next chunk or generated LM RMS reads the same UB partials.
                        PtoSetWaitFlag<PIPE_V, PIPE_S>();
                    }
#endif
                }
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            } else {
                Row x(reinterpret_cast<__gm__ bfloat16_t*>(source) + row * Width);
                TLOAD(input, x);
                TLOAD(gain, gamma);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
#if defined(DSPARK_RESIDENT_PYPTO_LEAVES) && defined(DSPARK_RESIDENT_LM_RMS)
            if constexpr (Collapse && !Emit && Width == 5120) {
                ::pypto_direct::lm_head_rms((__ubuf__ float*)sum.data(), (__ubuf__ float*)scratch.data(),
                                           (__ubuf__ bfloat16_t*)gain.data(), (__ubuf__ bfloat16_t*)normalized.data(),
                                           eps);
            } else
#endif
            {
                normalize_row<Width, Collapse, Emit>(gain.data(), input.data(), scratch.data(), scratch.data(),
                                                     sum.data(), normalized.data(), payload.data(), scales.data(),
                                                     row < count, eps);
            }
        } else {
            TEXPANDS(normalized, static_cast<bfloat16_t>(0));
            if constexpr (Emit) {
                Tile<TileType::Vec, uint8_t, 1, Width> zero_payload;
                TASSIGN(zero_payload, PayloadOffset);
                TEXPANDS(zero_payload, static_cast<uint8_t>(0));
                if (row == rows) TEXPANDS(scales, static_cast<uint8_t>(ScaleOne));
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Row norm_row(norm_out + row * Width);
        TSTORE(norm_row, normalized);
        if constexpr (Emit) {
            Payload dst(payload_out + row * Width);
            TSTORE(dst, payload);
            // Each live row owns two bytes in every MX_A_ZZ panel. The
            // first padding row fills the entire contiguous padding tail.
            if (row <= rows) {
                const int scale_bytes = row < rows ? 2 : 2 * (M - rows);
                pto_copy_ubuf_to_gm_align_v2(scales_out + 2 * row, (__ubuf__ uint8_t*)scales.data(),
                                             0, GroupsPerRow, scale_bytes, 0, 2 * M, 32);
            }
        }
        if (row + get_block_num(args) < M) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_ALL);
}

}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    if (args[9] == 0) run<1280, false, true>(args);
    else if (args[10] != 0) run<5120, true, true>(args);
    else run<5120, true, false>(args);
#endif
}
