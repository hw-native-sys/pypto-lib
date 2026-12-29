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

#ifdef __DAV_VEC__
namespace {
constexpr uint16_t Width = 1280;
constexpr int Panels = Width / KTile;
using GainTile = Tile<TileType::Vec, bfloat16_t, 1, KTile>;
using InputRows = Tile<TileType::Vec, bfloat16_t, M, Width, BLayout::RowMajor, DYNAMIC, Width>;
constexpr int InverseGroup = 11;
constexpr int RecordWidth = 8;
constexpr int SharedRows = 8;
using InverseRecord = Tile<TileType::Vec, float, 1, RecordWidth>;
using InverseRows = Tile<TileType::Vec, float, SharedRows, RecordWidth>;
using InverseGM = GlobalTensor<float, TileShape2D<float, SharedRows, RecordWidth>,
                               BaseShape2D<float, SharedRows, RecordWidth>>;
using InputBuf = Tile<TileType::Vec, bfloat16_t, M, Width>;
using NormTile = Tile<TileType::Vec, bfloat16_t, M, KTile>;
using PayloadTile = Tile<TileType::Vec, F, M, KTile>;
using PayloadBytes = Tile<TileType::Vec, uint8_t, M, KTile>;
using CodeTile = Tile<TileType::Vec, uint8_t, 1, 2 * M>;

constexpr int GainUb = 0;
constexpr int InputUb = 256;
constexpr int InverseUb = InputUb + M * KTile * sizeof(bfloat16_t);
constexpr int NormUb = InputUb + M * Width * sizeof(bfloat16_t);
constexpr int PayloadUb = NormUb + M * KTile * sizeof(bfloat16_t);
constexpr int CodeUb = PayloadUb + M * KTile * sizeof(F);
static_assert(CodeUb + 2 * M <= 192 * 1024);

__tf__ __aicore__ void inverse_record(InputBuf::TileDType __in__ input_arg,
                                     InverseRecord::TileDType __out__ output_arg, float eps)
{
    auto* row_in = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input_arg);
    auto* result = (__ubuf__ float*)__cce_get_tile_ptr(output_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        RegTensor<float> sums, inverse, one;
        vbr(one, 1.0f);
        vbr(sums, 0.0f);
        #pragma unroll(4)
        for (uint16_t col = 0; col < Width; col += KTile) {
            RegTensor<float> value, squared;
            RegTensor<bfloat16_t> bf;
            vlds(bf, row_in, col, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vmul(squared, value, value, full, MODE_ZEROING);
            vadd(sums, sums, squared, full, MODE_ZEROING);
        }
        vcadd(sums, sums, full, MODE_ZEROING);
        vmuls(sums, sums, 1.0f / Width, full, MODE_ZEROING);
        vadds(sums, sums, eps, full, MODE_ZEROING);
        vsqrt(sums, sums, full, MODE_ZEROING);
        vdiv(inverse, one, sums, full, MODE_ZEROING);
        vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
        vsts(inverse, result, 0, NORM_B32, pset_b32(PAT_VL8));
    }
}

constexpr int InverseSplit = 1024;
using InverseSums = Tile<TileType::Vec, float, 1, KTile>;

template <bool Final>
__tf__ __aicore__ void inverse_slice(InputBuf::TileDType __in__ input_arg,
    InverseSums::TileDType pending_arg, InverseRecord::TileDType __out__ output_arg, float eps)
{
    auto* input = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input_arg);
    auto* pending = (__ubuf__ float*)__cce_get_tile_ptr(pending_arg);
    auto* output = (__ubuf__ float*)__cce_get_tile_ptr(output_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        RegTensor<float> sums;
        if constexpr (Final) {
            mem_bar(VST_VLD);
            vlds(sums, pending, 0, NORM);
        } else {
            vbr(sums, 0.0f);
        }
        constexpr uint16_t First = Final ? InverseSplit : 0;
        constexpr uint16_t Last = Final ? Width : InverseSplit;
        #pragma unroll(4)
        for (uint16_t col = First; col < Last; col += KTile) {
            RegTensor<bfloat16_t> bf;
            RegTensor<float> value, square;
            vlds(bf, input, col, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vmul(square, value, value, full, MODE_ZEROING);
            vadd(sums, sums, square, full, MODE_ZEROING);
        }
        if constexpr (Final) {
            RegTensor<float> one, inverse;
            vbr(one, 1.0f);
            vcadd(sums, sums, full, MODE_ZEROING);
            vmuls(sums, sums, 1.0f / Width, full, MODE_ZEROING);
            vadds(sums, sums, eps, full, MODE_ZEROING);
            vsqrt(sums, sums, full, MODE_ZEROING);
            vdiv(inverse, one, sums, full, MODE_ZEROING);
            vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
            vsts(inverse, output, 0, NORM_B32, pset_b32(PAT_VL8));
        } else {
            vsts(sums, pending, 0, NORM_B32, full);
        }
    }
}

template <bool Shared = false>
__tf__ __aicore__ void normalize_panel64(
    GainTile::TileDType __in__ gain_arg, InputBuf::TileDType __in__ input_arg,
    NormTile::TileDType __out__ normalized_arg, PayloadTile::TileDType __out__ payload_arg,
    CodeTile::TileDType __out__ scale_arg, uint16_t rows, uint16_t active, float eps,
    uint16_t start, bool store_bf16, InverseRows::TileDType __in__ inverse_arg)
{
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gain_arg);
    auto* input = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(input_arg);
    auto* normalized = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized_arg);
    auto* inverses = (__ubuf__ float*)__cce_get_tile_ptr(inverse_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* scale = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scale_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const MaskReg one_code = pset_b16(PAT_VL1);
        RegTensor<int32_t> max_code;
        vbr(max_code, 254);
        RegTensor<float> one, weight;
        vbr(one, 1.0f);
        {
            RegTensor<bfloat16_t> gbf;
            vlds(gbf, gain, 0, UNPK_B16);
            vcvt(weight, gbf, full, PART_EVEN);
        }
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<float> sums, inverse;
            auto* row_in = input + row * (Shared ? KTile : Width);
            if constexpr (Shared) {
                vlds(inverse, inverses, row * RecordWidth, NORM);
                vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
            } else {
                vbr(sums, 0.0f);
                #pragma unroll(4)
                for (uint16_t col = 0; col < Width; col += KTile) {
                    RegTensor<float> value, squared;
                    RegTensor<bfloat16_t> bf;
                    vlds(bf, row_in, col, UNPK_B16);
                    vcvt(value, bf, full, PART_EVEN);
                    vmul(squared, value, value, full, MODE_ZEROING);
                    vadd(sums, sums, squared, full, MODE_ZEROING);
                }
                vcadd(sums, sums, full, MODE_ZEROING);
                vmuls(sums, sums, 1.0f / Width, full, MODE_ZEROING);
                vadds(sums, sums, eps, full, MODE_ZEROING);
                vsqrt(sums, sums, full, MODE_ZEROING);
                vdiv(inverse, one, sums, full, MODE_ZEROING);
                vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
            }

            RegTensor<bfloat16_t> bf;
            RegTensor<float> value;
            vlds(bf, row_in + start, 0, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vmul(value, value, inverse, full, MODE_ZEROING);
            vmul(value, value, weight, full, MODE_ZEROING);
            vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            if (store_bf16) vsts(bf, normalized, row * KTile, PK_B32, full);

            if (row < active) {
                vcvt(value, bf, full, PART_EVEN);
                RegTensor<float> abs_value, lo, hi, max_value, scale_input;
                vabs(abs_value, value, full);
                vcmax(lo, abs_value, lower);
                vcmax(hi, abs_value, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(max_value, lo, hi, lower);
                vmaxs(scale_input, max_value, 1.0e-4f, full, MODE_ZEROING);
                vmuls(scale_input, scale_input, 1.0f / 448.0f, full, MODE_ZEROING);
                RegTensor<int32_t> exponent, reciprocal;
                vadds(exponent, (RegTensor<int32_t>&)scale_input, 8388607, full, MODE_ZEROING);
                vshrs(exponent, exponent, 23, full, MODE_ZEROING);
                vsub(reciprocal, max_code, exponent, full);
                vshls(reciprocal, reciprocal, 23, full);
                MaskReg positive;
                vcmps_gt(positive, exponent, 0, full);
                vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
                vmaxs(value, value, -448.0f, full, MODE_ZEROING);
                vmins(value, value, 448.0f, full, MODE_ZEROING);
                vector_f8e4m3 fp8;
                vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
                vsts((vector_u8&)fp8, payload, row * KTile, PK4_B32, full);
                RegTensor<uint32_t> first, second;
                vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
                vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
                vshls(second, second, 8u, full, MODE_ZEROING);
                vor(first, first, second, full);
                vsts((RegTensor<uint16_t>&)first, scale, row, ONEPT_B16, one_code);
            }
        }
    }
}

using DraftRaw = Tile<TileType::Vec, bfloat16_t, 1, Width>;
using DraftPayload = Tile<TileType::Vec, uint8_t, 1, Width>;
using DraftCodes = Tile<TileType::Vec, uint16_t, Panels, 16>;

__tf__ __aicore__ inline void encode_draft_row(DraftRaw::TileDType __in__ raw,
    DraftRaw::TileDType __in__ gamma, InverseRecord::TileDType __in__ recip,
    DraftRaw::TileDType __out__ norm, DraftPayload::TileDType __out__ payload,
    DraftCodes::TileDType __out__ codes)
{
    auto* x = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(raw);
    auto* g = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gamma);
    auto* inv = (__ubuf__ float*)__cce_get_tile_ptr(recip);
    auto* y = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(norm);
    auto* q = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload);
    auto* s = (__ubuf__ uint16_t*)__cce_get_tile_ptr(codes);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto lower = pset_b32(PAT_VL32);
        const auto one_code = pset_b16(PAT_VL1);
        MaskReg upper;
        pnot(upper, lower, full);
        RegTensor<float> inverse;
        RegTensor<int32_t> max_code;
        vbr(max_code, 254);
        mem_bar(VST_VLD);
        vlds(inverse, inv, 0, BRC_B32);
        for (uint16_t panel = 0; panel < Panels; ++panel) {
            const uint16_t col = panel * KTile;
            RegTensor<bfloat16_t> bf, gain;
            RegTensor<float> value, weight;
            vlds(bf, x, col, UNPK_B16);
            vlds(gain, g, col, UNPK_B16);
            vcvt(value, bf, full, PART_EVEN);
            vcvt(weight, gain, full, PART_EVEN);
            vmul(value, value, inverse, full, MODE_ZEROING);
            vmul(value, value, weight, full, MODE_ZEROING);
            vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, y, col, PK_B32, full);
            vcvt(value, bf, full, PART_EVEN);
            RegTensor<float> abs_value, lo, hi, max_value, scale_input;
            vabs(abs_value, value, full);
            vcmax(lo, abs_value, lower);
            vcmax(hi, abs_value, upper);
            vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
            vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
            vsel(max_value, lo, hi, lower);
            vmaxs(scale_input, max_value, 1.0e-4f, full, MODE_ZEROING);
            vmuls(scale_input, scale_input, 1.0f / 448.0f, full, MODE_ZEROING);
            RegTensor<int32_t> exponent, reciprocal;
            vadds(exponent, (RegTensor<int32_t>&)scale_input, 8388607, full, MODE_ZEROING);
            vshrs(exponent, exponent, 23, full, MODE_ZEROING);
            vsub(reciprocal, max_code, exponent, full);
            vshls(reciprocal, reciprocal, 23, full);
            MaskReg positive;
            vcmps_gt(positive, exponent, 0, full);
            vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
            vmaxs(value, value, -448.0f, full, MODE_ZEROING);
            vmins(value, value, 448.0f, full, MODE_ZEROING);
            vector_f8e4m3 fp8;
            vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8&)fp8, q, col, PK4_B32, full);
            RegTensor<uint32_t> first, second;
            vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
            vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
            vshls(second, second, 8u, full, MODE_ZEROING);
            vor(first, first, second, full);
            vsts((RegTensor<uint16_t>&)first, s, panel * 16, ONEPT_B16, one_code);
        }
    }
}

}  // namespace
#endif

#if defined(__DAV_VEC__)
__aicore__ __attribute__((noinline)) inline void run_draft_row(mk1::StageArgs args, int row, int head_ready, int tail_ready)
{
    constexpr int RawUb = 0, GammaUb = 2560, BfUb = 5120, InverseUb = 7680;
    constexpr int FpUb = 7712, ScalesUb = 8992, ZeroUb = 9632, NeutralUb = 10912;
    constexpr int HeadCols = 1024, TailCols = Width - HeadCols;
    static_assert(NeutralUb + Panels * 32 <= 12 * 1024);
    using BfGM = GM<bfloat16_t, 1, Width>;
    using FpGM = GM<uint8_t, 1, Width>;
    DraftRaw source, gain, output;
    InputBuf wide_source;
    InverseRecord inverse;
    DraftPayload fp8, zero;
    DraftCodes codes, neutral;
    TASSIGN(source, RawUb);
    TASSIGN(wide_source, RawUb);
    TASSIGN(gain, GammaUb);
    TASSIGN(output, BfUb);
    TASSIGN(inverse, InverseUb);
    TASSIGN(fp8, FpUb);
    TASSIGN(codes, ScalesUb);
    TASSIGN(zero, ZeroUb);
    TASSIGN(neutral, NeutralUb);
    auto* counts = mk1::data<int32_t>(args, 2);
    auto* raw = mk1::data<bfloat16_t>(args, 0) + row * Width;
    auto* payload = mk1::data<uint8_t>(args, 4);
    auto* scales = mk1::data<uint8_t>(args, 5);
    TEXPANDS(zero, uint8_t{0});
    TEXPANDS(neutral, uint16_t{0x7f7f});
    BfGM gamma(mk1::data<bfloat16_t>(args, 1));
    TLOAD(gain, gamma);
    wait_intra_block(PIPE_MTE2, head_ready);
    GM<bfloat16_t, 1, HeadCols> head_src(raw);
    Tile<TileType::Vec, bfloat16_t, 1, HeadCols> head;
    TASSIGN(head, RawUb);
    TLOAD(head, head_src);
    wait_intra_block(PIPE_MTE2, tail_ready);
    GM<bfloat16_t, 1, TailCols> tail_src(raw + HeadCols);
    Tile<TileType::Vec, bfloat16_t, 1, TailCols> tail;
    TASSIGN(tail, RawUb + HeadCols * sizeof(bfloat16_t));
    TLOAD(tail, tail_src);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    inverse_record(wide_source.data(), inverse.data(), mk1::float_arg(args[7]));
    encode_draft_row(source.data(), gain.data(), inverse.data(), output.data(), fp8.data(), codes.data());
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    const bool active = row < static_cast<int>(__builtin_cce_ld_dev(counts, 0));
    BfGM norm(mk1::data<bfloat16_t>(args, 3) + row * Width);
    TSTORE(norm, output);
    FpGM live(payload + row * Width);
    FpGM pad(payload + (row + SharedRows) * Width);
    if (active) TSTORE(live, fp8);
    else TSTORE(live, zero);
    TSTORE(pad, zero);
    auto* code_source = reinterpret_cast<__ubuf__ uint8_t*>(active ? codes.data() : neutral.data());
    pto_copy_ubuf_to_gm_align_v2(scales + row * 2, code_source, 0, Panels, 2, 0, 32, 32);
    pto_copy_ubuf_to_gm_align_v2(scales + (row + SharedRows) * 2,
        reinterpret_cast<__ubuf__ uint8_t*>(neutral.data()), 0, Panels, 2, 0, 32, 32);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}

__aicore__ __attribute__((noinline)) inline void write_inverse(
    __gm__ bfloat16_t* raw, __gm__ float* scratch, int row, float eps)
{
    using RawTile = Tile<TileType::Vec, bfloat16_t, 1, Width>;
    using RawGM = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, Width>,
                               BaseShape2D<bfloat16_t, 1, Width>>;
    using RecordGM = GlobalTensor<float, TileShape2D<float, 1, RecordWidth>,
                                  BaseShape2D<float, 1, RecordWidth>>;
    RawTile source;
    InputBuf source_view;
    InverseRecord result;
    TASSIGN(source, InputUb);
    TASSIGN(source_view, InputUb);
    TASSIGN(result, InputUb + Width * sizeof(bfloat16_t));
    RawGM mem(raw + row * Width);
    TLOAD(source, mem);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    inverse_record(source_view.data(), result.data(), eps);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    RecordGM dst(scratch + row * RecordWidth);
    TSTORE(dst, result);
}

__aicore__ __attribute__((noinline)) inline void write_inverse_split(
    __gm__ bfloat16_t* raw, __gm__ float* scratch, int row, float eps, int lower, int upper)
{
    using Body = Tile<TileType::Vec, bfloat16_t, 1, InverseSplit>;
    using Tail = Tile<TileType::Vec, bfloat16_t, 1, Width - InverseSplit>;
    using BodyGM = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, InverseSplit>,
                                BaseShape2D<bfloat16_t, 1, InverseSplit>>;
    using TailGM = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, Width - InverseSplit>,
                                BaseShape2D<bfloat16_t, 1, Width - InverseSplit>>;
    using RecordGM = GlobalTensor<float, TileShape2D<float, 1, RecordWidth>,
                                  BaseShape2D<float, 1, RecordWidth>>;
    Body body;
    Tail tail;
    InputBuf input;
    InverseSums partial;
    InverseRecord result;
    TASSIGN(body, InputUb);
    TASSIGN(tail, InputUb + InverseSplit * sizeof(bfloat16_t));
    TASSIGN(input, InputUb);
    TASSIGN(partial, InputUb + Width * sizeof(bfloat16_t));
    TASSIGN(result, InputUb + Width * sizeof(bfloat16_t) + KTile * sizeof(float));
    BodyGM body_gm(raw + row * Width);
    TailGM tail_gm(raw + row * Width + InverseSplit);
    wait_intra_block(PIPE_MTE2, lower);
    TLOAD(body, body_gm);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_intra_block(PIPE_MTE2, upper);
    TLOAD(tail, tail_gm);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    inverse_slice<false>(input.data(), partial.data(), result.data(), eps);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    inverse_slice<true>(input.data(), partial.data(), result.data(), eps);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    RecordGM dst(scratch + row * RecordWidth);
    TSTORE(dst, result);
}

__aicore__ inline void pad_rows(__gm__ bfloat16_t*, __gm__ F*, __gm__ uint8_t*,
                                int, int, bool = true)
{
    // All 16 rows (live + padding) are written contiguously per 64-col panel in run().
}

__aicore__ inline void stage_gain(mk1::StageArgs args)
{
    const int worker = get_block_idx(args);
    if (worker >= Panels) return;
    const int start = worker * KTile;
    using GainGM = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, KTile>,
                                BaseShape2D<bfloat16_t, 1, KTile>>;
    GainTile gain;
    TASSIGN(gain, GainUb);
    GainGM source(mk1::data<bfloat16_t>(args, 1) + start);
    TLOAD(gain, source);
}
#endif

template <bool Shared = false, bool LocalQa = false>
__aicore__ __attribute__((noinline)) void run(mk1::StageArgs args, bool gain_ready = false,
                                             bool store_bf16 = true, __gm__ float* inverse_scratch = nullptr)
{
#ifdef __DAV_VEC__
    const int rows = Shared ? SharedRows : args[6];
    const float eps = mk1::float_arg(args[7]);
    auto* counts = mk1::data<int32_t>(args, 2);
    dcci(counts, SINGLE_CACHE_LINE);
    const int active = counts[0] < rows ? counts[0] : rows;
    const int worker = get_block_idx(args);
    const int workers = Shared ? Panels : get_block_num(args);
    if (worker >= Panels) return;

    auto* src_ptr = mk1::data<bfloat16_t>(args, 0);
    auto* gamma_ptr = mk1::data<bfloat16_t>(args, 1);
    auto* norm = mk1::data<bfloat16_t>(args, 3);
    auto* fp8 = mk1::data<F>(args, 4);
    auto* scale = mk1::data<uint8_t>(args, 5);

    InputRows input_rows(rows);
    InputBuf input_buf;
    InverseRows inverses;
    TASSIGN(inverses, InverseUb);
    GainTile gain;
    NormTile norm_tile;
    PayloadTile payload_tile;
    PayloadBytes payload_bytes;
    CodeTile code_tile;
    TASSIGN(input_rows, InputUb);
    TASSIGN(input_buf, LocalQa ? mk1::QaPanelUb : InputUb);
    TASSIGN(gain, GainUb);
    TASSIGN(norm_tile, NormUb);
    TASSIGN(payload_tile, PayloadUb);
    TASSIGN(payload_bytes, PayloadUb);
    TASSIGN(code_tile, CodeUb);

    using InShape = TileShape2D<bfloat16_t, DYNAMIC, Width>;
    using InStride = BaseShape2D<bfloat16_t, DYNAMIC, Width>;
    GlobalTensor<bfloat16_t, InShape, InStride> x_gm(src_ptr, InShape(rows, Width), InStride(rows, Width));
    if constexpr (!Shared) TLOAD(input_rows, x_gm);

    // The replay uses exactly one panel per worker after exchanging the
    // row inverses. Keep the original multi-panel dispatch for other callers.
    #pragma clang loop unroll(disable)
    for (int panel = worker; panel < Panels; panel += workers) {
        const int start = panel * KTile;
        if (!gain_ready || panel != worker) {
            using GainGM = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, KTile>,
                                        BaseShape2D<bfloat16_t, 1, KTile>>;
            GainGM gamma_gm(gamma_ptr + start);
            TLOAD(gain, gamma_gm);
        }
        if (store_bf16) TEXPANDS(norm_tile, static_cast<bfloat16_t>(0.0f));
        TEXPANDS(payload_bytes, static_cast<uint8_t>(0));
        TEXPANDS(code_tile, static_cast<uint8_t>(ScaleOne));
        if constexpr (Shared) {
            using PanelTile = Tile<TileType::Vec, bfloat16_t, M, KTile, BLayout::RowMajor, DYNAMIC, KTile>;
            using PanelGM = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, DYNAMIC, KTile>,
                                         BaseShape2D<bfloat16_t, DYNAMIC, Width>>;
            PanelTile panel_rows(rows);
            TASSIGN(panel_rows, InputUb);
            PanelGM panel_memory(src_ptr + start, {rows, KTile}, {rows, Width});
            if constexpr (!LocalQa) TLOAD(panel_rows, panel_memory);
            wait_flag_dev(PIPE_MTE2, InverseGroup);
            InverseGM inverse_memory(inverse_scratch);
            TLOAD(inverses, inverse_memory);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        normalize_panel64<Shared>(gain.data(), input_buf.data(), norm_tile.data(), payload_tile.data(),
                          code_tile.data(), static_cast<uint16_t>(rows), static_cast<uint16_t>(active),
                          eps, Shared ? 0 : static_cast<uint16_t>(start), store_bf16, inverses.data());

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (store_bf16) {
            using OutBf = GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, M, KTile>,
                                       BaseShape2D<bfloat16_t, M, Width>>;
            OutBf dst_bf(norm + start, {M, KTile}, {M, Width});
            TSTORE(dst_bf, norm_tile);
        }
        using OutF = GlobalTensor<F, TileShape2D<F, M, KTile>, BaseShape2D<F, M, Width>>;
        OutF dst_f(fp8 + start, {M, KTile}, {M, Width});
        TSTORE(dst_f, payload_tile);
        using OutS = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, 2 * M>, BaseShape2D<uint8_t, 1, 2 * M>>;
        OutS dst_s(scale + panel * 2 * M);
        TSTORE(dst_s, code_tile);
        if (panel + workers < Panels) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
#endif
}

}
