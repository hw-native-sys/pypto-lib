// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mxfp8_projection_m16.hpp"

namespace dsv41::mesh_prenorm {

#ifdef __DAV_VEC__
// Keep each worker's writes aligned to an MX_A_ZZ scale pair.
template <typename Emit64, typename Emit128>
__aicore__ inline void emit_next_input(int block, int vector_lane, Emit64 emit64, Emit128 emit128)
{
    const int panel = (block / 2) * 320 + (block % 2) * 128;
    if (vector_lane == 0) {
        emit64(panel);
    } else if (block % 2 == 0) {
        emit64(panel + 64);
    } else {
        emit128(panel + 64);
    }
}

constexpr int Columns = 5120;
constexpr int RowSquares = 32;
constexpr int InverseStride = 8;
using Squares = pto::Tile<pto::TileType::Vec, float, 1, RowSquares>;
using Reciprocal = pto::Tile<pto::TileType::Vec, float, 1, InverseStride>;

__tf__ __aicore__ inline void inverse_rms(
    Reciprocal::TileDType __out__ inverse_tile, Squares::TileDType __in__ squares_tile, float eps)
{
    auto* input = (__ubuf__ float*)__cce_get_tile_ptr(squares_tile);
    auto* output = (__ubuf__ float*)__cce_get_tile_ptr(inverse_tile);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        uint32_t count = RowSquares;
        const auto valid = plt_b32(count, POST_UPDATE);
        RegTensor<float> sum, one;
        vlds(sum, input, 0, NORM);
        vcadd(sum, sum, valid, MODE_ZEROING);
        vmuls(sum, sum, 1.0f / Columns, full, MODE_ZEROING);
        vadds(sum, sum, eps, full, MODE_ZEROING);
        vsqrt(sum, sum, full, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(sum, one, sum, full, MODE_ZEROING);
        vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
        vsts(sum, output, 0, NORM_B32, pset_b32(PAT_VL8));
    }
}

// A single vector owner reduces the 32 column-panel square sums for a row.
__aicore__ inline void publish_inverse(__gm__ float* statistics, __gm__ float* output, int row, float eps)
{
    using namespace pto;
    Squares squares;
    Reciprocal inverse;
    TASSIGN(squares, 0);
    TASSIGN(inverse, RowSquares * sizeof(float));
    GM<float, 1, RowSquares> source(statistics + RowSquares * row, {1, RowSquares}, {1, RowSquares});
    TLOAD(squares, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    inverse_rms(inverse.data(), squares.data(), eps);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    GM<float, 1, InverseStride> target(output + InverseStride * row, {1, InverseStride}, {1, InverseStride});
    TSTORE(target, inverse);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
namespace resident {

using namespace pto;

constexpr int Width = 5120;
constexpr int ArrivalSlots = 64;
constexpr int MinStoredRows = 6;

template <typename T, int Columns>
using RmsRow = Tile<TileType::Vec, T, 1, Columns>;
template <typename T, int Columns>
using RowGM = GlobalTensor<T, TileShape2D<T, 1, Columns>, BaseShape2D<T, 1, Columns>>;
template <typename T, int H, int W>
using Rows = Tile<TileType::Vec, T, H, W, BLayout::RowMajor, DYNAMIC, W>;
template <typename T, int W>
using RowsGM = GlobalTensor<T, TileShape2D<T, DYNAMIC, W>, BaseShape2D<T, DYNAMIC, DYNAMIC>>;
template <int Columns>
using ScalePanel = RmsRow<uint8_t, Columns / KTile * M * Groups>;

// Each writer has one aligned 32-byte slot in its half of the collapsed-input buffer.
constexpr int SquareSlotShift = 3;
constexpr int SquareSlotWords = 1 << SquareSlotShift;
constexpr int SquareHalfWords = 32 * SquareSlotWords;
static_assert(2 * SquareHalfWords <= MinStoredRows * Width);

template <int Parts>
using SquareSlots = RmsRow<float, ArrivalSlots / Parts * SquareSlotWords>;

template <int Parts, int Padding = 1>
using StatisticsTile = std::conditional_t<Parts == 1, RmsRow<float, ArrivalSlots * Padding>, SquareSlots<Parts>>;

// Gate consumes BF16 alone. The second pass reads that exact rounded
// value from UB and executes the same encoder as the single-pass path.
template <int Columns, int Parts, bool BfOnly = false, bool PackOnly = false, int Padding = 1, bool RowScale = false>
__tf__ __aicore__ void normalize_rows(
    typename RmsRow<bfloat16_t, Columns>::TileDType __in__ gain_arg,
    typename RmsRow<float, Columns>::TileDType __in__ collapsed_arg,
    typename StatisticsTile<Parts, Padding>::TileDType __in__ partial_arg,
    typename RmsRow<bfloat16_t, Columns>::TileDType normalized_arg,
    typename RmsRow<F, Columns>::TileDType __out__ payload_arg,
    typename ScalePanel<Columns>::TileDType __out__ scale_arg, uint16_t active,
    float eps, uint16_t count, uint16_t first)
{
    auto* gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gain_arg);
    auto* collapsed = (__ubuf__ float*)__cce_get_tile_ptr(collapsed_arg);
    auto* partials = (__ubuf__ float*)__cce_get_tile_ptr(partial_arg);
    auto* normalized = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* scale = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scale_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const MaskReg one_code = pset_b16(PAT_VL1);
        RegTensor<uint32_t> offsets;
        if constexpr (Parts > 1) {
            // Lane i is writer i / Parts, with offset i % Parts within the writer's row.
            RegTensor<uint32_t> lane, part;
            vci((vector_s32&)lane, 0, INC_ORDER);
            vshrs(offsets, lane, Parts == 2 ? 1u : 2u, full, MODE_ZEROING);
            vbr(part, static_cast<uint32_t>(Parts - 1));
            vand(part, lane, part, full, MODE_ZEROING);
            vshls(offsets, offsets, static_cast<uint32_t>(SquareSlotShift), full, MODE_ZEROING);
            vadd(offsets, offsets, part, full, MODE_ZEROING);
        } else if constexpr (Padding > 1) {
            static_assert(Padding == 8);
            RegTensor<uint32_t> lane, part;
            vci((vector_s32&)lane, 0, INC_ORDER);
            vshrs(offsets, lane, 2u, full, MODE_ZEROING);
            vshls(offsets, offsets, 5u, full, MODE_ZEROING);
            vbr(part, 3u);
            vand(part, lane, part, full, MODE_ZEROING);
            vadd(offsets, offsets, part, full, MODE_ZEROING);
        } else {
            mem_bar(VST_VLD);
        }
        for (uint16_t row = 0; row < count; ++row) {
            RegTensor<float> sum, one, inverse;
            if constexpr (!PackOnly) {
                if constexpr (Parts > 1) {
                    vgather2((RegTensor<uint32_t>&)sum, (__ubuf__ uint32_t*)partials + row * Parts, offsets, full);
                } else if constexpr (Padding > 1) {
                    vgather2((RegTensor<uint32_t>&)sum,
                        (__ubuf__ uint32_t*)partials + row * ArrivalSlots * Padding, offsets, full);
                } else {
                    vlds(sum, partials, row * ArrivalSlots, NORM);
                }
                vcadd(sum, sum, full, MODE_ZEROING);
                vmuls(sum, sum, 1.0f / Width, full, MODE_ZEROING);
                vadds(sum, sum, eps, full, MODE_ZEROING);
                vsqrt(sum, sum, full, MODE_ZEROING);
                vbr(one, 1.0f);
                vdiv(inverse, one, sum, full, MODE_ZEROING);
                vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
            }
            RegTensor<int32_t> zero, max_code;
            vbr(zero, 0);
            vbr(max_code, 254);
            for (uint16_t col = 0; col < Columns; col += KTile) {
                RegTensor<float> value, weight;
                RegTensor<bfloat16_t> bf;
                if constexpr (PackOnly) {
                    vlds(bf, normalized, row * Columns + col, UNPK_B16);
                } else {
                    vlds(value, collapsed, row * Columns + col, NORM);
                    vlds(bf, gain, col, UNPK_B16);
                    vcvt(weight, bf, full, PART_EVEN);
                    vmul(value, value, inverse, full, MODE_ZEROING);
                    vmul(value, value, weight, full, MODE_ZEROING);
                    vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(bf, normalized, row * Columns + col, PK_B32, full);
                }
                if constexpr (!BfOnly) {
                    RegTensor<int32_t> exponent;
                    vbr(exponent, ScaleOne);
                    if (first + row < active) {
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
                    vsts((vector_u8&)fp8, payload, row * Columns + col, PK4_B32, full);
                    RegTensor<uint32_t> first, second;
                    vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
                    vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
                    vshls(second, second, 8u, full);
                    vor(first, first, second, full);
                    vsts((RegTensor<uint16_t>&)first, scale, RowScale ? col / KTile : col / KTile * M + row, ONEPT_B16, one_code);
                }
            }
        }
    }
}



struct ResidentRms {
    __gm__ float* squares;
    __gm__ bfloat16_t* gamma;
    __gm__ bfloat16_t* normalized;
    __gm__ F* payload;
    __gm__ uint8_t* scales;
    uint16_t active;
    float epsilon;
};

template <int Columns>
__aicore__ inline void load_gain(const ResidentRms& rms, int column, int scratch)
{
    RmsRow<bfloat16_t, Columns> gain;
    TASSIGN(gain, scratch);
    RowGM<bfloat16_t, Columns> gain_source(rms.gamma + column);
    TLOAD(gain, gain_source);
}

template <int Count, int First>
__aicore__ inline void load_statistics(const ResidentRms& rms, int scratch)
{
    Rows<float, Count, ArrivalSlots> sums(Count);
    TASSIGN(sums, scratch);
    RowsGM<float, ArrivalSlots> statistics(rms.squares + First * ArrivalSlots,
                                          {Count, ArrivalSlots}, {Count, ArrivalSlots});
    TLOAD(sums, statistics);
}

template <int Count, int Parts>
using PackedSquares = RmsRow<float, ((Count * Parts + 7) / 8) * 8>;

template <int Count, int Parts>
__tf__ __aicore__ void pack_squares(
    typename PackedSquares<Count, Parts>::TileDType __out__ packed_arg,
    RmsRow<float, 8>::TileDType __in__ strided_arg, uint16_t count = Count)
{
    auto* packed = (__ubuf__ uint32_t*)__cce_get_tile_ptr(packed_arg);
    auto* strided = (__ubuf__ uint32_t*)__cce_get_tile_ptr(strided_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        uint32_t live_words = count * Parts;
        uint32_t tile_words = PackedSquares<Count, Parts>::Cols;
        const auto live = plt_b32(live_words, POST_UPDATE);
        const auto valid = plt_b32(tile_words, POST_UPDATE);
        RegTensor<uint32_t> lane, row, part, sums, zero;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshrs(row, lane, Parts == 2 ? 1u : 2u, full, MODE_ZEROING);
        vbr(part, static_cast<uint32_t>(Parts - 1));
        vand(part, lane, part, full, MODE_ZEROING);
        vshls(row, row, 3u, full, MODE_ZEROING);
        vadd(row, row, part, full, MODE_ZEROING);
        mem_bar(VST_VLD);
        vgather2(sums, strided, row, live);
        vbr(zero, 0u);
        vsel(sums, sums, zero, live);
        vsts(sums, packed, 0, NORM_B32, valid);
    }
}

template <int Columns, int Capacity, int Padding = 1>
struct ResidentScratch {
    // Preserve the six-row pad for smaller callers and reserve every S8 row.
    static constexpr int StoredRows = Capacity > MinStoredRows ? Capacity : MinStoredRows;
    static constexpr int Norm = Columns * sizeof(bfloat16_t) + Capacity * ArrivalSlots * Padding * sizeof(float);
    static constexpr int Payload = Norm + StoredRows * Columns * sizeof(bfloat16_t);
    static constexpr int Scales = Payload + StoredRows * Columns;
    static constexpr int End = Scales + Columns / KTile * M * Groups;
};

template <int Columns>
__aicore__ inline void store_resident_scales(
    const ResidentRms& rms, int column, ScalePanel<Columns>& codes, int count, int first, bool last)
{
    auto* scale = rms.scales + (column / KTile) * M * Groups;
    if (first == 0 && last) {
        RowGM<uint8_t, Columns / KTile * M * Groups> all_codes(scale);
        TSTORE(all_codes, codes);
    } else {
        const int bytes = (last ? M - first : count) * Groups;
        pto_copy_ubuf_to_gm_align_v2(scale + first * Groups, (__ubuf__ uint8_t*)codes.data(),
            0, Columns / KTile, bytes, 0, M * Groups, M * Groups);
    }
}


// Own every scale row in an aligned 64B/128B MX_A_ZZ block. The producer
// quorum must complete before entry; the caller retains UB through MTE3 drain.
template <int Columns = 256, int Rows = 8>
__aicore__ inline void quantize_aligned_input(const ResidentRms& rms, __gm__ bfloat16_t* stage, int pid)
{
    using namespace dsv41::mesh_prenorm::resident;
    using namespace pto;
    static_assert(Columns == 128 || Columns == 256);
    static_assert(Rows == 8);
    const int col = pid * Columns;
    RmsRow<bfloat16_t, Columns> gain, norm;
    RmsRow<float, Columns> z;
    StatisticsTile<1> partial;
    RmsRow<dsv41::F, Columns> payload;
    ScalePanel<Columns> codes;
    // The previous role's last MTE3 read completed at the BF16 publication.
    TASSIGN(norm, 0);
    TASSIGN(payload, 4096);
    TASSIGN(codes, 8192);
    TASSIGN(gain, 8448);
    TASSIGN(z, 8960);
    TASSIGN(partial, 9984);
    dsv41::mesh_prenorm::resident::Rows<bfloat16_t, Rows, Columns> source_rows(Rows);
    TASSIGN(source_rows, 0);
    RowsGM<bfloat16_t, Columns> source(stage + col,
        {Rows, Columns}, {Rows, Width});
    TLOAD(source_rows, source);
    TEXPANDS(codes, static_cast<uint8_t>(dsv41::ScaleOne));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    normalize_rows<Columns, 1, false, true>(gain.data(), z.data(), partial.data(), norm.data(),
        payload.data(), codes.data(), rms.active, rms.epsilon, Rows, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    dsv41::mesh_prenorm::resident::Rows<dsv41::F, Rows, Columns> fp(Rows);
    TASSIGN(fp, 4096);
    RowsGM<dsv41::F, Columns> out(rms.payload + col, {Rows, Columns}, {Rows, Width});
    TSTORE(out, fp);
    store_resident_scales<Columns>(rms, col, codes, Rows, 0, true);
    // Keep the local UB live until the caller's common publication fence.
}

// Keep contracted columns and the shared row partials in UB across the RMS join.
template <int Columns, int Capacity, bool CodesPrimed = false, int Parts = 1>
__aicore__ inline void emit_resident(
    const ResidentRms& rms, int column, int contracted, int scratch, int statistics,
    int count, int first, bool last)
{
    using Layout = ResidentScratch<Columns, Capacity>;
    constexpr int StoredRows = Layout::StoredRows;
    const int store_rows = last && first + count < StoredRows ? StoredRows - first : count;
    const int pad_rows = store_rows - count;
    RmsRow<bfloat16_t, Columns> gain;
    TASSIGN(gain, scratch);
    ScalePanel<Columns> codes;
    TASSIGN(codes, scratch + Layout::Scales);
    if constexpr (!CodesPrimed) TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
    RmsRow<float, Columns> input;
    StatisticsTile<Parts> partial;
    RmsRow<bfloat16_t, Columns> norm_ptr;
    RmsRow<F, Columns> quant_ptr;
    TASSIGN(input, contracted);
    TASSIGN(partial, statistics);
    TASSIGN(norm_ptr, scratch + Layout::Norm);
    TASSIGN(quant_ptr, scratch + Layout::Payload);
    if (pad_rows > 0) {
        Rows<bfloat16_t, StoredRows, Columns> norm_pad(pad_rows);
        Rows<uint8_t, StoredRows, Columns> payload_pad(pad_rows);
        TASSIGN(norm_pad, scratch + Layout::Norm + count * Columns * sizeof(bfloat16_t));
        TASSIGN(payload_pad, scratch + Layout::Payload + count * Columns);
        TEXPANDS(norm_pad, static_cast<bfloat16_t>(0.0f));
        TEXPANDS(payload_pad, static_cast<uint8_t>(0));
    }
    normalize_rows<Columns, Parts>(gain.data(), input.data(), partial.data(), norm_ptr.data(),
        quant_ptr.data(), codes.data(), rms.active, rms.epsilon, count, first);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Rows<bfloat16_t, StoredRows, Columns> normalized(store_rows);
    Rows<F, StoredRows, Columns> quantized(store_rows);
    TASSIGN(normalized, scratch + Layout::Norm);
    TASSIGN(quantized, scratch + Layout::Payload);
    const int offset = first * Width + column;
    if (rms.normalized) {
        RowsGM<bfloat16_t, Columns> destination(rms.normalized + offset, {store_rows, Columns}, {store_rows, Width});
        TSTORE(destination, normalized);
    }
    RowsGM<F, Columns> payload(rms.payload + offset, {store_rows, Columns}, {store_rows, Width});
    TSTORE(payload, quantized);
    store_resident_scales<Columns>(rms, column, codes, count, first, last);
}

}  // namespace resident

#endif

}  // namespace dsv41::mesh_prenorm


namespace dsv41::mesh_publication {

inline constexpr int RmsPublished = 14;

#ifdef __DAV_VEC__
// Each vector lane calls once after issuing this layer's payload and scale stores.
__aicore__ inline void publish_rms()
{
    // Publish in order with the BF16, payload and scale stores.
    set_intra_block(PIPE_MTE3, RmsPublished);
}
#endif

#ifdef __DAV_CUBE__
// The 32 Cubes call once before consuming the published RMS operands.
// Independent weight loads can stay in flight during this rendezvous.
__aicore__ inline void acquire_rms()
{
    wait_intra_block(PIPE_S, RmsPublished);
    wait_intra_block(PIPE_S, RmsPublished + 16);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
    wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
}
#endif

}  // namespace dsv41::mesh_publication
