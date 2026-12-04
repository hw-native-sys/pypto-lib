// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the license.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mk2_nz_fp4.hpp"
#include "routed_panels.hpp"

namespace dsv41::mk2 {
constexpr int DownRawSlots = 6;
template <int N>
constexpr int DownRingSlots = N == 160 ? DownRawSlots : RawSlots;

#if defined(__DAV_VEC__)
template <int N, int PackedN>
__aicore__ inline void load_down_panel(__gm__ uint8_t* panel, int offset, int slot)
{
    if constexpr (N == 160 && PackedN == 160) {
        constexpr int bytes = StreamK * N / 4;
        Tile<TileType::Vec, uint8_t, 1, bytes> packed;
        TASSIGN(packed, slot * bytes);
        GM<uint8_t, 1, bytes> source(panel + offset * N / 2 + get_subblockid() * bytes,
                                     {1, bytes}, {1, bytes});
        TLOAD<TLoadL2Hint::NotAllocDrop>(packed, source);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
    } else if constexpr (N == PackedN) {
        stream_load<N, StreamK, TLoadL2Hint::NotAllocDrop>(panel, offset, slot);
    } else {
        constexpr int Half = StreamK / 2;
        constexpr int Pitch = StreamK * N / 4;
        using Raw = Tile<TileType::Vec, uint8_t, Half, N / 2>;
        using Dense = GlobalTensor<uint8_t, TileShape2D<uint8_t, Half, N / 2>,
                                   BaseShape2D<uint8_t, Half, N / 2>>;
        Raw raw;
        TASSIGN(raw, slot * Pitch);
        Dense source(panel + (offset + get_subblockid() * Half) * PackedN / 2);
        TLOAD<TLoadL2Hint::NotAllocDrop>(raw, source);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
    }
}

template <int N, int PackedN = N, int Depth = L1Slots>
__aicore__ inline void nz_down_insert(__gm__ uint8_t* next, int next_offset, int step, bool last)
{
    constexpr int Half = StreamK / 2;
    constexpr int RawPitch = StreamK * N / 4;
    constexpr int ConvertedPitch = (Half + 1) * N;
    using Raw = Tile<TileType::Vec, uint8_t, 1, RawPitch>;
    using NZ = Tile<TileType::Vec, F, Half, N, BLayout::ColMajor, Half, N,
                    SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    constexpr int ConvertedSlots = 2;
    const int raw_slot = step % DownRingSlots<N>;
    const int converted_slot = step % ConvertedSlots;
    constexpr int StageK = DownWeightStageK<N>;
    constexpr int Slices = StageK / StreamK;
    const int weight_slot = (step / Slices) % Depth;
    const int weight_offset = (step % Slices) * StreamK;
    const auto raw_event = static_cast<event_t>(raw_slot);
    const auto converted_event = static_cast<event_t>(converted_slot);
    Raw raw;
    NZ converted;
    NzLut lut;
    TASSIGN(raw, raw_slot * RawPitch);
    TASSIGN(converted, DownRingSlots<N> * RawPitch + converted_slot * ConvertedPitch);
    TASSIGN(lut, NzLutUb);
    wait_flag(PIPE_MTE2, PIPE_V, raw_event);
    if (step >= ConvertedSlots) wait_flag(PIPE_MTE3, PIPE_V, converted_event);
    expand_nz_fp4<Half, N, 4, NZ, Raw, true>(converted.data(), raw.data(), lut.data());
    if (next != nullptr) {
        set_flag(PIPE_V, PIPE_MTE2, raw_event);
        wait_flag(PIPE_V, PIPE_MTE2, raw_event);
        load_down_panel<N, PackedN>(next, next_offset, raw_slot);
    }
    set_flag(PIPE_V, PIPE_MTE3, converted_event);
    wait_flag(PIPE_V, PIPE_MTE3, converted_event);
    if (weight_offset == 0 && step >= Slices * Depth)
        wait_intra_block(PIPE_MTE3, down_weight_free_event<Depth>(weight_slot));
    MatNZ<F, StageK, N> dst;
    TASSIGN(dst, WeightL1 + weight_slot * StageK * N);
    TINSERT(dst, converted, weight_offset + get_subblockid() * Half, 0);
    if (weight_offset == StageK - StreamK || last) set_intra_block(PIPE_MTE3, ReadyEvent + 2 * weight_slot);
    set_flag(PIPE_MTE3, PIPE_V, converted_event);
}

template <int N, int Depth = L1Slots>
__aicore__ inline void nz_down_retire(int steps)
{
    constexpr int Slices = DownWeightStageK<N> / StreamK;
    const int stages = (steps + Slices - 1) / Slices;
    for (int i = 0; i < Depth && i < stages; ++i)
        wait_intra_block(PIPE_MTE3, down_weight_free_event<Depth>((stages - 1 - i) % Depth));
    constexpr int ConvertedSlots = 2;
    for (int i = 0; i < ConvertedSlots && i < steps; ++i)
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>((steps - 1 - i) % ConvertedSlots));
}

#endif
}  // namespace dsv41::mk2
