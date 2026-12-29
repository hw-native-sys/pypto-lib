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

using namespace dsv41;

#ifdef __DAV_CUBE__
namespace {
constexpr int NTile = 16;
constexpr int KTileBF16 = 256;
template <bool Pair>
constexpr int StageK = Pair ? 1024 : 512;
constexpr int L1Slots = 4;
template <bool Pair>
constexpr int L1SlotBytes = (M + (Pair ? 2 : 1) * NTile) * StageK<Pair> * sizeof(bfloat16_t);
template <bool Pair>
constexpr int ActivationBytes = M * StageK<Pair> * sizeof(bfloat16_t);
constexpr int L0SlotBytesBF16 = KTileBF16 * NTile * sizeof(bfloat16_t);

template <bool Pair>
using Activation = MatNZ<bfloat16_t, M, StageK<Pair>>;
template <bool Pair, bool Transposed>
using Weight = std::conditional_t<Transposed,
    Tile<TileType::Mat, bfloat16_t, StageK<Pair>, NTile, BLayout::RowMajor,
         StageK<Pair>, NTile, SLayout::ColMajor>,
    MatNZ<bfloat16_t, StageK<Pair>, NTile>>;

__aicore__ inline bool transposed_weight(__gm__ int64_t* args, int index, int k, int n)
{
    auto* desc = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return k != n && desc->shapes[0] == n && desc->shapes[1] == k;
}

template <bool Pair, bool Transposed, bool PackedNz = false>
__aicore__ inline void prefetch(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ bfloat16_t* gate, int k, int n, int offset, int slot)
{
    Activation<Pair> activation;
    Weight<Pair, Transposed> panel;
    TASSIGN(activation, slot * L1SlotBytes<Pair>);
    TASSIGN(panel, slot * L1SlotBytes<Pair> + ActivationBytes<Pair>);
    // The resident attention header also declares a fixed-stride GM alias.
    using X = ::dsv41::GM<bfloat16_t, M, StageK<Pair>>;
    static_assert(!Transposed || !PackedNz);
    constexpr auto Storage = PackedNz ? Layout::NZ : Transposed ? Layout::DN : Layout::ND;
    using W = ::dsv41::GM<bfloat16_t, StageK<Pair>, NTile, Storage>;
    X gx(x + offset, typename X::Shape(M, StageK<Pair>), typename X::Stride(M, k));
    const int step = PackedNz ? offset * 16 : Transposed ? offset : offset * n;
    const int pitch = Transposed ? k : n;
    const auto shape = typename W::Shape(StageK<Pair>, NTile);
    const auto stride = typename W::Stride(PackedNz || Transposed ? k : StageK<Pair>,
                                           Transposed ? NTile : pitch);
    W gw(weight + step, shape, stride);
    TLOAD(activation, gx);
    TLOAD<TLoadL2Hint::NotAllocKeep>(panel, gw);
    if constexpr (Pair) {
        Weight<Pair, Transposed> panel_gate;
        TASSIGN(panel_gate, slot * L1SlotBytes<Pair> + 2 * ActivationBytes<Pair>);
        W gg(gate + step, shape, stride);
        TLOAD<TLoadL2Hint::NotAllocKeep>(panel_gate, gg);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <bool Pair, bool Transposed, bool PackedNz = false>
__aicore__ inline void project_tile(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* out,
    __gm__ bfloat16_t* gate, __gm__ float* gate_out, int k, int n)
{
    Acc<NTile> acc;
    TASSIGN(acc, 0);
    Acc<NTile> gate_acc;
    TASSIGN(gate_acc, M * NTile * sizeof(float));
    const int steps = k / StageK<Pair>;
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    if constexpr (Pair) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    for (int slot = 0; slot < L1Slots && slot < steps; ++slot) {
        prefetch<Pair, Transposed, PackedNz>(x, weight, gate, k, n, slot * StageK<Pair>, slot);
    }
    for (int step = 0; step < steps; ++step) {
        const int slot = step % L1Slots;
        const auto l1_event = static_cast<event_t>(slot);
        Activation<Pair> activation;
        Weight<Pair, Transposed> panel, gate_panel;
        TASSIGN(activation, slot * L1SlotBytes<Pair>);
        TASSIGN(panel, slot * L1SlotBytes<Pair> + ActivationBytes<Pair>);
        if constexpr (Pair) TASSIGN(gate_panel, slot * L1SlotBytes<Pair> + 2 * ActivationBytes<Pair>);
        wait_flag(PIPE_MTE2, PIPE_MTE1, l1_event);
#pragma unroll
        for (int inner = 0; inner < StageK<Pair> / KTileBF16; ++inner) {
            const int buffer = inner % 2;
            const auto event = static_cast<event_t>(buffer);
            const auto gate_event = static_cast<event_t>(buffer + 2);
            TileLeft<bfloat16_t, M, KTileBF16> a;
            TileRight<bfloat16_t, KTileBF16, NTile> b;
            TileRight<bfloat16_t, KTileBF16, NTile> bg;
            TASSIGN(a, buffer * L0SlotBytesBF16);
            TASSIGN(b, buffer * L0SlotBytesBF16);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            if constexpr (Pair) {
                wait_flag(PIPE_M, PIPE_MTE1, gate_event);
                TASSIGN(bg, (buffer + 2) * L0SlotBytesBF16);
            }
            TEXTRACT(a, activation, 0, inner * KTileBF16);
            TEXTRACT(b, panel, inner * KTileBF16, 0);
            set_flag(PIPE_MTE1, PIPE_M, event);
            if constexpr (Pair) {
                TEXTRACT(bg, gate_panel, inner * KTileBF16, 0);
                set_flag(PIPE_MTE1, PIPE_M, gate_event);
            }
            wait_flag(PIPE_MTE1, PIPE_M, event);
            if (step == 0 && inner == 0) {
                TMATMUL(acc, a, b);
            } else {
                TMATMUL_ACC(acc, acc, a, b);
            }
            set_flag(PIPE_M, PIPE_MTE1, event);
            if constexpr (Pair) {
                wait_flag(PIPE_MTE1, PIPE_M, gate_event);
                if (step == 0 && inner == 0) {
                    TMATMUL(gate_acc, a, bg);
                } else {
                    TMATMUL_ACC(gate_acc, gate_acc, a, bg);
                }
                set_flag(PIPE_M, PIPE_MTE1, gate_event);
            }
        }
        if (step + L1Slots < steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, l1_event);
            wait_flag(PIPE_MTE1, PIPE_MTE2, l1_event);
            prefetch<Pair, Transposed, PackedNz>(x, weight, gate, k, n, (step + L1Slots) * StageK<Pair>, slot);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    if constexpr (Pair) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        using Output = ::dsv41::GM<float, M, NTile>;
        Output values(out, {M, NTile}, {M, n});
        Output gates(gate_out, {M, NTile}, {M, n});
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TSTORE(values, acc);
        TSTORE(gates, gate_acc);
        pipe_barrier(PIPE_ALL);
    } else {
        store_acc<float, NTile>(acc, out, n);
    }
}
}  // namespace
#endif
