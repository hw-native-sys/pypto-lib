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
constexpr int StageK = 512;
constexpr int L1Slots = 4;
template <bool Pair>
constexpr int L1SlotBytes = (M + (Pair ? 2 : 1) * NTile) * StageK * sizeof(bfloat16_t);
constexpr int ActivationBytes = M * StageK * sizeof(bfloat16_t);
constexpr int L0SlotBytesBF16 = KTileBF16 * NTile * sizeof(bfloat16_t);

using Activation = MatNZ<bfloat16_t, M, StageK>;
using Weight = MatNZ<bfloat16_t, StageK, NTile>;

template <bool Pair>
__aicore__ inline void prefetch(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ bfloat16_t* gate, int k, int n, int offset, int slot)
{
    Activation activation;
    Weight panel;
    TASSIGN(activation, slot * L1SlotBytes<Pair>);
    TASSIGN(panel, slot * L1SlotBytes<Pair> + ActivationBytes);
    using X = GM<bfloat16_t, M, StageK>;
    using W = GM<bfloat16_t, StageK, NTile>;
    X gx(x + offset, X::Shape(M, StageK), X::Stride(M, k));
    W gw(weight + offset * n, W::Shape(StageK, NTile), W::Stride(StageK, n));
    TLOAD(activation, gx);
    TLOAD(panel, gw);
    if constexpr (Pair) {
        Weight panel_gate;
        TASSIGN(panel_gate, slot * L1SlotBytes<Pair> + 2 * ActivationBytes);
        W gg(gate + offset * n, W::Shape(StageK, NTile), W::Stride(StageK, n));
        TLOAD(panel_gate, gg);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <bool Pair>
__aicore__ inline void project_tile(
    __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* out,
    __gm__ bfloat16_t* gate, __gm__ float* gate_out, int k, int n)
{
    Acc<NTile> acc;
    TASSIGN(acc, 0);
    Acc<NTile> gate_acc;
    TASSIGN(gate_acc, M * NTile * sizeof(float));
    const int steps = k / StageK;
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int slot = 0; slot < L1Slots && slot < steps; ++slot) {
        prefetch<Pair>(x, weight, gate, k, n, slot * StageK, slot);
    }
    for (int step = 0; step < steps; ++step) {
        const int slot = step % L1Slots;
        const auto l1_event = static_cast<event_t>(slot);
        Activation activation;
        Weight panel, gate_panel;
        TASSIGN(activation, slot * L1SlotBytes<Pair>);
        TASSIGN(panel, slot * L1SlotBytes<Pair> + ActivationBytes);
        if constexpr (Pair) TASSIGN(gate_panel, slot * L1SlotBytes<Pair> + 2 * ActivationBytes);
        wait_flag(PIPE_MTE2, PIPE_MTE1, l1_event);
#pragma unroll
        for (int buffer = 0; buffer < 2; ++buffer) {
            const auto event = static_cast<event_t>(buffer);
            TileLeft<bfloat16_t, M, KTileBF16> a;
            TileRight<bfloat16_t, KTileBF16, NTile> b;
            TASSIGN(a, buffer * L0SlotBytesBF16);
            TASSIGN(b, buffer * L0SlotBytesBF16);
            wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(a, activation, 0, buffer * KTileBF16);
            TEXTRACT(b, panel, buffer * KTileBF16, 0);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            if (step == 0 && buffer == 0) {
                TMATMUL(acc, a, b);
            } else {
                TMATMUL_ACC(acc, acc, a, b);
            }
            set_flag(PIPE_M, PIPE_MTE1, event);
            if constexpr (Pair) {
                wait_flag(PIPE_M, PIPE_MTE1, event);
                TEXTRACT(b, gate_panel, buffer * KTileBF16, 0);
                set_flag(PIPE_MTE1, PIPE_M, event);
                wait_flag(PIPE_MTE1, PIPE_M, event);
                if (step == 0 && buffer == 0) {
                    TMATMUL(gate_acc, a, b);
                } else {
                    TMATMUL_ACC(gate_acc, gate_acc, a, b);
                }
                set_flag(PIPE_M, PIPE_MTE1, event);
            }
        }
        if (step + L1Slots < steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, l1_event);
            wait_flag(PIPE_MTE1, PIPE_MTE2, l1_event);
            prefetch<Pair>(x, weight, gate, k, n, (step + L1Slots) * StageK, slot);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    store_acc<float, NTile>(acc, out, n);
    if constexpr (Pair) store_acc<float, NTile>(gate_acc, gate_out, n);
}
}  // namespace
#endif
