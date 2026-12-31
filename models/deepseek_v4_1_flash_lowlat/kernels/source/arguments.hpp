// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "weights.hpp"

// All task signatures fit the 32-tensor and 16-scalar HBG limits.
namespace source_task {
enum Slot {
    Banks, Rope, WindowSlots, Requests, Lengths, Table,
    Hidden,
#if MLA_SOURCE_MODE == 2
    FreshMix, Cos, Sin, Slots, Starts, Positions, StateTable,
#elif MLA_SOURCE_MODE == 1
    Slots,
#else
    PoolMask, Keys, Scales,
#endif
    Window, Mesh, Signal, Partial, Residual, Mix,
#if MLA_SOURCE_MODE != 0
    Compressed,
#if MLA_SOURCE_MODE == 2
    State,
#endif
    Keys, Scales,
#endif
    Selected, Query, QueryScale, Weights, Scratch,
    Scores,
#if MLA_SOURCE_MODE == 1
    Blocks, PoolMask,
#endif
    WinCtx, SigCtx, Rank, Epoch, Source, Tokens, MeshEnabled, SineRow
};
static_assert(WinCtx <= 32 && SineRow - WinCtx < 16);
constexpr int CompressOffset = 587776;
using Raw = __gm__ int64_t*;
__aicore__ inline __gm__ Tensor* tensor(Raw args, int i) {
    return reinterpret_cast<__gm__ Tensor*>(args[i]);
}
template <typename T>
__aicore__ inline __gm__ T* address(Raw args, Slot slot) {
    auto t = tensor(args, slot);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}
} // namespace source_task

namespace source_bank {
// Argument-dependent lookup also serves the HC and normalization templates.
template <class T> __aicore__ inline __gm__ T* data(source_task::Raw args, Weight w) {
    auto p = row(args, source_task::Banks, args[source_task::Source]);
    return reinterpret_cast<__gm__ T*>(p[w]);
}
} // namespace source_bank
