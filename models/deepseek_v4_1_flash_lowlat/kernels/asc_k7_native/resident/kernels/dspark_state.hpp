// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "phase2_codec.hpp"

namespace dsv41 {
constexpr int Spec = ::dsv41_k7::kSpecDraftTokens;
constexpr int Verify = Spec + 1;
static_assert(Verify <= 16);
constexpr int TargetLayers = 40;
constexpr int DraftLayers = 3;
constexpr int M = 16;
constexpr int Window = 128;
constexpr int WindowCarrier = 256;
constexpr int UnionCarrier = 160;
constexpr int DraftIndex = 192;
constexpr int CacheBytes = 544;
constexpr int CmpBytes = 320;
constexpr int IndexBytes = 68;
constexpr int Ring = 8;
constexpr int RingWidth = 1024;
constexpr int Rope = 32;
constexpr int HashColumns = 24;
constexpr int Vocab = 129280;
constexpr int Noise = 128799;

enum StateField { Valid, Generation, Position, Limit, Count, Anchor, Previous1, Previous2 };
// K7 binds a full cache line so the third history entry remains isolated.
constexpr int Previous3 = 8;
constexpr int StateWords = 16;
enum ControlField { Expected, Eos, AnchorOnly, Pad, Prefill };
enum AcceptanceField { Accepted, CanDraft, NextPosition };

__aicore__ inline int min_int(int a, int b) { return a < b ? a : b; }
__aicore__ inline int max_int(int a, int b) { return a > b ? a : b; }

template <typename T>
__aicore__ inline void copy_words(__gm__ T* dst, __gm__ const T* src, int size)
{
    for (int i = 0; i < size; ++i) dst[i] = src[i];
    flush_row(reinterpret_cast<__gm__ uint8_t*>(dst), size * sizeof(T));
}

__aicore__ inline int choose_token(__gm__ int32_t* ids, __gm__ int32_t* state, int row)
{
    if (row >= 0) return ::dsv41::load_device_i32(ids + row);
    if (row == -3) return ::dsv41::load_device_i32(state + Previous3);
    return ::dsv41::load_device_i32(state + (row == -1 ? Previous1 : Previous2));
}
}  // namespace dsv41
