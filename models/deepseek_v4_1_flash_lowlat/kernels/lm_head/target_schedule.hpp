// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "packed_projection.hpp"

namespace tap_schedule {
constexpr int First = head_projection::TapFirst, Panel = head_projection::TapWidth;
constexpr int Shard = (32 - First) * Panel;
constexpr int LogitsUb = 112 * 1024;
constexpr int TileBytes = 8 * 128 * sizeof(bfloat16_t);
constexpr int InputReady = 10, TapReady = 11, ContextReady = 12;
constexpr int QuantDone = 5, GatherDone = 6, NormDone = 7, DecisionsDone = 8;
constexpr int TapDone = 5; // Separate AIC bank.
constexpr int ScoreUb = LogitsUb + 4 * TileBytes, WinnerUb = ScoreUb + 4 * 64;
static_assert(Shard * 8 == 5120 && WinnerUb + 256 <= 144 * 1024);
using head_projection::kv_panel;

struct Verification {
    static constexpr int Live = 8, TileReady = 4;
    __aicore__ static inline int raw(int tile) { return LogitsUb + tile * TileBytes; }
};
} // namespace tap_schedule
