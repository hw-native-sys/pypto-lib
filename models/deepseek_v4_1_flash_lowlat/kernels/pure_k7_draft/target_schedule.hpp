// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Native TargetWithTap vocabulary partition. Ten short owners first
// compute the ten N64 strips of this rank's 640-column context shard.
#pragma once

namespace tap_schedule {
constexpr int First = 22;
constexpr int Panel = 64;
constexpr int Shard = (32 - First) * Panel;
constexpr int LogitsUb = 112 * 1024;
constexpr int TileBytes = 8 * 128 * sizeof(bfloat16_t);
constexpr int InputReady = 10, TapReady = 11, ContextReady = 12;
constexpr int QuantDone = 5, GatherDone = 6, NormDone = 7, DecisionsDone = 8;
constexpr int TapDone = 5; // Separate AIC bank.
static_assert(Shard * 8 == 5120 && LogitsUb + 6 * TileBytes <= 240 * 1024);

__aicore__ inline int raw(int tile) { return LogitsUb + tile * TileBytes; }
__aicore__ inline int tiles(int cluster) { return cluster >= First ? 3 : cluster == 21 ? 6 : 5; }

__aicore__ inline void at(int cluster, int tile, int& col, int& width) {
    if (tile < 2) {
        col = (tile * 32 + cluster) * 128;
        width = 128;
    } else if (cluster >= First) {
        col = 15104 + (cluster - First) * 64;
        width = 64;
    } else if (tile < 4 || cluster < 10) {
        col = (64 + (tile - 2) * First + cluster) * 128;
        width = 128;
    } else {
        col = 15744 + (tile == 5 ? 12 : cluster - 10) * 32;
        width = 32;
    }
}

// The two late five-tile workers pick up the final two L2 panels.
__aicore__ inline int kv_panel(int cluster) {
    if (cluster >= First) return cluster - First;
    if (cluster >= 10) return cluster;
    return cluster < 2 ? cluster + First : -1;
}
} // namespace tap_schedule
