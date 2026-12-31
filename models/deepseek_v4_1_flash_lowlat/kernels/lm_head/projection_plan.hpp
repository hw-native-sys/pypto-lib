// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
namespace head_projection {
#ifdef __CCE_AICORE__
#define HEAD_PLAN_INLINE __aicore__ constexpr
#else
#define HEAD_PLAN_INLINE constexpr
#endif

constexpr int Clusters = 32, Vocabulary = 16160;
constexpr int Rows = 16, Hidden = 5120, Panel = 256, Columns = 128;
constexpr int Steps = Hidden / Panel, Depth = 5;
constexpr int XBytes = Rows * Hidden * 2, SlotBytes = Panel * Columns * 2;
constexpr int WEnd = XBytes + Depth * SlotBytes;
constexpr int AccBytes = Rows * Columns * 4;
constexpr int TapFirst = 12, TapWidth = 32;
constexpr int Wide = 512, Narrow = 480, FullOwners = 25;
static_assert(FullOwners * Wide + (Clusters - FullOwners) * Narrow == Vocabulary);
static_assert((Clusters - TapFirst) * TapWidth == 640);
static_assert(Steps == 20 && Steps % Depth == 0 && WEnd == 480 * 1024);

struct Slice {
    int col;
    int width;
};

HEAD_PLAN_INLINE int first_col(int owner) {
    return owner < FullOwners ? owner * Wide : FullOwners * Wide + (owner - FullOwners) * Narrow;
}

// The verifier has 126 full panels and the original terminal N32/K256.
// C0 takes the terminal panel. C31 joins context KV after three panels.
// Draft keeps four consecutive tiles local for its two Markov products.
HEAD_PLAN_INLINE int tiles(bool target, int owner) { return target && owner == 31 ? 3 : 4; }

HEAD_PLAN_INLINE Slice slice(bool target, int owner, int tile) {
    if (!target)
        return {first_col(owner) + tile * Columns, tile == 3 && owner >= FullOwners ? 96 : Columns};
    if (tile != 3) return {(tile * Clusters + owner) * Columns, Columns};
    if (owner == 0) return {Vocabulary - 32, 32};
    return {(95 + owner) * Columns, Columns};
}

HEAD_PLAN_INLINE int kv_panel(int owner) {
    return owner < TapFirst ? owner : owner >= 20 ? owner - 8 : -1;
}

HEAD_PLAN_INLINE int nz_offset(int col, int k) { return col * Hidden + k * 16; }
#undef HEAD_PLAN_INLINE
} // namespace head_projection
