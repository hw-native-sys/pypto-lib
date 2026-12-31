// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <cstdint>

namespace source_task {
#ifdef __CCE_AICORE__
#define SOURCE_SELECT_INLINE __aicore__ constexpr
#else
#define SOURCE_SELECT_INLINE constexpr
#endif

// The paging ABI hashes the first two BF16 scores. The native keys include
// a sign transformation, which must be inverted before generating the seed.
SOURCE_SELECT_INLINE unsigned original_bits(unsigned k) {
    return (k & 0x8000) ? (k ^ 0x8000) : (k ^ 0xffff);
}

struct ScanPage {
    int start;
    int count;
};

// PyPTO TopkPermGenerator. The last physical page straddles the warmup
// boundary. Keep its two pieces in the same order even across scan waves.
SOURCE_SELECT_INLINE ScanPage scan_page(int n, int i, int warmup, uint32_t seed) {
    const int pages = (n + 2047) / 2048;
    if (!warmup || pages <= warmup)
        return {i * 2048, n - i * 2048 < 2048 ? n - i * 2048 : 2048};
    const int end = (n - 2048 + 127) & ~127;
    if (i == warmup - 1) return {end, n - end};
    if (i == pages - 1) return {(pages - 2) * 2048, end - (pages - 2) * 2048};
    const unsigned size = pages - 2;
    const unsigned pivot = (seed >> 16) % size;
    unsigned v = i < warmup - 1 ? i : i - 1;
    v = (v * 65537u + uint16_t(seed)) % size;
    v = v <= pivot ? pivot - v : size + pivot - v;
    return {int((v * 65521u + pivot) % size) * 2048, 2048};
}

constexpr int WavePages = 10, Wave = WavePages * 2048, MaxKeep = 2048;
// V1 on C8..15 owns the eight final merges. The paired V0s can
// select the L20 pool concurrently. All other clusters supply six
// consecutive runs per row once a whole row no longer fits in UB.
constexpr int MergeFirst = 8, MergeRows = 8, Stripes = 6, Winners = 512;
SOURCE_SELECT_INLINE int merge_row(int worker) { return worker - MergeFirst; }
SOURCE_SELECT_INLINE int leaf_index(int worker, int lane) {
    return 2 * (worker < MergeFirst ? worker : worker - MergeRows) + lane;
}
SOURCE_SELECT_INLINE int runs(int visible) { return visible <= Wave ? 1 : Stripes; }
static_assert(leaf_index(31, 1) + 1 == MergeRows * Stripes);
#undef SOURCE_SELECT_INLINE
} // namespace source_task
