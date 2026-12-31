// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "markov_table.hpp"

namespace lowlat::draft {
struct InlineMarkovTable0Epilogue {
    static constexpr int Live = 7;
    static constexpr int TileReady = markov_table::TileReady;
    static constexpr int RawBase = markov_table::RawBase;
    __aicore__ static inline int raw(int tile) { return RawBase + tile * markov_table::RawCols * sizeof(BF); }
#ifdef __DAV_CUBE__
    __gm__ BF* weight;

    // Every four K256 extracts retire 32 KiB of X. Reuse the slot's
    // MTE1 -> MTE2 credit until the last ring turn. Each K64 slice
    // becomes the next four N16 slabs of the lower transposed W2.
    __aicore__ inline void refill(int k, bool narrow) const {
        constexpr int end = head_projection::Steps - head_projection::Depth;
        constexpr int chunk = 64, bytes = chunk * 256 * sizeof(BF);
        static_assert(end == 15 && 4 * bytes == 128 * 1024);
        if (k < end && (k & 3) != 3) return;
        if (k > end + 1) return;
        if (k >= end) PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>(EVENT_ID5, EVENT_ID5);
        if (k <= end) {
            const int part = k / 4;
            Tile<TileType::Mat, BF, 256, chunk, BLayout::ColMajor, 256, chunk, SLayout::RowMajor, 512> panel;
            TASSIGN(panel, markov_table::FirstPanel + part * bytes);
            GlobalTensor<BF, Shape<1, 1, 1, 256, chunk>, pto::Stride<65536, 65536, 65536, K, 1>> src(weight + part * chunk);
            TLOAD<TLoadL2Hint::NotAllocKeep>(panel, src);
            if (k == end) set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        } else {
            // Slots zero and one have both retired on the final turn.
            if (narrow) markov_table::load_weight<224>(weight, 256, markov_table::SecondPanel);
            else markov_table::load_weight<256>(weight, 256, markov_table::SecondPanel);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }
    }
#endif
};
} // namespace lowlat::draft
