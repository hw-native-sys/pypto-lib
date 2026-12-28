// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "markov_table_tp8.hpp"

namespace dsv41_k7::draft {
struct InlineMarkovTable0Epilogue {
    static constexpr int TileReady = markov_table::TileReady;
    static constexpr int RawBase = markov_table::RawBase;
    __aicore__ static inline int raw(int tile) { return RawBase + tile * markov_table::RawCols * sizeof(BF); }
#ifdef __DAV_CUBE__
    __gm__ BF* weight;

    __aicore__ inline void prefetch(bool narrow) const
    {
        if (narrow) markov_table::load_weight<224>(weight, 256, 0);
        else markov_table::load_weight<256>(weight, 256, 0);
    }
#endif
};
} // namespace dsv41_k7::draft
