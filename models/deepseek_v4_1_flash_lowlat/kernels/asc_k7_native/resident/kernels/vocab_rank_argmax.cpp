// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#include "resident_kernel_entry.hpp"
#include "vocab_argmax.hpp"

using namespace dsv41;

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    constexpr int OutStride = 16;
    using Scores = Tile<TileType::Vec, float, 1, VocabWorkers>;
    using Ids = Tile<TileType::Vec, int32_t, 1, VocabWorkers>;
    using ScoreOut = Tile<TileType::Vec, float, 1, OutStride>;
    using IdOut = Tile<TileType::Vec, int32_t, 1, OutStride>;
    const int row = get_block_idx(args);
    const int base = args[5];
    bool enabled = true;
    if (args[6] != 0) {
        auto* active = data<int32_t>(args, 2);
        dcci(active, SINGLE_CACHE_LINE);
        enabled = *active != 0;
    }
    Scores scores;
    Ids ids;
    ScoreOut score;
    IdOut token;
    TASSIGN(scores, 0);
    TASSIGN(ids, 256);
    TASSIGN(score, 512);
    TASSIGN(token, 576);
    if (enabled) {
        GM<float, 1, VocabWorkers> from_scores(data<float>(args, 0) + row * VocabWorkers);
        GM<int32_t, 1, VocabWorkers> from_ids(data<int32_t>(args, 1) + row * VocabWorkers);
        TLOAD(scores, from_scores);
        TLOAD(ids, from_ids);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        argmax_values<false>((__ubuf__ float*)scores.data(), nullptr, (__ubuf__ int32_t*)ids.data(),
                                          (__ubuf__ float*)score.data(), (__ubuf__ int32_t*)token.data(), 0, VocabWorkers);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else {
        score.SetValue(0, 0.0f);
        token.SetValue(0, base);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    }
    GM<float, 1, OutStride> dest_score(data<float>(args, 3) + row * OutStride);
    GM<int32_t, 1, OutStride> dest_token(data<int32_t>(args, 4) + row * OutStride);
    constexpr auto fold_wt = static_cast<pto::TStoreL2Hint>(12);
    TSTORE<fold_wt>(dest_score, score);
    TSTORE<fold_wt>(dest_token, token);
    pipe_barrier(PIPE_ALL);
#endif
}
