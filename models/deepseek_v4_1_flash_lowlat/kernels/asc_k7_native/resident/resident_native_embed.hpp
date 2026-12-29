// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <dsv41_k7/draft_if.hpp>

#ifdef __DAV_VEC__
namespace resident {
__aicore__ inline __gm__ bfloat16_t *embedding_row(__gm__ int64_t *args, int token)
{
    constexpr int Width = 5120;
    constexpr int Shard = dsv41_k7::draft::kVocabPerRank;
    auto *peers = dsv41::data<uint64_t>(args, 2);
    auto *weights = reinterpret_cast<__gm__ bfloat16_t *>(__builtin_cce_ld_dev(peers + token / Shard, 0));
    return weights + (token % Shard) * Width;
}

__aicore__ inline void embed_row(__gm__ int64_t *args, int row)
{
    using namespace pto;
    constexpr int Width = 5120, Streams = 4, Vocab = 129280;
    auto *ids = dsv41::data<uint32_t>(args, 0);
    const int id = static_cast<int32_t>(__builtin_cce_ld_dev(ids + row, 0));
    const int token = id < 0 ? 0 : id < Vocab ? id : Vocab - 1;
    auto *residual = dsv41::data<float>(args, 1) + row * Streams * Width;
    Tile<TileType::Vec, bfloat16_t, 1, Width> word;
    Tile<TileType::Vec, float, 1, Width> value;
    TASSIGN(word, 0);
    TASSIGN(value, Width * sizeof(bfloat16_t));
    dsv41::GM<bfloat16_t, 1, Width> source(embedding_row(args, token));
    TLOAD(word, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(value, word, RoundMode::CAST_NONE);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int channel = 0; channel < Streams; ++channel) {
        dsv41::GM<float, 1, Width> out(residual + channel * Width);
        TSTORE(out, value);
    }
    pipe_barrier(PIPE_MTE3);
}
} // namespace resident
#endif
