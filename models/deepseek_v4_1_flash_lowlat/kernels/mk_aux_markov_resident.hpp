// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_vocab.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
namespace dsv41::aux::markov_projection {
#define kernel_entry mk_aux_markov_projection
#include "markov_score.cpp"
#undef kernel_entry
}
#if defined(__DAV_VEC__)
namespace dsv41::aux::markov_confidence {
#define kernel_entry mk_aux_markov_confidence
#include "vocab_confidence.cpp"
#undef kernel_entry
}
#endif
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux {

struct MarkovArgs {
    Mesh mesh;
    uint64_t score[Steps];
    uint64_t confidence[Steps];
    VocabJoin select[Steps];
    uint64_t embedding;
    uint64_t previous_weight;
    uint64_t anchor;
    uint64_t enabled;
    uint64_t receipt;
};
static_assert(sizeof(MarkovArgs) == 408);

#if defined(__DAV_VEC__)
__aicore__ inline void markov_embed(const __gm__ MarkovArgs& args, int step)
{
    constexpr int VocabSize = 129280;
    constexpr int HiddenRank = 256;
    auto* previous = pointer<int32_t>(step == 0 ? args.anchor : args.select[step - 1].winner_ids);
    auto* enabled = pointer<int32_t>(args.enabled);
    dcci(previous, SINGLE_CACHE_LINE);
    dcci(enabled, SINGLE_CACHE_LINE);
    auto* embedding = pointer<bfloat16_t>(args.embedding);
    Tile<TileType::Vec, bfloat16_t, M, HiddenRank> zero;
    TASSIGN(zero, 0);
    if (step == 0) {
        TEXPANDS(zero, static_cast<bfloat16_t>(0.0f));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GM<bfloat16_t, M, HiddenRank> dst(embedding);
        TSTORE(dst, zero);
        pipe_barrier(PIPE_MTE3);
    }
    if (*enabled == 1) {
        int token = *previous;
        if (token < 0) token = 0;
        if (token >= VocabSize) token = VocabSize - 1;
        using Row = Tile<TileType::Vec, bfloat16_t, 1, HiddenRank>;
        Row input;
        TASSIGN(input, 0);
        GM<bfloat16_t, 1, HiddenRank> src(pointer<bfloat16_t>(args.previous_weight) + token * HiddenRank);
        GM<bfloat16_t, 1, HiddenRank> dst(embedding);
        TLOAD(input, src);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(dst, input);
    }
}
#endif

// One 32-triplet native MIX invocation. Each of the five phases owns a
// separate mailbox row so a faster peer cannot overwrite a live winner.
__aicore__ inline void run_markov(const __gm__ MarkovArgs& args)
{
    const auto start = get_sys_cnt();
    for (int step = 0; step < Steps; ++step) {
#if defined(__DAV_VEC__)
        if (role() == 1 && get_block_idx() == 0) markov_embed(args, step);
#endif
        join();
        markov_projection::mk_aux_markov_projection(pointer<int64_t>(args.score[step]));
        join();
#if defined(__DAV_VEC__)
        if (role() == 2 && get_block_idx() == 1)
            markov_confidence::mk_aux_markov_confidence(pointer<int64_t>(args.confidence[step]));
#endif
        vocab_join(args.select[step], args.mesh, 1, args.mesh.phase + step);
    }
    finish(args.receipt, args.mesh.epoch, start);
}

}  // namespace dsv41::aux
