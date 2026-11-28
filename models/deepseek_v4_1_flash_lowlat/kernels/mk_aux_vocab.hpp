// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_shared.hpp"
#include "vocab_argmax.hpp"
#include "phase2_codec.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#if defined(__DAV_VEC__)
namespace dsv41::aux::fold_impl {
#define kernel_entry mk_aux_fold_impl
#include "vocab_rank_argmax.cpp"
#undef kernel_entry
}
#endif
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux {

struct VocabJoin {
    uint64_t fold;
    uint64_t scores;
    uint64_t ids;
    uint64_t local;
    uint64_t winner_scores;
    uint64_t winner_ids;
};
static_assert(sizeof(VocabJoin) == 48);

__aicore__ inline void vocab_join(const __gm__ VocabJoin& args, const __gm__ Mesh& mesh, int rows, int phase)
{
#if defined(__DAV_VEC__)
    const int block = get_block_idx();
    if (role() == 1 && block < rows) {
        fold_impl::mk_aux_fold_impl(pointer<int64_t>(args.fold));
    }
#endif
    join();
#if defined(__DAV_VEC__)
    if (role() == 1 && block == 0) {
        auto* pair = pointer<int32_t>(args.local);
        for (int row = 0; row < rows; ++row) {
            auto* score = pointer<float>(args.scores) + row * PairWords;
            auto* id = pointer<int32_t>(args.ids) + row * PairWords;
            dcci(score, SINGLE_CACHE_LINE);
            dcci(id, SINGLE_CACHE_LINE);
            pair[2 * row] = __builtin_bit_cast(int32_t, *score);
            pair[2 * row + 1] = *id;
        }
        dcci(pair, SINGLE_CACHE_LINE);
    }
#endif
    join();
#if defined(__DAV_VEC__)
    if (role() == 1)
        send<PairWords>(mesh, pointer<int32_t>(args.local), phase, block);
    // The row lanes may wait while other lanes are sending. The transfer
    // phase is finished by the join before any lane enters the next step.
    if (role() == 2 && block < rows) {
        auto* own = pointer<int32_t>(args.local) + 2 * block;
        dcci(own, SINGLE_CACHE_LINE);
        float score = __builtin_bit_cast(float, own[0]);
        int token = own[1];
        for (int peer = 0; peer < mesh.ranks; ++peer) {
            if (peer == mesh.rank || !wait_peer(mesh, phase, peer, block)) continue;
            auto* pair = payload_slot<PairWords>(mesh, phase, peer) + 2 * block;
            dcci(pair, SINGLE_CACHE_LINE);
            const auto other = __builtin_bit_cast(float, pair[0]);
            const auto id = pair[1];
            if (other > score || (other == score && id < token)) {
                score = other;
                token = id;
            }
        }
        auto* out_id = pointer<int32_t>(args.winner_ids) + block * PairWords;
        auto* out_score = pointer<float>(args.winner_scores) + block * PairWords;
        *out_id = token;
        *out_score = score;
        dcci(out_id, SINGLE_CACHE_LINE);
        dcci(out_score, SINGLE_CACHE_LINE);
    }
#endif
    join();
}

}  // namespace dsv41::aux
