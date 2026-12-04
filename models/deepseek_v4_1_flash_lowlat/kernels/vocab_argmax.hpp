// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include <limits>
#include "bf16_vocab.hpp"

namespace dsv41 {

constexpr int VocabWorkers = 64;
constexpr int ArgmaxPitch = 8;

#ifdef __DAV_VEC__
template <bool Add>
__aicore__ inline void argmax_values(
    __ubuf__ float* left, __ubuf__ float* right, __ubuf__ int32_t* tokens,
    __ubuf__ float* max_out, __ubuf__ int32_t* id_out, int32_t base, int count)
{
    __VEC_SCOPE__ {
        uint32_t valid = count;
        const MaskReg active = plt_b32(valid, POST_UPDATE);
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg scalar = pset_b32(PAT_VL1);
        RegTensor<float> value, score, padding;
        vlds(value, left, 0, NORM);
        if constexpr (Add) {
            RegTensor<float> extra;
            vlds(extra, right, 0, NORM);
            vadd(value, value, extra, active, MODE_ZEROING);
        }
        vbr(padding, -std::numeric_limits<float>::infinity());
        vsel(value, value, padding, active);
        vcmax(score, value, all);
        vdup(score, score, all, POS_LOWEST, MODE_ZEROING);
        RegTensor<int32_t> ids, avoid, winner;
        if (tokens != nullptr) {
            vlds(ids, tokens, 0, NORM);
        } else {
            vci(ids, base, INC_ORDER);
        }
        MaskReg ties;
        vcmp_eq(ties, score, value, active);
        vbr(avoid, INT32_MAX);
        vsel(ids, ids, avoid, ties);
        vcmin(winner, ids, all);
        vsts(score, max_out, 0, ONEPT_B32, scalar);
        vsts(winner, id_out, 0, ONEPT_B32, scalar);
    }
}

template <int Rows>
struct WorkerWinners {
    using Scores = Tile<TileType::Vec, float, Rows, ArgmaxPitch>;
    using Tokens = Tile<TileType::Vec, int32_t, Rows, ArgmaxPitch>;
    Scores scores, next_scores;
    Tokens tokens, next_tokens;

    __aicore__ WorkerWinners()
    {
        TASSIGN(scores, 12288);
        TASSIGN(tokens, 12800);
        TASSIGN(next_scores, 13312);
        TASSIGN(next_tokens, 13824);
    }

    template <int Columns, bool Add>
    __aicore__ void update(__ubuf__ float* left, __ubuf__ float* right, int base, int rows, bool first)
    {
        for (int row = 0; row < rows; ++row) {
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
            if constexpr (Add && (Columns == 16 || Columns == 32 || Columns == 64)) {
                constexpr auto fold = Columns == 16 ? ::pypto_direct::markov_tail16 :
                    Columns == 32 ? ::pypto_direct::markov_tail32 : ::pypto_direct::markov_tile_fold;
                fold(left + row * Columns, right, (__ubuf__ float*)next_scores.data() + row * ArgmaxPitch,
                     (__ubuf__ int32_t*)next_tokens.data() + row * ArgmaxPitch, base);
                continue;
            }
#endif
            argmax_values<Add>(left + row * Columns, right, nullptr,
                                        (__ubuf__ float*)next_scores.data() + row * ArgmaxPitch,
                                        (__ubuf__ int32_t*)next_tokens.data() + row * ArgmaxPitch, base, Columns);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        for (int row = 0; row < rows; ++row) {
            int at = row * ArgmaxPitch;
            const float candidate = next_scores.GetValue(at);
            const int id = next_tokens.GetValue(at);
            if (first || candidate > scores.GetValue(at) ||
                (candidate == scores.GetValue(at) && id < tokens.GetValue(at))) {
                scores.SetValue(at, candidate);
                tokens.SetValue(at, id);
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    }

    __aicore__ void publish(__gm__ float* dest_scores, __gm__ int32_t* dest_ids,
                           int worker, int workers, int rows)
    {
        store(dest_scores, dest_ids, worker, rows);
        if (worker + workers < VocabWorkers) {
            for (int row = 0; row < rows; ++row) {
                scores.SetValue(row * ArgmaxPitch, -std::numeric_limits<float>::infinity());
                tokens.SetValue(row * ArgmaxPitch, INT32_MAX);
            }
            for (int padding = worker + workers; padding < VocabWorkers; padding += workers) {
                store(dest_scores, dest_ids, padding, rows);
            }
        }
    }

    __aicore__ void store(__gm__ float* dest_scores, __gm__ int32_t* dest_ids, int worker, int rows)
    {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        pto_copy_ubuf_to_gm_align_v2(dest_scores + worker, (__ubuf__ float*)scores.data(),
                                     0, rows, sizeof(float), 0, VocabWorkers * sizeof(float), 32);
        pto_copy_ubuf_to_gm_align_v2(dest_ids + worker, (__ubuf__ int32_t*)tokens.data(),
                                     0, rows, sizeof(int32_t), 0, VocabWorkers * sizeof(int32_t), 32);
        pipe_barrier(PIPE_ALL);
    }
};
#endif

}  // namespace dsv41
