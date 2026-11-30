// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "mk1_stage_args.hpp"
#include "mk1_attend_live_heads.hpp"

namespace mk1_stage_attend {

constexpr int PartialHeads = 8;

namespace {

constexpr int WindowParts = 5;
constexpr int SparseParts = 16;
constexpr int GroupsPerToken = WindowParts;

template <bool Compressed>
struct PartitionArguments {
    mk1::StageArgs args;

    __aicore__ inline int64_t operator[](int index) const
    {
        if (index == 1) return args[Compressed ? 5 : 1];
        if (index == 2) return args[Compressed ? 6 : 2];
        if (index == 8) return args[Compressed ? 9 : 7];
        if (index == 9) return args[Compressed ? 10 : 8];
        if (index == 13) return args[14];
        if (index == 15) return Compressed ? SparseParts : WindowParts;
        if (index == 16) return args[Compressed ? 17 : 16];
        return args[index];
    }
};

template <bool Compressed, int Slot>
__aicore__ inline void partition(mk1::StageArgs args, int token, int part, bool first, int query_slot = 0,
                                 bool prestaged = false, bool wait_prev_slot = false,
                                 bool set_next_slot = false, bool defer_final_fix = false)
{
    constexpr int Parts = Compressed ? SparseParts : WindowParts;
    const int output = (token * Parts + part) * PartialHeads;
    const PartitionArguments<Compressed> view{args};
#ifdef __DAV_CUBE__
    cube_attention<Slot, PartialHeads>(view, token, output, first, query_slot, prestaged,
                                       wait_prev_slot, set_next_slot, defer_final_fix);
#elif defined(__DAV_VEC__)
    vector_attention<Slot, PartialHeads, Compressed>(view, token, part, output);
#endif
}

#ifdef __DAV_VEC__
template <bool FirstCompressed, bool SecondCompressed, int Slot>
__aicore__ inline void partition_pair(mk1::StageArgs args, int token0, int part0, int token1, int part1)
{
    constexpr int Parts0 = FirstCompressed ? SparseParts : WindowParts;
    constexpr int Parts1 = SecondCompressed ? SparseParts : WindowParts;
    const int out0 = (token0 * Parts0 + part0) * PartialHeads;
    const int out1 = (token1 * Parts1 + part1) * PartialHeads;
    const PartitionArguments<FirstCompressed> view0{args};
    const PartitionArguments<SecondCompressed> view1{args};
    vector_attention_pair<Slot, PartialHeads, FirstCompressed, SecondCompressed>(
        view0, token0, part0, out0, view1, token1, part1, out1);
}
#endif

template <int Slot>
__aicore__ inline void group_job(mk1::StageArgs args, int token, int group, int job,
                                 bool wait_prev_slot = false, bool set_next_slot = false,
                                 bool defer_final_fix = false)
{
    // Each group gets one window partition and a disjoint stripe of sparse
    // partitions. Write every partial at its original Merge index.
    if (job == 0) {
        partition<false, Slot>(args, token, group, true, 0, false, wait_prev_slot, set_next_slot, defer_final_fix);
    } else {
        partition<true, Slot>(args, token, group + (job - 1) * GroupsPerToken, false, 0, false,
                              wait_prev_slot, set_next_slot, defer_final_fix);
    }
}

// Each spare Cube handles the last sparse partition of three rows.
__aicore__ inline void last_sparse_partitions(mk1::StageArgs args, int first)
{
#ifdef __DAV_CUBE__
    const PartitionArguments<true> view{args};
    for (int job = 0; job < 3; ++job)
        stage_attention_query(view, first + job, job);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    partition<true, 0>(args, first, SparseParts - 1, true, 0, true, false, true, true);
    partition<true, 1>(args, first + 1, SparseParts - 1, true, 1, true, false, false, true);
    partition<true, 0>(args, first + 2, SparseParts - 1, true, 2, true, true, false, false);
#elif defined(__DAV_VEC__)
    if (get_subblockid() == 0) {
        partition_pair<true, true, 0>(args, first, SparseParts - 1, first + 2, SparseParts - 1);
    } else {
        partition<true, 1>(args, first + 1, SparseParts - 1, true);
    }
#endif
}

template <int Slot>
__aicore__ inline void overflow(mk1::StageArgs args, int first, int count)
{
    // Part 15 is the fifth job on the first triplet of each token. The
    // last two triplets take three such jobs each and retain original slots.
    for (int job = Slot; job < count; job += 2)
        partition<true, Slot>(args, first + job, SparseParts - 1, true);
}


}  // namespace

__aicore__ inline void run(mk1::StageArgs args)
{
    const int cluster = get_block_idx(args);
    const int grouped = args[13] * GroupsPerToken;
    if (cluster >= grouped) {
        const int first = (cluster - grouped) * 3;
        const int count = args[13] - first < 3 ? args[13] - first : 3;
#if defined(__DAV_CUBE__)
        for (int job = 0; job < count; ++job) {
            if (job % 2 == 0) partition<true, 0>(args, first + job, SparseParts - 1, true);
            else partition<true, 1>(args, first + job, SparseParts - 1, true);
        }
#elif defined(__DAV_VEC__)
        if (get_subblockid() == 0) overflow<0>(args, first, count);
        else overflow<1>(args, first, count);
#endif
        return;
    }
    const int token = cluster / GroupsPerToken;
    if (token >= args[13]) return;
    const int group = cluster % GroupsPerToken;
    constexpr int jobs = 4;
#ifdef __DAV_CUBE__
    for (int job = 0; job < jobs; ++job) {
        if (job % 2 == 0) {
            group_job<0>(args, token, group, job);
        } else {
            group_job<1>(args, token, group, job);
        }
    }
#elif defined(__DAV_VEC__)
    if (get_subblockid() == 0) {
        for (int job = 0; job < jobs; job += 2) group_job<0>(args, token, group, job);
    } else {
        for (int job = 1; job < jobs; job += 2) group_job<1>(args, token, group, job);
    }
#endif
}

}  // namespace mk1_stage_attend
