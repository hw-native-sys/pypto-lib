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
__aicore__ inline void partition(mk1::StageArgs args, int token, int part, bool first)
{
    constexpr int Parts = Compressed ? SparseParts : WindowParts;
    const int output = (token * Parts + part) * PartialHeads;
    const PartitionArguments<Compressed> view{args};
#ifdef __DAV_CUBE__
    cube_attention<Slot, PartialHeads>(view, token, output, first);
#elif defined(__DAV_VEC__)
    vector_attention<Slot, PartialHeads, Compressed>(view, token, part, output);
#endif
}

template <int Slot>
__aicore__ inline void group_job(mk1::StageArgs args, int token, int group, int job)
{
    // Each group gets one window partition and a disjoint stripe of sparse
    // partitions. Write every partial at its original Merge index.
    if (job == 0) {
        partition<false, Slot>(args, token, group, true);
    } else {
        partition<true, Slot>(args, token, group + (job - 1) * GroupsPerToken, false);
    }
}

}  // namespace

__aicore__ inline void run(mk1::StageArgs args)
{
    const int cluster = get_block_idx(args);
    const int token = cluster / GroupsPerToken;
    if (token >= args[13]) return;
    const int group = cluster % GroupsPerToken;
    const int jobs = 1 + (SparseParts + GroupsPerToken - 1 - group) / GroupsPerToken;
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
