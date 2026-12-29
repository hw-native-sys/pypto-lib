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
    bool planned = false;

    __aicore__ inline int rows() const { return args[13]; }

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
                                 bool set_next_slot = false, bool defer_final_fix = false,
                                 bool planned = false, bool isolated_keys = false)
{
    constexpr int Parts = Compressed ? SparseParts : WindowParts;
    const int output = (token * Parts + part) * PartialHeads;
    const PartitionArguments<Compressed> view{args, planned};
#ifdef __DAV_CUBE__
    cube_attention<Slot, PartialHeads>(view, token, output, first, query_slot, prestaged,
                                       wait_prev_slot, set_next_slot, defer_final_fix, isolated_keys);
#elif defined(__DAV_VEC__)
    vector_attention<Slot, PartialHeads, Compressed>(view, token, part, output, isolated_keys);
#endif
}

#ifdef __DAV_VEC__
template <bool FirstCompressed, bool SecondCompressed, int Slot, bool OnlyPlanned = false>
__aicore__ inline void partition_pair(mk1::StageArgs args, int token0, int part0, int token1, int part1,
                                      bool planned = false, bool isolated_keys = false, bool prefetched = false)
{
    constexpr int Parts0 = FirstCompressed ? SparseParts : WindowParts;
    constexpr int Parts1 = SecondCompressed ? SparseParts : WindowParts;
    const int out0 = (token0 * Parts0 + part0) * PartialHeads;
    const int out1 = (token1 * Parts1 + part1) * PartialHeads;
    const PartitionArguments<FirstCompressed> view0{args, planned};
    const PartitionArguments<SecondCompressed> view1{args, planned};
    vector_attention_pair<Slot, PartialHeads, FirstCompressed, SecondCompressed, OnlyPlanned>(
        view0, token0, part0, out0, view1, token1, part1, out1, isolated_keys, prefetched);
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

constexpr int K7WindowGroups = 4;

__attribute__((noinline))
__aicore__ inline void window_k7(mk1::StageArgs args, int job, bool isolated_keys = false,
                                  bool prefetch_plan = false, const WindowPreparation* prepared = nullptr)
{
    const int row = job / K7WindowGroups;
    const int part = job % K7WindowGroups;
    const PartitionArguments<false> view{args};
#if defined(__DAV_VEC__)
    if (get_subblockid() != 0) return;
    auto* plan = prefetch_plan ? mk1::data<int32_t>(args, 6) : nullptr;
    const int key_part = row * SparseParts + part;
    if (part != 0) {
        vector_window_single<PartialHeads>(view, row, part, (row * WindowParts + part) * PartialHeads,
                                          isolated_keys, plan, key_part, prepared);
        return;
    }
#else
    if (part != 0) {
        partition<false, 0>(args, row, part, true, 0, false, false, false, false, false, isolated_keys);
        return;
    }
#endif

#if defined(__DAV_CUBE__)
    // Host reserves sixteen numerator rows per logical part, legacy uses eight.
    const int after_legacy = args[13] * WindowParts * PartialHeads;
    cube_attention<0, Heads>(view, row, after_legacy + row * Heads, true,
                            0, false, false, false, false, isolated_keys);
#elif defined(__DAV_VEC__)
    vector_window_ends<PartialHeads>(view, row, row * WindowParts * PartialHeads, isolated_keys, plan, key_part, prepared);
#endif
}

#ifdef __DAV_VEC__
__aicore__ inline WindowPreparation window_history(mk1::StageArgs args, int job, __gm__ int32_t* writes)
{
    const PartitionArguments<false> view{args};
    return stage_window_history(view, writes, job / K7WindowGroups, job % K7WindowGroups);
}
#endif

// AIV-only row arrivals cover the local FIX numerator and both MTE3
// statistics writers. Each row owns four clusters and two heads per cluster.
constexpr int RowAttendLocal = 10;

__aicore__ inline void pre_arrive_attend(int block)
{
#ifdef __DAV_VEC__
    const int row = block / K7WindowGroups;
    for (int i = 0; i < ::resident::TargetRows; ++i)
        if (i != row) ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, i));
#endif
}

__aicore__ inline void row_attend_ready(int block)
{
#ifdef __DAV_CUBE__
    PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
    set_intra_block(PIPE_S, RowAttendLocal);
    set_intra_block(PIPE_S, RowAttendLocal + 16);
#elif defined(__DAV_VEC__)
    const int row = block / K7WindowGroups;
    wait_intra_block(PIPE_S, RowAttendLocal);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, row));
    wait_flag_dev(PIPE_S, row);
#endif
}

__aicore__ inline void retire_attend(int block)
{
#ifdef __DAV_VEC__
    const int row = block / K7WindowGroups;
    for (int i = 0; i < ::resident::TargetRows; ++i)
        if (i != row) wait_flag_dev(PIPE_S, i);
#endif
}

struct NoSparseProbe {
    __aicore__ uint64_t begin() const { return 0; }
    __aicore__ void end(uint64_t, uint16_t) const {}
};

template <typename Probe = NoSparseProbe, bool OnlyPlanned = false, bool FullReplay = false, int VecRole = 0>
__aicore__ inline void sparse_k7(mk1::StageArgs args, int job, int parts, bool planned = false, Probe probe = {}, bool query_live = false, bool first_plan_prefetched = false)
{
    const int row = job / K7WindowGroups;
    const int group = job % K7WindowGroups;
    // With all 16 parts live each of the four groups has two pairs.
    static_assert(!FullReplay || (SparseParts == 16 && K7WindowGroups == 4));
    const int count = FullReplay ? 4 : (parts + K7WindowGroups - 1 - group) / K7WindowGroups;
#if defined(__DAV_CUBE__)
    static_assert(2 * KeyBytes == 65536 && 2 * Heads * Dim * sizeof(float) == 65536);
    static_assert(Heads * Dim * sizeof(B) + 2 * ProbBytes == 18432);
    const PartitionArguments<true> view{args, planned};
    // An independently staged query and high key banks have separate lifetimes.
    const bool high_keys = OnlyPlanned || query_live;
    for (int first = 0; first < count; first += 2) {
        const int part = group + first * K7WindowGroups;
        const int output = (row * SparseParts + part) * PartialHeads;
        const bool pair = first + 1 < count;
        const auto qk_begin = probe.begin();
        cube_sparse_qk<0>(view, row, first == 0 && !query_live, first != 0, high_keys);
        if (pair) cube_sparse_qk<1>(view, row, false, first != 0, high_keys);
        probe.end(qk_begin, 0x6c);
        const auto pv_begin = probe.begin();
        cube_sparse_pv<0, PartialHeads>(view, output, first + 2 < count, high_keys);
        if (pair) cube_sparse_pv<1, PartialHeads>(view, output + K7WindowGroups * PartialHeads,
                                                first + 3 < count, high_keys);
        probe.end(pv_begin, 0x6d);
    }
    if (count) PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
#elif defined(__DAV_VEC__)
    const int lane = VecRole == 1 ? 0 : (VecRole == 2 ? 1 : static_cast<int>(get_subblockid()));
    if constexpr (OnlyPlanned) {
        // The fixed 16-part replay gives each lane two jobs. The event index,
        // L1 destinations and UB bank offsets are independent parameters.
        const int first = group + lane * K7WindowGroups;
        const int next = first + 2 * K7WindowGroups;
        const int output = (row * SparseParts + first) * PartialHeads;
        const PartitionArguments<true> view{args, planned};
        vector_planned_stripe<PartialHeads>(view, row, first, next, output,
            output + 2 * K7WindowGroups * PartialHeads, lane, lane == 0 && first_plan_prefetched);
    } else
    if constexpr (FullReplay && VecRole != 0) {
        constexpr int StaticLane = VecRole - 1;
        const int first = group + StaticLane * K7WindowGroups;
        const int next = first + 2 * K7WindowGroups;
        partition_pair<true, true, StaticLane, OnlyPlanned>(
            args, row, first, row, next, planned, query_live, StaticLane == 0 && first_plan_prefetched);
    } else if (lane + 2 < count) {
        const int first = group + lane * K7WindowGroups;
        const int next = first + 2 * K7WindowGroups;
        if (lane) partition_pair<true, true, 1, OnlyPlanned>(args, row, first, row, next, planned, query_live);
        else partition_pair<true, true, 0, OnlyPlanned>(args, row, first, row, next, planned, query_live,
                                                            first_plan_prefetched);
    } else if (lane < count) {
        const int part = group + lane * K7WindowGroups;
        if (lane) partition<true, 1>(args, row, part, false, 0, false, false, false, false, planned, query_live);
        else partition<true, 0>(args, row, part, false, 0, false, false, false, false, planned, query_live);
    }
#endif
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
