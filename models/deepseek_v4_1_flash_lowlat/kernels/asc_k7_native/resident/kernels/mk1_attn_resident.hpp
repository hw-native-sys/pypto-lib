// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "../resident_target_geometry.hpp"

#include <cstdint>

namespace dsv41::mk1_abi {

inline constexpr int Clusters = 32;
inline constexpr int Rows = ::resident::TargetRows;
inline constexpr int Heads = 8;
inline constexpr int HeadWidth = 512;
inline constexpr int HiddenWidth = 5120;
inline constexpr int PaddedRows = 16;
inline constexpr int QueryRank = 1280;
inline constexpr int OutputRank = 1024;

enum class FrontArg : int {
    Collapsed, SquareSums, Gamma, Counts, Normalized, InputPayload, InputScales,
    QueryAWeight, QueryAScales, KVWeight, KVScales, RawQuery, RawKV, QueryGamma,
    QueryLatent, QueryPayload, QueryScales, QueryBWeight, QueryBScales,
    UnrotatedQuery, KVGamma, Cosine, Sine, PublishSlots, WindowCache, RotatedQuery,
    Count,
};

enum class BackArg : int {
    WindowNumerators, WindowStats, SparseNumerators, SparseStats, Sink,
    Cosine, Sine, Counts, MergedPayload, MergedScales, OutputAWeight, OutputAScales,
    OutputLatentPayload, OutputLatentScales, OutputBWeight, OutputBScales, Output,
    Count,
};

enum class FullSuffixArg : int {
    WindowNumerators = static_cast<int>(FrontArg::Count), WindowStats, SparseNumerators, SparseStats,
    Sink, MergedPayload, MergedScales, OutputAWeight, OutputAScales, OutputLatentPayload,
    OutputLatentScales, OutputBWeight, OutputBScales, Output,
    WindowSlots, KeyPositions, QueryPositions, CompressedCache, TopIndices,
    Count,
};

inline constexpr int FrontDescriptorCount = static_cast<int>(FrontArg::Count);
inline constexpr int BackDescriptorCount = static_cast<int>(BackArg::Count);
inline constexpr int FullDescriptorCount = static_cast<int>(FullSuffixArg::Count);

}  // namespace dsv41::mk1_abi

#if defined(DSPARK_MK1) && DSPARK_MK1 == 1 && (defined(__DAV_CUBE__) || defined(__DAV_VEC__))
#include "mk1_full_syncall.hpp"

namespace dsv41 {

static_assert(mk1_abi::FullDescriptorCount == mk1::FullInputs);
static_assert(mk1_abi::Clusters == mk1::Clusters);

// All 96 lanes of a native hard-MIX 1:2 grid enter each call with the same mode.
// Each packet is a GM array of addresses of caller-owned Tensor descriptors.
// The calling layer owns the final join before any cross-triplet consumer reads
// the outputs. Full uses the first 26 descriptors as its Front packet.
// Full rotates the Q tails in place in the UnrotatedQuery buffer. The separate
// Front entry publishes both its raw Q and its separate RotatedQuery output.
// Q-A and KV weights and E8M0 codes are packed by output tile, then K panels
// 2048/2048/1024. Q-A uses sixteen 64-column and eight 32-column tiles. KV
// uses eight 64-column tiles. Each panel keeps NZ payload and MX_B_NN codes.
// WindowCache rows use 544 bytes. CompressedCache rows use 320 bytes.
// Both are contiguous two-dimensional Tensor views. WindowSlots and KeyPositions have 160 padded entries.
// Back and Full return the M16 x 5120 BF16 O-B output in the supplied wire.
// A prenorm_ready caller supplies InputPayload and InputScales from a completed
// RMS for this layer's residual, gamma and active mask, including padded rows.

__aicore__ inline void run_mk1_front(__gm__ const int64_t* descriptors, int cluster, bool prenorm_ready)
{
    int64_t input[mk1_abi::FrontDescriptorCount];
    for (int i = 0; i < mk1_abi::FrontDescriptorCount; ++i) input[i] = descriptors[i];
    mk1::front(input, cluster, true, prenorm_ready);
}

__aicore__ inline void run_mk1_front(__gm__ const int64_t* descriptors, int cluster)
{
    run_mk1_front(descriptors, cluster, false);
}

__aicore__ inline void run_mk1_back(__gm__ const int64_t* descriptors, int cluster)
{
    int64_t input[mk1_abi::BackDescriptorCount];
    for (int i = 0; i < mk1_abi::BackDescriptorCount; ++i) input[i] = descriptors[i];
    mk1::back(input, cluster);
}

__aicore__ inline void run_mk1_full(__gm__ const int64_t* descriptors, int cluster, bool prenorm_ready)
{
    int64_t input[mk1_abi::FullDescriptorCount];
    for (int i = 0; i < mk1_abi::FullDescriptorCount; ++i) input[i] = descriptors[i];
    mk1::full(input, cluster, prenorm_ready);
}

__aicore__ inline void run_mk1_full(__gm__ const int64_t* descriptors, int cluster)
{
    run_mk1_full(descriptors, cluster, false);
}

}  // namespace dsv41
#endif
