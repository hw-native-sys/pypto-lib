#include "mode_a_profile_clock.hpp"
// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "mxfp8_projection_m16.hpp"

namespace dsv41::mk2 {
constexpr int Clusters = 32, Rows = 6, Width = 5120, LocalWidth = 640;
constexpr int Experts = 384, GatePanels = 6, SharedWidth = 320, RoutedWidth = 2304;
constexpr int RouteSlots = 36, Router = 24;
constexpr int PackWords = 32, ArgumentWords = 48;
constexpr int LaneWords = 256;
constexpr int DescriptorCount = 30;
constexpr int EntryWords = DescriptorCount + 2;
constexpr int ReceiptWords = 8;
constexpr int WorkspaceBytes = 2 * 1024 * 1024;

enum TensorArg {
    Collapsed, Squares, Gamma, Active, Ones, RouterWeight, Bias,
    SharedW1, SharedS1, SharedW3, SharedS3, SharedW2, SharedS2,
    RoutedW1, RoutedS1, RoutedW3, RoutedS3, RoutedW2, RoutedS2,
    Normalized, InputPayload, InputScales, GateParts,
    Ids, Weights, ExpertIds, Counts, Tokens, RouteWeights, Reverse,
    SharedGate, SharedUp, SharedPayload, SharedScales, SharedOutput,
    RoutedPayload, RoutedScales, Wire,
};

enum OuterArg {
    OuterIds = 19, OuterWire = 26, OuterPackets = 27,
    OuterReceipt = 28, OuterWorkspace = 29, OuterGeneration = 30, OuterRank = 31,
};

struct Region {
    TensorArg argument;
    int bytes;
};

constexpr Region Regions[] = {
    {Normalized, M * Width * 2}, {InputPayload, M * Width}, {InputScales, M * Width / Group},
    {GateParts, 4 * M * Experts * 4}, {SharedGate, M * SharedWidth * 2}, {SharedUp, M * SharedWidth * 2},
    {SharedPayload, M * SharedWidth}, {SharedScales, M * SharedWidth / Group}, {SharedOutput, M * Width * 4},
    {RoutedPayload, RouteSlots * M * RoutedWidth}, {RoutedScales, RouteSlots * M * RoutedWidth / Group},
};
static_assert(OuterGeneration == DescriptorCount && OuterRank + 1 == EntryWords);
static_assert((ArgumentWords + PackWords) * sizeof(int64_t) + sizeof(Regions) / sizeof(Region) * sizeof(Tensor)
              <= LaneWords * sizeof(int64_t));

enum class W2PanelLayout : uint8_t {
    Band640,       // The existing 256/256/128-column groups.
    Contiguous160  // Offline-packed 160-column panels in output order.
};

struct Mk2Args {
    __gm__ int64_t* descriptors;
    bool prenorm_ready = false;
    // When these descriptors are zero, the caller has filled the lane workspace.
    int64_t normalized = 0;
    int64_t input_payload = 0;
    int64_t input_scales = 0;
    W2PanelLayout w2_layout = W2PanelLayout::Band640;
    // The caller may reuse lane packets after preparing them with the same
    // descriptors and fencing their publication before entering MK2.
    bool packets_ready = false;
    // W1/W3 each contain the stock stream followed by an equal-size
    // two-way K-split stream using twelve 128- and four 192-column panels.
    bool split_k_w13 = false;
    // With prenorm_ready, each AIV publishes its input slice using
    // mesh_publication::publish_rms() instead of a separate full-MIX join.
    bool wait_for_prenorm = false;
};

struct Lane {
    __gm__ int64_t* args;
    __gm__ int64_t* scratch;
    __gm__ int64_t* receipt;
    uint32_t generation;
    uint32_t rank;
    uint64_t stamps[6];
    int block;

    __aicore__ Lane(__gm__ int64_t* source, int block_id, int kernel_role, bool packets_ready = false)
        : args(data<int64_t>(source, OuterPackets) + LaneWords * (3 * block_id + kernel_role)),
          scratch(args + ArgumentWords),
          receipt(data<int64_t>(source, OuterReceipt) + ReceiptWords * (3 * block_id + kernel_role)),
          generation(source[OuterGeneration]), rank(source[OuterRank]), block(block_id)
    {
        if (packets_ready) return;
        for (int i = 0; i < OuterIds; ++i) args[i] = source[i];
        for (int i = 0; i <= Reverse - Ids; ++i) args[Ids + i] = source[OuterIds + i];
        args[Wire] = source[OuterWire];
        auto* descriptor = reinterpret_cast<__gm__ Tensor*>(scratch + PackWords);
        auto* workspace = data<uint8_t>(source, OuterWorkspace);
        int offset = 0;
        // These lane-private descriptor views are used by data<T> only.
        for (int i = 0; i < sizeof(Regions) / sizeof(Region); ++i) {
            const auto region = Regions[i];
            descriptor[i].buffer.addr = reinterpret_cast<uint64_t>(workspace + offset);
            descriptor[i].buffer.size = region.bytes;
            descriptor[i].start_offset = 0;
            args[region.argument] = reinterpret_cast<int64_t>(descriptor + i);
            offset += (region.bytes + 63) & ~63;
        }
    }

    template <typename... Value>
    __aicore__ __gm__ int64_t* packet(Value... values)
    {
        const int64_t words[] = {static_cast<int64_t>(values)...};
        static_assert(sizeof...(values) <= PackWords);
        for (int i = 0; i < sizeof...(values); ++i) scratch[i] = words[i];
        return scratch;
    }

    // FFTS IDs 11, 12, 13, 28 and 29 belong to hard MIX. The reused
    // W13 and W2 intrinsics use disjoint, intra-triplet event IDs.
    __aicore__ void join(int stage)
    {
        // Commit FIX/MTE3 stores before publishing this lane's arrival.
        // Consumer scalar reads of shared GM use the constituent kernels'
        // acquire_route_ids / dcci, after the join.
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::Mix>();
        stamps[stage] = dsv41_mode_a_profile_tick();
    }

    __aicore__ void complete()
    {
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        stamps[5] = dsv41_mode_a_profile_tick();
        for (int i = 0; i < sizeof(stamps) / sizeof(stamps[0]); ++i) receipt[1 + i] = stamps[i];
        receipt[0] = generation;
        dcci(receipt, SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
};
}  // namespace dsv41::mk2
