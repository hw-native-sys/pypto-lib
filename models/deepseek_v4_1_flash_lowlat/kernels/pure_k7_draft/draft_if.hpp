// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include <stdint.h>
#include <stddef.h>
#include "config.hpp"
#include "moe_draft_local_contract.hpp"

namespace dsv41_k7::draft {

inline constexpr int kVocabPerRank = 16160;
inline constexpr int kMarkovPredecessorRows = kTpWorldSize * kVocabPerRank;
inline constexpr size_t kMarkovTableBytes = size_t{kMarkovPredecessorRows} * kVocabPerRank * sizeof(float);
static_assert(kMarkovTableBytes == 8356659200ULL);
inline constexpr int kHeadTileN = 128;
inline constexpr int kHeadFractal = 16;
inline constexpr int kL1HeadSlots = 4;
inline constexpr int kL1HeadPanelK = 128;
inline constexpr int kPaddedRows = 16;
inline constexpr uint32_t kHeadNz = 0;
inline constexpr uint32_t kHeadKPanels = 1;
static_assert(kHeadTileN == DraftTailContract::kHeadTileN);
static_assert(kL1HeadPanelK == DraftTailContract::kHeadInputPanelK);
inline constexpr uint32_t kDraftTailAbi = 0x4b370003;
inline constexpr int32_t kDraftDisabled = 0;
inline constexpr int32_t kDraftPropose = 1;
inline constexpr int32_t kDraftSeedContext = 2;

// Layout mirror of Track 1's native MarkovPacket<7>, for host-side
// bindings. Each select entry is the original six-address VocabJoin.
struct MarkovLayout {
    uint32_t mesh[12];
    uint64_t score[kSpecDraftTokens];
    uint64_t confidence[kSpecDraftTokens];
    uint64_t select[kSpecDraftTokens][6];
    uint64_t embedding;
    uint64_t previous_weight;
    uint64_t anchor;
    uint64_t enabled;
    uint64_t receipt;
};
static_assert(sizeof(MarkovLayout) == 536);
static_assert(offsetof(MarkovLayout, score) == 48);
static_assert(offsetof(MarkovLayout, confidence) == 104);
static_assert(offsetof(MarkovLayout, select) == 160);
static_assert(offsetof(MarkovLayout, embedding) == 496);
static_assert(offsetof(MarkovLayout, receipt) == 528);

// normalized is BF16 [16,5120]. The first rows entries contain the
// verified Target rows or the seven Draft query rows. A standalone caller
// may pass the original BF16 NZ weights. The persistent binder packs them
// by N tile and K panel without padding the final N32 tile.
struct alignas(64) HeadPacket {
    uint64_t normalized;
    uint64_t weights;
    uint64_t logits;
    uint64_t trace;
    uint64_t fault;
    uint32_t rows;
    uint32_t rank;
    uint32_t trace_capacity;
    uint32_t weight_layout;
    uint64_t norm;
};
static_assert(sizeof(HeadPacket) == 64);

// Each field points to the corresponding native kernel's caller-owned
// packet. The three layer packets are stored in chronological order.
struct alignas(32) DraftLayerPacket {
    uint64_t attention;
    uint64_t attention_collective;
    uint64_t moe;
    uint64_t moe_collective;
};
static_assert(sizeof(DraftLayerPacket) == 32);

struct alignas(64) DraftHc640Tag {
    uint64_t generation_fault;
    uint64_t arrival_release;  // Local #14 generation payload, independent of the peer epoch.
};

inline constexpr int kDraftHcBanks = 4;
inline constexpr int kW13StripsArg = 40;
inline constexpr int kPipelinePanelHitsArg = 41;
inline constexpr int kPipelineLayoutArg = 42;
inline constexpr int kDraftRouteEdges = PacketAbiContract::kDraftRouteEdges;
inline constexpr int kDraftW2Rows = PacketAbiContract::kDraftW2Rows;
#ifdef __CCE_AICORE__
__aicore__
#endif
inline constexpr unsigned draft_hc_bank(uint32_t epoch) { return (epoch - 1u) % kDraftHcBanks; }

struct alignas(64) DraftTailPacket {
    uint32_t version;
    uint32_t rank;
    uint32_t world;
    uint32_t reserved;
    uint64_t target_head;
    uint64_t target_select;
    uint64_t accept;
    uint64_t draft_context;
    uint64_t draft_layers;
    uint64_t draft_head;
    uint64_t markov;  // Track 1 MarkovPacket<7>, exactly 536 bytes
    uint64_t commit;
    uint64_t enabled;
    uint64_t fault;
    uint64_t markov_table;
};
static_assert(sizeof(DraftTailPacket) == 128);
static_assert(offsetof(DraftTailPacket, target_head) == 16);
static_assert(offsetof(DraftTailPacket, markov) == 64);
static_assert(offsetof(DraftTailPacket, markov_table) == 96);

struct DraftContextBinding {
    uint64_t main_quant;
    uint64_t main_project;
    uint64_t main_partial;
    uint64_t main_full;
    uint64_t main_rms;
    uint64_t main_mesh;
    uint64_t context_quant;
    uint64_t context_project[kDraftLayers];
    uint64_t context_publish[kDraftLayers];
    uint64_t query_embed;
    uint64_t query_identity;
    uint64_t first_prepare;
    uint64_t position_word{};
    uint64_t query_positions{};
    uint64_t key_positions{};
};

// The first 45 words are Track 1 Full's Tensor descriptors. The trailing
// addresses are raw GM scratch / HC linear args, not Tensor descriptors.
inline constexpr int kDraftMlaDescriptors = 45;
struct DraftMlaPacket {
    uint64_t descriptors[kDraftMlaDescriptors];
    uint64_t merge_scale_rows;
    uint64_t query_inverse;
    uint64_t hc_linear;
};
static_assert(offsetof(DraftMlaPacket, merge_scale_rows) == 45 * sizeof(uint64_t));
static_assert(offsetof(DraftMlaPacket, query_inverse) == 46 * sizeof(uint64_t));
static_assert(offsetof(DraftMlaPacket, hc_linear) == 47 * sizeof(uint64_t));
static_assert(sizeof(DraftMlaPacket) == 48 * sizeof(uint64_t));

// Keep all standard descriptors at their ABI offsets for context, the
// unmodified generic implementation and host inspection. The packed
// reader gets one array of fixed addresses without dereferencing Tensor.
struct PackedDraftMla {
    DraftMlaPacket original;
    uint64_t address[kDraftMlaDescriptors];
};
static_assert(offsetof(PackedDraftMla, address) == 48 * sizeof(uint64_t));

struct DraftAttentionBinding {
    uint64_t mk1;
    uint64_t hc;
    uint64_t mesh_post;
    uint64_t hc_notice;
    uint64_t hc_epoch;
    uint32_t input_ready{};
    uint32_t mla_v9{};
};

// One cache sector per live query, with Top3 IDs followed by FP32 gain bits.
inline constexpr int kDraftRouteWords = 8;
inline constexpr int kDraftRouteBytes = kSpecDraftTokens * kDraftRouteWords * sizeof(uint32_t);

struct DraftMoeBinding {
    uint64_t native_descriptors;
    uint64_t shared_activation;
    uint64_t grouped_tp8;
    uint64_t hc;
    uint64_t hc_notice;
    uint64_t hc_epoch;
    uint32_t route_scale_bits;
    uint32_t reserved;
    uint64_t mesh_post{};
    uint64_t route_rows{};
    struct {
        uint64_t router, bias, w1, s1, w3, s3;
        uint64_t bf16, payload, scale, gate_parts, gate, up;
    } input{};
};

struct DraftSelectBinding {
    uint64_t native_head;
    uint64_t candidate_scores;
    uint64_t candidate_ids;
};

__aicore__ inline uint64_t nz_offset(int inner, int column) {
    return static_cast<uint64_t>(column / 16) * kHiddenSize * 16 +
           static_cast<uint64_t>(inner / 16) * 256 + (inner % 16) * 16 + column % 16;
}

#ifdef __CCE_AICORE__
__aicore__ void run_head_k7(const __gm__ HeadPacket& packet, int cluster, int role);
__aicore__ void run_draft_tail_k7(uint64_t packet, int cluster, int role);
#endif

}  // namespace dsv41_k7::draft
