// Copyright (c) PyPTO Contributors.
#pragma once

#include <cstdint>
#include "config.hpp"
#include "mla_local_contract.hpp"

namespace dsv41_k7::indexer {
inline constexpr uint32_t kB1IndexerVersion = 0x4b370003;
inline constexpr int kTop = SourceMlaContract::Geometry::top;
inline constexpr int kIndexHeads = SourceMlaContract::Geometry::index_heads;
inline constexpr int kIndexDim = SourceMlaContract::Geometry::dim;
inline constexpr int kMaxContext = 131072;
inline constexpr int kC2APageRows = 64;
inline constexpr int kC1APageRows = SourceMlaContract::Geometry::page_rows;

// A compressed record becomes visible when its last raw token is causal.
#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr uint8_t causal_mask(uint32_t anchor, uint32_t last_position) {
    if (last_position <= anchor) return 0xff;
    const uint32_t offset = last_position - anchor;
    return offset >= kStepRows ? 0 : static_cast<uint8_t>(0xffu << offset);
}

// Query/key FP4 payloads and E8M0 scale codes are already projected.
// Scoring uses 64-row C2A or 128-row C1A pages. Attention remap uses the committed table
// plus the provisional tail base. Those page geometries are independent.
struct alignas(64) Packet {
    uint64_t query_payload;   // [8,32,64]
    uint64_t query_scale;     // [8,32,4]
    uint64_t query_weights;   // BF16 [8,32], before the reference multiply by 1/64
    uint64_t key_payload;     // [score_pages,score_page_rows,64] page-major
    uint64_t key_scale;       // [score_pages,score_page_rows,4] MX_B_DN carrier
    uint64_t score_table;     // INT32 [score_table_entries]
    uint64_t attention_table;// INT32 [attention_table_entries]
    uint64_t window_indices;// INT32 [8,128], physical slots
    uint64_t candidate_keys; // UINT16 [8,32,512]
    uint64_t candidate_ids;  // UINT32 [8,32,512]
    uint64_t logical_top;    // INT32 [8,512], logical order
    uint64_t physical_top;   // INT32 [8,512], same order
    uint64_t run_plan;       // KvChunkPlan [8,4,2,3]
    uint64_t trace;
    uint64_t faults;         // UINT32 [96]
    uint32_t version;
    uint32_t anchor;         // position of Target query 0
    uint32_t ratio;          // 1017 C2A is 2, C1A is 1
    uint32_t score_page_rows;
    uint32_t score_pages;
    uint32_t score_table_entries;
    uint32_t attention_page_rows;
    uint32_t attention_table_entries;
    uint32_t committed_attention_rows; // physical start of the provisional eight slots
    uint32_t attention_rows;
    uint32_t window_rows;
    uint32_t trace_capacity;
    uint32_t layer;
};
static_assert(sizeof(Packet) == 192);

#ifdef __CCE_AICORE__
__aicore__ void run_indexer_s8_b1(const __gm__ Packet& packet, int cluster, int role);
#endif
}
