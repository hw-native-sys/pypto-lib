#pragma once
#include <cstddef>
#include <stdint.h>
#include "config.hpp"
#include "moe_draft_local_contract.hpp"

namespace dsv41_k7 {

// Unified Host <-> Device ABI (aligned to 64B cache lines; compatible launch style with #2027).
inline constexpr uint32_t kAbiVersion    = 0x4B370001u; // "K7" v1
inline constexpr int kMaxPersistentSteps = 64;

enum class CommTransport : uint32_t {
    kHccsPush        = 0,
    kHccsRingPull    = 1,
    kHccsStripedPull = 2,
    kSdmaAsync       = 3,
    kCcuPreArmed     = 4,
    kUrmaAsync       = 5,
    kHccsHc640Notify = 6,
    kHccsHc640Direct = 7,
    kHccsOneHop = 8,
};

struct alignas(64) LayerDesc {
    uint64_t attn_pkt;       // Track 3 mk1_mla_s8 packet
    uint64_t moe_pkt;        // Track 3 mk2_tp8_s8 packet (Pure TP8)
    uint64_t attn_hc_pkt;    // Track 2 640-col sharded (or replicated) HC packet
    uint64_t ffn_hc_pkt;     // Track 2 FFN HC packet
    uint64_t h0_comm_pkt;    // Track 2 Attention->MoE collective packet
    uint64_t h1_comm_pkt;    // Track 2 MoE->NextLayer collective packet
    uint64_t source_pkt;     // Indexer / KV source layer packet (0 if non-source)
    uint64_t engram_pkt;     // Device Engram packet (layers 1 & 14, else 0)
};
static_assert(sizeof(LayerDesc) == PacketAbiContract::kLayerDescBytes);
static_assert(offsetof(LayerDesc, attn_pkt) == 0);
static_assert(offsetof(LayerDesc, moe_pkt) == sizeof(uint64_t));
static_assert(offsetof(LayerDesc, engram_pkt) == 7 * sizeof(uint64_t));

struct alignas(64) StepReceipt {
    uint64_t device_begin_tick;
    uint64_t device_end_tick;
    int32_t  live;
    int32_t  position;
    int32_t  accepted;
    int32_t  can_draft;
    int32_t  draft_tokens[kStepRows]; // S=8 tokens (1 verify + 7 draft)
    uint64_t stage_ticks[8];          // 0:mk1 1:h0 2:mk2 3:h1 4:src 5:engram 6:draft 7:lm_accept
    uint32_t active_u_sum;            // Sum of unique active experts U across 40 layers
    uint32_t comm_fault_mask;         // Non-zero on wire/timeout fault
    uint32_t active_rows;
};
static_assert(sizeof(StepReceipt) == PacketAbiContract::kStepReceiptBytes);
static_assert(offsetof(StepReceipt, stage_ticks) ==
              2 * sizeof(uint64_t) + 4 * sizeof(int32_t) + kStepRows * sizeof(int32_t));
static_assert(offsetof(StepReceipt, comm_fault_mask) == offsetof(StepReceipt, stage_ticks) + 8 * sizeof(uint64_t) + sizeof(uint32_t));

struct alignas(64) EnginePacket {
    uint32_t version;
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_layers;
    uint32_t comm_transport; // CommTransport
    uint32_t profile_flags;  // 0 = Mode A pure timing, 1 = Mode B Swimlane ringbuffer
    uint64_t layers_addr;    // LayerDesc[kTargetLayers]
    uint64_t draft_addr;     // 3L Draft + K=7 Markov packet
    uint64_t lm_head_addr;   // LM Head + Accept + Commit packet
    uint64_t receipt_addr;   // StepReceipt*
    uint64_t trace_buf_addr; // Mode B ProfEvent ringbuffer (0 in Mode A)
    uint32_t trace_cap_per_core;
    uint32_t reserved0;
};
static_assert((sizeof(EnginePacket) % PacketAbiContract::kEnginePacketAlignment) == 0);
static_assert(offsetof(EnginePacket, layers_addr) == 6 * sizeof(uint32_t));
static_assert(offsetof(EnginePacket, trace_buf_addr) ==
              offsetof(EnginePacket, layers_addr) + 4 * sizeof(uint64_t));

}  // namespace dsv41_k7
