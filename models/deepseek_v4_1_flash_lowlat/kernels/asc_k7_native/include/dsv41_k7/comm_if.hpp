#pragma once
#include <stdint.h>
#include "abi.hpp"

namespace dsv41_k7::comm {

inline constexpr int kPushRemoteLanes = 14;
inline constexpr int kPushLanes = kPushRemoteLanes + 1;  // one additional local writer
inline constexpr int kHcJoinWidth = 3;
inline constexpr int kHcJoinGroups = kPushLanes / kHcJoinWidth;
static_assert(kPushLanes % kHcJoinWidth == 0);
inline constexpr int kPullLanes = kNumClusters * kAivPerCluster;
inline constexpr int kHcStreams = 4;
inline constexpr int kHcCoeffs = 24;
inline constexpr int kHcCoeffPitch = 32;
inline constexpr int kHcRmsPartsPerPeer = 8;
inline constexpr int kHcStripe = 160;
inline constexpr int kHcStripes = kShardedHcCols / kHcStripe;
inline constexpr int kHcPostFirst = 16;
inline constexpr int kHcPostLanes = kStepRows * kHcStripes;
inline constexpr int kHcSidecarFirst = kHcPostFirst + kHcPostLanes;
inline constexpr int kHcSidecarLanes = 2 * kTpWorldSize;
static_assert(kHcSidecarFirst + kHcSidecarLanes == kPullLanes);
inline constexpr int kHcProjectionAic = kNumClusters - kHcStreams;
inline constexpr int kHcPadRows = 16;
inline constexpr int kHcSplits = kHcStreams * kTpWorldSize;

enum class HcPhase : uint32_t { kPost, kProject };
enum class WirePhase : uint32_t { kReserve, kPublish, kAcquire, kRetire };
enum class PushPayload : uint32_t { kScatter, kCollapse, kMeta };
enum class HcMetadataLayout : uint32_t { kCompactGather, kAssembledDirect, kAssembledNotify, kAssembledSplitGm };

struct alignas(128) WireTag {
    uint32_t epoch;
};

struct alignas(128) HcProducerStripe {
    WireTag ready;
    uint64_t ready_tick;
};

struct alignas(128) HcRsSpan {
    uint64_t ready_tick;
    uint64_t sent_tick;
};

enum HcPhasePoint : uint32_t {
    kHcEnter, kHcRsSent, kHcRsReady, kHcRsCacheReady, kHcPostOut, kHcRowsReady,
    kHcCollapseSent, kHcProjectInput, kHcProjectOut, kHcMetaSent, kHcCollapseReady,
    kHcMetaReady, kHcMetaOut, kHcLocalDone, kHcFusedDone, kHcRetireDone, kHcPhasePoints
};
struct alignas(128) HcPhaseRecord {
    uint64_t ticks[kHcPhasePoints];
};
static_assert(sizeof(HcPhaseRecord) == 128);

struct alignas(128) HcLaneReceipt {
    uint64_t generation_fault; // generation in high 32 bits, fault mask in low 32 bits
};

struct alignas(128) HcCompactMeta {
    float projection[kHcStreams][kStepRows][kHcCoeffs];
    float residual_squares[kStepRows][kHcStripes];
    float collapse_squares[kStepRows][kHcStripes];
};

struct alignas(128) HcAssembledMeta {
    float projection[kHcSplits][kHcPadRows][kHcCoeffPitch];
    float residual_squares[kStepRows][kHiddenSize / kHcStripe];
    float collapse_squares[kStepRows][kHiddenSize / kHcStripe];
};

struct HcPeerWindow {
    uint64_t payload;
    uint64_t ready;
    uint64_t retired;
};

// A push bank has kTpWorldSize * 2 ready and credit lines on every rank.
// Line [rank][half] belongs to that source on arrival or destination on retirement.
// The pull bank uses one ready line and kPullLanes reader-credit lines.
struct HcPushBank {
    HcPeerWindow peer[kTpWorldSize];
    uint64_t source;
};

struct alignas(64) HccsPush14Packet {
    HcPushBank bank;
    uint32_t rank;
    uint32_t epoch;
    uint32_t previous_bank_epoch;
    PushPayload kind;
    WirePhase phase;
};

struct alignas(64) HccsPull64Packet {
    HcPeerWindow peer[kTpWorldSize]; // payload is immutable producer output [8][5120]
    uint64_t inbox;                 // [8 ranks][8 rows][5120]; self uses the producer output
    uint32_t rank;
    uint32_t epoch;
    uint32_t previous_bank_epoch;
    WirePhase phase;
};

struct alignas(64) Hc640Packet {
    uint64_t inbox_bf16;       // [source][S][640]
    uint64_t residual_in;      // [S][4][640], may alias residual_out
    uint64_t residual_out;     // [S][4][640]
    uint64_t collapse_bf16;    // [S][640]
    uint64_t residual_squares; // [S][4]
    uint64_t collapse_squares; // [S][4]
    uint64_t coeff_pre;        // [S][4]
    uint64_t coeff_post;       // [S][4]
    uint64_t coeff_mix;        // [S][4][4], source stream major
    uint64_t weight_fn;        // [24][4][640], FP32
    uint64_t projection;      // [4][8][24], compact
    HcPhase phase;             // standalone HC entry only
    uint64_t epoch_counters{}; // local HcEpochCounters for kAssembledNotify
    uint64_t collapse_fp32{}; // optional full-precision local shard for Target prenorm
};
static_assert(sizeof(Hc640Packet) == 128);

struct alignas(128) HcFusedScratch {
    WireTag post_done[kHcPostLanes];
    WireTag row_done[kStepRows];
    WireTag project_done[kHcStreams];
    HcLaneReceipt lane_done[kPushLanes];
    HcLaneReceipt group_done[kHcJoinGroups];
    HcLaneReceipt done;
};

struct alignas(128) HcSplitGmScratch {
    HcFusedScratch common;
    WireTag scatter_half_ready[2];
    HcLaneReceipt sidecar_done[kHcSidecarLanes];
    HcRsSpan rs_span[kPushLanes];
    HcRsSpan work_span[kPullLanes]; // Mode B post compute or AG transmit
    WireTag precision_ready[2][kTpWorldSize];
    WireTag consumer_ready[2];
    WireTag outgoing_partials_ready[2];
    alignas(128) float outgoing_partials[kStepRows][kHcRmsPartsPerPeer];
    WireTag sidecars_ready;
    WireTag coeff_ready[kStepRows];
    WireTag stream_failure;
};
static_assert(__builtin_offsetof(HcSplitGmScratch, common) == 0);

// Per-bank ACL-leased SoC SRAM SET addresses, with device ADD at +8 and OR
// at +16. Counters start at zero and grow monotonically over the bank lifetime.
// The alternating-bank ABI requires consecutive epoch numbers starting at 1.
struct alignas(64) HcEpochCounters {
    uint64_t incoming[2];
    uint64_t post[2];
    uint64_t project[2];
    uint64_t done;
    uint64_t fault;
};
static_assert(sizeof(HcEpochCounters) == 64);

struct HcFp32Bridge {
    uint64_t peer[kTpWorldSize]; // symmetric FP32 collapse or residual destination
};

// One bank of one logical HC boundary. The caller supplies generations so this
// descriptor can be reused in a persistent Target loop. The three push banks
// have disjoint wire payloads and flags.
struct alignas(64) FusedHc640Packet {
    Hc640Packet hc;
    HcPushBank scatter;
    HcPushBank collapse;
    HcPushBank metadata;       // compact source, peer payload selected by metadata_layout
    uint64_t scratch;        // local HcFusedScratch or HcSplitGmScratch, zero before first use
    uint64_t next_parts;     // local [32 original splits][16][32], first 8x24 valid
    uint64_t next_residual_squares; // local [8][32 original panels]
    uint64_t next_collapse_squares; // local [8][32 original panels]
    uint32_t rank;
    HcMetadataLayout metadata_layout;
    uint64_t fp32_bridge{};
    uint64_t producer_ready{}; // optional local producer stripes, one per 160 columns
    uint64_t consumer_partials{}; // optional local FP32 normalization statistics [S][64]
    uint64_t prior_coeff{}; // local row receipts from the preceding HC boundary
    uint64_t fp32_stats_bridge{}; // symmetric H0 RMS destinations [S][64]
};
static_assert(sizeof(FusedHc640Packet) == 832);

static_assert(sizeof(WireTag) == 128 && sizeof(HcLaneReceipt) == 128);
static_assert(sizeof(HcCompactMeta) == 3328);

#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr int hc_split_index(int rank, int stream) { return stream * kTpWorldSize + rank; }

#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr int hc_panel_index(int rank, int local_panel) { return rank * kHcStripes + local_panel; }

#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr int hc_streaming_lane(int cluster, int role)
{
    // AIV1 of C0-14 sends; in O-B it owns no O-A work, and in W2 it
    // does not write the output stripe. Assign the remaining roles densely.
    if (cluster < kPushLanes) return role == 2 ? cluster : kPushLanes + cluster;
    return 2 * cluster + role - 1;
}

#ifdef __CCE_AICORE__
// Select the matching fixed packet with kHccsPush or kHccsStripedPull.
// The caller joins worker lanes before consuming a standalone lane result.
__aicore__ uint32_t run_collective_hop(uint64_t comm_pkt, int cluster, int role, uint32_t transport_id);
__aicore__ void run_hc_sharded_640(uint64_t hc_pkt, int cluster, int role);

// All 32 AIC and 64 AIV roles of the resident MIX dispatch enter the same bank
// and epoch. Successful return includes collapse, residual, and next HC inputs.
// A fault aborts the step. A faulted bank is recovered after quiescing all peers.
__aicore__ uint32_t run_fused_hc640(uint64_t packet, uint32_t epoch, uint32_t previous_bank_epoch,
                                   int cluster, int role);

// Return each window credit after its own last local reader.
enum class HcRetire : uint32_t { kBoth = 3, kActivation = 1, kSidecar = 2 };
__aicore__ uint32_t retire_fused_hc640(uint64_t packet, uint32_t epoch, int cluster, int role,
                                    HcRetire what = HcRetire::kBoth);
__aicore__ void run_hc640_projection(uint64_t packet, uint32_t epoch, int cluster);
__aicore__ void run_hc640_sidecar_lanes(uint64_t packet, uint32_t epoch, uint32_t previous, int cluster, int role);

// Per-lane work for the streamed Target consumer. The Target joins all
// lanes after their reads before returning any bank credit.
__aicore__ uint32_t run_hc640_producer_lanes(uint64_t packet, uint32_t epoch, uint32_t previous_bank_epoch,
                                           int cluster, int role);

// The profiling benchmark links an independent template instance. Mode A
// performs no phase counter reads or record writes.
__aicore__ uint32_t run_fused_hc640_profiled(uint64_t packet, uint32_t epoch, uint32_t previous_bank_epoch,
                                            int cluster, int role, uint64_t phase_record);
#endif
}  // namespace dsv41_k7::comm
