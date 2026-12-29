#pragma once
#include "abi.hpp"
#include "prof_trace.hpp"

namespace dsv41_k7 {

inline constexpr uint16_t kTraceNoLayer = 255;
inline constexpr int kCoarseEventsPerStep = 6 * kTargetLayers + 2 + 3;
inline constexpr int kEngineTraceReservePerStep = kCoarseEventsPerStep + 18 * kTargetLayers + 128;

enum EngineError : uint32_t {
    kEngineOk = 0,
    kBadPacket = 1u << 0,
    kBadTraceCapacity = 1u << 1,
    kBadRouteCount = 1u << 2,
    kTraceOverflow = 1u << 3,
    kHcFailedEpoch = 1u << 28,
};

enum class EnginePhasePoint : uint32_t {
    kNone, kEnter, kPrepare, kEngram, kAttnHc, kAttention, kSourceProjection,
    kSourcePrepare, kSourceScores, kSourceExchange, kSourcePublish, kAttentionRelease,
    kH0, kFfnHc, kMoeShared, kMoeRouter, kMoeLeaf, kMoeW13, kMoeW2,
    kMoeWire, kH1, kHcTransport, kHcConsumer, kHcCredit, kTail, kStepJoin, kRetired, kMoeTicket, kH1Prefetch, kMoEWirePublisher, kObGroupReady,
};

struct EngineProgress {
    uint64_t address{};
    uint32_t step{};
    uint16_t layer{};
#ifdef __CCE_AICORE__
    __aicore__ inline void mark(EnginePhasePoint phase, uint32_t flag = 0) const
    {
        if (!address) return;
        const uint64_t value = (static_cast<uint64_t>(phase) << 56) |
            (static_cast<uint64_t>(step) << 48) | (static_cast<uint64_t>(layer) << 40) | flag;
        __builtin_cce_st_dev(value, reinterpret_cast<__gm__ uint64_t *>(address), 0);
        dsb(DSB_DDR);
    }
#endif
};

// Writers may update only their own line. The batch receipt is published by
// AIV0 of cluster zero after the final mixed join.
struct alignas(64) EngineLaneStatus {
    uint32_t fault;
    uint32_t trace_count;
    uint32_t retired;
    uint32_t hc_fused_hits;
    uint64_t progress;
};
static_assert(sizeof(EngineLaneStatus) == 64);

struct alignas(64) EngineBatchReceipt {
    uint64_t begin_tick;
    uint64_t end_tick;
    uint32_t steps;
    uint32_t reserved;
};
static_assert(sizeof(EngineBatchReceipt) == 64);

struct alignas(64) EngineRun {
    uint64_t lane_status;
    uint64_t batch_receipt;
    uint32_t step_limit;
    int32_t position_limit;
    uint64_t diagnostic{};
    uint32_t watchdog{};
};
static_assert(sizeof(EngineRun) == 64);

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline constexpr int physical_lane(int cluster, int role)
{
    return role == 0 ? cluster : kNumClusters + kAivPerCluster * cluster + role - 1;
}

}  // namespace dsv41_k7
