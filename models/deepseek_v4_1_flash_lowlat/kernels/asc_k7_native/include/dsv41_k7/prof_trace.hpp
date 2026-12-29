#pragma once
#include <stdint.h>
#include "config.hpp"

namespace dsv41_k7 {

// Mode A (-DDSV41_PROFILE_MODE=0): compiles out to ZERO instructions inside the hot loop.
// Mode B (-DDSV41_PROFILE_MODE=1): records compact 16B per-core events for Perfetto Swimlane export.
#ifndef DSV41_PROFILE_MODE
#define DSV41_PROFILE_MODE 0
#endif

enum ProfStageId : uint16_t {
    kStageStep       = 1,
    kStageHcAttn     = 2,
    kStageMk1Gather  = 3,
    kStageMk1Attend  = 4,
    kStageMk1Back    = 5,
    kStageCommH0     = 6,
    kStageHcFfn      = 7,
    kStageMk2Gate    = 8,
    kStageMk2Routed  = 9,
    kStageMk2Shared  = 10,
    kStageCommH1     = 11,
    kStageSourceIdx  = 12,
    kStageEngram     = 13,
    kStageLmHead     = 14,
    kStageDraft3L    = 15,
    kStageAccept     = 16,
    kStageTargetMk1  = 17,
    kStageTargetMk2  = 18,
    kStageOther      = 19,
    kStageDraftTail  = 20,
    kStageHcWire     = 21,
    kStageHcConsumer = 22,
    kStageHcRetire   = 23,
    kStageSourceProjection = 24,
    kStageSourcePrepare    = 25,
    kStageSourceScan       = 26,
    kStageSourcePeerMerge  = 27,
    kStageHcRsPublish = 28,
    kStageTailTargetHead = 29,
    kStageTailAcceptContext = 30,
    kStageTailDraftLayers = 31,
    kStageTailDraftHead = 32,
    kStageTailMarkovCommit = 33,
    kStageDraftAttention = 34,
    kStageDraftH0 = 35,
    kStageDraftMoe = 36,
    kStageDraftH1 = 37,
    kStageTailTargetNorm = 38,
    kStageTailTargetProject = 39,
    kStageTailTargetVocab = 40,
    kStageTailVerifyPromote = 41,
    kStageTailContext = 42,
    kStageTailMarkov = 43,
    kStageTailCommit = 44,
    kStageHcInputWait = 45,
    kStageHcConsumerExec = 46,
    kStageHcSidecarWait = 47,
    kStageHcCoeff = 48,
    kStageSourceLocalTop = 49,
    kStageSourceRemap = 50,
    kStageSourcePeerPrefix = 51,
    kStageSourceGlobalTop = 52,
    kStageDraftQkv = 53,
    kStageDraftWindow = 54,
    kStageDraftAttentionOut = 55,
    kStageHcProjection = 56,
    kStageHcDeferredSidecar = 57,
    kStageHcPostCompute = 58,
    kStageHcAgPublish = 59,
    kStageHcAgReceive = 60,
    kStageDraftScatterSend = 61,
    kStageDraftReduce = 62,
    kStageDraftGatherSend = 63,
    kStageDraftHcCoefficients = 64,
    kStageDraftGatherReady = 65,
    kStageDraftHcRetire = 66,
    kStageHcOneHopPull = 67,
    kStageHcOneHopLease = 68,
    kStageDraftOneHopPull = 69,
    kStageEngramLookupAhead = 70,
    kStageEngramProjectAhead = 71,
    kStageRouteCPreload = 72,
    kStageRouteCProjectionReady = 73,
    kStageRouteCGateReady = 74,
    kStageRouteCPlanReady = 75,
    kStageRouteCSharedActivation = 76,
    kStageRouteCW13Entry = 77,
    kStageMarkovTableRound = 78,
    kStageHybridShared = 79,
    kStageHybridCubeW13 = 80,
    kStageHybridSharedDone = 81,
    kStageHybridW13 = 82,
    kStageHybridReady = 83,
    kStageHybridW2Inputs = 84,
    kStageHybridW2 = 85,
    kStageHybridWire = 86,
    kStageSourcePeerOffers = 87,
    kStageSourcePrefixTail = 88,
    kStageSourceScanPanels = 89,
    kStageH0ResidualRelease = 90,
    kStageHcAsyncEvent = 94,
    kStageHcAsyncCarry = 95,
    kStageMlaFrontV7 = 91,
    kStageSourceRollingPanels = 92,
    kStageSourceCoarse = 93,
    kStageMoeScatterRestoreStart = 96,
    kStageMoeScatterRestoreDone = 97,
    kStageMoeScatterOwnerPlan = 98,
    kStageMoeScatterRestorePlan = 99,
    kStageMoeScatterRowPlan = 100,
    kStageT8Handoff = 101, // aux 0 collapse, 1 normalized, 2 plan, 3 W2
    kStageT8Dispatch = 102, // per-layer specialized Target dispatch
    kStageT8SlotA = 103, // even arrival, aux = half:1/reserved:1/turn:3/rank:3
    kStageT8SlotB = 104, // odd arrival, same aux layout
    kStageH1PrivateInput = 250, // per-row gain and three coefficient commands
    kStageH1Precompute = 251, // private prefix before final wire outcome
    kStageHcFirstSet = 232, // first four certified sources, aux half<<7 | source
    kStageHcOtherSet = 233, // complementary four, aux half<<7 | source
    kStageH1FrontPublish = 209, // C16 V1 has released rows 0..2
    kStageW2FrontRows = 212, // last contributing expert slot for tokens 0..2
    kStageH1FrontRead = 213, // V1 has queued the eight initial row stripes
    kStageT8L1 = 105,    // H0 HC filters / H1 MLA prime
    kStageT8Restore = 106, // completed expert slot, in consumption order
    kStageT8GateInput = 107,  // BF16 publication issue, before H0 FP8
    kStageT8Shared = 108,     // Shared Cube projection, after FP8 and scales
    kStageT8QaInput = 109,    // H1 last UB read, before local 6/22
    kStageDraftPipelineGate = 110,
    kStageDraftTapProjectWithVocab = 111,
    kStageDraftTargetNormAhead = 112,
    kStageDraftPullBurst = 113,
    kStageMarkovPrime = 114,
    kStageT8FrontRow = 115, // H0 dictionary owner, aux = 8 * stripe + token
    kStageT8DownWeights = 130,
    kStageT8X4Issue = 131,
    kStageT8X4Release = 132, // V1 queues #7 -> local #2 on MTE3
    kStageT8DirectRestore = 133,
    kStageT8JobsStart = 134,
    kStageT8FirstJob = 135,
    kStageT8W2Prefetch = 136,  // V1 issue, aux = fixed first-token expert count
    kStageT8PrefixReady = 137, // A/SA prefix admit, independent of head insertion
    kStageT8TailReady = 138,
    kStageT8PrefixJobs = 139,
    kStageT8SharedDownIssue = 140,
    kStageT8ActivationJobs = 141,
    kStageSourceArchive = 162, // 1 history, 64+n causal, 0 general
    kStageH0Pack = 153, // H0 FP8 issue after BF16, aux 1 for Gate forwarders
    kStageHcDenseRms = 149, // 256 B compact RMS row, aux 0 H0 or 1 H1
    kStageWirePosted = 150, // H1 producer, aux 0 V0 or 1 V1
    kStageW2Append = 143, // Cube and V0, aux = total live contributions
    kStageDraftRoutePlan = 155,
    kStageDraftRouteW13 = 156,
    kStageDraftRouteW2 = 157,
    kStageDraftTop3 = 158,
    kStageDraftDensePost = 162,
    kStageDraftMxGrant = 163,
    kStageDraftEarlyCoeff = 164,
    kStageDraftQRow = 165,
    kStageDraftHeadProbability = 166,
    kStageDraftHeadPv = 167,
    kStageDraftLocalProduct = 171,
    kStageDraftTargetWeights = 194,
    kStageTargetProjectionRetired = 195,
    kStageDraftProjectionRetired = 196,
    kStageDraftWinnerLocal = 197,
    kStageDraftWinnerSent = 198,
    kStageDraftWinnerReceived = 199,
    kStageDraftTapInput = 200,
    kStageDraftTapAcquire = 201,
    kStageRouteQueued = 142, // aux 0 Cube control acquire, 1 V0 selector, 2 V1 activation
};

struct alignas(16) ProfEvent {
    uint64_t start_tick;
    uint32_t dur_ticks;
    uint16_t stage_id;
    uint16_t layer_or_meta; // bits[0..7]=layer, bits[8..15]=aux (e.g. active U)
};
static_assert(sizeof(ProfEvent) == 16);

#if defined(__CCE_AICORE__) && (DSV41_PROFILE_MODE == 1)
struct CoreTracer {
    __gm__ ProfEvent* base;
    uint32_t cap;
    uint32_t idx;

    __aicore__ inline void init(uint64_t buf_addr, uint32_t cap_per_core, int core_id) {
        cap = buf_addr ? cap_per_core : 0;
        idx = 0;
        base = buf_addr ? (reinterpret_cast<__gm__ ProfEvent*>(buf_addr) + static_cast<uint64_t>(core_id) * cap_per_core) : nullptr;
    }

    __aicore__ inline uint64_t begin() const { return get_sys_cnt(); }

    __aicore__ inline void end(uint64_t t0, uint16_t stage, uint16_t meta) {
        if (idx < cap) {
            const uint64_t t1 = get_sys_cnt();
            auto* event = base + idx;
            event->start_tick = t0;
            event->dur_ticks = static_cast<uint32_t>(t1 - t0);
            event->stage_id = stage;
            event->layer_or_meta = meta;
            ++idx;
        }
    }
};
#define DSV41_PROF_BEGIN(tracer) ((tracer).begin())
#define DSV41_PROF_END(tracer, t0, stage, meta) ((tracer).end((t0), (stage), (meta)))
#else
struct CoreTracer {
    __attribute__((always_inline)) inline void init(uint64_t, uint32_t, int) {}
};
#define DSV41_PROF_BEGIN(tracer) (0ULL)
#define DSV41_PROF_END(tracer, t0, stage, meta) ((void)(t0), (void)(stage), (void)(meta))
#endif

}  // namespace dsv41_k7
