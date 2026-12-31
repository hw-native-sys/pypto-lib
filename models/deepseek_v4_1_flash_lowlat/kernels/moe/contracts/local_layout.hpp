// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Compile-time-only contracts for the Target MoE and post-40L Draft tail.
//
// This header intentionally contains no device intrinsics, storage, or helper
// with a runtime body.  The hot headers consume these values as aliases, so
// moving a value here does not add a load, branch, or instruction to a kernel.

#include <cstddef>
#include <cstdint>
#include "config.hpp"
#include "memory_layout.hpp"

namespace lowlat {

struct LocalByteRange {
    std::size_t begin;
    std::size_t end;

    constexpr bool valid() const { return begin <= end; }
    constexpr bool disjoint(LocalByteRange other) const {
        return end <= other.begin || other.end <= begin;
    }
};

// Target MoE local ABI.  Values mirror the W13/W2 schedules and are kept
// in one place so a producer and its consumer cannot silently drift apart.
struct TargetMoeContract {
    static constexpr int kHidden = 5120;
    static constexpr int kTilePad = 16;
    static constexpr int kHalfRows = 8;
    static constexpr int kTokens = 8;
    static constexpr int kTopK = 6;
    static constexpr int kRows = kTokens * kTopK;
    static constexpr int kMaxRows = 48;
    static constexpr int kOwnerN = 160;
    static constexpr int kW2K = 320;
    static constexpr int kRoutedW2K = 2304;
    static constexpr int kMxGroup = 32;
    static constexpr int kW2Packet = 256;
    static constexpr int kW2ExpandedBytes = 20608;
    static constexpr int kW2LaneBytes = 10240;
    static constexpr int kW2ResultSlot = 5120;
    static constexpr int kW2PanelCount = 32;
    static constexpr int kW2PacketCount = 9;
    static constexpr int kW2Stages = 12;
    static constexpr int kW2BatchRows = kTokens * kTopK * 16;
    static constexpr int kDraftW2BatchRows = 7 * 3 * 16;
    static constexpr int kLaneOffset = 16;
    static constexpr int kCohorts = 2;

    // Cross-core flags used by the Draft W13/W2 bridge.  Cohort 0 and 1 are
    // the only live offsets in an epoch.
    static constexpr int kDraftW13Ffts = 7;
    static constexpr int kDraftW2Ffts = 9;
    static constexpr int kDraftW2Split = 8;
    static constexpr int kDraftW2Intra = 8;

    struct Events {
        static constexpr int k0 = 0;
        static constexpr int k1 = 1;
        static constexpr int k2 = 2;
        static constexpr int k3 = 3;
        static constexpr int k4 = 4;
        static constexpr int k5 = 5;
        static constexpr int k6 = 6;
        static constexpr int k7 = 7;
    };

    // Intra-block credits.  W13 credits are retired before W2 reuses the
    // lower IDs after the MIX barrier.
    struct Intra {
        static constexpr int kW13Ready = 0;
        static constexpr int kW13Free = 4;
        static constexpr int kGroupedReady = 0;
        static constexpr int kGroupedFree = 1;
        static constexpr int kW13ResultReady = 8;
        static constexpr int kW13ResultFree = 9;
        static constexpr int kW2Ready = 6;
        static constexpr int kW2Free = 7;
        static constexpr int kW2ResultShared = 12;
        static constexpr int kW2ResultEven = 13;
        static constexpr int kW2ResultOdd = 14;
        static constexpr int kW2ResultFree = 15;
        static constexpr int kSharedReady = 4;
        static constexpr int kW13SecondReady = 2;
        static constexpr int kW13SecondFree = 3;
    };

    struct Panels {
        static constexpr int kWidth0 = 96;
        static constexpr int kWidth1 = 128;
        static constexpr int kWidth2 = 64;
        static constexpr int kColumn0 = 0;
        static constexpr int kColumn1 = 96;
        static constexpr int kColumn2 = 224;
        static constexpr int kPayloadBytes = 27200;
        static constexpr int kPacketPitch = 27648;
        static constexpr int kSlotBytes = 512;
        static constexpr int kPanelCount = 3;
    };

    struct W2Panel {
        static constexpr int kScaleBytes = kOwnerN * (kW2K / kMxGroup);
        static constexpr int kPrefixBytes = kOwnerN * 256 / 2;
        static constexpr int kTailBytes = kOwnerN * (kTp8ExpertInter - 256) / 2;
        static constexpr int kHeadBytes = kScaleBytes + kPrefixBytes;
        static constexpr int kStoredBytes = kHeadBytes + kTailBytes;
        static constexpr int kExpertBytes = kStoredBytes * kNumClusters;
        static constexpr int kStride = Panels::kPacketPitch;
        static constexpr int kScaleOffset = kStride - Panels::kPayloadBytes;
        static constexpr int kValueOffset = kScaleOffset + kScaleBytes;
        static constexpr int kTailOffset = kValueOffset + kPrefixBytes;
        static constexpr L1Region scales = L1Region::from_size(kScaleOffset, kScaleBytes);
        static constexpr L1Region values = L1Region::from_size(kValueOffset, kPrefixBytes);
        static constexpr L1Region tail = L1Region::from_size(kTailOffset, 2 * kTailBytes);
        static_assert(kStoredBytes == 24640 && kExpertBytes == 788480);
        static_assert(kScaleOffset % 32 == 0 && kValueOffset % 512 == 0);
        static_assert(contract::all_valid_disjoint_l1(scales, values, tail) && tail.end == kStride);
        // The host keeps the existing external expert pitch.
        static constexpr int kExpertStride = kHiddenSize * kW2K / 2;
        static_assert(kExpertBytes <= kExpertStride);
    };

    struct L1 {
        // Routed W13 / shared-W2 layout.
        static constexpr std::size_t kW13WeightBase = 0;
        static constexpr std::size_t kW13X = 327680;
        static constexpr std::size_t kW13SX = 409600;
        static constexpr std::size_t kW13SG = 412160;
        static constexpr std::size_t kW13SU = 463360;
        static constexpr std::size_t kW13End = 514560;
        static constexpr std::size_t kSharedX = 0;
        static constexpr std::size_t kSharedSX = 5120;
        static constexpr std::size_t kSharedW = 5632;
        static constexpr std::size_t kSharedSW = 56832;

        // Direct W2 K320 ring.
        static constexpr std::size_t kW2WeightBase = 0;
        static constexpr std::size_t kW2ABase = 245760;
        static constexpr std::size_t kW2ScaleBBase = 320000;
        static constexpr std::size_t kW2ScaleABase = 343040;
        static constexpr std::size_t kW2End = 345344;
        static constexpr std::size_t kW2SlotBytes = 40960;
        static constexpr int kW2RingSlots = 6;
    };

    struct Ub {
        static constexpr std::size_t kW13Raw = 0;
        static constexpr std::size_t kW13DecodeK128 = 81920;
        static constexpr std::size_t kW13ResultK128 = 164480;
        static constexpr std::size_t kW13EpilogueK128 = 189056;
        static constexpr std::size_t kW13DecodeK256 = 65536;
        static constexpr std::size_t kW13ResultK256 = 197120;
        static constexpr std::size_t kW13EpilogueK256 = 65536;
        static constexpr std::size_t kW2Raw = 0;
        static constexpr std::size_t kW2Decode = 61440;
        static constexpr std::size_t kW2Partials = 102656;
        static constexpr std::size_t kW2Total = 118016;
        static constexpr std::size_t kW2Weighted = 123136;
        static constexpr std::size_t kW2Bf16 = 128256;
        static constexpr std::size_t kLutHigh = 245248;
        static constexpr std::size_t kLutLow = 245504;
        static constexpr std::size_t kW2Coeff = 243968;
        static constexpr std::size_t kDraftRaw = 114688;
        static constexpr std::size_t kDraftRawOther = 147456;
        static constexpr std::size_t kDraftTotal = 180224;
        static constexpr std::size_t kDraftOutput = 186368;
    };
};

// Post-40L Draft tail local ABI.  The IDs are split into explicit producer
// groups so an internal flag cannot accidentally alias a cross-stage flag.
struct DraftTailContract {
    static constexpr int kHistoryWindow = 128;
    static constexpr int kKeyPositions = 192;
    static constexpr int kHeadTileN = 128;
    static constexpr int kHeadInputPanelK = 128;
    static constexpr int kHeadPanelK = 256;
    static constexpr int kHeadSubK = 128;
    static constexpr int kHeadRingSlots = 4;
    static constexpr int kHeadN128Tiles = 118;
    static constexpr int kHeadN64Tiles = 10;
    static constexpr int kHeadN32Tiles = 13;
    static constexpr int kVocabPerRank = 16160;
    static constexpr int kMarkovChunkCols = 4096;
    static constexpr int kMarkovWorkers = 16;
    static constexpr int kMarkovSliceCols = 1024;

    struct Events {
        static constexpr int k0 = 0;
        static constexpr int k1 = 1;
        static constexpr int k2 = 2;
        static constexpr int k3 = 3;
        static constexpr int k4 = 4;
        static constexpr int k5 = 5;
        static constexpr int k6 = 6;
        static constexpr int k7 = 7;
    };

    struct Ffts {
        static constexpr int k0 = 0;
        static constexpr int k1 = 1;
        static constexpr int k2 = 2;
        static constexpr int k3 = 3;
        static constexpr int k4 = 4;
        static constexpr int k5 = 5;
        static constexpr int k6 = 6;
        static constexpr int k7 = 7;
        // Draft projection / HC handoff flags.
        static constexpr int kRoute = 2;
        static constexpr int kHcFfn = 6;
        static constexpr int kPrepDone = 7;
        static constexpr int kGate = 8;
        static constexpr int kShared = 9;
        static constexpr int kSharedAct = 10;
        static constexpr int kHcCoeffDone = 8;
        static constexpr int kTapDone = 8;
        static constexpr int kGatherDone = 8;
        static constexpr int kCtxQuantDone = 10;
        static constexpr int kVocabDone = 11;
        static constexpr int kSyncAicFlag = 0;
        static constexpr int kSyncAivOnlyAll = 0;
    };

    struct Intra {
        static constexpr int kRawLocal = 1;
        static constexpr int kNormReady = 2;
        static constexpr int kQueryReady = 3;
        static constexpr int kH1Residual = 4;
        static constexpr int kHcProjectionReady = 5;
        static constexpr int kWindowKvReady = 6;
        static constexpr int kWindowScoreReady = 7;
        static constexpr int kWindowPHigh = 8;
        static constexpr int kWindowPLow = 11;
        static constexpr int kPvReady = 9;
        static constexpr int kMergeReady = 14;
        static constexpr int kLatentReady = 15;
        static constexpr int kTapProjReady = 11;
        static constexpr int kCtxQuantReady = 10;
        static constexpr int kQuantizedTapsReady = 13;
        static constexpr int kAcceptScalars = 15;
        static constexpr int kContextProjection = 12;
        static constexpr int kConsumerReady = 14;
        static constexpr int kOperandReady = 13;
        static constexpr int kAttnWireReady = 10;
        static constexpr int kMoeWireReady = 11;
        static constexpr int kMarkovLocal = 12;
    };

    struct L1 {
        static constexpr std::size_t kQaBytes = 5120 * 64;
        static constexpr std::size_t kQkvXBase = 337920;
        static constexpr std::size_t kQbXBase = 172032;
        static constexpr std::size_t kWobSoloBase = 0;
        static constexpr std::size_t kSwbSoloBase = 163840;
        static constexpr std::size_t kWindowQ = 196608;
        static constexpr std::size_t kWindowP = 212992;
        static constexpr std::size_t kWindowKvLo = 262144;
        static constexpr std::size_t kWindowKvHi = 327680;
        static constexpr std::size_t kWoaBase = 0;
        static constexpr std::size_t kSwaBase = 262144;
        static constexpr std::size_t kWobOaBase = 270336;
        static constexpr std::size_t kSwbOaBase = 434176;
        static constexpr std::size_t kActBase = 439296;
        static constexpr std::size_t kSactBase = 504832;
        static constexpr std::size_t kHcWeightBase = 81920;
        static constexpr std::size_t kHcWeightBytes = 32 * 640 * sizeof(float);
        static constexpr std::size_t kHcPrimeCount = 5;
    };

    struct Ub {
        static constexpr std::size_t kQueryPipe = 96 * 1024;
        static constexpr std::size_t kPv4 = 16384;
        static constexpr std::size_t kPv01 = 32768;
        static constexpr std::size_t kPv23 = 49152;
        static constexpr std::size_t kScore = 65536;
        static constexpr std::size_t kProb = 73728;
        static constexpr std::size_t kPStaging = 75776;
        static constexpr std::size_t kPStaging2 = 78080;
        static constexpr std::size_t kStatsAll = 82176;
        static constexpr std::size_t kSink = 82560;
        static constexpr std::size_t kCos = 82688;
        static constexpr std::size_t kSin = 82816;
        static constexpr std::size_t kMerged = 83968;
        static constexpr std::size_t kRound = 86016;
        static constexpr std::size_t kAbs = 88064;
        static constexpr std::size_t kInv = 88320;
        static constexpr std::size_t kPack = 88576;
        static constexpr std::size_t kExp = 89600;
        static constexpr std::size_t kRaw = 114688;
        static constexpr std::size_t kNz = 151552;
        static constexpr std::size_t kGatherId = 188416;
        static constexpr std::size_t kVerification = 48 * 1024;
        static constexpr std::size_t kTargetLogitsBase = 16 * 1024;
        static constexpr std::size_t kSelectBias = 48 * 1024;
        static constexpr std::size_t kSelectBestScore = 49 * 1024;
        static constexpr std::size_t kSelectBestId = 49 * 1024 + 64;
        static constexpr std::size_t kMarkovLogitsSlot = 65536;
        static constexpr std::size_t kMarkovLogits0 = 0;
        static constexpr std::size_t kMarkovBias0 = 2 * kMarkovLogitsSlot;
        static constexpr std::size_t kMarkovBest = 192 * 1024;
        static constexpr std::size_t kMarkovId = kMarkovBest + 256;
        static constexpr std::size_t kMarkovResult = kMarkovId + 256;
        static constexpr std::size_t kMarkovCandidateScore = kMarkovResult + 64;
        static constexpr std::size_t kMarkovCandidateId = kMarkovCandidateScore + 256;
        static constexpr std::size_t kDraftHcProduct = 112 * 1024;
        static constexpr std::size_t kFresh = 192 * 1024;
    };
};

// Host/device packet ABI.  Host builders use these values when reserving
// buffers and the device-facing packet builders use the same values when
// lowering descriptors.  Keeping the geometry here makes a size or slot
// change fail at compile time in every consumer.
struct PacketAbiContract {
    static constexpr std::size_t kLeafArgumentWords = 48;
    static constexpr std::size_t kLeafArgumentBytes = kLeafArgumentWords * sizeof(uint64_t);
    static constexpr std::size_t kTargetMlaTensorWords = 18;
    static constexpr std::size_t kTargetMoeTensorWords = 24;
    static constexpr std::size_t kRouterGateWords = 3;
    static constexpr std::size_t kRouterSelectWords = 4;
    static constexpr std::size_t kRouterCompactWords = 6;
    static constexpr std::size_t kTargetMoeWorkspaceSlots = 24;
    static constexpr std::size_t kTargetMoeDescriptorCount = 2;
    static constexpr std::size_t kDescriptorAlignment = 64;
    static constexpr std::size_t kLayerDescBytes = 8 * sizeof(uint64_t);
    static constexpr std::size_t kStepReceiptBytes = 192;
    static constexpr std::size_t kEnginePacketAlignment = 64;

    static constexpr std::size_t kTargetMoeRows = std::size_t{kStepRows} * kTargetTopK;
    static constexpr std::size_t kTargetMoeSharedK = 320;
    static constexpr std::size_t kTargetMoePackedRows = 6 * kStepRows;
    static constexpr std::size_t kTargetMoePackedBytes = kTargetMoeSharedK / 2;
    static constexpr std::size_t kTargetMoePackedScaleBytes = 32;
    static constexpr std::size_t kTargetMoeFp8Stride = 2304;
    static constexpr std::size_t kTargetMoeFp8ScaleBytes = 3 * 96;
    static constexpr std::size_t kTargetMoeActivationLutBytes = std::size_t{kTargetTopK} * 256;
    static constexpr std::size_t kTargetMoeNormalizedBytes =
        kTargetMoeRows * kHiddenSize * sizeof(uint16_t);
    static constexpr std::size_t kTargetMoeLogitsBytes =
        kTargetMoeRows * kTargetExperts * sizeof(float);
    static constexpr std::size_t kTargetMoeIdBytes =
        std::size_t{kStepRows} * kRouterPadWidth * sizeof(uint32_t);

    static constexpr std::size_t kWorkspaceRouteMasksSlot = 2;
    static constexpr std::size_t kWorkspaceNormalizedSlot = 3;
    static constexpr std::size_t kWorkspaceActivationLutSlot = 7;
    static constexpr std::size_t kWorkspaceWireSlot = 15;
    static constexpr std::size_t kWorkspaceW13WeightSlot = 12;
    static constexpr std::size_t kWorkspaceW13ScaleSlot = 13;

    static constexpr std::size_t kDraftRows = 16;
    static constexpr std::size_t kDraftRouteEdges = std::size_t{kSpecDraftTokens} * kDraftTopK;
    static constexpr std::size_t kDraftW2Rows = kDraftRouteEdges * 16;
    static constexpr std::size_t kDraftRopeColumns = 32;
    // Draft MLA KV projection width is the frozen 1017 ABI width. It is
    // independent of the larger head panel staging width used by reuse MLA.
    static constexpr std::size_t kDraftKvWidth = 512;
    static constexpr std::size_t kDraftVocabWorkers = 64;
    static constexpr std::size_t kDraftKvRowBytes = 544;
    static constexpr std::size_t kDraftPackedWindow = 192;
    static constexpr std::size_t kDraftHistoryPages = 64;
    static constexpr std::size_t kDraftRingWidth = 1024;
    static constexpr std::size_t kDraftSourceBranches = 4;
    static constexpr std::size_t kDraftWireStart = 8 * 1024 * 1024;
    static constexpr std::size_t kDraftWireEnd = 16 * 1024 * 1024;
    static constexpr std::size_t kDraftMeshWordsBytes = 48;
    static constexpr std::size_t kDraftNativeHeadBytes = 128;

    static_assert(kLeafArgumentBytes == 384);
    static_assert(kLayerDescBytes == 64);
    static_assert(kStepReceiptBytes % kEnginePacketAlignment == 0);
    static_assert(kTargetMoeRows == 48);
    static_assert(kTargetMoeActivationLutBytes == 1536);
    static_assert(kTargetMoePackedBytes == 160);
    static_assert(kTargetMoePackedScaleBytes == 32);
    static_assert(kTargetMoeIdBytes == 256);
    static_assert(kDraftKvWidth == 512);
    static_assert(kWorkspaceRouteMasksSlot < kTargetMoeWorkspaceSlots);
    static_assert(kWorkspaceW13ScaleSlot == kWorkspaceW13WeightSlot + 1);
    static_assert(kDraftWireEnd - kDraftWireStart == 8 * 1024 * 1024);
    static_assert(kDraftNativeHeadBytes == 2 * kDraftMeshWordsBytes + 3 * sizeof(uint64_t) +
                  2 * sizeof(uint32_t));
};

// The proofs below are deliberately independent of device headers.  They are
// therefore checked by host builds as well as CCE builds.
static_assert(TargetMoeContract::kRows == TargetMoeContract::kMaxRows);
static_assert(TargetMoeContract::kDraftW13Ffts != TargetMoeContract::kDraftW2Ffts);
static_assert(TargetMoeContract::kDraftW13Ffts + 1 < TargetMoeContract::kDraftW2Ffts);
static_assert(TargetMoeContract::Intra::kW13SecondFree < TargetMoeContract::Intra::kW2Ready);
static_assert(TargetMoeContract::Intra::kW2ResultFree < TargetMoeContract::kLaneOffset);
static_assert(TargetMoeContract::Panels::kColumn0 + TargetMoeContract::Panels::kWidth0 ==
              TargetMoeContract::Panels::kColumn1);
static_assert(TargetMoeContract::Panels::kColumn1 + TargetMoeContract::Panels::kWidth1 ==
              TargetMoeContract::Panels::kColumn2);
static_assert(TargetMoeContract::Panels::kColumn2 + TargetMoeContract::Panels::kWidth2 == 288);
static_assert(TargetMoeContract::Panels::kPayloadBytes ==
              TargetMoeContract::kOwnerN * TargetMoeContract::kW2K / 2 +
              TargetMoeContract::kOwnerN * (TargetMoeContract::kW2K / 32));
static_assert(TargetMoeContract::Panels::kPacketPitch >= TargetMoeContract::Panels::kPayloadBytes);
static_assert(TargetMoeContract::Panels::kPacketPitch % TargetMoeContract::Panels::kSlotBytes == 0);
static_assert(LocalByteRange{TargetMoeContract::L1::kW13X, TargetMoeContract::L1::kW13End}.valid());
static_assert(LocalByteRange{TargetMoeContract::L1::kW13X, TargetMoeContract::L1::kW13End}.end <= 512 * 1024);
static_assert(LocalByteRange{TargetMoeContract::L1::kW2ABase, TargetMoeContract::L1::kW2End}.end <= 512 * 1024);
static_assert(LocalByteRange{TargetMoeContract::Ub::kDraftRaw, TargetMoeContract::Ub::kDraftTotal}.end <= 248 * 1024);
static_assert(LocalByteRange{TargetMoeContract::Ub::kDraftRaw, TargetMoeContract::Ub::kDraftRawOther}.disjoint(
              {TargetMoeContract::Ub::kDraftTotal, TargetMoeContract::Ub::kDraftOutput}));
static_assert(DraftTailContract::kHeadN128Tiles * 128 + DraftTailContract::kHeadN64Tiles * 64 +
              DraftTailContract::kHeadN32Tiles * 32 == DraftTailContract::kVocabPerRank);
static_assert(DraftTailContract::Ffts::kRoute < DraftTailContract::Ffts::kHcFfn);
static_assert(DraftTailContract::Ffts::kHcFfn < DraftTailContract::Ffts::kPrepDone);
static_assert(DraftTailContract::Intra::kRawLocal < 16 && DraftTailContract::Intra::kLatentReady < 16);
static_assert(DraftTailContract::L1::kSactBase + 2048 <= 512 * 1024);
static_assert(DraftTailContract::Ub::kMarkovCandidateId + 256 <= 200 * 1024);
static_assert(DraftTailContract::Ub::kFresh >= TargetMoeContract::Ub::kDraftRaw);

namespace moe_draft_local_contract {
using ::lowlat::DraftTailContract;
using ::lowlat::LocalByteRange;
using ::lowlat::TargetMoeContract;
using ::lowlat::PacketAbiContract;
}  // namespace moe_draft_local_contract

}  // namespace lowlat
