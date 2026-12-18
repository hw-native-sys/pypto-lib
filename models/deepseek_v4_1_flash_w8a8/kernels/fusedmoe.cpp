/*
 * SPDX-License-Identifier: MIT
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

// A3 W8A8 Decode FusedMoE kernel, ported from openEuler UMDK e3363810 (dav_c220, CANN 9.0.0):
// https://gitcode.com/openeuler/umdk/commit/e3363810eb140f68f67689e80905dd82173b3ff7
//
// Pipeline: EP16 Dispatch -> Shared/Routed W8A8 GMM1 + SwiGLU + DynamicQuant + GMM2 -> Combine
// on 24 1C2V clusters (dual_aiv_dispatch=True, sync_start=True), 0 <= actualRows <= maxRows <= 64,
// 384 routed experts (24 local), topk=6, H=5120, M=2304. Top-k IDs per token must be distinct.
//
// UMDK sections below keep upstream structure verbatim (paths under fused_deep_moe/op_kernel/);
// PyPTO adapter blocks at top/bottom bind Simpler core IDs, symmetric HCCL windows, and NZ weights.
// BEGIN PyPTO adapter: Simpler core IDs and kernel includes
#define CATLASS_ARCH 2201
// Simpler links kernel_entry standalone without CANN's generated g_opSystemRunCfg.
#undef L2_CACHE_HINT
#define TILING_KEY_VAR 0
#ifndef ASC_DEVKIT_MAJOR
#define ASC_DEVKIT_MAJOR 9
#define ASC_DEVKIT_MINOR 0
#define ASC_DEVKIT_PATCH 0
#define ASC_DEVKIT_VERSION_NUM 90000000
#endif
#include <cstddef>
#include <cstdint>
#include <kernel_operator.h>
#include <tensor.h>
#include <intrinsic.h>
// Map UMDK GetBlockIdx() calls to Simpler's logical cluster/lane IDs (24 AICs, 48 AIVs).
namespace fdm {
__BLOCK_LOCAL__ inline int64_t cluster;
__BLOCK_LOCAL__ inline int64_t lane;
#ifdef __DAV_C220_VEC__
constexpr int64_t lanes = 2;
#else
constexpr int64_t lanes = 1;
#endif
__aicore__ inline int64_t GetBlockIdx() {
    return cluster * lanes + lane;
}
__aicore__ inline int64_t GetBlockNum() {
    return 24;
}
__aicore__ inline int64_t GetSubBlockIdx() {
    return lane;
}
__aicore__ inline int64_t GetSubBlockNum() {
    return lanes;
}
// Round FP32 intermediates to BF16 precision using a non-overlapping UB scratch tile.
__aicore__ inline void roundBF16(AscendC::LocalTensor<float> values, AscendC::LocalTensor<float> scratch,
                                 uint32_t count) {
    auto rounded = scratch.ReinterpretCast<bfloat16_t>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rounded, values, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(values, rounded, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace fdm

#include <catlass/catlass.hpp>
#include <catlass/arch/arch.hpp>
#include <catlass/layout/layout.hpp>
#include <catlass/epilogue/tile/tile_broadcast_mul.hpp>
#include <catlass/epilogue/tile/tile_broadcast_one_blk.hpp>
#include <catlass/epilogue/tile/tile_swizzle.hpp>
#include <catlass/gemm/block/block_swizzle.hpp>
#include <platform_comm/comm_context.h>
#include <catlass/arch/resource.hpp>
#include <catlass/coord.hpp>
#include <catlass/detail/callback.hpp>
#include <catlass/gemm_coord.hpp>
#include <catlass/matrix_coord.hpp>
#include <catlass/gemm/gemm_type.hpp>
#include <catlass/epilogue/dispatch_policy.hpp>
#include <catlass/gemm/dispatch_policy.hpp>
#include <catlass/epilogue/block/block_epilogue.hpp>
#include <catlass/gemm/block/block_mmad.hpp>
#include <catlass/gemm/helper.hpp>
#include <catlass/epilogue/tile/tile_copy.hpp>
// END PyPTO adapter

// BEGIN UMDK port: fused_deep_moe_base.h
// This specialization omits the unused ReduceScatter template argument.
#define TemplateMC2TypeClass                                                                                           \
    typename ExpandXType, typename W1ScaleType, typename W2ScaleType, typename ExpandIdxType, uint32_t EXEC_FLAG
#define TemplateMC2TypeFunc ExpandXType, W1ScaleType, W2ScaleType, ExpandIdxType, EXEC_FLAG
constexpr int64_t SLEEP_CYCLE = 25;

__aicore__ inline void SPIN_WAIT_CYCLES()
{
    int64_t st = AscendC::GetSystemCycle();
    while (AscendC::GetSystemCycle() - st < (SLEEP_CYCLE)) {
        ;
    }
}
// END UMDK port

// BEGIN PyPTO adapter: symmetric EP window
// Single source of truth for the recv_meta symmetric window layout (sized identically in moe.py):
//   [0, data) MiB                      : Dispatch + Combine payloads (remote peer-accessible)
//   [data, data + 2) MiB               : Sync/state bank (persistent parity + per-launch counters)
//       Persistent across rounds : +0..192K peer counts, +256K/+768K/+800K/+900K parity & epilogue barrier
//       Cleared before launch    : +802K NOTIFY_GMM2, +932K GROUP_TOKEN_NUM, +964K SOFT_SYNC, +992K SEND_DONE
//   [data + 2, data + 2 + scratch) MiB : Rank-local GEMM/SwiGLU/quant workspace
//   [total - 2, total - 1) MiB         : Rank-local received routing weights
//   [total - 1, total) MiB             : Rank-local expertTokenNums tail
namespace Cam {
struct EpWindow {
    __gm__ CommContext *context;
    uint64_t offset;
    uint32_t rank;
    __gm__ float *weights;
    uint64_t stateOffset;
    uint64_t weightsOffset;

    __aicore__ inline __gm__ float *receivedWeights() const {
        return reinterpret_cast<__gm__ float *>(data(rank) + weightsOffset);
    }

    __aicore__ inline GM_ADDR data(uint32_t peer) const {
        return reinterpret_cast<GM_ADDR>(context->windowsIn[peer] + offset);
    }

    __aicore__ inline GM_ADDR state(uint32_t peer) const { return data(peer) + stateOffset; }
};
} // namespace Cam
// END PyPTO adapter

// BEGIN UMDK port: fused_deep_moe_tiling.h
// The Simpler window replaces MC2 tiling. W3 stays in its own model weight bank.
namespace Cam {
struct WorkSpaceOffset {
    int64_t shareX1TokenOffset;
    int64_t x1TokenOffset;
    int64_t shareX1ScaleOffset;
    int64_t x1ScaleOffset;
    int64_t shareSwigluOffset;
    int64_t swigluOffset;
    int64_t shareX2TokenOffset;
    int64_t x2TokenOffset;
    int64_t shareX2ScaleOffset;
    int64_t x2ScaleOffset;
    int64_t swapSpaceOffset;
    int64_t y2TokenOffset;
    int64_t groupListOffset;
    int64_t expandIdxOffset;
    int64_t epSendCountOffset;
    int64_t reservedOffset;
    int64_t gmm2COffset;
};

struct FusedDeepMoeInfo {
    EpWindow window;
    __gm__ int8_t *routedUp;
    uint32_t epRankSize;
    uint32_t epRankId;
    uint32_t moeExpertNum;
    uint32_t moeExpertNumPerRank;
    uint32_t quantMode;
    uint32_t globalBs;
    uint32_t bs;
    uint32_t k;
    uint32_t h;
    uint32_t aicNum;
    uint32_t aivNum;
    uint64_t totalUbSize;
    uint64_t totalWinSize;
    uint64_t gmm1HLen;
    uint64_t shareGmm1HLen;
    bool isTensorList;
};

struct FusedDeepMoeTilingData {
    FusedDeepMoeInfo fusedDeepMoeInfo;
    WorkSpaceOffset workSpaceOffset;
};

constexpr uint32_t CUSTOM_PRELOAD_STAGES = 1;
constexpr uint32_t CUSTOM_L1_STAGES = 2;
constexpr uint32_t CUSTOM_L0A_STAGES = 2;
constexpr uint32_t CUSTOM_L0B_STAGES = 2;
constexpr uint32_t CUSTOM_L0C_STAGES = 1;
constexpr bool CUSTOM_ENABLE_UNIT_FLAG = true;
constexpr bool CUSTOM_ENABLE_SHUFFLE_K = true;
constexpr uint32_t GMM1_L1M = 256;
constexpr uint32_t GMM1_L1N = 128;
constexpr uint32_t GMM1_L1K = 512;
constexpr uint32_t GMM1_L0K = 128;
constexpr uint32_t GMM1_EPIM = 64;
constexpr uint32_t GMM1_SWIZZLE_OFFSET = 3;
constexpr uint32_t GMM1_SWIZZLE_DIRECTION = 0;
constexpr uint32_t GMM2_L1A_STAGES = 4;
constexpr uint32_t GMM2_L1B_STAGES = 2;
constexpr uint32_t GMM2_L0A_STAGES = 4;
constexpr uint32_t GMM2_L0B_STAGES = 2;
constexpr uint32_t GMM2_L1M = 128;
constexpr uint32_t GMM2_L1N = 256;
constexpr uint32_t GMM2_L1K = 512;
constexpr uint32_t GMM2_L0K = 128;
constexpr uint32_t GMM2_EPIM = 32;
constexpr uint32_t GMM2_SWIZZLE_OFFSET = 3;
constexpr uint32_t GMM2_SWIZZLE_DIRECTION = 0;
constexpr uint32_t WORKSPACE_STAGES = 4;
constexpr uint32_t EXEC_FLAG_DEEP_FUSE = (1U << 0);
constexpr uint32_t EXEC_FLAG_SHARED_EXPERT = (1U << 3);
} // namespace Cam
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/fused_deep_moe_utils.h
namespace CVSoftSync {
    constexpr uint32_t SOFT_SYNC_SPACE_SIZE = 512;
    constexpr int32_t SOFT_SYNC_EVENT_ID = 7;
} // namespace CVSoftSync

namespace CombineDataAsFlag {
    constexpr int32_t SENTINEL_FLAG = 0x7F817F81;
    constexpr uint32_t BLOCK_BYTES = 512;
    constexpr uint32_t TAIL_BYTES = 32;
    constexpr uint32_t TAIL_OFFSET = BLOCK_BYTES - TAIL_BYTES;
constexpr uint32_t TAIL_INTS = TAIL_BYTES / sizeof(int32_t);
constexpr uint32_t BLOCK_ELEMS = 256;
} // namespace CombineDataAsFlag

template<typename T>
__aicore__ inline T FlushAndGetValue(AscendC::GlobalTensor<T> &globalTensor, uint64_t index)
{
        __asm__ __volatile__("");
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(globalTensor[index]);
        __asm__ __volatile__("");
        T value = globalTensor.GetValue(index);
        return value;
}

template<typename T>
__aicore__ inline void SetValueAndFlush(AscendC::GlobalTensor<T> &globalTensor, uint64_t index, T value)
{
        globalTensor.SetValue(index, value);
        __asm__ __volatile__("");
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(globalTensor[index]);
        __asm__ __volatile__("");
}

template<typename T>
__aicore__ inline T FlushAndSpinValue(AscendC::GlobalTensor<T> &globalTensor, uint64_t index)
{
        T value = FlushAndGetValue(globalTensor, index);
        if (value == 0) {
            SetValueAndFlush(globalTensor, index, 1);
        } else {
            SetValueAndFlush(globalTensor, index, 0);
        }
        return value;
}

__aicore__ inline void EncreaseSyncFlag(__gm__ uint8_t *flagAddr, uint8_t idx)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<int32_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
        flagAddr + idx * CVSoftSync::SOFT_SYNC_SPACE_SIZE));
    int32_t value = FlushAndGetValue<int32_t>(global, 0);
    SetValueAndFlush<int32_t>(global, 0, value + 1);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void PublishSyncFlag(__gm__ uint8_t *flagAddr, uint8_t idx, int32_t value,
                                       AscendC::LocalTensor<int32_t> scratch)
{
    if ASCEND_IS_AIV {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Duplicate<int32_t>(scratch, value, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(CVSoftSync::SOFT_SYNC_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(CVSoftSync::SOFT_SYNC_EVENT_ID);
        AscendC::GlobalTensor<int32_t> global;
        global.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
            flagAddr + idx * CVSoftSync::SOFT_SYNC_SPACE_SIZE));
        AscendC::DataCopy(global, scratch, 8UL);
        AscendC::PipeBarrier<PIPE_MTE3>();
    } else {
        EncreaseSyncFlag(flagAddr, idx);
    }
}

__aicore__ inline void CheckSyncFlag(__gm__ uint8_t *flagAddr, uint8_t idx, uint32_t target,
                                     AscendC::LocalTensor<int32_t> scratch)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    if ASCEND_IS_AIV {
        AscendC::GlobalTensor<int32_t> global;
        global.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
            flagAddr + idx * CVSoftSync::SOFT_SYNC_SPACE_SIZE));
        while (true) {
            AscendC::DataCopy(scratch, global, 8UL);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(CVSoftSync::SOFT_SYNC_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(CVSoftSync::SOFT_SYNC_EVENT_ID);
            int32_t value = scratch.GetValue(0);
            if (static_cast<uint32_t>(value) >= target) {
                break;
            }
            SPIN_WAIT_CYCLES();
        }
    } else {
        AscendC::GlobalTensor<int32_t> global;
        global.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
            flagAddr + idx * CVSoftSync::SOFT_SYNC_SPACE_SIZE));
        while (true) {
            int32_t value = FlushAndGetValue<int32_t>(global, 0);
            if (static_cast<uint32_t>(value) >= target) {
                break;
            }
            SPIN_WAIT_CYCLES();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/raw_distributed/cam_moe_distribute_combine.h
#define OPT_RANK_OFFSET 512
using namespace Cam;
// Combine. Vector lane 1 polls each returned slot and sums six already weighted outputs.
namespace MoeDistributeCombineImpl {
constexpr uint8_t BUFFER_NUM = 2;
constexpr uint32_t STATE_OFFSET = 512;
constexpr uint32_t UB_ALIGN = 32;
constexpr uint32_t SELF_STATE_OFFSET = 256 * 1024;
constexpr uint32_t SELF_STATE_SLOT_INTS = 512 / sizeof(int32_t);
constexpr uint8_t EP_DOMAIN = 0;
constexpr uint64_t WIN_STATE_OFFSET = 512 * 1024;
constexpr uint64_t STATE_WIN_OFFSET = 900 * 1024;
constexpr uint16_t RECV_SYNC_EVENT_ID = 7;
constexpr uint64_t ANNOUNCE_EPILOGUE_OFFSET = 800 * 1024;
constexpr uint32_t ANNOUNCE_SLOT_FLOATS = 8;

template <AscendC::HardEvent event>
__aicore__ inline void SyncFunc()
{
    int32_t eventID = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventID);
    AscendC::WaitFlag<event>(eventID);
}

using namespace AscendC;

struct CombineCalcInfo {
    uint64_t expertPerSizeOnWin_;
    uint32_t epRankId_;
    uint32_t epWorldSize_;
    uint32_t moeExpertPerRankNum_;
    uint32_t axisH_;
    uint32_t moeSendNum_;
    GM_ADDR epSendCount_;
    EpWindow window;
    uint64_t winDataSizeOffset_;
};

template <TemplateMC2TypeClass>
class CamMoeDistributeCombine {
public:
    __aicore__ inline CamMoeDistributeCombine()
    {
    }

    __aicore__ inline void Init(GM_ADDR expandX, GM_ADDR expertIds, GM_ADDR expandIdx, GM_ADDR epSendCount,
                                GM_ADDR scales, GM_ADDR XOut, GM_ADDR workspaceGM, TPipe *pipe,
                                const FusedDeepMoeTilingData *tilingData);

    __aicore__ inline void ProcessCombine();
    __aicore__ inline void CombineAivBarrier();

    // Intra-rank AIV barrier (`state(epRankId_) + 800 KiB`) gating local C<->V soft-sync cleanup.
    __aicore__ inline void AnnounceEpilogueDone();
    __aicore__ inline void WaitEpiloguesDone();

    __aicore__ inline CombineCalcInfo &GetCalcInfo()
    {
        return calcInfo_;
    }

    __aicore__ inline void TPipeSet(AscendC::TPipe *pipe)
    {
        pipe_barrier(PIPE_ALL);
        tpipe_ = pipe;
    }

private:
    __aicore__ inline void InitStatusTargetSum();
    __aicore__ inline void AlltoAllBuffInit();
    __aicore__ inline void LocalWindowCopy();

    __aicore__ inline void SplitCoreCal();

    __aicore__ inline bool CombineSlotReady(GM_ADDR slotAddr);

    __aicore__ GM_ADDR GetWinAddrByRankId(const int32_t rankId, const uint8_t domain, const uint8_t expertLocalId = 0U)
    {
        return window_.data(rankId) + winDataSizeOffset_ + expertLocalId * expertPerSizeOnWin_ +
               rankId * OPT_RANK_OFFSET;
    }

    __aicore__ GM_ADDR GetWinStateAddrByRankId(const int32_t rankId, const uint8_t domain)
    {
        return window_.state(rankId) + dataState_ * WIN_STATE_OFFSET;
    }
    TPipe *tpipe_{nullptr};
    GlobalTensor<ExpandXType> expandXGM_;
    GlobalTensor<ExpandIdxType> expertIdsGM_;
    GlobalTensor<ExpandIdxType> expandIdxGM_;
    GlobalTensor<ExpandIdxType> epSendCountGM_;
    GlobalTensor<float> expandScalesGM_;
    GlobalTensor<ExpandXType> expandOutGlobal_;
    GlobalTensor<float> epStatusSpaceGlobalTensor_;
    GlobalTensor<ExpandXType> rowTmpGlobal_;
    GM_ADDR workspaceGM_;
    GM_ADDR epWindowGM_;
    GM_ADDR epStatusSpaceGm_;
    LocalTensor<ExpandIdxType> epSendCountLocal_;
    CombineCalcInfo calcInfo_;
    uint32_t axisBS_{0};
    uint32_t axisMaxBs_{0};
    uint64_t activeMaskBsCnt_{0};
    uint32_t axisH_{0};
    uint32_t axisK_{0};
    uint32_t aivNum_{0};
    uint32_t epWorldSize_{0};
    uint32_t tpWorldSize_{0};
    uint32_t epRankId_{0};
    uint32_t tpRankId_{0};
    uint32_t coreIdx_{0};
    uint32_t moeExpertNum_{0};
    uint32_t moeExpertPerRankNum_{0};
    uint32_t moeSendNum_{0};
    EpWindow window_;
    uint32_t epDataOffsetOnWin_{0};
    uint32_t epStateOffsetOnWin_{0};
    uint32_t axisHFloatSize_{0};
    uint32_t axisHExpandXTypeSize_{0};
    uint32_t bsKNum_{0};
    uint32_t startRankId_{0};
    uint32_t endRankId_{0};
    uint32_t sendRankNum_{0};
    uint32_t ubSize_{0};
    uint32_t dataState_{0};
    uint32_t stateOffset_{0};
    uint64_t winDataSizeOffset_{0};
    uint64_t expertPerSizeOnWin_{0};
    uint64_t totalWinSize_{0};
    TQue<QuePosition::VECIN, 1> moeSumQueue_;
    TQue<QuePosition::VECIN, 1> combineTailQueue_;
    TBuf<> readStateBuf_;
    TBuf<> expertIdsBuf_;
    TBuf<> expandScalesBuf_;
    TBuf<> rowTmpFloatBuf_;
    TBuf<> sumFloatBuf_;
    TBuf<> mulBuf_;
    TBuf<> indexCountsBuf_;
    TBuf<> tokenBuf_;
    TBuf<> gatherMaskOutBuf_;
    TBuf<> combinePollBuf_;
    float sumTarget_{0.0};
    int32_t epStateValue_;
    float announceFlag_{0.0f};
    uint32_t announceCount_{0};
};

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::Init(GM_ADDR expandX, GM_ADDR expertIds,
                                                                          GM_ADDR expandIdx, GM_ADDR epSendCount,
                                                                          GM_ADDR scales, GM_ADDR XOut,
                                                                          GM_ADDR workspaceGM, TPipe *pipe,
                                                                          const FusedDeepMoeTilingData *tilingData)
{
    tpipe_ = pipe;
    coreIdx_ = ::fdm::GetBlockIdx();
    epRankId_ = tilingData->fusedDeepMoeInfo.epRankId;
    window_ = tilingData->fusedDeepMoeInfo.window;
    GlobalTensor<int32_t> selfDataStatusTensor;
    GM_ADDR statusDataSpaceGm = window_.state(epRankId_);
    selfDataStatusTensor.SetGlobalBuffer((__gm__ int32_t *)(statusDataSpaceGm + STATE_WIN_OFFSET));
    dataState_ = 1;
    pipe_barrier(PIPE_ALL);
    workspaceGM_ = workspaceGM;
    expandXGM_.SetGlobalBuffer((__gm__ ExpandXType *)expandX);
    expertIdsGM_.SetGlobalBuffer((__gm__ ExpandIdxType *)expertIds);
    expandIdxGM_.SetGlobalBuffer((__gm__ ExpandIdxType *)expandIdx);
    epSendCountGM_.SetGlobalBuffer((__gm__ int32_t *)epSendCount);
    expandScalesGM_.SetGlobalBuffer((__gm__ float *)scales);
    expandOutGlobal_.SetGlobalBuffer((__gm__ ExpandXType *)XOut);
    axisBS_ = tilingData->fusedDeepMoeInfo.bs;
    activeMaskBsCnt_ = axisBS_;
    axisH_ = tilingData->fusedDeepMoeInfo.h;
    axisK_ = tilingData->fusedDeepMoeInfo.k;
    announceCount_ = ::fdm::GetBlockNum() * ::fdm::GetSubBlockNum();
    aivNum_ = tilingData->fusedDeepMoeInfo.aicNum;
    ubSize_ = tilingData->fusedDeepMoeInfo.totalUbSize;
    moeExpertNum_ = tilingData->fusedDeepMoeInfo.moeExpertNum;
    moeExpertPerRankNum_ = tilingData->fusedDeepMoeInfo.moeExpertNumPerRank;
    epWorldSize_ = tilingData->fusedDeepMoeInfo.epRankSize;
    axisMaxBs_ = tilingData->fusedDeepMoeInfo.globalBs / epWorldSize_;
    moeSendNum_ = epWorldSize_ * moeExpertPerRankNum_;
    tpWorldSize_ = 1;
    tpRankId_ = 0;
    totalWinSize_ = tilingData->fusedDeepMoeInfo.totalWinSize;
    stateOffset_ = (moeSendNum_ > 512) ? (STATE_OFFSET / 2) : STATE_OFFSET;
    expertPerSizeOnWin_ =
        static_cast<uint64_t>(axisMaxBs_) * static_cast<uint64_t>(axisH_) * static_cast<uint64_t>(sizeof(ExpandXType));
    winDataSizeOffset_ = static_cast<uint64_t>(dataState_) * static_cast<uint64_t>(moeSendNum_) * expertPerSizeOnWin_;
    epWindowGM_ = GetWinAddrByRankId(epRankId_, EP_DOMAIN);
    epStatusSpaceGm_ = GetWinStateAddrByRankId(epRankId_, EP_DOMAIN);
    epStatusSpaceGlobalTensor_.SetGlobalBuffer((__gm__ float *)epStatusSpaceGm_);
    epDataOffsetOnWin_ = epRankId_ * moeExpertPerRankNum_ * static_cast<uint32_t>(expertPerSizeOnWin_);
    epStateOffsetOnWin_ = epRankId_ * stateOffset_;
    axisHFloatSize_ = axisH_ * sizeof(float);
    axisHExpandXTypeSize_ = axisH_ * sizeof(ExpandXType);
    bsKNum_ = axisBS_ * axisK_;
    InitStatusTargetSum();
    coreIdx_ = ::fdm::GetBlockIdx() / ::fdm::GetSubBlockNum();
    SplitCoreCal();
    calcInfo_.epRankId_ = epRankId_;
    calcInfo_.epWorldSize_ = epWorldSize_;
    calcInfo_.expertPerSizeOnWin_ = expertPerSizeOnWin_;
    calcInfo_.moeExpertPerRankNum_ = moeExpertPerRankNum_;
    calcInfo_.axisH_ = axisH_;
    calcInfo_.moeSendNum_ = moeSendNum_;
    calcInfo_.epSendCount_ = epSendCount;
    calcInfo_.window = window_;
    calcInfo_.winDataSizeOffset_ = winDataSizeOffset_;
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::InitStatusTargetSum()
{
    AscendC::TPipe localPipe;
    localPipe.Reset();
    AscendC::TBuf<> stateBuf;
    localPipe.InitBuffer(stateBuf, UB_ALIGN);
    AscendC::LocalTensor<int32_t> stateLocal = stateBuf.Get<int32_t>();
    GlobalTensor<int32_t> selfStatusTensor;
    selfStatusTensor.SetGlobalBuffer((__gm__ int32_t *)(epStatusSpaceGm_ + SELF_STATE_OFFSET));
    AscendC::DataCopy(stateLocal, selfStatusTensor[coreIdx_ * SELF_STATE_SLOT_INTS], 8UL);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(CVSoftSync::SOFT_SYNC_EVENT_ID);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(CVSoftSync::SOFT_SYNC_EVENT_ID);
    int32_t state = stateLocal.GetValue(0);
    sumTarget_ = state == 0 ? 1.0f : 0.0f;
    epStateValue_ = state == 0 ? 0x3F800000 : 0;
    announceFlag_ = state == 0 ? 1.0f : 2.0f;
    AscendC::Duplicate<int32_t>(stateLocal, state == 0 ? 0x3F800000 : 0, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(CVSoftSync::SOFT_SYNC_EVENT_ID);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(CVSoftSync::SOFT_SYNC_EVENT_ID);
    AscendC::DataCopy(selfStatusTensor[coreIdx_ * SELF_STATE_SLOT_INTS], stateLocal, 8UL);
    AscendC::PipeBarrier<PIPE_MTE3>();
    localPipe.Destroy();
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::AnnounceEpilogueDone()
{
    AscendC::TPipe localPipe;
    localPipe.Reset();
    AscendC::TBuf<> flagBuf;
    localPipe.InitBuffer(flagBuf, UB_ALIGN);
    AscendC::LocalTensor<float> flagLocal = flagBuf.Get<float>();
    AscendC::Duplicate<float>(flagLocal, announceFlag_, ANNOUNCE_SLOT_FLOATS);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(CVSoftSync::SOFT_SYNC_EVENT_ID);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(CVSoftSync::SOFT_SYNC_EVENT_ID);
    AscendC::GlobalTensor<float> announceTensor;
    announceTensor.SetGlobalBuffer((__gm__ float *)(window_.state(epRankId_) + ANNOUNCE_EPILOGUE_OFFSET));
    AscendC::DataCopy(announceTensor[::fdm::GetBlockIdx() * ANNOUNCE_SLOT_FLOATS], flagLocal, ANNOUNCE_SLOT_FLOATS);
    AscendC::PipeBarrier<PIPE_MTE3>();
    localPipe.Destroy();
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::WaitEpiloguesDone()
{
    const uint32_t count = announceCount_;
    const float target = announceFlag_ * static_cast<float>(static_cast<int32_t>(count));
    AscendC::TPipe localPipe;
    localPipe.Reset();
    AscendC::TBuf<> statusBuf;
    AscendC::TBuf<> gatherBuf;
    AscendC::TBuf<> sumBuf;
    AscendC::TBuf<> gatherTmpBuf;
    AscendC::TBuf<> sumTmpBuf;
    localPipe.InitBuffer(statusBuf, count * ANNOUNCE_SLOT_FLOATS * sizeof(float));
    localPipe.InitBuffer(gatherBuf, count * sizeof(float));
    localPipe.InitBuffer(sumBuf, UB_ALIGN);
    localPipe.InitBuffer(gatherTmpBuf, UB_ALIGN);
    localPipe.InitBuffer(sumTmpBuf, UB_ALIGN);
    AscendC::LocalTensor<float> statusTensor = statusBuf.Get<float>();
    AscendC::LocalTensor<float> gatherTensor = gatherBuf.Get<float>();
    AscendC::LocalTensor<float> sumTensor = sumBuf.Get<float>();
    AscendC::LocalTensor<uint32_t> gatherTmpTensor = gatherTmpBuf.Get<uint32_t>();
    AscendC::LocalTensor<uint8_t> sumTmpTensor = sumTmpBuf.Get<uint8_t>();
    gatherTmpTensor.SetValue(0, 1);
    AscendC::GlobalTensor<float> announceTensor;
    announceTensor.SetGlobalBuffer((__gm__ float *)(window_.state(epRankId_) + ANNOUNCE_EPILOGUE_OFFSET));
    AscendC::DataCopyParams flatParams{static_cast<uint16_t>(count), 1, 0, 0};
    AscendC::SumParams sumParams{1, count, count};
    uint32_t mask = 1;
    uint64_t rsvdCnt = 0;
    AscendC::SetFlag<AscendC::HardEvent::S_V>(CVSoftSync::SOFT_SYNC_EVENT_ID);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(CVSoftSync::SOFT_SYNC_EVENT_ID);
    while (true) {
        AscendC::DataCopy(statusTensor, announceTensor, flatParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(CVSoftSync::SOFT_SYNC_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(CVSoftSync::SOFT_SYNC_EVENT_ID);
        AscendC::GatherMask(gatherTensor, statusTensor, gatherTmpTensor, true, mask,
                            {1, static_cast<uint16_t>(count), 1, 0}, rsvdCnt);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sum(sumTensor, gatherTensor, sumTmpTensor, sumParams);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(CVSoftSync::SOFT_SYNC_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(CVSoftSync::SOFT_SYNC_EVENT_ID);
        float sum = sumTensor.GetValue(0);
        if (sum > target - 0.5f && sum < target + 0.5f) {
            break;
        }
        SPIN_WAIT_CYCLES();
    }
    localPipe.Destroy();
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::AlltoAllBuffInit()
{
    tpipe_->Reset();
    uint32_t bsMulTopkSizeAligned = Ceil(axisBS_ * axisK_ * sizeof(int32_t), UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(readStateBuf_, UB_ALIGN);
    tpipe_->InitBuffer(expertIdsBuf_, bsMulTopkSizeAligned);
    tpipe_->InitBuffer(expandScalesBuf_, bsMulTopkSizeAligned);
    tpipe_->InitBuffer(tokenBuf_, axisH_ * sizeof(ExpandXType));
    tpipe_->InitBuffer(rowTmpFloatBuf_, axisHFloatSize_);
    tpipe_->InitBuffer(mulBuf_, axisHFloatSize_);
    tpipe_->InitBuffer(sumFloatBuf_, axisHFloatSize_);
    tpipe_->InitBuffer(indexCountsBuf_, bsMulTopkSizeAligned);
    tpipe_->InitBuffer(moeSumQueue_, BUFFER_NUM, axisHExpandXTypeSize_);
    {
        const uint32_t blocks = axisH_ / CombineDataAsFlag::BLOCK_ELEMS;
        const uint32_t tailWords = blocks * CombineDataAsFlag::TAIL_INTS;
        const uint32_t compareRepeats = Ceil(tailWords, 64U);
        const uint32_t paddedTailBytes = compareRepeats * 64U * sizeof(int32_t);
        const uint32_t maskBytes = compareRepeats * UB_ALIGN;
        tpipe_->InitBuffer(combinePollBuf_, maskBytes + UB_ALIGN);
        tpipe_->InitBuffer(combineTailQueue_, 1U, paddedTailBytes);
    }
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::SplitCoreCal()
{
    sendRankNum_ = epWorldSize_ / aivNum_;
    uint32_t remainderRankNum = epWorldSize_ % aivNum_;
    startRankId_ = sendRankNum_ * coreIdx_;
    if (coreIdx_ < remainderRankNum) {
        sendRankNum_++;
        startRankId_ += coreIdx_;
    } else {
        startRankId_ += remainderRankNum;
    }
    endRankId_ = startRankId_ + sendRankNum_;
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::CombineAivBarrier()
{
    AscendC::CrossCoreSetFlag<1, PIPE_MTE3>(RECV_SYNC_EVENT_ID);
    AscendC::CrossCoreWaitFlag<1>(RECV_SYNC_EVENT_ID);
}

template <TemplateMC2TypeClass>
__aicore__ inline bool CamMoeDistributeCombine<TemplateMC2TypeFunc>::CombineSlotReady(
    GM_ADDR slotAddr)
{
    const uint32_t blocksPerToken = axisH_ / CombineDataAsFlag::BLOCK_ELEMS;
    if (blocksPerToken == 0U) {
        return true;
    }
    static_assert(sizeof(ExpandXType) == 2, "combine sentinel blocks are 256 2-byte elements");
    const uint32_t tailWords = blocksPerToken * CombineDataAsFlag::TAIL_INTS;
    const uint32_t compareRepeats = (tailWords + 63U) / 64U;
    const uint32_t paddedWords = compareRepeats * 64U;
    GlobalTensor<int32_t> tailGM;
    tailGM.SetGlobalBuffer(
        (__gm__ int32_t *)(slotAddr + CombineDataAsFlag::TAIL_OFFSET),
        (static_cast<uint64_t>(blocksPerToken - 1U) * CombineDataAsFlag::BLOCK_BYTES +
         CombineDataAsFlag::TAIL_BYTES) / sizeof(int32_t));

    DataCopyParams tailParams{
        static_cast<uint16_t>(blocksPerToken), 1U,
        static_cast<uint16_t>(CombineDataAsFlag::BLOCK_BYTES / UB_ALIGN - 1U), 0U};
    LocalTensor<int32_t> tailUb = combineTailQueue_.AllocTensor<int32_t>();
    DataCopy(tailUb, tailGM, tailParams);
    combineTailQueue_.EnQue(tailUb);
    tailUb = combineTailQueue_.DeQue<int32_t>();
    LocalTensor<uint8_t> maskBytes = combinePollBuf_.Get<uint8_t>();

    if (paddedWords > tailWords) {
        AscendC::Duplicate<int32_t>(
            tailUb[tailWords], static_cast<int32_t>(0), paddedWords - tailWords);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetMaskNorm();
    for (uint32_t repeat = 0; repeat < compareRepeats; ++repeat) {
        AscendC::Duplicate<int32_t>(
            maskBytes[repeat * UB_ALIGN].ReinterpretCast<int32_t>(), 0, UB_ALIGN / sizeof(int32_t));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar<int32_t, uint8_t>(
            maskBytes[repeat * UB_ALIGN], tailUb[repeat * 64U],
            CombineDataAsFlag::SENTINEL_FLAG, AscendC::CMPMODE::EQ, 64U);
    }
    SyncFunc<AscendC::HardEvent::V_S>();
    LocalTensor<uint32_t> masks = maskBytes.ReinterpretCast<uint32_t>();
    bool ready = true;
    for (uint32_t repeat = 0; repeat < compareRepeats; ++repeat) {
        if (masks.GetValue(repeat * 8U) != 0U || masks.GetValue(repeat * 8U + 1U) != 0U) {
            ready = false;
        }
    }
    combineTailQueue_.FreeTensor<int32_t>(tailUb);
    return ready;
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::LocalWindowCopy()
{
    if (activeMaskBsCnt_ == 0U) {
        return;
    }
    uint32_t beginIndex = 0;
    uint32_t endIndex = 0;
    uint32_t processLen = 0;
    uint32_t tokenOffset = 0;
    if (activeMaskBsCnt_ < aivNum_) {
        uint32_t aivNumPerToken = aivNum_ / activeMaskBsCnt_;
        if (coreIdx_ >= (activeMaskBsCnt_ * aivNumPerToken)) {
            return;
        }
        uint32_t tokenIndex = coreIdx_ / aivNumPerToken;
        processLen = ((axisH_ / UB_ALIGN) / aivNumPerToken) * UB_ALIGN;
        tokenOffset = processLen * (coreIdx_ % aivNumPerToken);
        if ((coreIdx_ % aivNumPerToken) == (aivNumPerToken - 1)) {
            processLen = axisH_ - ((aivNumPerToken - 1) * processLen);
        }
        beginIndex = tokenIndex;
        endIndex = beginIndex + 1U;
    } else {
        uint32_t tokenPerAivNum = activeMaskBsCnt_ / aivNum_;
        uint32_t remainderToken = activeMaskBsCnt_ % aivNum_;
        beginIndex = tokenPerAivNum * coreIdx_;
        if (coreIdx_ < remainderToken) {
            tokenPerAivNum++;
            beginIndex = tokenPerAivNum * coreIdx_;
        } else {
            beginIndex += remainderToken;
        }
        endIndex = beginIndex + tokenPerAivNum;
        processLen = axisH_;
    }
    LocalTensor<ExpandIdxType> expertIdsLocal = expertIdsBuf_.Get<ExpandIdxType>();
    LocalTensor<float> rowTmpFloatLocal = rowTmpFloatBuf_.Get<float>();
    LocalTensor<float> sumFloatBufLocal = sumFloatBuf_.Get<float>();
    LocalTensor<ExpandIdxType> indexCountsLocal = indexCountsBuf_.Get<ExpandIdxType>();
    const DataCopyExtParams bskParams = {1U, static_cast<uint32_t>(bsKNum_ * sizeof(uint32_t)), 0U, 0U, 0U};
    const DataCopyPadExtParams<ExpandIdxType> copyPadParams{false, 0U, 0U, 0U};
    DataCopyPad(indexCountsLocal, expandIdxGM_, bskParams, copyPadParams);
    DataCopyPad(expertIdsLocal, expertIdsGM_, bskParams, copyPadParams);
    SyncFunc<AscendC::HardEvent::MTE2_S>();

    for (uint32_t tokenIndex = beginIndex; tokenIndex < endIndex; tokenIndex++) {
        uint32_t index = tokenIndex * axisK_;
        SyncFunc<AscendC::HardEvent::MTE3_V>();
        Duplicate(sumFloatBufLocal, (float)0, axisH_);
        const uint32_t tokenBase = index;
        uint32_t pending = 0;
        for (uint32_t i = 0; i < axisK_; i++) {
            pending |= static_cast<uint32_t>(expertIdsLocal.GetValue(tokenBase + i) >= 0) << i;
        }

        while (pending != 0U) {
            for (uint32_t i = 0; i < axisK_; i++) {
                if ((pending & (1U << i)) == 0U) {
                    continue;
                }
                GM_ADDR slotBase = (__gm__ uint8_t *)(epWindowGM_) +
                                   expertPerSizeOnWin_ * expertIdsLocal.GetValue(tokenBase + i) +
                                   indexCountsLocal.GetValue(tokenBase + i) * axisHExpandXTypeSize_;
                if (!CombineSlotReady(slotBase)) {
                    continue;
                }
                pending &= ~(1U << i);
                GM_ADDR wAddr = slotBase + tokenOffset * sizeof(ExpandXType);
                rowTmpGlobal_.SetGlobalBuffer((__gm__ ExpandXType *)wAddr);
                LocalTensor<ExpandXType> tmpUb = moeSumQueue_.AllocTensor<ExpandXType>();
                DataCopy(tmpUb, rowTmpGlobal_, processLen);
                moeSumQueue_.EnQue(tmpUb);
                tmpUb = moeSumQueue_.DeQue<ExpandXType>();
                Cast(rowTmpFloatLocal, tmpUb, AscendC::RoundMode::CAST_NONE, processLen);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(sumFloatBufLocal, sumFloatBufLocal, rowTmpFloatLocal, processLen);
                moeSumQueue_.FreeTensor<ExpandXType>(tmpUb);
            }
            if (pending != 0U) {
                SPIN_WAIT_CYCLES();
            }
        }
        LocalTensor<ExpandXType> rowTmpLocal = tokenBuf_.Get<ExpandXType>();
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<ExpandXType> sumBufLocal = tokenBuf_.Get<ExpandXType>();
        Cast(sumBufLocal, sumFloatBufLocal, AscendC::RoundMode::CAST_RINT, processLen);
        SyncFunc<AscendC::HardEvent::V_MTE3>();
        DataCopy(expandOutGlobal_[tokenIndex * axisH_ + tokenOffset], sumBufLocal, processLen);
    }
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeDistributeCombine<TemplateMC2TypeFunc>::ProcessCombine()
{
    AlltoAllBuffInit();
    LocalWindowCopy();
    CombineAivBarrier();
}
} // namespace MoeDistributeCombineImpl
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/gemm/kernel/grouped_matmul_slice_m_per_token_dequant_multistage_workspace.h
using namespace Cam;

namespace Catlass::Gemm::Kernel {
// Down projection. Each group can start as soon as its own INT8 input has been published.
namespace GMM2 {
constexpr uint64_t SOFT_SYNC_OFFSET = 976 * 1024;
constexpr int64_t INT32_COUNT_PER_BLOCK = 32 / sizeof(int32_t);
constexpr uint64_t NOTIFY_GMM2_SOFT_SYNC_OFFSET = 802 * 1024;
constexpr uint32_t NOTIFY_GMM2_SLOT_STRIDE = 32;
constexpr uint32_t GMM2_GROUP_M_COLS = 72;
constexpr uint32_t GMM2_GROUP_M_ROW_STRIDE = 576;
constexpr uint32_t GMM2_GROUP_M_AIV_COL_BASE = 24;
constexpr uint32_t GROUP_LIST_REGION_ALIGN = 512;
constexpr uint64_t SEND_DONE_TABLE_OFFSET = 992 * 1024;
constexpr uint32_t NOTIFY_TABLE_CELLS = 24;
constexpr uint32_t NOTIFY_TABLE_ROW_STRIDE = 192;
constexpr uint32_t NOTIFY_PUBLISH_ROW_INDEX = 24;
constexpr int64_t TOP_UB_SCRATCH_OFFSET = 183 * 1024;
constexpr uint64_t GMM1_SOFT_SYNC_OFFSET = 964 * 1024;
constexpr uint64_t GROUP_TOKEN_NUM_OFFSET = 932 * 1024;
constexpr uint64_t SHARE_QUANT_SOFT_SYNC_OFFSET = 988 * 1024;
constexpr uint32_t GROUP_INFO_SIZE = 32;
constexpr uint32_t CLEAN_CHUNK_INTS = 8192;
constexpr uint64_t RECV_PREFIX_OFFSET = 4096;
constexpr uint32_t RECV_PREFIX_GROUP_STRIDE = 512;
constexpr uint32_t RECV_PREFIX_MAX_GROUPS = 16;
constexpr uint32_t RECV_REPLICATE_MAX_CORES = 32;
constexpr uint32_t RECV_PERFLAG_CORE_INTS = 512 / sizeof(int32_t);
constexpr uint32_t RECV_PERFLAG_GROUP_INTS = RECV_REPLICATE_MAX_CORES * RECV_PERFLAG_CORE_INTS;
constexpr uint64_t RECV_PREFIX_FLAG_BASE =
    RECV_PREFIX_OFFSET + static_cast<uint64_t>(RECV_PREFIX_MAX_GROUPS) * RECV_PREFIX_GROUP_STRIDE;
constexpr uint32_t RECV_PREFIX_COPY_STRIDE = 288;
constexpr uint32_t RECV_PREFIX_COPY_INTS =
    RECV_PREFIX_MAX_GROUPS * RECV_REPLICATE_MAX_CORES * (RECV_PREFIX_COPY_STRIDE / sizeof(int32_t));
constexpr uint64_t FIRST_EXPERT_FRACTAL_BYTES = 512;
constexpr uint64_t FIRST_EXPERT_ACK_OFFSET =
    (RECV_PREFIX_FLAG_BASE +
     static_cast<uint64_t>(RECV_PREFIX_MAX_GROUPS) * RECV_PERFLAG_GROUP_INTS * sizeof(int32_t) +
     RECV_PREFIX_COPY_INTS * sizeof(int32_t) + FIRST_EXPERT_FRACTAL_BYTES - 1) /
    FIRST_EXPERT_FRACTAL_BYTES * FIRST_EXPERT_FRACTAL_BYTES;
constexpr uint32_t FIRST_EXPERT_CORE_SLOT = 24;
constexpr uint32_t FIRST_EXPERT_MMA_M = 16;
constexpr uint32_t FIRST_EXPERT_OUT_TILES = 3;
constexpr uint32_t FIRST_EXPERT_SLOT_TOTAL = FIRST_EXPERT_OUT_TILES * FIRST_EXPERT_MMA_M;
constexpr uint32_t FIRST_EXPERT_OUT_STRIDE_BYTES = 512;
constexpr uint64_t FIRST_EXPERT_REGION_BYTES =
    FIRST_EXPERT_CORE_SLOT * FIRST_EXPERT_FRACTAL_BYTES +
    static_cast<uint64_t>(FIRST_EXPERT_SLOT_TOTAL) * FIRST_EXPERT_OUT_STRIDE_BYTES;
} // namespace GMM2

template <TemplateMC2TypeClass, class BlockMmad_, class BlockEpilogue_, class BlockScheduler_,
          uint32_t WORKSPACE_STAGES_, class ElementGroupList_>
class GroupedMatmulSliceMPerTokenDequantMultiStageWorkspace {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using BlockEpilogue = BlockEpilogue_;
    using ElementScale = typename BlockEpilogue::ElementRawScale;
    using LayoutScale = typename BlockEpilogue::LayoutScale;
    using ElementPerTokenScale = typename BlockEpilogue::ElementPerTokenScale;
    using LayoutPerTokenScale = typename BlockEpilogue::LayoutPerTokenScale;
    using ElementD = typename BlockEpilogue::ElementD;
    using LayoutD = typename BlockEpilogue::LayoutD;
    using EpilogueParams = typename BlockEpilogue::Params;
    using BlockScheduler = BlockScheduler_;
    using ElementGroupList = ElementGroupList_;

    struct Params {
        GemmCoord problemShape;
        uint32_t problemCount;
        __gm__ ElementGroupList_ *ptrGroupList;
        __gm__ ElementA *ptrA;
        LayoutA layoutA;
        __gm__ ElementB *ptrB;
        LayoutB layoutB;
        __gm__ ElementScale *ptrScale;
        LayoutScale layoutScale;
        __gm__ ElementPerTokenScale *ptrPerTokenScale;
        LayoutPerTokenScale layoutPerTokenScale;
        __gm__ ElementD *ptrD;
        LayoutD layoutD;
        uint32_t batchSize;
        GemmCoord sharedGmm2ProblemShape;
        __gm__ ElementA *ptrSharedA;
        __gm__ ElementB *ptrSharedB;
        __gm__ ElementD *ptrSharedD;
        __gm__ ElementScale *ptrSharedScale;
        __gm__ ElementPerTokenScale *ptrSharedPtrPerTokenScale;
        LayoutA sharedLayoutA;
        LayoutB sharedLayoutB;
        LayoutPerTokenScale sharedLayoutPerTokenScale;
        LayoutD sharedLayoutD;
        GM_ADDR ptrWorkspace;
        void *combiner;
        GM_ADDR ptrC;
        GM_ADDR ptrGroupListI32;
        uint32_t epRankSize;
        GM_ADDR ptrExpertTokenNums;
        GM_ADDR gmReserved;

        CATLASS_DEVICE
        Params() {}

        CATLASS_DEVICE
        Params(GemmCoord problemShape_, uint32_t problemCount_, GM_ADDR ptrGroupList_, GM_ADDR ptrA_, LayoutA layoutA_,
               GM_ADDR ptrB_, LayoutB layoutB_, GM_ADDR ptrScale_, LayoutScale layoutScale_, GM_ADDR ptrPerTokenScale_,
               LayoutPerTokenScale layoutPerTokenScale_, GM_ADDR ptrD_, LayoutD layoutD_, uint32_t batchSize_,
               GemmCoord sharedGmm2ProblemShape_, GM_ADDR ptrSharedA_, GM_ADDR ptrSharedB_, GM_ADDR ptrSharedD_,
               GM_ADDR ptrSharedScale_, GM_ADDR ptrSharedPtrPerTokenScale_, LayoutA sharedLayoutA_,
               LayoutB sharedLayoutB_,
               LayoutPerTokenScale sharedLayoutPerTokenScale_, LayoutD sharedLayoutD_,
               GM_ADDR ptrWorkspace_, void *combiner_, GM_ADDR ptrC_, GM_ADDR ptrGroupListI32_,
               uint32_t epRankSize_, GM_ADDR ptrExpertTokenNums_, GM_ADDR gmReserved_)
            : problemShape(problemShape_),
              problemCount(problemCount_),
              ptrGroupList(reinterpret_cast<__gm__ ElementGroupList *>(ptrGroupList_)),
              ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)),
              layoutA(layoutA_),
              ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)),
              layoutB(layoutB_),
              ptrScale(reinterpret_cast<__gm__ ElementScale *>(ptrScale_)),
              layoutScale(layoutScale_),
              ptrPerTokenScale(reinterpret_cast<__gm__ ElementPerTokenScale *>(ptrPerTokenScale_)),
              layoutPerTokenScale(layoutPerTokenScale_),
              ptrD(reinterpret_cast<__gm__ ElementD *>(ptrD_)),
              layoutD(layoutD_),
              batchSize(batchSize_),
              sharedGmm2ProblemShape(sharedGmm2ProblemShape_),
              ptrSharedB(reinterpret_cast<__gm__ ElementB *>(ptrSharedB_)),
              ptrSharedScale(reinterpret_cast<__gm__ ElementScale *>(ptrSharedScale_)),
              ptrSharedD(reinterpret_cast<__gm__ ElementD *>(ptrSharedD_)),
              ptrSharedA(reinterpret_cast<__gm__ ElementA *>(ptrSharedA_)),
              ptrSharedPtrPerTokenScale(reinterpret_cast<__gm__ ElementPerTokenScale *>(ptrSharedPtrPerTokenScale_)),
              sharedLayoutA(sharedLayoutA_),
              sharedLayoutB(sharedLayoutB_),
              sharedLayoutPerTokenScale(sharedLayoutPerTokenScale_),
              sharedLayoutD(sharedLayoutD_),
              ptrWorkspace(ptrWorkspace_),
              combiner(combiner_),
              ptrC(ptrC_),
              ptrGroupListI32(ptrGroupListI32_),
              epRankSize(epRankSize_),
              ptrExpertTokenNums(ptrExpertTokenNums_),
              gmReserved(gmReserved_)
        {}
    };

    CATLASS_DEVICE GroupedMatmulSliceMPerTokenDequantMultiStageWorkspace(const EpWindow &window)
    {
        syncGmAddr = window.state(window.rank);
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);
    CATLASS_DEVICE
    void WaitGmm2QuantReady(uint32_t slotIdx)
    {
        AscendC::GlobalTensor<int32_t> notifyTensor;
        notifyTensor.SetGlobalBuffer((__gm__ int32_t *)(syncGmAddr + GMM2::NOTIFY_GMM2_SOFT_SYNC_OFFSET));
        int64_t index = static_cast<int64_t>(slotIdx) * GMM2::NOTIFY_GMM2_SLOT_STRIDE;
        int32_t expected = static_cast<int32_t>(::fdm::GetBlockNum());
        while (FlushAndGetValue<int32_t>(notifyTensor, index) != expected) {
            SPIN_WAIT_CYCLES();
        }
    }

    CATLASS_DEVICE
    __gm__ int32_t *Gmm2GroupMTable(__gm__ void *groupListGm, uint32_t problemCount)
    {
        uint64_t entries = (static_cast<uint64_t>(problemCount) * sizeof(int64_t) +
                            GMM2::GROUP_LIST_REGION_ALIGN - 1) / GMM2::GROUP_LIST_REGION_ALIGN *
                            GMM2::GROUP_LIST_REGION_ALIGN;
        return reinterpret_cast<__gm__ int32_t *>(
            reinterpret_cast<__gm__ uint8_t *>(groupListGm) + entries);
    }

    CATLASS_DEVICE
    uint32_t GetGroupM(uint32_t groupIdx, uint32_t colIdx, __gm__ int32_t *groupMBase)
    {
        AscendC::GlobalTensor<int32_t> mTensor;
        mTensor.SetGlobalBuffer(groupMBase);
        return static_cast<uint32_t>(FlushAndGetValue<int32_t>(
            mTensor,
            static_cast<int64_t>(groupIdx) * GMM2::GMM2_GROUP_M_ROW_STRIDE +
            static_cast<int64_t>(colIdx) * GMM2::INT32_COUNT_PER_BLOCK));
    }

    CATLASS_DEVICE
    uint32_t GetGroupMAiv(uint32_t groupIdx, uint32_t colIdx, __gm__ int32_t *groupMBase)
    {
        AscendC::LocalTensor<int32_t> mCellTensor =
            resource.ubBuf.template GetBufferByByte<int32_t>(GMM2::TOP_UB_SCRATCH_OFFSET);
        AscendC::GlobalTensor<int32_t> mTensor;
        mTensor.SetGlobalBuffer(groupMBase +
            static_cast<int64_t>(groupIdx) * GMM2::GMM2_GROUP_M_ROW_STRIDE +
            static_cast<int64_t>(colIdx) * GMM2::INT32_COUNT_PER_BLOCK);
        AscendC::DataCopy(mCellTensor, mTensor, GMM2::INT32_COUNT_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        return static_cast<uint32_t>(mCellTensor.GetValue(0));
    }

    CATLASS_DEVICE
    void WaitRowPublished(uint32_t groupIdx)
    {
        uint32_t consumerIdx = ::fdm::GetBlockIdx() / ::fdm::GetSubBlockNum();
        AscendC::GlobalTensor<float> cellTensor;
        cellTensor.SetGlobalBuffer(
            (__gm__ float *)(syncGmAddr + GMM2::SEND_DONE_TABLE_OFFSET) +
            static_cast<uint64_t>(GMM2::NOTIFY_PUBLISH_ROW_INDEX) * GMM2::NOTIFY_TABLE_ROW_STRIDE +
            static_cast<uint64_t>(consumerIdx) * GMM2::INT32_COUNT_PER_BLOCK);

        AscendC::LocalTensor<float> flagTensor =
            resource.ubBuf.template GetBufferByByte<float>(GMM2::TOP_UB_SCRATCH_OFFSET);
        float target = static_cast<float>(static_cast<int32_t>(groupIdx) + 2);
        bool rowPublished = false;
        while (!rowPublished) {
            AscendC::DataCopy(flagTensor, cellTensor, GMM2::INT32_COUNT_PER_BLOCK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            rowPublished = flagTensor.GetValue(0) >= target;
            if (!rowPublished) {
                SPIN_WAIT_CYCLES();
            }
        }
    }

    CATLASS_DEVICE
    void LateStateCleanup(Params const &params, bool isCleanupOwner, bool withGmm1Work)
    {
        uint32_t aivIdx = ::fdm::GetBlockIdx();
        uint32_t subBlockNum = ::fdm::GetSubBlockNum();
        uint32_t coreIdx = subBlockNum > 0 ? aivIdx / subBlockNum : aivIdx;
        uint32_t localExpertNum = params.problemCount;
        uint32_t zeroInts = GMM2::INT32_COUNT_PER_BLOCK;
        if (withGmm1Work && isCleanupOwner) {
            zeroInts = GMM2::CLEAN_CHUNK_INTS;
        }
        AscendC::LocalTensor<int32_t> tmpZeroLocalTensor =
            resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::Duplicate(tmpZeroLocalTensor, (int32_t)0, zeroInts);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

        LateStateCleanupDeepFuse(params, localExpertNum, isCleanupOwner, withGmm1Work,
                                 tmpZeroLocalTensor);
    }

    CATLASS_DEVICE
    void LateStateCleanupDeepFuse(Params const &params, uint32_t localExpertNum, bool isCleanupOwner,
                                  bool withGmm1Work, AscendC::LocalTensor<int32_t> &tmpZeroLocalTensor)
    {
        if (isCleanupOwner && withGmm1Work) {
            const uint16_t slotBlocks =
                static_cast<uint16_t>(::fdm::GetBlockNum() * 2 + ((EXEC_FLAG & EXEC_FLAG_SHARED_EXPERT) ? 1 : 0));
            AscendC::GlobalTensor<int32_t> softSyncTensor;
            softSyncTensor.SetGlobalBuffer(
                (__gm__ int32_t *)(syncGmAddr + GMM2::GMM1_SOFT_SYNC_OFFSET));
            AscendC::DataCopy(softSyncTensor, tmpZeroLocalTensor,
                              AscendC::DataCopyParams{slotBlocks, 1, 0, 15});
        }
        if (!isCleanupOwner || !withGmm1Work) {
            return;
        }
        CleanLateNotifyRegions(params, localExpertNum, tmpZeroLocalTensor);
        WriteLateExpertTokenNums(params, localExpertNum);
    }

    CATLASS_DEVICE void CleanLateNotifyRegions(Params const &params, uint32_t localExpertNum,
                                               AscendC::LocalTensor<int32_t> &tmpZeroLocalTensor)
    {
        // Cleared before launch in moe.py so lagging AICs on 0-token ranks never race an in-kernel reset.
        CleanLateRecvFlagRegions(params, localExpertNum, tmpZeroLocalTensor);
    }

    CATLASS_DEVICE
    void CleanLateRecvFlagRegions(Params const &params, uint32_t localExpertNum,
                                  AscendC::LocalTensor<int32_t> &tmpZeroLocalTensor)
    {
        const uint32_t flagGroups = (localExpertNum < GMM2::RECV_PREFIX_MAX_GROUPS)
                                        ? localExpertNum : GMM2::RECV_PREFIX_MAX_GROUPS;
        const uint32_t flagInts = flagGroups * GMM2::RECV_PERFLAG_GROUP_INTS;
        AscendC::GlobalTensor<int32_t> flagRegion;
        flagRegion.SetGlobalBuffer(
            (__gm__ int32_t *)(params.gmReserved + GMM2::RECV_PREFIX_FLAG_BASE));
        for (uint32_t done = 0; done < flagInts; done += GMM2::CLEAN_CHUNK_INTS) {
            const uint32_t thisChunk = (flagInts - done < GMM2::CLEAN_CHUNK_INTS)
                                          ? (flagInts - done) : GMM2::CLEAN_CHUNK_INTS;
            AscendC::DataCopy(flagRegion[done], tmpZeroLocalTensor, thisChunk);
        }
        const uint32_t firstExpertInts =
            static_cast<uint32_t>(GMM2::FIRST_EXPERT_REGION_BYTES / sizeof(int32_t));
        AscendC::GlobalTensor<int32_t> firstExpertRegion;
        firstExpertRegion.SetGlobalBuffer(
            (__gm__ int32_t *)(params.gmReserved + GMM2::FIRST_EXPERT_ACK_OFFSET),
            firstExpertInts);
        for (uint32_t done = 0; done < firstExpertInts; done += GMM2::CLEAN_CHUNK_INTS) {
            const uint32_t thisChunk = (firstExpertInts - done < GMM2::CLEAN_CHUNK_INTS)
                                          ? (firstExpertInts - done) : GMM2::CLEAN_CHUNK_INTS;
            AscendC::DataCopy(firstExpertRegion[done], tmpZeroLocalTensor, thisChunk);
        }
    }

    CATLASS_DEVICE
    void WriteLateExpertTokenNums(Params const &params, uint32_t localExpertNum)
    {
        AscendC::GlobalTensor<int32_t> sendCountsGlobal;
        sendCountsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrGroupListI32));
        AscendC::GlobalTensor<int64_t> expertTokenNumsTensor;
        expertTokenNumsTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(params.ptrExpertTokenNums));

        const uint64_t tokenNumsAddr =
            reinterpret_cast<uint64_t>(expertTokenNumsTensor.GetPhyAddr());
        const uint32_t headElems = static_cast<uint32_t>(
            (((tokenNumsAddr + 63ULL) & ~63ULL) - tokenNumsAddr) / sizeof(int64_t));
        const uint32_t clampedHead = headElems > localExpertNum ? localExpertNum : headElems;
        const uint32_t midElems = (localExpertNum - clampedHead) & ~7U;
        const uint32_t tailElems = localExpertNum - clampedHead - midElems;

        AscendC::LocalTensor<int64_t> midLocal =
            resource.ubBuf.template GetBufferByByte<int64_t>(GMM2::CLEAN_CHUNK_INTS * sizeof(int32_t));
        uint32_t midIdx = 0;
        uint32_t tmpTokenNum = 0;
        for (uint32_t localMoeIndex = 0; localMoeIndex < localExpertNum; ++localMoeIndex) {
            uint32_t tokenNum = FlushAndGetValue<int32_t>(
                sendCountsGlobal, localMoeIndex * params.epRankSize + params.epRankSize - 1);
            int64_t expertTokenNum =
                static_cast<int64_t>(tokenNum) - static_cast<int64_t>(tmpTokenNum);
            tmpTokenNum = tokenNum;
            if (localMoeIndex < clampedHead || localMoeIndex >= clampedHead + midElems) {
                expertTokenNumsTensor.SetValue(localMoeIndex, expertTokenNum);
            } else {
                midLocal.SetValue(midIdx, expertTokenNum);
                midIdx += 1;
            }
        }
        if (midElems > 0) {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(expertTokenNumsTensor[clampedHead], midLocal, midElems);
        }
        if (clampedHead > 0) {
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(
                expertTokenNumsTensor[0]);
        }
        if (tailElems > 0) {
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(
                expertTokenNumsTensor[clampedHead + midElems]);
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        {
            gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrB));
        }
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(params.ptrGroupList);
        uint32_t coreIdx = ::fdm::GetBlockIdx();
        uint32_t coreNum = ::fdm::GetBlockNum();
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = 0;
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrC));
        gmGroupOffsetC += params.sharedGmm2ProblemShape.m() * params.sharedGmm2ProblemShape.n();
        uint32_t startCoreIdx = 0;
        aicSetFunc = {syncGmAddr + GMM2::SOFT_SYNC_OFFSET, static_cast<uint8_t>(::fdm::GetBlockIdx()),
                      resource.ubBuf.template GetBufferByByte<int32_t>(180 * 1024)};

        __gm__ int32_t *groupMBase = Gmm2GroupMTable(params.ptrGroupList, params.problemCount);
        for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
            uint32_t currentM;
            {
                WaitGmm2QuantReady(groupIdx);
                currentM = GetGroupM(groupIdx, static_cast<uint32_t>(::fdm::GetBlockIdx()), groupMBase);
            }
            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};

            LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutB layoutB = params.layoutB;
            layout::RowMajor layoutC = layout::RowMajor{currentM, params.problemShape.n()};

            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                Callback callbackBeforeFixpipe{};
                Callback callbackAfterFixpipe = MakeCallback(&aicSetFunc);
                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetB = layoutB.GetOffset(offsetB);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);

                blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB[gmGroupOffsetB + gmOffsetB], layoutB,
                          gmC[gmGroupOffsetC + gmOffsetC], layoutC, actualBlockShape, callbackBeforeFixpipe,
                          callbackAfterFixpipe);
            }
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();
            gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }

        {
            WaitGmm2QuantReady(params.problemCount);
            gmA.SetGlobalBuffer(params.ptrSharedA);
            gmB.SetGlobalBuffer(params.ptrSharedB);
            gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrC));
            GemmCoord inGroupProblemShape = params.sharedGmm2ProblemShape;
            LayoutA layoutA = params.sharedLayoutA;
            LayoutB layoutB = params.sharedLayoutB;
            layout::RowMajor layoutC = layout::RowMajor{
                params.sharedGmm2ProblemShape.m(), params.sharedGmm2ProblemShape.n()};

            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                Callback callbackBeforeFixpipe{};
                Callback callbackAfterFixpipe = MakeCallback(&aicSetFunc);
                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetB = layoutB.GetOffset(offsetB);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);

                blockMmad(
                    gmA[gmOffsetA], layoutA,
                    gmB[gmOffsetB], layoutB,
                    gmC[gmOffsetC], layoutC,
                    actualBlockShape,
                    callbackBeforeFixpipe, callbackAfterFixpipe
                );
            }
        }
        blockMmad.SynchronizeBlock();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        auto *combiner = (MoeDistributeCombineImpl::CamMoeDistributeCombine<TemplateMC2TypeFunc> *)params.combiner;
        uint32_t coreIdx = ::fdm::GetBlockIdx() / ::fdm::GetSubBlockNum();
        uint32_t coreNum = ::fdm::GetBlockNum();
        do {
            BlockScheduler blockScheduler;
            BlockEpilogue blockEpilogue(resource, combiner->GetCalcInfo());
            int64_t gmGroupOffsetC = 0;
            gmGroupOffsetC += params.sharedGmm2ProblemShape.m() * params.sharedGmm2ProblemShape.n();
            int64_t gmGroupOffsetScale = 0;
            int64_t gmGroupOffsetPerTokenScale = 0;
            int64_t gmGroupOffsetD = 0;
            AscendC::GlobalTensor<ElementGroupList> groupList;
            groupList.SetGlobalBuffer(params.ptrGroupList);
            uint32_t target = 1;
            uint32_t startCoreIdx = 0;
            __gm__ ElementScale *gmScalePtr;
            {
                gmScalePtr = reinterpret_cast<__gm__ ElementScale *>(params.ptrScale);
            }

            __gm__ int32_t *groupMBase = Gmm2GroupMTable(params.ptrGroupList, params.problemCount);
            for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
                uint32_t currentM;
                {
                    if (::fdm::GetSubBlockIdx() == 1) {
                        WaitRowPublished(groupIdx);
                    }
                    currentM = GetGroupMAiv(
                        groupIdx, GMM2::GMM2_GROUP_M_AIV_COL_BASE + static_cast<uint32_t>(::fdm::GetBlockIdx()),
                        groupMBase);
                }
                GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};

                auto layoutC = layout::RowMajor{currentM, params.problemShape.n()};
                LayoutScale layoutScale = params.layoutScale;
                LayoutPerTokenScale layoutPerTokenScale =
                    params.layoutPerTokenScale.GetTileLayout(inGroupProblemShape.template GetCoordByAxis<0>());
                LayoutD layoutD = params.layoutD.GetTileLayout(inGroupProblemShape.GetCoordMN());
                EpilogueParams epilogueParams;
                __gm__ ElementC *gmCBase = reinterpret_cast<__gm__ ElementC *>(params.ptrC);
                epilogueParams = EpilogueParams {
                        gmCBase + gmGroupOffsetC,
                                                gmScalePtr + gmGroupOffsetScale,
                                                layoutScale,
                                                params.ptrPerTokenScale + gmGroupOffsetPerTokenScale,
                                                layoutPerTokenScale,
                                                params.ptrD + gmGroupOffsetD,
                                                layoutD};
                blockScheduler.Update(inGroupProblemShape, L1TileShape::ToCoordMN());
                blockEpilogue.UpdateParams(epilogueParams);
                uint32_t coreLoops = blockScheduler.GetCoreLoops();
                GemmCoord blockShapeMNK = L1TileShape::ToCoord();
                uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
                for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                    GemmCoord blockCoordMNK = blockScheduler.GetBlockCoord(loopIdx);
                    GemmCoord actualBlockShapeMNK = blockScheduler.GetActualBlockShape(blockCoordMNK);
                    CheckSyncFlag(syncGmAddr + GMM2::SOFT_SYNC_OFFSET, static_cast<uint8_t>(coreIdx), target,
                                      resource.ubBuf.template GetBufferByByte<int32_t>(GMM2::TOP_UB_SCRATCH_OFFSET));
                    target += 1;
                    blockEpilogue(gmGroupOffsetD, groupIdx, blockShapeMNK, blockCoordMNK, actualBlockShapeMNK);
                }

                gmGroupOffsetC += currentM * params.problemShape.n();
                gmGroupOffsetScale += inGroupProblemShape.n();
                gmGroupOffsetPerTokenScale += inGroupProblemShape.m();
                gmGroupOffsetD += inGroupProblemShape.m() * inGroupProblemShape.n();
                startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
            }
            {
                if (::fdm::GetSubBlockIdx() == 0) {
                    GemmCoord inGroupProblemShape = params.sharedGmm2ProblemShape;

                    auto layoutC = layout::RowMajor{
                        params.sharedGmm2ProblemShape.m(), params.sharedGmm2ProblemShape.n()};
                    LayoutScale layoutScale = params.layoutScale;
                    LayoutPerTokenScale layoutPerTokenScale =
                        params.sharedLayoutPerTokenScale.GetTileLayout(
                            inGroupProblemShape.template GetCoordByAxis<0>());
                    LayoutD layoutD = params.sharedLayoutD.GetTileLayout(inGroupProblemShape.GetCoordMN());

                    EpilogueParams epilogueParams{reinterpret_cast<__gm__ ElementC *>(params.ptrC),
                                                  params.ptrSharedScale,
                                                  layoutScale,
                                                  params.ptrSharedPtrPerTokenScale,
                                                  layoutPerTokenScale,
                                                  params.ptrSharedD,
                                                  layoutD};
                    blockScheduler.Update(inGroupProblemShape, L1TileShape::ToCoordMN());
                    blockEpilogue.UpdateParams(epilogueParams);
                    uint32_t coreLoops = blockScheduler.GetCoreLoops();
                    GemmCoord blockShapeMNK = L1TileShape::ToCoord();
                    uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
                    for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                        GemmCoord blockCoordMNK = blockScheduler.GetBlockCoord(loopIdx);
                        GemmCoord actualBlockShapeMNK = blockScheduler.GetActualBlockShape(blockCoordMNK);
                        CheckSyncFlag(syncGmAddr + GMM2::SOFT_SYNC_OFFSET, static_cast<uint8_t>(coreIdx), target,
                                      resource.ubBuf.template GetBufferByByte<int32_t>(GMM2::TOP_UB_SCRATCH_OFFSET));
                        target += 1;
                        blockEpilogue(0, UINT32_MAX, blockShapeMNK, blockCoordMNK, actualBlockShapeMNK);
                    }
                    combiner->AnnounceEpilogueDone();
                    combiner->WaitEpiloguesDone();
                    if (::fdm::GetBlockIdx() == ::fdm::GetBlockNum() * ::fdm::GetSubBlockNum() - 2) {
                        LateStateCleanup(params, true, true);
                    }

                    AscendC::CrossCoreSetFlag<1, PIPE_MTE3>(
                        MoeDistributeCombineImpl::RECV_SYNC_EVENT_ID);
                    AscendC::CrossCoreWaitFlag<1>(
                        MoeDistributeCombineImpl::RECV_SYNC_EVENT_ID);
                }
            }
        } while (false);
        if (::fdm::GetSubBlockIdx() == 1) {
            combiner->AnnounceEpilogueDone();
        }
        icache_preload(4);
        if (::fdm::GetSubBlockIdx() == 1) {
            resource.pipe.Init();
            combiner->TPipeSet(&resource.pipe);
            combiner->ProcessCombine();
            combiner->TPipeSet(nullptr);
            resource.pipe.Destroy();
        }
    }

private:
    friend struct AicSetFunc;
    struct AicSetFunc {
        CATLASS_DEVICE
        AicSetFunc() = default;

        CATLASS_DEVICE
        void operator()() const
        {
            PublishSyncFlag(flagAddr, idx, ++count, scratch);
        }

        __gm__ uint8_t *flagAddr;
        uint8_t idx;
        AscendC::LocalTensor<int32_t> scratch;
        mutable int32_t count{0};
    };

    AicSetFunc aicSetFunc;
    AscendC::GlobalTensor<GM_ADDR> epWinContext_;
    GM_ADDR syncGmAddr;
    Arch::Resource<ArchTag> resource;
};
} // namespace Catlass::Gemm::Kernel
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/epilogue/dispatch_policy.h
// GEMM epilogues. Apply the model's FP32 channel scales and the runtime per-token scales.
namespace Catlass::Epilogue {
template <uint32_t UB_STAGES_, uint32_t EXEC_FLAG_>
struct EpilogueAtlasA2PerTokenDequantSwiglu {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t EXEC_FLAG = EXEC_FLAG_;
};

template <uint32_t UB_STAGES_, uint32_t EXEC_FLAG_>
struct EpilogueAtlasA2PerTokenDequantCombine {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t EXEC_FLAG = EXEC_FLAG_;
};
} // namespace Catlass::Epilogue
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/gemm/dispatch_policy.h
namespace Catlass::Gemm {
template <uint32_t PRELOAD_STAGES_, uint32_t L1A_STAGES_, uint32_t L1B_STAGES_, uint32_t L0A_STAGES_,
          uint32_t L0B_STAGES_, uint32_t L0C_STAGES_, bool ENABLE_UNIT_FLAG_, bool ENABLE_SHUFFLE_K_>
struct MmadAtlasA2PreloadAsyncWithCallbackResidentA : public MmadAtlasA2Async {
    static constexpr uint32_t PRELOAD_STAGES = PRELOAD_STAGES_;
    static constexpr uint32_t L1A_STAGES = L1A_STAGES_;
    static constexpr uint32_t L1B_STAGES = L1B_STAGES_;
    static constexpr uint32_t L0A_STAGES = L0A_STAGES_;
    static constexpr uint32_t L0B_STAGES = L0B_STAGES_;
    static constexpr uint32_t L0C_STAGES = L0C_STAGES_;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
    static constexpr bool ENABLE_SHUFFLE_K = ENABLE_SHUFFLE_K_;
};
} // namespace Catlass::Gemm
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/epilogue/block/block_epilogue_per_token_dequant_swiglu.h
namespace Catlass::Epilogue::Block {
template <uint32_t UB_STAGES_, uint32_t EXEC_FLAG_,
          class CType_, class ScaleType_, class LayoutScale_, class LayoutPerTokenScale_,
          class DType_, class TileRowBroadcastMul_, class TileBroadcastOneBlk_, class TileOneBlkColumnBroadcastMul_,
          class TileCopy_, class EpilogueTileSwizzle_>
class BlockEpilogue<EpilogueAtlasA2PerTokenDequantSwiglu<UB_STAGES_, EXEC_FLAG_>,
                    CType_, Gemm::GemmType<ScaleType_, LayoutScale_>, Gemm::GemmType<float, LayoutPerTokenScale_>,
                    DType_, TileRowBroadcastMul_, TileBroadcastOneBlk_, TileOneBlkColumnBroadcastMul_,
                    TileCopy_, EpilogueTileSwizzle_>
{
public:
    using DispatchPolicy = EpilogueAtlasA2PerTokenDequantSwiglu<UB_STAGES_, EXEC_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementRawScale = ScaleType_;
    using ElementFp32Scale = float;
    using LayoutScale = LayoutScale_;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = LayoutPerTokenScale_;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;

    static_assert(std::is_same_v<ElementC, int32_t> && std::is_same_v<ElementD, float>,
                  "The element type template parameters of BlockEpilogue are wrong");
    static_assert(std::is_same_v<LayoutC, layout::RowMajor> && std::is_same_v<LayoutScale, layout::VectorLayout> &&
                      std::is_same_v<LayoutPerTokenScale, layout::VectorLayout> &&
                      std::is_same_v<LayoutD, layout::RowMajor>,
                  "The layout template parameters of BlockEpilogue are wrong");
    using TileRowBroadcastMul = TileRowBroadcastMul_;
    using TileBroadcastOneBlk = TileBroadcastOneBlk_;
    using TileOneBlkColumnBroadcastMul = TileOneBlkColumnBroadcastMul_;
    using CopyGmToUbC = typename TileCopy_::CopyGmToUbC;
    using CopyGmToUbScale = typename TileCopy_::CopyGmToUbX;
    using CopyGmToUbPerTokenScale = typename TileCopy_::CopyGmToUbY;
    using CopyUbToGmD = typename TileCopy_::CopyUbToGmD;
    using EpilogueTileSwizzle = EpilogueTileSwizzle_;
    using TileShape = typename TileRowBroadcastMul::TileShape;
    static_assert(TileShape::ROW * sizeof(float) % BYTE_PER_BLK == 0,
                  "The per token scale granularity for word calculation must be 32 bytes aligned.");
    static_assert(TileShape::COLUMN % 2 == 0, "The n-axis needs to be divided into two parts.");

    static_assert(TileShape::ROW == TileBroadcastOneBlk::COMPUTE_LENGTH &&
                      std::is_same_v<TileShape, typename TileOneBlkColumnBroadcastMul::TileShape>,
                  "TileShape must be consistent for all tile compute ops");
    static_assert(UB_STAGES <= 2, "UB stages too large, event id is not enough.");

    static_assert((UB_STAGES * (TileShape::COUNT * sizeof(ElementC) +
                                (std::is_same_v<ElementRawScale, ElementFp32Scale> ?
                                    0 : TileShape::COLUMN * sizeof(ElementRawScale)) +
                                TileShape::COLUMN * sizeof(ElementFp32Scale) +
                                TileShape::ROW * sizeof(ElementPerTokenScale) + TileShape::COUNT * sizeof(ElementD)) +
                   (TileShape::COUNT + TileShape::COUNT) * sizeof(float) + TileShape::ROW * BYTE_PER_BLK) <=
                      ArchTag::UB_SIZE,
                  "TileShape is too large to fit in UB");

    struct Params {
        __gm__ ElementC *ptrC{nullptr};
        __gm__ ElementRawScale *ptrScale{nullptr};
        LayoutScale layoutScale{};
        __gm__ ElementPerTokenScale *ptrPerTokenScale{nullptr};
        LayoutPerTokenScale layoutPerTokenScale{};
        __gm__ ElementD *ptrD{nullptr};
        LayoutD layoutD{};

        CATLASS_DEVICE
        Params() {};

        CATLASS_DEVICE
        Params(__gm__ ElementC *ptrC_, __gm__ ElementRawScale *ptrScale_, LayoutScale const &layoutScale_,
               __gm__ ElementPerTokenScale *ptrPerTokenScale_, LayoutPerTokenScale const &layoutPerTokenScale_,
               __gm__ ElementD *ptrD_, LayoutD const &layoutD_)
            : ptrC(ptrC_),
              ptrScale(ptrScale_),
              layoutScale(layoutScale_),
              ptrPerTokenScale(ptrPerTokenScale_),
              layoutPerTokenScale(layoutPerTokenScale_),
              ptrD(ptrD_),
              layoutD(layoutD_)
        {}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> const &resource, Params const &params = Params{},
                  size_t *ubOffsetPtr = nullptr) : params(params)
    {
        size_t ubOffset = (ubOffsetPtr != nullptr) ? *ubOffsetPtr : 0;
        int32_t eventVMTE2 = 0;
        int32_t eventMTE2V = 0;
        int32_t eventMTE3V = 0;
        int32_t eventVMTE3 = 0;
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            ubCList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);
            ubOffset += TileShape::COUNT * sizeof(ElementC);
            ubFp32ScaleList[i] = resource.ubBuf.template GetBufferByByte<ElementFp32Scale>(ubOffset);
            ubOffset += TileShape::COLUMN * sizeof(ElementFp32Scale);
            ubPerTokenScaleList[i] = resource.ubBuf.template GetBufferByByte<ElementPerTokenScale>(ubOffset);
            ubOffset += TileShape::ROW * sizeof(ElementPerTokenScale);
            ubDList[i] = resource.ubBuf.template GetBufferByByte<ElementD>(ubOffset);
            ubOffset += TileShape::COUNT * sizeof(ElementD);
            eventUbCVMTE2List[i] = eventVMTE2++;
            eventUbCMTE2VList[i] = eventMTE2V++;
            eventUbScaleVMTE2List[i] = eventVMTE2++;
            eventUbScaleMTE2VList[i] = eventMTE2V++;
            eventUbPerTokenScaleVMTE2List[i] = eventVMTE2++;
            eventUbPerTokenScaleMTE2VList[i] = eventMTE2V++;
            eventUbDMTE3VList[i] = eventMTE3V++;
            eventUbDVMTE3List[i] = eventVMTE3++;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbPerTokenScaleVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[i]);
        }
        ubTmpMxN = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TileShape::COUNT * sizeof(float);
        ubTmpMx32B = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TileShape::ROW * BYTE_PER_BLK;
        ubDenominatorMxN = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TileShape::COUNT * sizeof(float);
        if (ubOffsetPtr != nullptr) {
            *ubOffsetPtr = ubOffset;
        }
    }

    CATLASS_DEVICE
    ~BlockEpilogue()
    {
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbPerTokenScaleVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[i]);
        }
    }

    CATLASS_DEVICE
    void UpdateParams(Params const &params_)
    {
        params = params_;
    }

    CATLASS_DEVICE
    void operator()(GemmCoord const &blockShapeMNK, GemmCoord const &blockCoordMNK,
                    GemmCoord const &actualBlockShapeMNK, bool act_left = true, Callback &&callback = Callback{},
                    bool singleAiv = false)
    {
        if (0 == actualBlockShapeMNK.k()) {
            return;
        }
        callback();
        MatrixCoord blockShape = blockShapeMNK.GetCoordMN();
        MatrixCoord blockCoord = blockCoordMNK.GetCoordMN();
        MatrixCoord actualBlockShape = actualBlockShapeMNK.GetCoordMN();
        MatrixCoord blockOffset = blockCoord * blockShape;
        bool isLeft = blockOffset.column() < (params.layoutD.shape(1) >> 1);
        isLeft = act_left ? isLeft : (!isLeft);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(params.ptrC);
        AscendC::GlobalTensor<ElementRawScale> gmScale;
        gmScale.SetGlobalBuffer(params.ptrScale);
        AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale;
        gmPerTokenScale.SetGlobalBuffer(params.ptrPerTokenScale);
        AscendC::GlobalTensor<ElementD> gmD;
        gmD.SetGlobalBuffer(params.ptrD);
        auto ubTileStride = MakeCoord(static_cast<int64_t>(TileShape::COLUMN), 1L);
        auto tileShape = TileShape::ToCoord();
        EpilogueTileSwizzle epilogueTileSwizzle(actualBlockShape, tileShape);
        uint32_t tileLoops = epilogueTileSwizzle.GetLoops();
        uint32_t subblockIdx = singleAiv ? 0 : ::fdm::GetSubBlockIdx();
        uint32_t subblockNum = singleAiv ? 1 : ::fdm::GetSubBlockNum();
        for (uint32_t loopIdx = subblockIdx; loopIdx < tileLoops; loopIdx += subblockNum) {
            auto tileCoord = epilogueTileSwizzle.GetTileCoord(loopIdx);
            auto actualTileShape = epilogueTileSwizzle.GetActualTileShape(tileCoord);
            auto tileOffsetInBlock = tileCoord * tileShape;
            auto tileOffset = blockOffset + tileOffsetInBlock;
            auto gmTileC = gmC[params.layoutD.GetOffset(tileOffset)];
            auto layoutGmTileC = params.layoutD.GetTileLayout(actualTileShape);
            auto &ubC = ubCList[ubListId];
            LayoutC layoutUbC{actualTileShape, ubTileStride};

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[ubListId]);
            copyGmToUbC(ubC, gmTileC, layoutUbC, layoutGmTileC);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[ubListId]);
            auto scaleTileOffset = tileOffset.template GetCoordByAxis<1>();
            auto scaleTileShape = actualTileShape.template GetCoordByAxis<1>();
            auto gmTileScale = gmScale[params.layoutScale.GetOffset(scaleTileOffset)];
            auto layoutGmTileScale = params.layoutScale.GetTileLayout(scaleTileShape);
            auto &ubFp32Scale = ubFp32ScaleList[ubListId];
            auto layoutFp32UbScale = LayoutScale::template MakeLayoutInUb<ElementFp32Scale>(scaleTileShape);
            auto &ubRawScale = ubRawScaleList[ubListId];
            auto layoutRawUbScale = LayoutScale::template MakeLayoutInUb<ElementRawScale>(scaleTileShape);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[ubListId]);
            copyGmToUbScale(ubFp32Scale, gmTileScale, layoutFp32UbScale, layoutGmTileScale);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbScaleMTE2VList[ubListId]);
            auto perTokenScaleTileOffset = tileOffset.template GetCoordByAxis<0>();
            auto perTokenScaleTileShape = actualTileShape.template GetCoordByAxis<0>();
            auto gmTilePerTokenScale = gmPerTokenScale[params.layoutPerTokenScale.GetOffset(perTokenScaleTileOffset)];
            auto layoutGmTilePerTokenScale = params.layoutPerTokenScale.GetTileLayout(perTokenScaleTileShape);
            auto &ubPerTokenScale = ubPerTokenScaleList[ubListId];
            auto layoutUbPerTokenScale =
                LayoutScale::template MakeLayoutInUb<ElementPerTokenScale>(perTokenScaleTileShape);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbPerTokenScaleVMTE2List[ubListId]);
            copyGmToUbPerTokenScale(ubPerTokenScale, gmTilePerTokenScale, layoutUbPerTokenScale,
                                    layoutGmTilePerTokenScale);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbPerTokenScaleMTE2VList[ubListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[ubListId]);
            AscendC::Cast(ubTmpMxN, ubC, AscendC::RoundMode::CAST_RINT, TileShape::COUNT);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[ubListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbScaleMTE2VList[ubListId]);
            tileRowBroadcastMul(ubTmpMxN, ubTmpMxN, ubFp32Scale);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[ubListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbPerTokenScaleMTE2VList[ubListId]);
            tileBroadcastOneBlk(ubTmpMx32B, ubPerTokenScale);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbPerTokenScaleVMTE2List[ubListId]);
            auto &ubD = ubDList[ubListId];
            LayoutD layoutUbD{actualTileShape, ubTileStride};
            AscendC::PipeBarrier<PIPE_V>();
            tileOneBlkColumnBroadcastMul(ubTmpMxN, ubTmpMxN, ubTmpMx32B);
            ::fdm::roundBF16(ubTmpMxN, ubDenominatorMxN, TileShape::COUNT);
            if (isLeft) {
                AscendC::Mins(ubTmpMxN, ubTmpMxN, 10.0f, TileShape::COUNT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubDenominatorMxN, ubTmpMxN, -1.0f, TileShape::COUNT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(ubDenominatorMxN, ubDenominatorMxN, TileShape::COUNT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ubDenominatorMxN, ubDenominatorMxN, 1.0f, TileShape::COUNT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[ubListId]);
                AscendC::Div(ubD, ubTmpMxN, ubDenominatorMxN, TileShape::COUNT);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[ubListId]);
                AscendC::Maxs(ubTmpMxN, ubTmpMxN, -10.0f, TileShape::COUNT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(ubD, ubTmpMxN, 10.0f, TileShape::COUNT);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventUbDVMTE3List[ubListId]);
            auto gmTileD = gmD[params.layoutD.GetOffset(tileOffset)];
            auto layoutGmTileD = params.layoutD.GetTileLayout(actualTileShape);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventUbDVMTE3List[ubListId]);
            copyUbToGmD(gmTileD, ubD, layoutGmTileD, layoutUbD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[ubListId]);
            ubListId = (ubListId + 1 < UB_STAGES) ? (ubListId + 1) : 0;
        }
    }

private:
    Params params;
    AscendC::LocalTensor<ElementC> ubCList[UB_STAGES];
    AscendC::LocalTensor<ElementRawScale> ubRawScaleList[UB_STAGES];
    AscendC::LocalTensor<ElementFp32Scale> ubFp32ScaleList[UB_STAGES];
    AscendC::LocalTensor<ElementPerTokenScale> ubPerTokenScaleList[UB_STAGES];
    AscendC::LocalTensor<ElementD> ubDList[UB_STAGES];
    int32_t eventUbCVMTE2List[UB_STAGES];
    int32_t eventUbCMTE2VList[UB_STAGES];
    int32_t eventUbScaleVMTE2List[UB_STAGES];
    int32_t eventUbScaleMTE2VList[UB_STAGES];
    int32_t eventUbPerTokenScaleVMTE2List[UB_STAGES];
    int32_t eventUbPerTokenScaleMTE2VList[UB_STAGES];
    int32_t eventUbDMTE3VList[UB_STAGES];
    int32_t eventUbDVMTE3List[UB_STAGES];
    uint32_t ubListId{0};

    AscendC::LocalTensor<float> ubTmpMxN;
    AscendC::LocalTensor<float> ubTmpMx32B;
    AscendC::LocalTensor<float> ubDenominatorMxN;
    TileRowBroadcastMul tileRowBroadcastMul;
    TileBroadcastOneBlk tileBroadcastOneBlk;
    TileOneBlkColumnBroadcastMul tileOneBlkColumnBroadcastMul;
    CopyGmToUbC copyGmToUbC;
    CopyGmToUbScale copyGmToUbScale;
    CopyGmToUbPerTokenScale copyGmToUbPerTokenScale;
    CopyUbToGmD copyUbToGmD;
};
} // namespace Catlass::Epilogue::Block
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/epilogue/block/block_epilogue_per_token_dequant.hpp
namespace Catlass::Epilogue::Block {
template <uint32_t UB_STAGES_, uint32_t EXEC_FLAG_,
          class CType_, class ScaleType_, class LayoutScale_, class LayoutPerTokenScale_, class DType_,
          class TileRowBroadcastMul_, class TileBroadcastOneBlk_, class TileOneBlkColumnBroadcastMul_,
          class TileCopy_, class EpilogueTileSwizzle_>
class BlockEpilogue<EpilogueAtlasA2PerTokenDequantCombine<UB_STAGES_, EXEC_FLAG_>,
          CType_, Gemm::GemmType<ScaleType_, LayoutScale_>, Gemm::GemmType<float, LayoutPerTokenScale_>, DType_,
          TileRowBroadcastMul_, TileBroadcastOneBlk_, TileOneBlkColumnBroadcastMul_,
          TileCopy_, EpilogueTileSwizzle_>
{
public:
    using DispatchPolicy = EpilogueAtlasA2PerTokenDequantCombine<UB_STAGES_, EXEC_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t EXEC_FLAG = EXEC_FLAG_;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementRawScale = ScaleType_;
    using ElementFp32Scale = float;
    using LayoutScale = LayoutScale_;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = LayoutPerTokenScale_;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;

    static_assert(std::is_same_v<ElementC, int32_t> &&
                      (std::is_same_v<ElementD, half> || std::is_same_v<ElementD, bfloat16_t>),
                  "The element type template parameters of BlockEpilogue are wrong");
    static_assert(std::is_same_v<LayoutC, layout::RowMajor> && std::is_same_v<LayoutScale, layout::VectorLayout> &&
                      std::is_same_v<LayoutPerTokenScale, layout::VectorLayout> &&
                      std::is_same_v<LayoutD, layout::RowMajor>,
                  "The layout template parameters of BlockEpilogue are wrong");
    using TileRowBroadcastMul = TileRowBroadcastMul_;
    using TileBroadcastOneBlk = TileBroadcastOneBlk_;
    using TileOneBlkColumnBroadcastMul = TileOneBlkColumnBroadcastMul_;
    using CopyGmToUbC = typename TileCopy_::CopyGmToUbC;
    using CopyGmToUbScale = typename TileCopy_::CopyGmToUbX;
    using CopyGmToUbPerTokenScale = typename TileCopy_::CopyGmToUbY;
    using CopyUbToGmD = typename TileCopy_::CopyUbToGmD;
    using EpilogueTileSwizzle = EpilogueTileSwizzle_;
    using TileShape = typename TileRowBroadcastMul::TileShape;

    static_assert(TileShape::ROW == TileBroadcastOneBlk::COMPUTE_LENGTH &&
                      std::is_same_v<TileShape, typename TileOneBlkColumnBroadcastMul::TileShape>,
                  "TileShape must be consistent for all tile compute ops");

    static_assert((UB_STAGES * (TileShape::COUNT * sizeof(ElementC) +
                  (std::is_same_v<ElementRawScale, ElementFp32Scale> ?
                      0 : TileShape::COLUMN * sizeof(ElementRawScale)) +
                  TileShape::COLUMN * sizeof(ElementFp32Scale) +
                                TileShape::ROW * sizeof(ElementPerTokenScale) + TileShape::COUNT * sizeof(ElementD)) +
                   (TileShape::COUNT + TileShape::COUNT) * sizeof(float) + TileShape::ROW * BYTE_PER_BLK) <=
                      ArchTag::UB_SIZE,
                  "TileShape is too large to fit in UB");

    struct Params {
        __gm__ ElementC *ptrC{nullptr};
        __gm__ ElementRawScale *ptrScale{nullptr};
        LayoutScale layoutScale{};
        __gm__ ElementPerTokenScale *ptrPerTokenScale{nullptr};
        LayoutPerTokenScale layoutPerTokenScale{};
        __gm__ ElementD *ptrD{nullptr};
        LayoutD layoutD{};

        CATLASS_DEVICE
        Params(){};

        CATLASS_DEVICE
        Params(__gm__ ElementC *ptrC_, __gm__ ElementRawScale *ptrScale_, LayoutScale const &layoutScale_,
               __gm__ ElementPerTokenScale *ptrPerTokenScale_, LayoutPerTokenScale const &layoutPerTokenScale_,
               __gm__ ElementD *ptrD_, LayoutD const &layoutD_)
            : ptrC(ptrC_),
              ptrScale(ptrScale_),
              layoutScale(layoutScale_),
              ptrPerTokenScale(ptrPerTokenScale_),
              layoutPerTokenScale(layoutPerTokenScale_),
              ptrD(ptrD_),
              layoutD(layoutD_)
        {
        }
    };

    CATLASS_DEVICE void AlignUbOffset()
    {
        size_t ubMask = ubOffset & (MoeDistributeCombineImpl::UB_ALIGN - 1);
        if (ubMask != 0) {
            ubOffset += MoeDistributeCombineImpl::UB_ALIGN - ubMask;
        }
    }

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource, MoeDistributeCombineImpl::CombineCalcInfo &calcInfo,
                  Params const &params = Params{})
        : resource(resource),
          calcInfo(calcInfo),
          params(params)
    {
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            ubCList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);
            ubOffset += TileShape::COUNT * sizeof(ElementC);
            ubFp32ScaleList[i] = resource.ubBuf.template GetBufferByByte<ElementFp32Scale>(ubOffset);
            ubOffset += TileShape::COLUMN * sizeof(ElementFp32Scale);
            ubPerTokenScaleList[i] = resource.ubBuf.template GetBufferByByte<ElementPerTokenScale>(ubOffset);
            ubOffset += TileShape::ROW * sizeof(ElementPerTokenScale);
            ubDList[i] = resource.ubBuf.template GetBufferByByte<ElementD>(ubOffset);
            ubOffset += TileShape::COUNT * sizeof(ElementD);
            eventUbCVMTE2List[i] = eventVMTE2++;
            eventUbCMTE2VList[i] = eventMTE2V++;
            eventUbScaleVMTE2List[i] = eventVMTE2++;
            eventUbScaleMTE2VList[i] = eventMTE2V++;
            eventUbPerTokenScaleVMTE2List[i] = eventVMTE2++;
            eventUbPerTokenScaleMTE2VList[i] = eventMTE2V++;
            eventUbDMTE3VList[i] = eventMTE3V++;
            eventUbDVMTE3List[i] = eventVMTE3++;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbPerTokenScaleVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[i]);
        }
        ubCFp32 = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TileShape::COUNT * sizeof(float);
        ubMul = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TileShape::COUNT * sizeof(float);
        ubPerTokenScaleBrcb = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TileShape::ROW * BYTE_PER_BLK;
        ubPerTokenMul = ubCFp32;
        {
            AlignUbOffset();
            epSendCountLocal_ = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
            ubOffset += calcInfo.moeSendNum_ * sizeof(int32_t);
            AlignUbOffset();
        }
    }

    CATLASS_DEVICE
    ~BlockEpilogue()
    {
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbPerTokenScaleVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[i]);
        }
    }

    CATLASS_DEVICE
    void UpdateParams(Params const &params_)
    {
        params = params_;
    }

    CATLASS_DEVICE GM_ADDR GetWinAddrByRankId(const int32_t rankId, const uint8_t expertLocalId = 0U)
    {
        return calcInfo.window.data(rankId) + calcInfo.winDataSizeOffset_ +
               expertLocalId * calcInfo.expertPerSizeOnWin_ + rankId * OPT_RANK_OFFSET;
    }

    CATLASS_DEVICE void SetCombineSendEpRank(uint32_t epRank, uint32_t &remoteEpRank, uint32_t &localEpRank)
    {
        remoteEpRank = epRank;
        localEpRank = calcInfo.epRankId_;
    }

    CATLASS_DEVICE void DoCombineSend(AscendC::LocalTensor<ElementD> &ubD, layout::RowMajor &layoutGmTileD,
                                      LayoutD &layoutUbD, int64_t groupOffsetD, uint32_t expertIdx,
                                      uint32_t tileOffsetD)
    {
        if (!epSendCountLoaded_) {
            AscendC::GlobalTensor<int32_t> epSendCountGM;
            epSendCountGM.SetGlobalBuffer((__gm__ int32_t *)calcInfo.epSendCount_);
            const AscendC::DataCopyExtParams epSendCntParams = {
                1U, static_cast<uint32_t>(calcInfo.moeSendNum_ * sizeof(uint32_t)), 0U, 0U, 0U};
            const AscendC::DataCopyPadExtParams<int32_t> copyPadParams{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(epSendCountLocal_, epSendCountGM, epSendCntParams, copyPadParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(eventMTE2S);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(eventMTE2S);
            epSendCountLoaded_ = true;
        }

        const uint32_t copyTokenLen = layoutGmTileD.shape(1) * sizeof(ElementD);
        const uint32_t copyTokenSrcStride =
            (layoutUbD.stride(0) - layoutUbD.shape(1)) / (BYTE_PER_C0 / sizeof(ElementD));
        const uint32_t copyTokenDstStride = (layoutGmTileD.stride(0) - layoutGmTileD.shape(1)) * sizeof(ElementD);
        int64_t offsetD = groupOffsetD + tileOffsetD;
        uint32_t startToken = offsetD / calcInfo.axisH_;
        uint32_t tokenOffset = offsetD - startToken * calcInfo.axisH_;
        uint32_t itToken = startToken;
        uint32_t endToken = startToken + layoutGmTileD.shape(0);
        constexpr uint32_t epRankStart = 0;
        uint32_t sendCount =
            expertIdx == 0 && epRankStart == 0 ? 0 : epSendCountLocal_.GetValue(expertOffset + epRankStart - 1);
        for (uint32_t epRank = epRankStart; epRank < calcInfo.epWorldSize_ && itToken < endToken; ++epRank) {
            uint32_t prevSendCount = sendCount;
            sendCount = epSendCountLocal_.GetValue(expertOffset + epRank);
            if (prevSendCount <= itToken && itToken < sendCount) {
                uint32_t copyTokenCount = (sendCount < endToken ? sendCount : endToken) - itToken;
                AscendC::DataCopyExtParams dataCopyParams(copyTokenCount, copyTokenLen, copyTokenSrcStride,
                                                          copyTokenDstStride, 0);
                uint32_t remoteEpRank;
                uint32_t localEpRank;
                SetCombineSendEpRank(epRank, remoteEpRank, localEpRank);
                GM_ADDR rankGM = GetWinAddrByRankId(remoteEpRank, expertIdx) +
                                 localEpRank * calcInfo.moeExpertPerRankNum_ * calcInfo.expertPerSizeOnWin_;
                AscendC::GlobalTensor<ElementD> rankWindow;
                rankWindow.SetGlobalBuffer((__gm__ ElementD *)rankGM);
                AscendC::DataCopyPad(rankWindow[(itToken - prevSendCount) * calcInfo.axisH_ + tokenOffset],
                                     ubD[(itToken - startToken) * layoutUbD.stride(0)], dataCopyParams);
                itToken += copyTokenCount;
            }
        }
    }

    CATLASS_DEVICE
    void operator()(int64_t groupOffsetD, uint32_t expertIdx, GemmCoord const &blockShapeMNK,
                    GemmCoord const &blockCoordMNK, GemmCoord const &actualBlockShapeMNK,
                    Callback &&callback = Callback{})
    {
        if (actualBlockShapeMNK.k() == 0) {
            return;
        }

        expertOffset = expertIdx * calcInfo.epWorldSize_;
        callback();
        MatrixCoord blockShape = blockShapeMNK.GetCoordMN();
        MatrixCoord blockCoord = blockCoordMNK.GetCoordMN();
        MatrixCoord actualBlockShape = actualBlockShapeMNK.GetCoordMN();
        MatrixCoord blockOffset = blockCoord * blockShape;
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(params.ptrC);
        AscendC::GlobalTensor<ElementRawScale> gmScale;
        gmScale.SetGlobalBuffer(params.ptrScale);
        AscendC::GlobalTensor<ElementPerTokenScale> gmPerTokenScale;
        gmPerTokenScale.SetGlobalBuffer(params.ptrPerTokenScale);
        AscendC::GlobalTensor<ElementD> gmD;
        gmD.SetGlobalBuffer(params.ptrD);
        auto ubTileStride = MakeCoord(static_cast<int64_t>(TileShape::COLUMN), 1L);
        auto tileShape = TileShape::ToCoord();
        EpilogueTileSwizzle epilogueTileSwizzle(actualBlockShape, tileShape);
        uint32_t tileLoops = epilogueTileSwizzle.GetLoops();
        uint32_t subblockIdx = expertIdx == UINT32_MAX ? 0 : ::fdm::GetSubBlockIdx();
        uint32_t subblockNum = expertIdx == UINT32_MAX ? 1 : ::fdm::GetSubBlockNum();
        for (uint32_t loopIdx = subblockIdx; loopIdx < tileLoops; loopIdx += subblockNum) {
            auto tileCoord = epilogueTileSwizzle.GetTileCoord(loopIdx);
            auto actualTileShape = epilogueTileSwizzle.GetActualTileShape(tileCoord);
            auto tileOffsetInBlock = tileCoord * tileShape;
            auto tileOffset = blockOffset + tileOffsetInBlock;
            auto gmTileC = gmC[params.layoutD.GetOffset(tileOffset)];
            auto layoutGmTileC = params.layoutD.GetTileLayout(actualTileShape);
            auto &ubC = ubCList[ubListId];
            LayoutC layoutUbC{actualTileShape, ubTileStride};

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[ubListId]);
            copyGmToUbC(ubC, gmTileC, layoutUbC, layoutGmTileC);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[ubListId]);
            auto scaleTileOffset = tileOffset.template GetCoordByAxis<1>();
            auto scaleTileShape = actualTileShape.template GetCoordByAxis<1>();
            auto gmTileScale = gmScale[params.layoutScale.GetOffset(scaleTileOffset)];
            auto layoutGmTileScale = params.layoutScale.GetTileLayout(scaleTileShape);
            auto &ubFp32Scale = ubFp32ScaleList[ubListId];
            auto layoutFp32UbScale = LayoutScale::template MakeLayoutInUb<ElementFp32Scale>(scaleTileShape);
            auto &ubRawScale = ubRawScaleList[ubListId];
            auto layoutRawUbScale = LayoutScale::template MakeLayoutInUb<ElementRawScale>(scaleTileShape);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[ubListId]);
            copyGmToUbScale(ubFp32Scale, gmTileScale, layoutFp32UbScale, layoutGmTileScale);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbScaleMTE2VList[ubListId]);
            auto perTokenScaleTileOffset = tileOffset.template GetCoordByAxis<0>();
            auto perTokenScaleTileShape = actualTileShape.template GetCoordByAxis<0>();
            auto gmTilePerTokenScale = gmPerTokenScale[params.layoutPerTokenScale.GetOffset(perTokenScaleTileOffset)];
            auto layoutGmTilePerTokenScale = params.layoutPerTokenScale.GetTileLayout(perTokenScaleTileShape);
            auto &ubPerTokenScale = ubPerTokenScaleList[ubListId];
            auto layoutUbPerTokenScale =
                LayoutScale::template MakeLayoutInUb<ElementPerTokenScale>(perTokenScaleTileShape);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbPerTokenScaleVMTE2List[ubListId]);
            copyGmToUbPerTokenScale(ubPerTokenScale, gmTilePerTokenScale, layoutUbPerTokenScale,
                                    layoutGmTilePerTokenScale);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbPerTokenScaleMTE2VList[ubListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[ubListId]);
            AscendC::Cast(ubCFp32, ubC, AscendC::RoundMode::CAST_RINT, TileShape::COUNT);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[ubListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbScaleMTE2VList[ubListId]);
            tileRowBroadcastMul(ubMul, ubCFp32, ubFp32Scale);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbScaleVMTE2List[ubListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbPerTokenScaleMTE2VList[ubListId]);
            tileBroadcastOneBlk(ubPerTokenScaleBrcb, ubPerTokenScale);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbPerTokenScaleVMTE2List[ubListId]);
            AscendC::PipeBarrier<PIPE_V>();
            tileOneBlkColumnBroadcastMul(ubPerTokenMul, ubMul, ubPerTokenScaleBrcb);
            AscendC::PipeBarrier<PIPE_V>();
            auto &ubD = ubDList[ubListId];
            LayoutD layoutUbD{actualTileShape, ubTileStride};

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[ubListId]);
            AscendC::Cast(ubD, ubPerTokenMul, AscendC::RoundMode::CAST_RINT, TileShape::COUNT);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventUbDVMTE3List[ubListId]);
            auto tileOffsetD = params.layoutD.GetOffset(tileOffset);
            auto layoutGmTileD = params.layoutD.GetTileLayout(actualTileShape);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventUbDVMTE3List[ubListId]);

            {
                if (expertIdx == UINT32_MAX) {
                    auto gmTileD = gmD[tileOffsetD];
                    copyUbToGmD(gmTileD, ubD, layoutGmTileD, layoutUbD);
                } else {
                    DoCombineSend(ubD, layoutGmTileD, layoutUbD, groupOffsetD, expertIdx, tileOffsetD);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[ubListId]);
            ubListId = (ubListId + 1 < UB_STAGES) ? (ubListId + 1) : 0;
        }
    }

private:
    Params params;
    Arch::Resource<ArchTag> &resource;
    MoeDistributeCombineImpl::CombineCalcInfo calcInfo;
    AscendC::LocalTensor<ElementC> ubCList[UB_STAGES];
    AscendC::LocalTensor<ElementRawScale> ubRawScaleList[UB_STAGES];
    AscendC::LocalTensor<ElementFp32Scale> ubFp32ScaleList[UB_STAGES];
    AscendC::LocalTensor<ElementPerTokenScale> ubPerTokenScaleList[UB_STAGES];
    AscendC::LocalTensor<ElementD> ubDList[UB_STAGES];
    int32_t eventUbCVMTE2List[UB_STAGES];
    int32_t eventUbCMTE2VList[UB_STAGES];
    int32_t eventUbScaleVMTE2List[UB_STAGES];
    int32_t eventUbScaleMTE2VList[UB_STAGES];
    int32_t eventUbPerTokenScaleVMTE2List[UB_STAGES];
    int32_t eventUbPerTokenScaleMTE2VList[UB_STAGES];
    int32_t eventUbDMTE3VList[UB_STAGES];
    int32_t eventUbDVMTE3List[UB_STAGES];
    AscendC::LocalTensor<int32_t> epSendCountLocal_;
    bool epSendCountLoaded_{false};

    size_t ubOffset{0};
    int32_t eventVMTE2{0};
    int32_t eventMTE2V{0};
    int32_t eventMTE3V{0};
    int32_t eventVMTE3{0};
    int32_t eventVS{0};
    int32_t eventMTE2S{0};

    uint32_t expertOffset;
    uint32_t ubListId{0};

    AscendC::LocalTensor<float> ubCFp32;
    AscendC::LocalTensor<float> ubMul;
    AscendC::LocalTensor<float> ubPerTokenScaleBrcb;
    AscendC::LocalTensor<float> ubPerTokenMul;
    TileRowBroadcastMul tileRowBroadcastMul;
    TileBroadcastOneBlk tileBroadcastOneBlk;
    TileOneBlkColumnBroadcastMul tileOneBlkColumnBroadcastMul;
    CopyGmToUbC copyGmToUbC;
    CopyGmToUbScale copyGmToUbScale;
    CopyGmToUbPerTokenScale copyGmToUbPerTokenScale;
    CopyUbToGmD copyUbToGmD;
};
} // namespace Catlass::Epilogue::Block
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/gemm/block/block_mmad_preload_async_with_callback_resident_a.h
// Down projection streams five K tiles through four L1 activation buffers.
namespace Catlass::Gemm::Block {
template <uint32_t PRELOAD_STAGES_, uint32_t L1A_STAGES_, uint32_t L1B_STAGES_, uint32_t L0A_STAGES_,
          uint32_t L0B_STAGES_, uint32_t L0C_STAGES_, bool ENABLE_UNIT_FLAG_, bool ENABLE_SHUFFLE_K_,
          class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_,
          class TileCopy_, class TileMmad_>
struct BlockMmad<
    MmadAtlasA2PreloadAsyncWithCallbackResidentA<PRELOAD_STAGES_, L1A_STAGES_, L1B_STAGES_, L0A_STAGES_, L0B_STAGES_,
                                                 L0C_STAGES_, ENABLE_UNIT_FLAG_, ENABLE_SHUFFLE_K_>,
    L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_, TileMmad_> {
public:
    using DispatchPolicy =
        MmadAtlasA2PreloadAsyncWithCallbackResidentA<PRELOAD_STAGES_, L1A_STAGES_, L1B_STAGES_, L0A_STAGES_,
                                                     L0B_STAGES_, L0C_STAGES_, ENABLE_UNIT_FLAG_, ENABLE_SHUFFLE_K_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using TileMmad = TileMmad_;
    using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using CopyL0CToGm = typename TileCopy_::CopyL0CToGm;
    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = layout::zN;
    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;
    static constexpr uint32_t PRELOAD_STAGES = DispatchPolicy::PRELOAD_STAGES;
    static constexpr uint32_t L1A_STAGES = DispatchPolicy::L1A_STAGES;
    static constexpr uint32_t L1B_STAGES = DispatchPolicy::L1B_STAGES;
    static constexpr uint32_t L0A_STAGES = DispatchPolicy::L0A_STAGES;
    static constexpr uint32_t L0B_STAGES = DispatchPolicy::L0B_STAGES;
    static constexpr uint32_t L0C_STAGES = DispatchPolicy::L0C_STAGES;
    static constexpr bool ENABLE_UNIT_FLAG = DispatchPolicy::ENABLE_UNIT_FLAG;
    static constexpr bool ENABLE_SHUFFLE_K = DispatchPolicy::ENABLE_SHUFFLE_K;
    static constexpr uint32_t L1A_TILE_SIZE = L1TileShape::M * L1TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L1B_TILE_SIZE = L1TileShape::N * L1TileShape::K * sizeof(ElementB);
    static constexpr uint32_t L0A_TILE_SIZE = L0TileShape::M * L0TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0TileShape::K * L0TileShape::N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L1TileShape::M * L1TileShape::N * sizeof(ElementAccumulator);
    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    static_assert(L1A_TILE_SIZE * L1A_STAGES + L1B_TILE_SIZE * L1B_STAGES <= ArchTag::L1_SIZE,
                  "L1TileShape exceeding the L1 space!");
    static_assert(L0A_TILE_SIZE * L0A_STAGES <= ArchTag::L0A_SIZE, "L0TileShape exceeding the L0A space!");
    static_assert(L0B_TILE_SIZE * L0B_STAGES <= ArchTag::L0B_SIZE, "L0TileShape exceeding the L0B space!");
    static_assert(L0C_TILE_SIZE * L0C_STAGES <= ArchTag::L0C_SIZE, "L0TileShape exceeding the L0C space!");

    static_assert(L1TileShape::M == L0TileShape::M && L1TileShape::N == L0TileShape::N,
                  "The situation where the basic blocks of L1 and L0 differ on the m and n axes is not supported yet");
    static constexpr auto L1A_LAYOUT = LayoutAInL1::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
    static constexpr auto L1B_LAYOUT = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);

    CATLASS_DEVICE
    BlockMmad(Arch::Resource<ArchTag> &resource, uint32_t l1BufAddrStart = 0)
    {
        InitL1(resource, l1BufAddrStart);
        InitL0A(resource);
        InitL0B(resource);
        InitL0C(resource);
    }

    CATLASS_DEVICE
    ~BlockMmad()
    {
        SynchronizeBlock();
        for (uint32_t i = 0; i < L1A_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
        }
        for (uint32_t i = 0; i < L1B_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
        }
        for (uint32_t i = 0; i < L0A_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
        }
        for (uint32_t i = 0; i < L0B_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        for (uint32_t i = 0; i < L0C_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
        }
    }

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementA> const &gmBlockA, LayoutA const &layoutA,
                    AscendC::GlobalTensor<ElementB> const &gmBlockB, LayoutB const &layoutB,
                    AscendC::GlobalTensor<ElementC> const &gmBlockC, LayoutC const &layoutC,
                    GemmCoord const &actualShape, Callback const &callbackBeforeFixpipe,
                    Callback const &callbackAfterFixpipe)
    {
        uint32_t kTileCount = CeilDiv<L1TileShape::K>(actualShape.k());
        uint32_t mRound = RoundUp<L1AAlignHelper::M_ALIGNED>(actualShape.m());
        uint32_t nRound = RoundUp<L1BAlignHelper::N_ALIGNED>(actualShape.n());
        const uint32_t startTileIdx = ::fdm::GetBlockIdx() % kTileCount;
        for (uint32_t kLoopIdx = 0; kLoopIdx < kTileCount; ++kLoopIdx) {
            uint32_t kTileIdx = (startTileIdx + kLoopIdx < kTileCount) ? (startTileIdx + kLoopIdx)
                                                                       : (startTileIdx + kLoopIdx - kTileCount);

            uint32_t kActual =
                (kTileIdx < kTileCount - 1) ? L1TileShape::K : (actualShape.k() - kTileIdx * L1TileShape::K);
            MatrixCoord gmTileAOffset{0, kTileIdx * L1TileShape::K};
            MatrixCoord gmTileBOffset{kTileIdx * L1TileShape::K, 0};
            auto gmTileA = gmBlockA[layoutA.GetOffset(gmTileAOffset)];
            auto gmTileB = gmBlockB[layoutB.GetOffset(gmTileBOffset)];
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
            auto layoutTileA = layoutA.GetTileLayout(MakeCoord(actualShape.m(), kActual));
            copyGmToL1A(l1ATensorList[l1AListId], gmTileA, L1A_LAYOUT, layoutTileA);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
            auto layoutTileB = layoutB.GetTileLayout(MakeCoord(kActual, actualShape.n()));
            copyGmToL1B(l1BTensorList[l1BListId], gmTileB, L1B_LAYOUT, layoutTileB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);

            if (preloadCount == PRELOAD_STAGES) {
                L1TileMmad(l1TileMmadParamsList[l1TileMmadParamsId]);
            }

            uint32_t preloadL1TileMmadParamsId = (l1TileMmadParamsId + preloadCount < PRELOAD_STAGES)
                                                     ? (l1TileMmadParamsId + preloadCount)
                                                     : (l1TileMmadParamsId + preloadCount - PRELOAD_STAGES);
            auto &l1TileMmadParams = l1TileMmadParamsList[preloadL1TileMmadParamsId];
            l1TileMmadParams.l1AListId = l1AListId;
            l1TileMmadParams.l1BListId = l1BListId;
            l1TileMmadParams.mRound = mRound;
            l1TileMmadParams.nRound = nRound;
            l1TileMmadParams.kActual = kActual;
            l1TileMmadParams.isKLoopFirst = (kLoopIdx == 0);
            l1TileMmadParams.isKLoopLast = (kLoopIdx == kTileCount - 1);
            if (kLoopIdx == kTileCount - 1) {
                l1TileMmadParams.gmBlockC = gmBlockC;
                l1TileMmadParams.layoutCInGm = layoutC.GetTileLayout(actualShape.GetCoordMN());
                l1TileMmadParams.callbackBeforeFixpipe = callbackBeforeFixpipe;
                l1TileMmadParams.callbackAfterFixpipe = callbackAfterFixpipe;
            }

            if (preloadCount < PRELOAD_STAGES) {
                ++preloadCount;
            } else {
                l1TileMmadParamsId = (l1TileMmadParamsId + 1 < PRELOAD_STAGES) ? (l1TileMmadParamsId + 1) : 0;
            }
            l1AListId = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
            l1BListId = (l1BListId + 1 < L1B_STAGES) ? (l1BListId + 1) : 0;
        }
    }

    CATLASS_DEVICE
    void SynchronizeBlock()
    {
        while (preloadCount > 0) {
            L1TileMmad(l1TileMmadParamsList[l1TileMmadParamsId]);
            l1TileMmadParamsId = (l1TileMmadParamsId + 1 < PRELOAD_STAGES) ? (l1TileMmadParamsId + 1) : 0;
            --preloadCount;
        }
    }

private:
    struct L1TileMmadParams {
        uint32_t l1AListId;
        uint32_t l1BListId;
        uint32_t mRound;
        uint32_t nRound;
        uint32_t kActual;
        bool isKLoopFirst;
        bool isKLoopLast;
        AscendC::GlobalTensor<ElementC> gmBlockC;
        LayoutC layoutCInGm;
        Callback callbackBeforeFixpipe;
        Callback callbackAfterFixpipe;

        CATLASS_DEVICE
        L1TileMmadParams() = default;
    };

    CATLASS_DEVICE
    void InitL1(Arch::Resource<ArchTag> &resource, uint32_t l1BufAddrStart)
    {
        uint32_t l1AOffset = l1BufAddrStart;
        for (uint32_t i = 0; i < L1A_STAGES; ++i) {
            l1ATensorList[i] = resource.l1Buf.template GetBufferByByte<ElementA>(l1AOffset + L1A_TILE_SIZE * i);
            l1AEventList[i] = i;
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
        }
        uint32_t l1BOffset = l1BufAddrStart + L1A_TILE_SIZE * L1A_STAGES;
        for (uint32_t i = 0; i < L1B_STAGES; ++i) {
            l1BTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BOffset + L1B_TILE_SIZE * i);
            l1BEventList[i] = i + L1A_STAGES;
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
        }
    }

    CATLASS_DEVICE
    void InitL0A(Arch::Resource<ArchTag> &resource)
    {
        for (uint32_t i = 0; i < L0A_STAGES; ++i) {
            l0ATensorList[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_TILE_SIZE * i);
            l0AEventList[i] = i;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
        }
    }

    CATLASS_DEVICE
    void InitL0B(Arch::Resource<ArchTag> &resource)
    {
        for (uint32_t i = 0; i < L0B_STAGES; ++i) {
            l0BTensorList[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_TILE_SIZE * i);
            l0BEventList[i] = i + L0A_STAGES;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
    }

    CATLASS_DEVICE
    void InitL0C(Arch::Resource<ArchTag> &resource)
    {
        for (uint32_t i = 0; i < L0C_STAGES; ++i) {
            l0CTensorList[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_TILE_SIZE * i);
            l0CEventList[i] = i;
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
        }
    }

    CATLASS_DEVICE
    void L1TileMmad(L1TileMmadParams const &params)
    {
        uint32_t mPartLoop = CeilDiv<L0TileShape::M>(params.mRound);
        uint32_t nPartLoop = CeilDiv<L0TileShape::N>(params.nRound);
        uint32_t kPartLoop = CeilDiv<L0TileShape::K>(params.kActual);
        auto &l1ATensor = l1ATensorList[params.l1AListId];
        auto &l1BTensor = l1BTensorList[params.l1BListId];
        auto &l0CTensor = l0CTensorList[l0CListId];
        LayoutCInL0 layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(params.mRound, params.nRound));

        for (uint32_t mPartIdx = 0; mPartIdx < mPartLoop; ++mPartIdx) {
            uint32_t mPartActual =
                (mPartIdx < mPartLoop - 1) ? L0TileShape::M : (params.mRound - mPartIdx * L0TileShape::M);

            for (uint32_t kPartIdx = 0; kPartIdx < kPartLoop; ++kPartIdx) {
                uint32_t kPartActual =
                    (kPartIdx < kPartLoop - 1) ? L0TileShape::K : (params.kActual - kPartIdx * L0TileShape::K);
                auto &l0ATile = l0ATensorList[l0AListId];
                auto layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mPartActual, kPartActual);
                auto l1AOffset = MakeCoord(mPartIdx, kPartIdx) * L0TileShape::ToCoordMK();
                auto l1ATile = l1ATensor[L1A_LAYOUT.GetOffset(l1AOffset)];
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                if ((mPartIdx == 0) && (kPartIdx == 0)) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[params.l1AListId]);
                }
                copyL1ToL0A(l0ATile, l1ATile, layoutAInL0, L1A_LAYOUT);
                if ((mPartIdx == mPartLoop - 1) && (kPartIdx == kPartLoop - 1)) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[params.l1AListId]);
                }

                for (uint32_t nPartIdx = 0; nPartIdx < nPartLoop; ++nPartIdx) {
                    uint32_t nPartActual =
                        (nPartIdx < nPartLoop - 1) ? L0TileShape::N : (params.nRound - nPartIdx * L0TileShape::N);
                    auto &l0BTile = l0BTensorList[l0BListId];
                    auto layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kPartActual, nPartActual);
                    auto l1BOffset = MakeCoord(kPartIdx, nPartIdx) * L0TileShape::ToCoordKN();
                    auto l1BTile = l1BTensor[L1B_LAYOUT.GetOffset(l1BOffset)];
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                    if ((kPartIdx == 0) && (nPartIdx == 0)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[params.l1BListId]);
                    }
                    copyL1ToL0B(l0BTile, l1BTile, layoutBInL0, L1B_LAYOUT);
                    if ((kPartIdx == kPartLoop - 1) && (nPartIdx == nPartLoop - 1)) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[params.l1BListId]);
                    }

                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    auto l0COffset = MakeCoord(mPartIdx, nPartIdx) * L0TileShape::ToCoordMN();
                    auto l0CTile = l0CTensor[layoutCInL0.GetOffset(l0COffset)];
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    bool initC = (params.isKLoopFirst && (kPartIdx == 0));
                    uint8_t unitFlag = 0b00;
                    if (params.isKLoopLast && (mPartIdx == mPartLoop - 1) && (kPartIdx == kPartLoop - 1) &&
                        (nPartIdx == nPartLoop - 1)) {
                        unitFlag = 0b11;
                    } else {
                        unitFlag = 0b10;
                    }
                    tileMmad(l0CTile, l0ATile, l0BTile, mPartActual, nPartActual, kPartActual, initC, unitFlag);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                    l0BListId = (l0BListId + 1 < L0B_STAGES) ? (l0BListId + 1) : 0;
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                l0AListId = (l0AListId + 1 < L0A_STAGES) ? (l0AListId + 1) : 0;
            }
        }

        if (params.isKLoopLast) {
            auto layoutCInGm = params.layoutCInGm;
            params.callbackBeforeFixpipe();
            copyL0CToGm(params.gmBlockC, l0CTensor, layoutCInGm, layoutCInL0, 0b11);
            l0CListId = (l0CListId + 1 < L0C_STAGES) ? (l0CListId + 1) : 0;
            params.callbackAfterFixpipe();
        }
    }

    AscendC::LocalTensor<ElementA> l1ATensorList[L1A_STAGES];
    AscendC::LocalTensor<ElementB> l1BTensorList[L1B_STAGES];
    int32_t l1AEventList[L1A_STAGES];
    int32_t l1BEventList[L1B_STAGES];
    uint32_t l1AListId{0};
    uint32_t l1BListId{0};

    AscendC::LocalTensor<ElementA> l0ATensorList[L0A_STAGES];
    int32_t l0AEventList[L0A_STAGES];
    uint32_t l0AListId{0};

    AscendC::LocalTensor<ElementB> l0BTensorList[L0B_STAGES];
    int32_t l0BEventList[L0B_STAGES];
    uint32_t l0BListId{0};

    AscendC::LocalTensor<ElementAccumulator> l0CTensorList[L0C_STAGES_];
    int32_t l0CEventList[L0C_STAGES_];
    uint32_t l0CListId{0};

    L1TileMmadParams l1TileMmadParamsList[PRELOAD_STAGES];
    uint32_t l1TileMmadParamsId{0};
    uint32_t preloadCount{0};

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;
};
} // namespace Catlass::Gemm::Block
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/gemm/kernel/post_swiglu_dynamic_quant.h
namespace Catlass::Gemm::Kernel {
// Multiply clamped silu(gate) and up halves from BlockEpilogue<Swiglu>, scale routed rows by
// `routeWeights` (nullptr for shared expert), round to BF16 to match the native activation boundary,
// and dynamically quantize to INT8 with an absmax floor of 127e-30f so zero-weight rows stay finite.
namespace QuantSpaceInfo {
    constexpr uint32_t UB_SIZE = 32;
    constexpr uint32_t MAX_QUANT_ROW_ONCE = 8;
    constexpr uint32_t QUANT_SPACE_FACTOR = 176 * 1024 / 11;
    constexpr uint32_t REDUCE_MAX_DST_STRIDE = UB_SIZE / sizeof(float);
} // namespace QuantSpaceInfo
constexpr int32_t EPILOGUE_QUANT_HANDOFF_EVENT_ID = 4;
constexpr int32_t BLOCK_QUANT_INPUT_EVENT_ID = 3;
constexpr int32_t BLOCK_QUANT_OUTPUT_EVENT_ID = 2;

__aicore__ inline void SyncEpilogueQuantHandoff()
{
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EPILOGUE_QUANT_HANDOFF_EVENT_ID);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EPILOGUE_QUANT_HANDOFF_EVENT_ID);
}

__aicore__ inline void CalQuantRow(const uint32_t column, uint32_t &row)
{
    row = QuantSpaceInfo::QUANT_SPACE_FACTOR / column;
    row = row < QuantSpaceInfo::MAX_QUANT_ROW_ONCE ? row : QuantSpaceInfo::MAX_QUANT_ROW_ONCE;
}

template <class ArchTag>
class BlockQuant {
public:
    using ElementInput = float;
    using LayoutInput = layout::RowMajor;
    using ElementDequantScale = float;
    using LayoutDequantScale = layout::VectorLayout;
    using ElementOutput = int8_t;
    using LayoutOutput = layout::RowMajor;
    using InputType = GemmType<ElementInput, LayoutInput>;
    using DequantScaleType = GemmType<ElementDequantScale, LayoutDequantScale>;
    using OutputType = GemmType<ElementOutput, LayoutOutput>;
    using EpilogueTileSwizzle = Epilogue::Tile::EpilogueHorizontalTileSwizzle;

    struct Params {
        __gm__ ElementInput *ptrInput{nullptr};
        LayoutInput layoutInput;
        __gm__ ElementDequantScale *ptrDequantScale{nullptr};
        LayoutDequantScale layoutDequantScale;
        __gm__ ElementOutput *ptrOutput{nullptr};
        LayoutOutput layoutOutput;
        uint32_t tileRow;
        uint32_t tileColumn;
        __gm__ float *routeWeights{nullptr};

        CATLASS_DEVICE
        Params() {};

        CATLASS_DEVICE
        Params(__gm__ ElementInput *ptrInput_, LayoutInput const &layoutInput_,
               __gm__ ElementDequantScale *ptrQuantScale_, LayoutDequantScale const &layoutQuantScale_,
               __gm__ ElementOutput *ptrOutput_, LayoutOutput const layoutOutput_, const uint32_t tileRow_,
               const uint32_t tileColumn_)
            : ptrInput(ptrInput_),
              layoutInput(layoutInput_),
              ptrDequantScale(ptrQuantScale_),
              layoutDequantScale(layoutQuantScale_),
              ptrOutput(ptrOutput_),
              layoutOutput(layoutOutput_),
              tileRow(tileRow_),
              tileColumn(tileColumn_)
        {}
    };

    CATLASS_DEVICE
    BlockQuant(Arch::Resource<ArchTag> const &resource, Params const &params_) : params(params_)
    {
        int64_t ubOffset = 0;
        tileRow = params_.tileRow;
        tileColumn = params_.tileColumn;
        tileCount = tileRow * tileColumn;
        halfTileColumn = tileColumn >> 1U;
        halfTileCount = tileRow * halfTileColumn;
        ubInput = resource.ubBuf.template GetBufferByByte<ElementInput>(ubOffset);
        ubOffset += tileCount * sizeof(ElementInput);
        ubDequantScale = resource.ubBuf.template GetBufferByByte<ElementDequantScale>(ubOffset);
        ubOffset += AscendC::Ceil(tileRow * sizeof(ElementDequantScale), QuantSpaceInfo::UB_SIZE) *
                        QuantSpaceInfo::UB_SIZE;
        ubOutput = resource.ubBuf.template GetBufferByByte<ElementOutput>(ubOffset);
        ubOffset += tileCount * sizeof(ElementOutput);
        ubAbs = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += tileCount * sizeof(float);
        ubMax = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += halfTileCount * sizeof(float);
        ubReduceMax = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += AscendC::Ceil(tileRow * QuantSpaceInfo::REDUCE_MAX_DST_STRIDE * sizeof(float),
                                  QuantSpaceInfo::UB_SIZE) * QuantSpaceInfo::UB_SIZE;
        ubQuantScale = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += AscendC::Ceil(tileRow * sizeof(float), QuantSpaceInfo::UB_SIZE) * QuantSpaceInfo::UB_SIZE;
        ubInputTmp = ubAbs;
        ubInputRightHalf = ubAbs;
        ubQuantF32 = ubAbs;
        ubQuantS32 = ubAbs.ReinterpretCast<int32_t>();
        ubQuantF16 = ubAbs.ReinterpretCast<half>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_OUTPUT_EVENT_ID);
    }

    CATLASS_DEVICE
    void UpdateParams(Params const &params_)
    {
        params = params_;
    }

    CATLASS_DEVICE
    ~BlockQuant()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_OUTPUT_EVENT_ID);
    }

    CATLASS_DEVICE
    void operator()(MatrixCoord const &blockShape, MatrixCoord const &blockCoord, MatrixCoord const &actualBlockShape,
                    bool singleAiv = false)
    {
        MatrixCoord blockOffset = blockCoord * blockShape;
        AscendC::GlobalTensor<ElementInput> gmInput;
        gmInput.SetGlobalBuffer(params.ptrInput);
        AscendC::GlobalTensor<ElementDequantScale> gmDequantScale;
        gmDequantScale.SetGlobalBuffer(params.ptrDequantScale);
        AscendC::GlobalTensor<ElementOutput> gmOutput;
        gmOutput.SetGlobalBuffer(params.ptrOutput);
        auto ubTileStride = MakeCoord(static_cast<int64_t>(tileColumn), 1L);
        auto ubHalfTileStride = MakeCoord(static_cast<int64_t>(halfTileColumn), 1L);
        auto tileShape = MakeCoord(tileRow, tileColumn);
        EpilogueTileSwizzle epilogueTileSwizzle(actualBlockShape, tileShape);
        uint32_t tileLoops = epilogueTileSwizzle.GetLoops();
        uint32_t subblockIdx = singleAiv ? 0 : ::fdm::GetSubBlockIdx();
        uint32_t subblockNum = singleAiv ? 1 : ::fdm::GetSubBlockNum();
        for (uint32_t loopIdx = subblockIdx; loopIdx < tileLoops; loopIdx += subblockNum) {
            QuantTileComputeScales(blockOffset, actualBlockShape, epilogueTileSwizzle, loopIdx, gmInput);
            QuantTileEmitOutput(blockOffset, actualBlockShape, epilogueTileSwizzle, loopIdx, gmDequantScale,
                                gmOutput);
        }
    }

    CATLASS_DEVICE
    void QuantTileComputeScales(MatrixCoord const &blockOffset, MatrixCoord const &actualBlockShape,
                                EpilogueTileSwizzle &epilogueTileSwizzle, uint32_t loopIdx,
                                AscendC::GlobalTensor<ElementInput> gmInput)
    {
        auto ubTileStride = MakeCoord(static_cast<int64_t>(tileColumn), 1L);
        auto tileShape = MakeCoord(tileRow, tileColumn);
        auto tileCoord = epilogueTileSwizzle.GetTileCoord(loopIdx);
        auto actualTileShape = epilogueTileSwizzle.GetActualTileShape(tileCoord);
        auto tileOffsetInBlock = tileCoord * tileShape;
        auto tileOffset = blockOffset + tileOffsetInBlock;
        auto gmTileInput = gmInput[params.layoutInput.GetOffset(tileOffset)];
        auto layoutGmTileInput = params.layoutInput.GetTileLayout(actualTileShape);
        layout::RowMajor layoutUbInput{actualTileShape, ubTileStride};

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
        copyGmToUbInput(ubInput, gmTileInput, layoutUbInput, layoutGmTileInput);
        copyGmToUbInput(ubInputRightHalf, gmTileInput[params.layoutInput.shape(1) >> 1],
                        layoutUbInput, layoutGmTileInput);
        const uint32_t valid = actualTileShape[0];
        if (params.routeWeights != nullptr) {
            AscendC::GlobalTensor<float> weights;
            weights.SetGlobalBuffer(params.routeWeights + tileOffset[0]);
            AscendC::DataCopyExtParams copy{1U, valid * 4U, 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<float> pad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(ubQuantScale, weights, copy, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(BLOCK_QUANT_INPUT_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(BLOCK_QUANT_INPUT_EVENT_ID);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::Mul(ubInput, ubInput, ubInputRightHalf, tileCount);
        AscendC::PipeBarrier<PIPE_V>();
        if (params.routeWeights != nullptr) {
            for (uint32_t row = 0; row < valid; ++row) {
                auto values = ubInput[row * tileColumn];
                AscendC::Muls(values, values, ubQuantScale.GetValue(row), tileColumn);
            }
        }
        ::fdm::roundBF16(ubInput, ubMax, tileCount);
        AscendC::Abs(ubAbs, ubInput, tileCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(ubAbs, ubAbs, 127.0e-30f, tileCount);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t rowIdx = 0; rowIdx < tileRow; ++rowIdx) {
            AscendC::Max(ubMax[rowIdx * halfTileColumn], ubAbs[rowIdx * tileColumn],
                         ubAbs[rowIdx * tileColumn + halfTileColumn], halfTileColumn);
        }

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubInputTmp, ubInput, 127.f, tileCount);
        AscendC::PipeBarrier<PIPE_V>();

        for (uint32_t rowIdx = 0; rowIdx < tileRow; ++rowIdx) {
            AscendC::ReduceMax<float>(ubReduceMax[rowIdx * QuantSpaceInfo::REDUCE_MAX_DST_STRIDE],
                ubMax[rowIdx * halfTileColumn], ubInput[rowIdx * halfTileColumn], halfTileColumn, false);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WholeReduceMax(ubQuantScale, ubReduceMax, 1, tileRow, 1, 1, 1,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::Muls(ubDequantScale, ubQuantScale, 1.0f / 127.0f, tileRow);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_INPUT_EVENT_ID);
    }

    CATLASS_DEVICE
    void QuantTileEmitOutput(MatrixCoord const &blockOffset, MatrixCoord const &actualBlockShape,
                             EpilogueTileSwizzle &epilogueTileSwizzle, uint32_t loopIdx,
                             AscendC::GlobalTensor<ElementDequantScale> gmDequantScale,
                             AscendC::GlobalTensor<ElementOutput> gmOutput)
    {
        auto ubTileStride = MakeCoord(static_cast<int64_t>(tileColumn), 1L);
        auto tileShape = MakeCoord(tileRow, tileColumn);
        auto tileCoord = epilogueTileSwizzle.GetTileCoord(loopIdx);
        auto actualTileShape = epilogueTileSwizzle.GetActualTileShape(tileCoord);
        auto tileOffset = blockOffset + tileCoord * tileShape;
        auto dequantScaleTileOffset = tileOffset.template GetCoordByAxis<0>();
        auto dequantScaleTileShape = actualTileShape.template GetCoordByAxis<0>();
        auto gmTileDequantScale = gmDequantScale[params.layoutDequantScale.GetOffset(dequantScaleTileOffset)];
        auto layoutGmTileDequantScale = params.layoutDequantScale.GetTileLayout(dequantScaleTileShape);

        auto layoutUbDequantScale =
            LayoutDequantScale::template MakeLayoutInUb<ElementDequantScale>(dequantScaleTileShape);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_INPUT_EVENT_ID);
        copyUbToGmDequantScale(gmTileDequantScale, ubDequantScale, layoutGmTileDequantScale, layoutUbDequantScale);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(BLOCK_QUANT_INPUT_EVENT_ID);
        for (uint32_t rowIdx = 0; rowIdx < tileRow; ++rowIdx) {
            AscendC::Muls(ubQuantF32[rowIdx * tileColumn], ubInputTmp[rowIdx * tileColumn],
                          1.f / ubReduceMax.GetValue(rowIdx * QuantSpaceInfo::REDUCE_MAX_DST_STRIDE),
                          tileColumn);
        }

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubQuantS32, ubQuantF32, AscendC::RoundMode::CAST_RINT, tileCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetDeqScale(static_cast<half>(1.0));
        AscendC::Cast(ubQuantF16, ubQuantS32, AscendC::RoundMode::CAST_RINT, tileCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_OUTPUT_EVENT_ID);
        AscendC::Cast(ubOutput, ubQuantF16, AscendC::RoundMode::CAST_RINT, tileCount);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_OUTPUT_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
        auto gmTileOutput = gmOutput[params.layoutOutput.GetOffset(tileOffset)];
        auto layoutGmTileOutput = params.layoutOutput.GetTileLayout(actualTileShape);
        LayoutOutput layoutUbOutput{actualTileShape, ubTileStride};

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_OUTPUT_EVENT_ID);
        copyUbToGmOutput(gmTileOutput, ubOutput, layoutGmTileOutput, layoutUbOutput);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_OUTPUT_EVENT_ID);
    }

private:
    Params params;
    uint32_t tileRow;
    uint32_t tileColumn;
    uint32_t tileCount;
    uint32_t halfTileColumn;
    uint32_t halfTileCount;
    AscendC::LocalTensor<ElementInput> ubInput;
    AscendC::LocalTensor<ElementDequantScale> ubDequantScale;
    AscendC::LocalTensor<ElementOutput> ubOutput;
    AscendC::LocalTensor<float> ubAbs;
    AscendC::LocalTensor<float> ubMax;
    AscendC::LocalTensor<float> ubReduceMax;
    AscendC::LocalTensor<float> ubQuantScale;
    AscendC::LocalTensor<float> ubQuantScaleBrcb;
    AscendC::LocalTensor<float> ubInputTmp;
    AscendC::LocalTensor<float> ubInputRightHalf;
    AscendC::LocalTensor<float> ubQuantF32;
    AscendC::LocalTensor<int32_t> ubQuantS32;
    AscendC::LocalTensor<half> ubQuantF16;
    Epilogue::Tile::CopyGm2Ub<ArchTag, InputType> copyGmToUbInput;
    Epilogue::Tile::CopyUb2Gm<ArchTag, DequantScaleType> copyUbToGmDequantScale;
    Epilogue::Tile::CopyUb2Gm<ArchTag, OutputType> copyUbToGmOutput;
};
} // namespace Catlass::Gemm::Kernel
// END UMDK port

// BEGIN UMDK port: fused_deep_moe_workspace.h
namespace Cam {
constexpr std::size_t FUSED_DEEP_MOE_RECV_WORKSPACE_BYTES = 512 * 1024;
}
// END UMDK port

// BEGIN UMDK port: fused_deep_moe/gemm/kernel/grouped_matmul_slice_m_per_token_dequant_swiglu_quant_multistage_workspace.h
constexpr uint32_t STATE_OFFSET = 512;
constexpr uint32_t MAX_EXPERTS_FULL_STATE_SLOT = 512;
constexpr uint64_t WIN_STATE_OFFSET = 512 * 1024;
constexpr uint64_t STATE_WIN_OFFSET = 900 * 1024;
constexpr uint64_t GROUP_TOKEN_NUM_OFFSET = 932 * 1024;
constexpr uint64_t SOFT_SYNC_OFFSET = 964 * 1024;
constexpr uint64_t SHARE_QUANT_SOFT_SYNC_OFFSET = 988 * 1024;
constexpr uint64_t SEND_DONE_TABLE_OFFSET = 992 * 1024;
constexpr uint32_t NOTIFY_TABLE_CELLS = 24;
constexpr uint32_t NOTIFY_TABLE_ROW_STRIDE = 192;
constexpr uint32_t NOTIFY_PUBLISH_ROW_INDEX = 24;
constexpr uint32_t NOTIFY_EVENT_SEQ_SHARED_EXPERT = 1;
constexpr uint32_t NOTIFY_EVENT_SEQ_ROUTED_GROUP_BASE = 2;
constexpr int32_t V_MTE3_STAGING_DRAIN_EVENT_ID = 4;
constexpr uint64_t NOTIFY_GMM2_SOFT_SYNC_OFFSET = 802 * 1024;
constexpr uint32_t NOTIFY_GMM2_SLOT_STRIDE = 32;
constexpr uint32_t GMM2_GROUP_M_COLS = 72;
constexpr uint32_t GMM2_GROUP_M_ROW_STRIDE = 576;
constexpr uint32_t GMM2_GROUP_M_AIV_COL_BASE = 24;
constexpr uint32_t GROUP_LIST_REGION_ALIGN = 512;
constexpr uint32_t SELF_STATE_OFFSET = 256 * 1024;
constexpr uint32_t SELF_STATE_SLOT_INTS = 512 / sizeof(int32_t);
constexpr uint32_t UB_ALIGN = 32;
constexpr int64_t STATE_SLOT_DMA_READ_UB_OFFSET = 0;
constexpr int64_t STATE_SLOT_DMA_WRITE_UB_OFFSET = UB_ALIGN;
constexpr uint32_t AIC_STATE_BASE_INTS = 15360 / sizeof(int32_t);
constexpr uint32_t AIC_STATE_SLOT_INTS = 512 / sizeof(int32_t);
constexpr uint32_t SPLIT_BLOCK_SIZE = 512;
constexpr uint32_t SPLIT_BLOCK_DATA_SIZE = 480;
constexpr uint32_t SPLIT_BLOCK_DATA_INTS = SPLIT_BLOCK_DATA_SIZE / sizeof(int32_t);
constexpr uint32_t SPLIT_BLOCK_SIZE_INTS = SPLIT_BLOCK_SIZE / sizeof(int32_t);
constexpr uint32_t SPLIT_COPY_HEAD_INTS = 64;
constexpr uint32_t SPLIT_COPY_TAIL_INTS = SPLIT_BLOCK_DATA_INTS - SPLIT_COPY_HEAD_INTS;
constexpr uint32_t INT32_COUNT_PER_BLOCK = 8;
constexpr uint64_t RECV_PREFIX_OFFSET = 4096;
constexpr uint32_t RECV_PREFIX_GROUP_STRIDE = 512;
constexpr uint32_t RECV_PREFIX_MAX_GROUPS = 16;
constexpr uint32_t RECV_PREFIX_DATA_INDEX = 8;
constexpr uint32_t RECV_REPLICATE_MAX_CORES = 32;
constexpr uint32_t RECV_PERFLAG_CORE_INTS = 512 / sizeof(int32_t);
constexpr uint32_t RECV_PERFLAG_GROUP_INTS = RECV_REPLICATE_MAX_CORES * RECV_PERFLAG_CORE_INTS;
constexpr uint64_t RECV_PREFIX_FLAG_BASE =
    RECV_PREFIX_OFFSET + RECV_PREFIX_MAX_GROUPS * RECV_PREFIX_GROUP_STRIDE;
constexpr uint64_t RECV_PREFIX_COPY_BASE =
    RECV_PREFIX_FLAG_BASE +
    static_cast<uint64_t>(RECV_PREFIX_MAX_GROUPS) * RECV_PERFLAG_GROUP_INTS * sizeof(int32_t);
constexpr uint32_t RECV_PREFIX_COPY_STRIDE = 288;
constexpr uint32_t RECV_PREFIX_COPY_INTS =
    RECV_PREFIX_MAX_GROUPS * RECV_REPLICATE_MAX_CORES * (RECV_PREFIX_COPY_STRIDE / sizeof(int32_t));
constexpr uint32_t RECV_FLAG_STAGE_BYTES = RECV_REPLICATE_MAX_CORES * 512;
constexpr uint32_t FIRST_EXPERT_CORE_SLOT = 24;
constexpr uint32_t FIRST_EXPERT_FRACTAL_BYTES = 512;
constexpr uint32_t FIRST_EXPERT_SLOT_BYTES = FIRST_EXPERT_FRACTAL_BYTES;
constexpr uint32_t FIRST_EXPERT_MMA_M = 16;
constexpr uint32_t FIRST_EXPERT_OUT_STRIDE_BYTES = 512;
constexpr uint32_t FIRST_EXPERT_OUT_TILES = 3;
constexpr uint32_t FIRST_EXPERT_SLOT_TOTAL = FIRST_EXPERT_OUT_TILES * FIRST_EXPERT_MMA_M;
constexpr uint32_t FIRST_EXPERT_AIV_SLOT_BASE = FIRST_EXPERT_CORE_SLOT;
static_assert(FIRST_EXPERT_AIV_SLOT_BASE + FIRST_EXPERT_CORE_SLOT <= FIRST_EXPERT_SLOT_TOTAL,
              "first-expert output tiles must cover one slot per cube and per vector core");

constexpr uint64_t FIRST_EXPERT_ACK_OFFSET =
    (RECV_PREFIX_COPY_BASE + RECV_PREFIX_COPY_INTS * sizeof(int32_t) + FIRST_EXPERT_FRACTAL_BYTES - 1) /
    FIRST_EXPERT_FRACTAL_BYTES * FIRST_EXPERT_FRACTAL_BYTES;
constexpr uint64_t FIRST_EXPERT_REGION_BYTES =
    FIRST_EXPERT_CORE_SLOT * FIRST_EXPERT_SLOT_BYTES +
    FIRST_EXPERT_SLOT_TOTAL * FIRST_EXPERT_OUT_STRIDE_BYTES;
static_assert(FIRST_EXPERT_ACK_OFFSET + FIRST_EXPERT_REGION_BYTES <= Cam::FUSED_DEEP_MOE_RECV_WORKSPACE_BYTES,
              "first-expert region overflows the reserved workspace");
constexpr int32_t SUB_AIV_NUM = 2;
constexpr int32_t ODD_EVEN_BASE = 2;
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t MAX_OUT_BUFFER_NUM = 8;
constexpr int32_t UB_SIZE = 184 * 1024;
#define CEIL_UP(x) ((x + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN)
#define CEIL(x, y) (((x) + (y - 1)) / (y))
#define UB_BLOCK_SIZE (32)
#define TOKEN_FLAG_1 (0x55555555)
#define TOKEN_FLAG_2 (0x33333333)
#define V_TO_C_FLAG_1 (0x03030303)
#define V_TO_C_FLAG_2 (0x05050505)
#define CV_FLAG_INDEX 0
#define GROUP_ID_INDEX 1
#define PRE_COUNT_INDEX 2
#define SELF_COUNT_INDEX 3
#define TOTAL_COUNT_INDEX 4
#define SWIGLU_DONE_INDEX 5
#define GROUP_TOKEN_COUNT 3
#define GROUP_INFO_SIZE 32
using namespace Cam;
// Dispatch and gate/up. Send lanes run dequantization while receive lanes quantize the next GEMM input.
namespace Catlass::Gemm::Kernel {
template <TemplateMC2TypeClass, class BlockMmad_, class BlockEpilogue_, class BlockScheduler_,
          uint32_t WORKSPACE_STAGES_, class ElementGroupList_>
class GroupedMatmulSliceMPerTokenDequantSwigluQuantMultiStageWorkspace {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using BlockEpilogue = BlockEpilogue_;
    using ElementScale = typename BlockEpilogue::ElementRawScale;
    using LayoutScale = typename BlockEpilogue::LayoutScale;
    using ElementPerTokenScale = typename BlockEpilogue::ElementPerTokenScale;
    using LayoutPerTokenScale = typename BlockEpilogue::LayoutPerTokenScale;
    using ElementD = typename BlockEpilogue::ElementD;
    using LayoutD = typename BlockEpilogue::LayoutD;
    using EpilogueParams = typename BlockEpilogue::Params;
    using ElementDequantScale = typename BlockQuant<ArchTag>::ElementDequantScale;
    using LayoutDequantScale = typename BlockQuant<ArchTag>::LayoutDequantScale;
    using ElementOutput = typename BlockQuant<ArchTag>::ElementOutput;
    using LayoutOutput = typename BlockQuant<ArchTag>::LayoutOutput;
    using BlockScheduler = BlockScheduler_;
    using ElementGroupList = ElementGroupList_;
    using XType = ExpandXType;

    struct Params {
        GemmCoord problemShape;
        uint32_t problemCount;
        __gm__ ElementGroupList_ *ptrGroupList;
        __gm__ ElementA *ptrA;
        LayoutA layoutA;
        __gm__ ElementB *ptrShareB;
        LayoutB layoutShareB;
        __gm__ ElementB *ptrB;
        LayoutB layoutB;
        __gm__ ElementScale *ptrShareScale;
        LayoutScale layoutShareScale;
        __gm__ ElementScale *ptrScale;
        LayoutScale layoutScale;
        __gm__ ElementPerTokenScale *ptrPerTokenScale;
        LayoutPerTokenScale layoutPerTokenScale;
        __gm__ ElementOutput *ptrOutput;
        LayoutOutput layoutOutput;
        __gm__ ElementDequantScale *ptrDequantScale;
        LayoutDequantScale layoutDequantScale;
        GM_ADDR ptrWorkspace;
        GM_ADDR gmX;
        GM_ADDR gmexpertIds;
        GM_ADDR gmShareX1;
        GM_ADDR gmShareX1Scale;
        GM_ADDR gmShareSwigluOut;
        GM_ADDR gmShareX2;
        LayoutOutput layoutShareOutput;
        GM_ADDR gmShareX2Scale;
        GM_ADDR gmSwigluOut;
        GM_ADDR gmExpandIdx;
        GM_ADDR gmEpSendCount;
        GM_ADDR gmReserved;
        GM_ADDR gmExpertTokenNums;
        uint32_t epRankSize;
        uint32_t epRankId;
        uint32_t moeExpertNum;
        uint32_t moeExpertNumPerRank;
        uint32_t quantMode;
        uint32_t globalBs;
        uint32_t bs;
        uint32_t topK;
        uint32_t tokenLen;
        uint32_t shareN;

        CATLASS_DEVICE
        Params() {}

        CATLASS_DEVICE
        Params(GemmCoord problemShape_, uint32_t problemCount_, GM_ADDR ptrGroupList_, GM_ADDR ptrA_,
               LayoutA const &layoutA_, GM_ADDR ptrShareB_, LayoutB const &layoutShareB_, GM_ADDR ptrB_,
               LayoutB const &layoutB_, GM_ADDR ptrShareScale_, LayoutScale const &layoutShareScale_,
               GM_ADDR ptrScale_, LayoutScale const &layoutScale_, GM_ADDR ptrPerTokenScale_,
               LayoutPerTokenScale const &layoutPerTokenScale_, GM_ADDR ptrOutput_, LayoutOutput const &layoutOutput_,
               GM_ADDR ptrDequantScale_, LayoutDequantScale const &layoutDequantScale_, GM_ADDR ptrWorkspace_,
               GM_ADDR gmX_, GM_ADDR gmexpertIds_, GM_ADDR gmExpandIdx_, GM_ADDR gmEpSendCount_, GM_ADDR gmReserved_,
               GM_ADDR gmExpertTokenNums_, GM_ADDR gmShareX1_, GM_ADDR gmShareX1Scale_, GM_ADDR gmShareSwigluOut_,
               GM_ADDR gmShareX2_, LayoutOutput const &layoutShareOutput_, GM_ADDR gmShareX2Scale_,
               GM_ADDR gmSwigluOut_, const FusedDeepMoeInfo &fusedDeepMoeInfo)
            : problemShape(problemShape_),
              problemCount(problemCount_),
              ptrGroupList(reinterpret_cast<__gm__ ElementGroupList *>(ptrGroupList_)),
              ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)),
              layoutA(layoutA_),
              ptrShareB(reinterpret_cast<__gm__ ElementB *>(ptrShareB_)),
              layoutShareB(layoutShareB_),
              ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)),
              layoutB(layoutB_),
              ptrShareScale(reinterpret_cast<__gm__ ElementScale *>(ptrShareScale_)),
              layoutShareScale(layoutShareScale_),
              ptrScale(reinterpret_cast<__gm__ ElementScale *>(ptrScale_)),
              layoutScale(layoutScale_),
              ptrPerTokenScale(reinterpret_cast<__gm__ ElementPerTokenScale *>(ptrPerTokenScale_)),
              layoutPerTokenScale(layoutPerTokenScale_),
              ptrOutput(reinterpret_cast<__gm__ ElementOutput *>(ptrOutput_)),
              layoutOutput(layoutOutput_),
              ptrDequantScale(reinterpret_cast<__gm__ ElementDequantScale *>(ptrDequantScale_)),
              layoutDequantScale(layoutDequantScale_),
              ptrWorkspace(ptrWorkspace_),
              gmX(gmX_),
              gmexpertIds(gmexpertIds_),
              gmExpandIdx(gmExpandIdx_),
              gmEpSendCount(gmEpSendCount_),
              gmExpertTokenNums(gmExpertTokenNums_), gmReserved(gmReserved_), gmShareX1(gmShareX1_),
              gmShareX1Scale(gmShareX1Scale_),
              gmShareSwigluOut(gmShareSwigluOut_),
              gmShareX2(gmShareX2_),
              layoutShareOutput(layoutShareOutput_),
              gmShareX2Scale(gmShareX2Scale_),
              gmSwigluOut(gmSwigluOut_),
              epRankSize(fusedDeepMoeInfo.epRankSize),
              epRankId(fusedDeepMoeInfo.epRankId),
              moeExpertNum(fusedDeepMoeInfo.moeExpertNum),
              moeExpertNumPerRank(fusedDeepMoeInfo.moeExpertNumPerRank),
              quantMode(fusedDeepMoeInfo.quantMode),
              globalBs(fusedDeepMoeInfo.globalBs),
              bs(fusedDeepMoeInfo.bs),
              topK(fusedDeepMoeInfo.k),
              tokenLen(fusedDeepMoeInfo.h),
              shareN(fusedDeepMoeInfo.shareGmm1HLen)
        {}
    };

    CATLASS_DEVICE
    int32_t LoadStateSlotByDma(AscendC::GlobalTensor<int32_t> &stateTensor, uint64_t index)
    {
        auto readBuf = resource.ubBuf.template GetBufferByByte<int32_t>(STATE_SLOT_DMA_READ_UB_OFFSET);
        AscendC::DataCopyParams oneBlock{1U, 1U, 0U, 0U};
        AscendC::DataCopy(readBuf, stateTensor[index], oneBlock);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        return readBuf.GetValue(0);
    }

    CATLASS_DEVICE
    void StoreStateSlotByDma(AscendC::GlobalTensor<int32_t> &stateTensor, uint64_t index, int32_t value)
    {
        auto writeBuf = resource.ubBuf.template GetBufferByByte<int32_t>(STATE_SLOT_DMA_WRITE_UB_OFFSET);

        for (uint32_t i = 0; i < INT32_COUNT_PER_BLOCK; ++i) {
            writeBuf.SetValue(static_cast<int64_t>(i), 0);
        }
        writeBuf.SetValue(0, value);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyParams oneBlock{1U, 1U, 0U, 0U};
        AscendC::DataCopy(stateTensor[index], writeBuf, oneBlock);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }

    CATLASS_DEVICE GroupedMatmulSliceMPerTokenDequantSwigluQuantMultiStageWorkspace(const EpWindow &window,
                                                                                    __gm__ int8_t *routedUp)
    {
        aiCoreGroupNum = ::fdm::GetBlockNum();
        subBlockNum = ::fdm::GetSubBlockNum();
        aiCoreGroupIdx = ::fdm::GetBlockIdx() / subBlockNum;
        aicNum = aiCoreGroupNum;
        aivNum = aiCoreGroupNum * SUB_AIV_NUM;
        if ASCEND_IS_AIC {
            aicIdx = ::fdm::GetBlockIdx();
        }
        if ASCEND_IS_AIV {
            aivIdx = ::fdm::GetBlockIdx();
        }
        window_ = window;
        routedUp_ = routedUp;
        statusDataSpaceGm = window.state(window.rank);
        if ASCEND_IS_AIV {
            compCoreNum = aiCoreGroupNum;
            isCompCore = true;
            compCoreIdx = aiCoreGroupIdx;
        }
        recvCoreNum = aiCoreGroupNum;
        sendCoreNum = aiCoreGroupNum;
        shareQuantCoreNum = recvCoreNum;
        AscendC::GlobalTensor<int32_t> selfDataStatusTensor;
        selfDataStatusTensor.SetGlobalBuffer((__gm__ int32_t *)(statusDataSpaceGm + STATE_WIN_OFFSET));
        if ASCEND_IS_AIC {
            aicStateGlobalCoreIdx = AIC_STATE_BASE_INTS + aicIdx * AIC_STATE_SLOT_INTS;
            cvDataState = FlushAndSpinValue<int32_t>(selfDataStatusTensor, aicStateGlobalCoreIdx);
            vToCFlag = (cvDataState == 0) ? V_TO_C_FLAG_1 : V_TO_C_FLAG_2;
        }
        if ASCEND_IS_AIV {
            isRecvCore = ((aivIdx % ODD_EVEN_BASE) == 0);
            recvCoreIdx = aiCoreGroupIdx;
            isSendCore = ((aivIdx % ODD_EVEN_BASE) == 1);
            sendCoreIdx = aiCoreGroupIdx;
            isShareQuantCore = isRecvCore;
            shareQuantCoreIdx = recvCoreIdx;
            aivStateGlobalCoreIdx = aivNum + aicNum + aivIdx;
            dataState = 0;
            cvDataState = FlushAndSpinValue<int32_t>(selfDataStatusTensor, aivStateGlobalCoreIdx * UB_ALIGN);
            vToCFlag = (cvDataState == 0) ? V_TO_C_FLAG_1 : V_TO_C_FLAG_2;
        }
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);
    __aicore__ inline void WaitGroupTokenNumReady(AscendC::GlobalTensor<int32_t>& groupTokenNumStateTensor,
                                                  uint32_t expected)
    {
        bool tokenNumReady = false;
        while (!tokenNumReady) {
            tokenNumReady = FlushAndGetValue<int32_t>(groupTokenNumStateTensor, 0) ==
                            static_cast<int32_t>(expected);
            if (!tokenNumReady) {
                SPIN_WAIT_CYCLES();
            }
        }
    }

    CATLASS_DEVICE
    void NotifySendCoreDone(uint32_t eventSeq, int64_t notifyDoneUbOffset)
    {
        AscendC::LocalTensor<float> notifyTensor =
            resource.ubBuf.template GetBufferByByte<float>(notifyDoneUbOffset);
        const bool isPublishCore = (aiCoreGroupIdx == aiCoreGroupNum - 1);
        const uint32_t publishCells = isPublishCore ? 2 : 1;
        AscendC::Duplicate<float>(notifyTensor, static_cast<float>(static_cast<int32_t>(eventSeq)),
                                  publishCells * NOTIFY_TABLE_CELLS * INT32_COUNT_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_STAGING_DRAIN_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_STAGING_DRAIN_EVENT_ID);
        AscendC::GlobalTensor<float> rowTensor;
        rowTensor.SetGlobalBuffer((__gm__ float *)(statusDataSpaceGm + SEND_DONE_TABLE_OFFSET) +
                                  static_cast<uint64_t>(aiCoreGroupIdx) * NOTIFY_TABLE_ROW_STRIDE);
        AscendC::DataCopy(rowTensor, notifyTensor,
                          publishCells * NOTIFY_TABLE_CELLS * INT32_COUNT_PER_BLOCK);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }

    struct SwigluDoneWaitScratch {
        AscendC::LocalTensor<float> statusTensor;
        AscendC::LocalTensor<float> gatherTensor;
        AscendC::LocalTensor<float> sumTensor;
        AscendC::LocalTensor<uint32_t> gatherTmpTensor;
        AscendC::LocalTensor<uint8_t> sumTmpTensor;
        AscendC::GlobalTensor<float> colTensor;
    };

    CATLASS_DEVICE
    void WaitSendCoresDone(uint32_t eventSeq, int64_t waitUbOffset)
    {
        WaitSendCoresDoneDeepFuse(eventSeq, waitUbOffset);
    }

    CATLASS_DEVICE
    void WaitSendCoresDoneDeepFuse(uint32_t eventSeq, int64_t waitUbOffset)
    {
        SwigluDoneWaitScratch scratch;
        InitSwigluDoneWaitScratch(scratch, waitUbOffset);
        PollSwigluDoneTable(scratch, eventSeq);
    }

    CATLASS_DEVICE
    void InitSwigluDoneWaitScratch(SwigluDoneWaitScratch &scratch, int64_t waitUbOffset)
    {
        uint32_t coreCount = aiCoreGroupNum;
        int64_t subUbOffset = waitUbOffset;
        scratch.statusTensor = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += coreCount * INT32_COUNT_PER_BLOCK * sizeof(int32_t);
        scratch.gatherTensor = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += coreCount * sizeof(float);
        scratch.sumTensor = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += INT32_COUNT_PER_BLOCK * sizeof(int32_t);
        scratch.gatherTmpTensor = resource.ubBuf.template GetBufferByByte<uint32_t>(subUbOffset);
        subUbOffset += INT32_COUNT_PER_BLOCK * sizeof(int32_t);
        scratch.sumTmpTensor = resource.ubBuf.template GetBufferByByte<uint8_t>(subUbOffset);
        scratch.gatherTmpTensor.SetValue(0, 1);
        scratch.colTensor.SetGlobalBuffer((__gm__ float *)(statusDataSpaceGm + SEND_DONE_TABLE_OFFSET) +
                                          static_cast<uint64_t>(aiCoreGroupIdx) * INT32_COUNT_PER_BLOCK);
    }

    // A sender owns one 32-byte cell. Wait for all senders before reusing the row.
    CATLASS_DEVICE
    void PollSwigluDoneTable(SwigluDoneWaitScratch &scratch, uint32_t eventSeq)
    {
        uint32_t coreCount = aiCoreGroupNum;

        AscendC::DataCopyParams intriParams{static_cast<uint16_t>(coreCount), 1,
                                            NOTIFY_TABLE_ROW_STRIDE / INT32_COUNT_PER_BLOCK - 1, 0};
        AscendC::SumParams sumParams{1, coreCount, coreCount};
        uint32_t mask = 1;
        uint64_t rsvdCnt = 0;
        float target = static_cast<float>(static_cast<int32_t>(eventSeq));
        float sumTarget = target * static_cast<float>(static_cast<int32_t>(coreCount));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        bool allCoresDone = false;
        while (!allCoresDone) {
            AscendC::DataCopy(scratch.statusTensor, scratch.colTensor, intriParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::GatherMask(scratch.gatherTensor, scratch.statusTensor, scratch.gatherTmpTensor,
                                true, mask, {1, static_cast<uint16_t>(coreCount), 1, 0}, rsvdCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(scratch.gatherTensor, scratch.gatherTensor, target, coreCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sum(scratch.sumTensor, scratch.gatherTensor, scratch.sumTmpTensor, sumParams);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            allCoresDone = scratch.sumTensor.GetValue(0) >= sumTarget;
            if (!allCoresDone) {
                SPIN_WAIT_CYCLES();
            }
        }
    }

    CATLASS_DEVICE
    __gm__ int32_t *Gmm2GroupMTable(__gm__ ElementGroupList *groupListGm)
    {
        uint64_t entries = (static_cast<uint64_t>(localExpertNum) * sizeof(int64_t) +
                            GROUP_LIST_REGION_ALIGN - 1) / GROUP_LIST_REGION_ALIGN * GROUP_LIST_REGION_ALIGN;
        return reinterpret_cast<__gm__ int32_t *>(
            reinterpret_cast<__gm__ uint8_t *>(groupListGm) + entries);
    }

    // The shared expert and the 24 routed experts have separate ready slots.
    CATLASS_DEVICE
    void NotifyGmm2QuantDone(uint32_t slotIdx, int64_t notifyUbOffset)
    {
        AscendC::LocalTensor<int32_t> notifyTensor =
            resource.ubBuf.template GetBufferByByte<int32_t>(notifyUbOffset);
        for (uint32_t field = 0; field < INT32_COUNT_PER_BLOCK; ++field) {
            notifyTensor.SetValue(field, 0);
        }
        notifyTensor.SetValue(0, 1);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<int32_t> slotTensor;
        slotTensor.SetGlobalBuffer((__gm__ int32_t *)(statusDataSpaceGm + NOTIFY_GMM2_SOFT_SYNC_OFFSET));
        AscendC::SetAtomicAdd<int32_t>();
        AscendC::DataCopy(slotTensor[slotIdx * NOTIFY_GMM2_SLOT_STRIDE], notifyTensor,
                          INT32_COUNT_PER_BLOCK);
        AscendC::SetAtomicNone();
    }

    CATLASS_DEVICE
    void RunSwigluQuantBlocks(BlockQuant<ArchTag> &blockQuant, uint32_t rows, uint32_t nOut,
                              uint32_t quantRowOnce, bool singleAiv, uint32_t coreIdx,
                              uint32_t &startCoreIdx)
    {
        MatrixCoord quantShape(rows, nOut);
        MatrixCoord quantBlockShape(
            (uint16_t)(singleAiv ? quantRowOnce : subBlockNum * quantRowOnce), nOut);
        Epilogue::Tile::EpilogueHorizontalTileSwizzle quantSwizzle(quantShape, quantBlockShape);
        uint32_t coreLoops = quantSwizzle.GetLoops();
        uint32_t startLoopIdx =
            ((coreIdx < startCoreIdx) ? (coreIdx + aiCoreGroupNum) : coreIdx) - startCoreIdx;
        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aiCoreGroupNum) {
            auto blockCoord = quantSwizzle.GetTileCoord(loopIdx);
            auto actualBlockShape = quantSwizzle.GetActualTileShape(blockCoord);
            blockQuant(quantBlockShape, blockCoord, actualBlockShape, singleAiv);
        }
        startCoreIdx = (startCoreIdx + coreLoops) % aiCoreGroupNum;
    }

    __aicore__ inline GM_ADDR GetWindStateAddrByRankId(int64_t rankId)
    {
        return window_.state(rankId) + dataState * WIN_STATE_OFFSET;
    }

    __aicore__ inline GM_ADDR GetWindAddrByRankId(int64_t rankId)
    {
        return window_.data(rankId) + winDataSizeOffset + rankId * OPT_RANK_OFFSET;
    }

    __aicore__ inline GM_ADDR GetCombineRecvBaseAddr()
    {
        uint32_t combineDataState = (dataState == 0) ? 1 : 0;
        uint64_t halfStride = static_cast<uint64_t>(epRankSize) * moeExpertNumPerRank * expertPerSizeOnWin;
        int64_t halfDelta = static_cast<int64_t>(combineDataState) - static_cast<int64_t>(dataState);
        return GetWindAddrByRankId(epRankId) + static_cast<int64_t>(halfDelta * halfStride);
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params)
    {
        moeExpertNumPerRank = params.moeExpertNumPerRank;
        localExpertNum = moeExpertNumPerRank;
        epRankSize = params.epRankSize;
        gmReserved_ = params.gmReserved;
        uint32_t coreNumPerGroup = recvCoreNum;
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);
        AscendC::GlobalTensor<ElementA> gmA;
        AscendC::GlobalTensor<ElementB> gmB;
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrWorkspace));
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(params.ptrGroupList);
        uint32_t currentM = 0;
        uint32_t startCoreIdx = 0;

        aicSetFunc = {statusDataSpaceGm + SOFT_SYNC_OFFSET, static_cast<uint8_t>(::fdm::GetBlockIdx()),
                      resource.ubBuf.template GetBufferByByte<int32_t>(180 * 1024)};
        int64_t gmGroupOffsetC = 0;

        {
            gmA.SetGlobalBuffer((__gm__ ElementA*)params.gmShareX1);
            gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrShareB);
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            currentM = params.bs;
            GemmCoord inGroupProblemShape{currentM, params.shareN, params.problemShape.k()};
            LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutB layoutB = params.layoutShareB;
            LayoutC layoutC = {currentM, params.shareN};
            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx = ((aicIdx < startCoreIdx) ? (aicIdx + aicNum) : aicIdx) - startCoreIdx;

            {
                AscendC::GlobalTensor<int32_t> shareQuantTokenStateTensor;
                uint32_t waitFlagCount = params.bs < shareQuantCoreNum ? params.bs : shareQuantCoreNum;
                shareQuantTokenStateTensor.SetGlobalBuffer((__gm__ int32_t*)(
                    statusDataSpaceGm + SHARE_QUANT_SOFT_SYNC_OFFSET));
                uint32_t expected = waitFlagCount * vToCFlag;
                WaitGroupTokenNumReady(shareQuantTokenStateTensor, expected);
            }

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                Callback callbackBeforeFixpipe{};
                Callback callbackAfterFixpipe = MakeCallback(&aicSetFunc);
                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                constexpr uint32_t panel = 64;
                static_assert(L1TileShape::N == 2 * panel && BlockMmad::DispatchPolicy::ASYNC);
                uint32_t col = blockCoord.n() * L1TileShape::N;
                const uint32_t projectionWidth = params.shareN / 2;
                // Native shared_w13 interleaves 64-col gate and 64-col up NZ panels; compute each 128-col
                // logical tile as two 64-col sub-tiles and fire the C->V callback only on the second half (i==1).
                uint32_t nzCol = 2 * (col % projectionWidth) + (col / projectionWidth) * panel;
                GemmCoord tile{actualBlockShape.m(), panel, actualBlockShape.k()};
                auto a = gmA[layoutA.GetOffset(offsetA)];
                for (uint32_t i = 0; i < 2; ++i) {
                    MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, nzCol + i * 2 * panel};
                    MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, col + i * panel};
                    blockMmad(a, layoutA, gmB[layoutB.GetOffset(offsetB)], layoutB, gmC[layoutC.GetOffset(offsetC)],
                              layoutC, tile, callbackBeforeFixpipe, i == 0 ? Callback{} : callbackAfterFixpipe);
                }
            }
            startCoreIdx = (startCoreIdx + coreLoops) % aicNum;
            gmGroupOffsetC += currentM * params.shareN;
        }
        gmA.SetGlobalBuffer(params.ptrA);
        {
            gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrB));
        }
        AscendC::GlobalTensor<int32_t> groupTokenNumStateTensor;
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        for (uint32_t groupIdx = 0; groupIdx < localExpertNum; ++groupIdx) {
            {
                {
                    groupTokenNumStateTensor.SetGlobalBuffer(
                        (__gm__ int32_t *)(statusDataSpaceGm + GROUP_TOKEN_NUM_OFFSET) + groupIdx * GROUP_INFO_SIZE);
                    uint32_t expected = coreNumPerGroup * vToCFlag;
                    WaitGroupTokenNumReady(groupTokenNumStateTensor, expected);
                    currentM = groupTokenNumStateTensor.GetValue(GROUP_TOKEN_COUNT);
                }
            }
            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
            LayoutA layoutA = params.layoutA.GetTileLayout(inGroupProblemShape.GetCoordMK());
            LayoutB layoutB = params.layoutB;
            LayoutC layoutC = {currentM, params.problemShape.n()};
            blockScheduler.Update(inGroupProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
            uint32_t coreLoops = blockScheduler.GetCoreLoops();
            uint32_t startLoopIdx = ((aicIdx < startCoreIdx) ? (aicIdx + aicNum) : aicIdx) - startCoreIdx;
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicNum) {
                GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);
                Callback callbackBeforeFixpipe{};
                Callback callbackAfterFixpipe = MakeCallback(&aicSetFunc);
                MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
                uint32_t col = blockCoord.n() * L1TileShape::N;
                const uint32_t projectionWidth = params.problemShape.n() / 2;
                // Model keeps routed W1 (gate) and W3 (up) in separate [24, 5120, 2304] NZ banks;
                // switch bank at col == 2304 so each bank uses the same per-expert offset `gmGroupOffsetB`.
                gmB.SetGlobalBuffer(col < projectionWidth ? params.ptrB : routedUp_);
                MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, col % projectionWidth};
                MatrixCoord offsetC{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
                int64_t gmOffsetA = layoutA.GetOffset(offsetA);
                int64_t gmOffsetB = layoutB.GetOffset(offsetB);
                int64_t gmOffsetC = layoutC.GetOffset(offsetC);

                blockMmad(gmA[gmGroupOffsetA + gmOffsetA], layoutA, gmB[gmGroupOffsetB + gmOffsetB], layoutB,
                          gmC[gmGroupOffsetC + gmOffsetC], layoutC, actualBlockShape, callbackBeforeFixpipe,
                          callbackAfterFixpipe);
            }
            gmGroupOffsetA += inGroupProblemShape.m() * inGroupProblemShape.k();
            gmGroupOffsetB += inGroupProblemShape.k() * (inGroupProblemShape.n() / 2);
            gmGroupOffsetC += inGroupProblemShape.m() * inGroupProblemShape.n();
            startCoreIdx = (startCoreIdx + coreLoops) % aicNum;
        }

        blockMmad.SynchronizeBlock();
    }

    CATLASS_DEVICE
    void CalExpandxIdx(int32_t dstExpertId, uint32_t tokenIndex, int32_t &curExpertCnt)
    {
        if (tokenIndex == 0U) {
            return;
        }
        AscendC::Duplicate<int32_t>(dstExpIdTensor_, dstExpertId, tokenIndex);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(subExpIdTensor_, expertIdsTensor_, dstExpIdTensor_, tokenIndex);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::LocalTensor<float> tmpFp32 = subExpIdTensor_.ReinterpretCast<float>();
        AscendC::LocalTensor<float> tmpoutFp32 = dstExpIdTensor_.ReinterpretCast<float>();
        AscendC::Abs(tmpoutFp32, tmpFp32, tokenIndex);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(subExpIdTensor_, dstExpIdTensor_, 1, tokenIndex);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(tmpoutFp32, tmpFp32, workLocalTensor_, tokenIndex);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        int32_t curOtherExpertCnt = dstExpIdTensor_(0);
        if (tokenIndex > curOtherExpertCnt) {
            curExpertCnt = tokenIndex - curOtherExpertCnt;
        }
    }

    CATLASS_DEVICE
    void CalAndSendTokenCount()
    {
        uint32_t totalExpertNum = moeExpertNum;
        uint32_t sendCountExpertNum = totalExpertNum / aivNum;
        uint32_t remainderRankNum = totalExpertNum % aivNum;
        uint32_t startExpertId = sendCountExpertNum * aivIdx;
        if (aivIdx < remainderRankNum) {
            sendCountExpertNum += 1;
            startExpertId += aivIdx;
        } else {
            startExpertId += remainderRankNum;
        }
        uint32_t endExpertId = startExpertId + sendCountExpertNum;
        if (startExpertId >= totalExpertNum || sendCountExpertNum == 0) {
            return;
        }

        AscendC::LocalTensor<int32_t> statusTensor_ = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        ubOffset += CEIL_UP(sendCountExpertNum * INT32_COUNT_PER_BLOCK * static_cast<int32_t>(sizeof(int32_t)));
        AscendC::Duplicate(statusTensor_, (int32_t)0, sendCountExpertNum * INT32_COUNT_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        if (state == 0) {
            for (uint32_t i = 0; i < sendCountExpertNum; ++i) {
                statusTensor_(i * INT32_COUNT_PER_BLOCK) = 0x3F800000;
            }
        }

        CalAndPublishExpertCounts(statusTensor_, startExpertId, endExpertId);
    }

    CATLASS_DEVICE
    void CountOwnedExperts(AscendC::LocalTensor<int32_t> &records, uint32_t first, uint32_t end)
    {
        const uint32_t n = expertIdsCnt;
        if (n == 0) {
            return;
        }
        const uint32_t lanes = CEIL(n, 64U) * 64U;
        const uint32_t maskBytes = CEIL_UP(lanes / 8U);
        auto routesF = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        auto idsF = resource.ubBuf.template GetBufferByByte<float>(ubOffset + lanes * sizeof(float));
        const int64_t masks = ubOffset + 2 * lanes * sizeof(float);
        auto lo = resource.ubBuf.template GetBufferByByte<uint8_t>(masks);
        auto hi = resource.ubBuf.template GetBufferByByte<uint8_t>(masks + maskBytes);
        auto keep = resource.ubBuf.template GetBufferByByte<uint16_t>(masks + 2 * maskBytes);

        if (lanes != n) {
            AscendC::Duplicate(routesF[lanes - 64], -1.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(routesF, expertIdsTensor_, AscendC::RoundMode::CAST_ROUND, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(lo, routesF, static_cast<float>(static_cast<int32_t>(first)), AscendC::CMPMODE::GE, lanes);
        AscendC::CompareScalar(hi, routesF, static_cast<float>(static_cast<int32_t>(end)), AscendC::CMPMODE::LT, lanes);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(keep, lo.template ReinterpretCast<uint16_t>(), hi.template ReinterpretCast<uint16_t>(), lanes / 16U);
        AscendC::Duplicate(idsF, -1.0f, lanes);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t hits = 0;
        AscendC::GatherMask(idsF, routesF, keep.template ReinterpretCast<uint32_t>(), true, n, {1, 1, 0, 0}, hits);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        if (hits == 0) {
            return;
        }
        const uint32_t hLanes = CEIL(static_cast<uint32_t>(hits), 64U) * 64U;

        for (uint32_t expertId = first; expertId < end; ++expertId) {
            AscendC::CompareScalar(lo, idsF, static_cast<float>(static_cast<int32_t>(expertId)),
                                   AscendC::CMPMODE::EQ, hLanes);
            AscendC::PipeBarrier<PIPE_V>();
            uint64_t count = 0;
            AscendC::GatherMask(routesF, idsF, lo.template ReinterpretCast<uint32_t>(), true,
                                static_cast<uint32_t>(hits), {1, 1, 0, 0}, count);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            records.SetValue((expertId - first) * INT32_COUNT_PER_BLOCK + 1, static_cast<int32_t>(count));
        }
    }

    CATLASS_DEVICE
    void CalAndPublishExpertCounts(AscendC::LocalTensor<int32_t> &statusTensor_, uint32_t startExpertId,
                                   uint32_t endExpertId)
    {
        CountOwnedExperts(statusTensor_, startExpertId, endExpertId);
        uint32_t dstStrideBlocks = epRankSize * (stateOffset / UB_BLOCK_SIZE) - 1;
        AscendC::GlobalTensor<int32_t> rankGMTensor;
        for (uint32_t curExpertId = startExpertId; curExpertId < endExpertId;) {
            uint32_t dstRankId = curExpertId;
            uint32_t offset = stateOffset * epRankId;
            uint32_t segNum = 1;
            if (moeExpertNumPerRank > 1) {
                uint32_t localExpertId = curExpertId % moeExpertNumPerRank;
                dstRankId = curExpertId / moeExpertNumPerRank;
                offset = (epRankId + localExpertId * epRankSize) * stateOffset;
                uint32_t leftInRank = moeExpertNumPerRank - localExpertId;
                uint32_t remainingExpertNum = endExpertId - curExpertId;
                segNum = remainingExpertNum < leftInRank ? remainingExpertNum : leftInRank;
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            GM_ADDR rankGM = (__gm__ uint8_t *)(GetWindStateAddrByRankId(dstRankId) + offset);
            rankGMTensor.SetGlobalBuffer((__gm__ int32_t *)rankGM);
            if (segNum == 1) {
                AscendC::DataCopy<int32_t>(rankGMTensor,
                                           statusTensor_[(curExpertId - startExpertId) * INT32_COUNT_PER_BLOCK],
                                           INT32_COUNT_PER_BLOCK);
            } else {
                AscendC::DataCopyParams cntParams{static_cast<uint16_t>(segNum), 1U, 0,
                                                  static_cast<uint16_t>(dstStrideBlocks)};
                AscendC::DataCopy<int32_t>(rankGMTensor,
                                           statusTensor_[(curExpertId - startExpertId) * INT32_COUNT_PER_BLOCK],
                                           cntParams);
            }
            curExpertId += segNum;
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }

    CATLASS_DEVICE void PrepareAndSendTokenCount(GM_ADDR gmExpertIds)
    {
        ubOffset = 0;
        expertIdsCnt = activeMaskBsCnt * axisK;
        AscendC::GlobalTensor<int32_t> expertIdsGMTensor_;
        expertIdsGMTensor_.SetGlobalBuffer((__gm__ int32_t *)gmExpertIds);
        expertIdsTensor_ = (resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset));
        ubOffset += CEIL_UP(expertIdsCnt * sizeof(int32_t));
        dstExpIdTensor_ = (resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset));
        subExpIdTensor_ = (resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset));
        workLocalTensor_ = (resource.ubBuf.template GetBufferByByte<float>(ubOffset));
        ubOffset += CEIL_UP(expertIdsCnt * sizeof(int32_t));

        AscendC::DataCopyExtParams expertIdsCntParams = {1U, static_cast<uint32_t>(expertIdsCnt * sizeof(uint32_t)),
                                                         0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> copyPadParams{false, 0U, 0U, 0U};
        if (expertIdsCnt != 0) {
            AscendC::DataCopyPad(expertIdsTensor_, expertIdsGMTensor_, expertIdsCntParams, copyPadParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        }

        CalAndSendTokenCount();
    }

    CATLASS_DEVICE
    void SpreadTokenToBlocks(AscendC::LocalTensor<int8_t> &yBlocks, AscendC::LocalTensor<int8_t> &yDense)
    {
        AscendC::LocalTensor<int32_t> dstInt32 = yBlocks.template ReinterpretCast<int32_t>();
        AscendC::LocalTensor<int32_t> srcInt32 = yDense.template ReinterpretCast<int32_t>();
        AscendC::CopyRepeatParams spreadParams(1, 1,
                                               static_cast<uint16_t>(SPLIT_BLOCK_SIZE_INTS /
                                                                     INT32_COUNT_PER_BLOCK),
                                               static_cast<uint16_t>(SPLIT_BLOCK_DATA_INTS /
                                                                     INT32_COUNT_PER_BLOCK));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Copy(dstInt32, srcInt32, static_cast<uint64_t>(SPLIT_COPY_HEAD_INTS),
                      static_cast<uint8_t>(blockCntPerToken), spreadParams);
        AscendC::Copy(dstInt32[SPLIT_COPY_HEAD_INTS], srcInt32[SPLIT_COPY_HEAD_INTS],
                      static_cast<uint64_t>(SPLIT_COPY_TAIL_INTS),
                      static_cast<uint8_t>(blockCntPerToken), spreadParams);
    }

    CATLASS_DEVICE void QuantTokenFp32(AscendC::LocalTensor<int8_t> &yInt8Tensor, int32_t syncFlag,
                                       float routeWeight = 1.0f)
    {
        AscendC::LocalTensor<int32_t> ytmpInt32Tensor = xFp32TmpTensor_.template ReinterpretCast<int32_t>();
        AscendC::LocalTensor<half> yHalfTensor = xFp32TmpTensor_.template ReinterpretCast<half>();
        AscendC::LocalTensor<float> yFp32Tensor = yInt8Tensor.template ReinterpretCast<float>();
        AscendC::Abs(xFp32AbsTensor_, xFp32TmpTensor_, tokenLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(xRowMaxTensor_, xFp32AbsTensor_, xFp32AbsTensor_, tokenLength, false);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(syncFlag);
        const float peak = xRowMaxTensor_.GetValue(0);
        const float dynamicQuantScale = 127.0f / (peak < 127.0e-30f ? 127.0e-30f : peak);
        // Packed Dispatch record (11 * 480 = 5280 B payload): bytes [0, 5120) INT8 activations,
        // byte 5120 (float[1280]) dequantScale, byte 5152 (float[1288], 32B-aligned for DataCopyPad) routeWeight.
        yFp32Tensor.SetValue(tokenLength / sizeof(float) + 8, routeWeight);
        yFp32Tensor.SetValue(tokenLength / sizeof(float), float(1.0) / dynamicQuantScale);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(syncFlag);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Muls(xFp32TmpTensor_, xFp32TmpTensor_, dynamicQuantScale, tokenLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ytmpInt32Tensor, xFp32TmpTensor_, AscendC::RoundMode::CAST_RINT, tokenLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yHalfTensor, ytmpInt32Tensor, AscendC::RoundMode::CAST_ROUND, tokenLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yInt8Tensor, yHalfTensor, AscendC::RoundMode::CAST_TRUNC, tokenLength);
    }

    CATLASS_DEVICE void QuantToken(AscendC::LocalTensor<XType> &xInTensor, AscendC::LocalTensor<int8_t> &yInt8Tensor,
                                   int32_t syncFlag = 0)
    {
        AscendC::Cast(xFp32TmpTensor_, xInTensor, AscendC::RoundMode::CAST_NONE, tokenLength);
        AscendC::PipeBarrier<PIPE_V>();
        QuantTokenFp32(yInt8Tensor, syncFlag);
    }

    // Send INT8 rows, activation scales and routing weights to the owning ranks.
    CATLASS_DEVICE void SendToMoeExprt(GM_ADDR gmX, GM_ADDR gmExpandIdx)
    {
        uint32_t sendTokenNum = expertIdsCnt / sendToMoeAivNum;
        uint32_t remainderTokenNum = expertIdsCnt % sendToMoeAivNum;
        uint32_t startTokenId = sendTokenNum * sendCoreIdx;
        if (sendCoreIdx < remainderTokenNum) {
            sendTokenNum += 1;
            startTokenId += sendCoreIdx;
        } else {
            startTokenId += remainderTokenNum;
        }
        uint32_t endTokenId = startTokenId + sendTokenNum;
        if (startTokenId >= expertIdsCnt) {
            return;
        }
        auto routeWeights = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += CEIL_UP(expertIdsCnt * sizeof(float));
        AscendC::GlobalTensor<float> routeGM;
        routeGM.SetGlobalBuffer(window_.weights);
        AscendC::DataCopyExtParams routeCopy{1U, expertIdsCnt * 4U, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<float> routePad{false, 0U, 0U, 0U};
        AscendC::DataCopyPad(routeWeights, routeGM, routeCopy, routePad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::LocalTensor<int32_t> expertCountTensor = (resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset));
        ubOffset += CEIL_UP(expertIdsCnt * sizeof(int32_t));
        AscendC::Duplicate(expertCountTensor, (int32_t)0, expertIdsCnt);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(1);
        AscendC::LocalTensor<XType> xInTensor[BUFFER_NUM];
        AscendC::LocalTensor<float> yFp32Tensor[BUFFER_NUM];
        AscendC::GlobalTensor<XType> srcWinGMTensor;
        srcWinGMTensor.SetGlobalBuffer((__gm__ XType *)gmX);
        xInTensor[0] = resource.ubBuf.template GetBufferByByte<XType>(ubOffset);
        ubOffset += CEIL_UP(tokenLength * sizeof(XType));
        xInTensor[1] = resource.ubBuf.template GetBufferByByte<XType>(ubOffset);
        ubOffset += CEIL_UP(tokenLength * sizeof(XType));
        xFp32TmpTensor_ = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += CEIL_UP(tokenLength * sizeof(float));
        xFp32AbsTensor_ = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += CEIL_UP(tokenLength * sizeof(float));
        xRowMaxTensor_ = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += CEIL_UP(UB_BLOCK_SIZE);
        AscendC::LocalTensor<int8_t> yDenseTensor;
        if (CEIL_UP(tokenLength * sizeof(float)) >= denseTokenBytes) {
            yDenseTensor = xFp32AbsTensor_.template ReinterpretCast<int8_t>();
        } else {
            yDenseTensor = resource.ubBuf.template GetBufferByByte<int8_t>(ubOffset);
            ubOffset += CEIL_UP(denseTokenBytes);
        }

        const uint32_t combineSentinelBlocks = tokenLength / CombineDataAsFlag::BLOCK_ELEMS;
        const uint32_t combineSentinelBytes = combineSentinelBlocks * CombineDataAsFlag::TAIL_BYTES;
        AscendC::LocalTensor<int32_t> combineSentinel = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        ubOffset += CEIL_UP(combineSentinelBytes);
        int32_t outBufferNum = (UB_SIZE - ubOffset) / hCommuSize;
        if (outBufferNum > MAX_OUT_BUFFER_NUM) {
            outBufferNum = MAX_OUT_BUFFER_NUM;
        }
        AscendC::LocalTensor<int8_t> yInt8Tensor[MAX_OUT_BUFFER_NUM];
        for (int i = 0; i < outBufferNum; ++i) {
            yInt8Tensor[i] = resource.ubBuf.template GetBufferByByte<int8_t>(ubOffset);
            ubOffset += CEIL_UP(hCommuSize);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(i);
        }

        for (int i = 0; i < outBufferNum; ++i) {
            AscendC::Duplicate<float>(yInt8Tensor[i].template ReinterpretCast<float>(), 1.0f,
                                      hCommuSize / sizeof(float));
        }
        AscendC::Duplicate<int32_t>(combineSentinel, CombineDataAsFlag::SENTINEL_FLAG,
                                    combineSentinelBytes / sizeof(int32_t));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<int8_t> dstWinGMTensor;
        GM_ADDR combineRecvBase = GetCombineRecvBaseAddr();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        uint32_t sendValidTokenIndex = 0;
        for (uint32_t tokenIndex = startTokenId; tokenIndex < endTokenId; ++tokenIndex) {
            int32_t dstExpertId = expertIdsTensor_(tokenIndex);
            if (dstExpertId < 0) {
                continue;
            }
            int32_t curExpertCnt = 0;
            CalExpandxIdx(dstExpertId, tokenIndex, curExpertCnt);
            expertCountTensor(tokenIndex - startTokenId) = curExpertCnt;

            {
                GM_ADDR tailAddr = combineRecvBase +
                                   static_cast<uint64_t>(dstExpertId) * expertPerSizeOnWin +
                                   static_cast<uint64_t>(curExpertCnt) * tokenLength * sizeof(XType) +
                                   CombineDataAsFlag::TAIL_OFFSET;
                AscendC::GlobalTensor<int32_t> tailGM;
                tailGM.SetGlobalBuffer((__gm__ int32_t *)tailAddr);

                AscendC::DataCopyParams tailParams{
                    static_cast<uint16_t>(combineSentinelBlocks), 1U, 0U,
                    static_cast<uint16_t>(CombineDataAsFlag::BLOCK_BYTES / UB_BLOCK_SIZE - 1)};
                AscendC::DataCopy(tailGM, combineSentinel, tailParams);
            }
        }
        for (uint32_t sendGroupIndex = 0; sendGroupIndex < moeExpertNumPerRank; ++sendGroupIndex) {
            for (uint32_t tokenIndex = startTokenId; tokenIndex < endTokenId; ++tokenIndex) {
                int32_t dstExpertId = expertIdsTensor_(tokenIndex);
                if (dstExpertId < 0) {
                    continue;
                }

                if ((dstExpertId % moeExpertNumPerRank) != sendGroupIndex) {
                    continue;
                }
                uint32_t index = (sendValidTokenIndex & 1) ? 0 : 1;
                int32_t eventId = (sendValidTokenIndex & 1) ? 0 : 1;
                uint32_t outIndex = sendValidTokenIndex % outBufferNum;
                int32_t outEventId = sendValidTokenIndex % outBufferNum;
                sendValidTokenIndex += 1;
                int32_t curExpertCnt = expertCountTensor(tokenIndex - startTokenId);
                uint32_t tempRankId = dstExpertId / moeExpertNumPerRank;
                GM_ADDR rankGM = (__gm__ uint8_t *)(
                    GetWindAddrByRankId(tempRankId) +
                    (expertPerSizeOnWin * (epRankId * moeExpertNumPerRank + dstExpertId % moeExpertNumPerRank)) +
                    hCommuSize * curExpertCnt);
                dstWinGMTensor.SetGlobalBuffer((__gm__ int8_t *)rankGM);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventId);
                const uint32_t srcRow = tokenIndex / axisK;
                AscendC::DataCopy(xInTensor[index], srcWinGMTensor[srcRow * tokenLength], tokenLength);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outEventId);
                AscendC::Cast(xFp32TmpTensor_, xInTensor[index], AscendC::RoundMode::CAST_NONE, tokenLength);
                AscendC::PipeBarrier<PIPE_V>();
                QuantTokenFp32(yDenseTensor, outEventId, routeWeights.GetValue(tokenIndex));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventId);
                SpreadTokenToBlocks(yInt8Tensor[outIndex], yDenseTensor);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outEventId);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(outEventId);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outEventId);
                AscendC::DataCopy(dstWinGMTensor, yInt8Tensor[outIndex], axisHCommu);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outEventId);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(outEventId);
            }
        }
        for (int i = 0; i < outBufferNum; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(i);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::GlobalTensor<int32_t> expandIdxGMTensor;
        expandIdxGMTensor.SetGlobalBuffer((__gm__ int32_t *)gmExpandIdx + startTokenId);
        AscendC::DataCopyExtParams expertIdsCntParams = {1U, static_cast<uint32_t>(sendTokenNum * sizeof(uint32_t)),
                                                         0U, 0U, 0U};
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyPad(expandIdxGMTensor, expertCountTensor, expertIdsCntParams);
    }

    CATLASS_DEVICE void SendCoreFunc(GM_ADDR gmX, GM_ADDR gmExpertIds, GM_ADDR gmX1, GM_ADDR gmX1Scale,
                                     GM_ADDR gmExpandIdx)
    {
        sendToMoeAivNum = sendCoreNum;
        AscendC::SetDeqScale((half)1.000000e+00f);
        SendToMoeExprt(gmX, gmExpandIdx);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE void shareQuantCoreFunc(GM_ADDR gmX, GM_ADDR gmShareX1Token, GM_ADDR gmShareX1Scale)
    {
        int64_t subUbOffset = 0;
        uint32_t quantTokenPerCore = axisBS / shareQuantCoreNum;
        uint32_t remainTokenNum = axisBS % shareQuantCoreNum;
        uint32_t startTokenId = quantTokenPerCore * shareQuantCoreIdx;
        if (shareQuantCoreIdx < remainTokenNum) {
            quantTokenPerCore += 1;
            startTokenId += shareQuantCoreIdx;
        } else {
            startTokenId += remainTokenNum;
        }
        uint32_t endTokenId = startTokenId + quantTokenPerCore;
        if (startTokenId >= axisBS) {
            return;
        }
        AscendC::SetDeqScale(static_cast<half>(1.0));
        AscendC::GlobalTensor<XType> srcXGMTensor;
        srcXGMTensor.SetGlobalBuffer((__gm__ XType*)gmX);
        AscendC::GlobalTensor<int8_t> dstXInt8GMTensor;
        dstXInt8GMTensor.SetGlobalBuffer((__gm__ int8_t*)gmShareX1Token);
        AscendC::GlobalTensor<float> dstXScaleGMTensor;
        dstXScaleGMTensor.SetGlobalBuffer((__gm__ float *)gmShareX1Scale);
        AscendC::LocalTensor<XType> xInTensor[BUFFER_NUM];
        xInTensor[0] = resource.ubBuf.template GetBufferByByte<XType>(subUbOffset);
        subUbOffset += CEIL_UP(tokenLength * sizeof(XType));
        xInTensor[1] = resource.ubBuf.template GetBufferByByte<XType>(subUbOffset);
        subUbOffset += CEIL_UP(tokenLength * sizeof(XType));
        xFp32TmpTensor_ = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(tokenLength * sizeof(float));
        xFp32AbsTensor_ = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(tokenLength * sizeof(float));
        xRowMaxTensor_ = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(UB_BLOCK_SIZE);
        int32_t outBufferNum = (UB_SIZE - subUbOffset) / hCommuSize;
        if (outBufferNum > MAX_OUT_BUFFER_NUM) {
            outBufferNum = MAX_OUT_BUFFER_NUM;
        }
        AscendC::LocalTensor<int8_t> yInt8Tensor[MAX_OUT_BUFFER_NUM];
        AscendC::LocalTensor<float> yFp32Tensor[MAX_OUT_BUFFER_NUM];
        for (int i = 0; i < outBufferNum; ++i) {
            yInt8Tensor[i] = resource.ubBuf.template GetBufferByByte<int8_t>(subUbOffset);
            yFp32Tensor[i] = yInt8Tensor[i].template ReinterpretCast<float>();
            subUbOffset += CEIL_UP(hCommuSize);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(i);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::DataCopyExtParams dataCopyParamsFloat = {1U, sizeof(float), 0U, 0U, 0U};
        for (uint32_t tokenIndex = startTokenId; tokenIndex < endTokenId; ++tokenIndex) {
            uint32_t index = (tokenIndex & 1) ? 0 : 1;
            int32_t eventId = (tokenIndex & 1) ? 0 : 1;
            uint32_t outIndex = tokenIndex % outBufferNum;
            int32_t outEventId = tokenIndex % outBufferNum;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventId);
            AscendC::DataCopy(xInTensor[index], srcXGMTensor[tokenIndex * tokenLength], tokenLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outEventId);
            QuantToken(xInTensor[index], yInt8Tensor[outIndex], outEventId);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventId);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outEventId);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(outEventId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outEventId);
            AscendC::DataCopy(dstXInt8GMTensor[tokenIndex * tokenLength], yInt8Tensor[outIndex], tokenLength);
            AscendC::DataCopyPad(
                dstXScaleGMTensor[tokenIndex], yFp32Tensor[outIndex][tokenLength / sizeof(float)], dataCopyParamsFloat);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outEventId);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(outEventId);
        }
        for (int i = 0; i < outBufferNum; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(i);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::LocalTensor<int32_t> tmpLocalTensor = resource.ubBuf.template GetBufferByByte<int32_t>(subUbOffset);
        subUbOffset += CEIL_UP(UB_BLOCK_SIZE);
        tmpLocalTensor.SetValue(CV_FLAG_INDEX, vToCFlag);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<int32_t> shareQuantTokenStateTensor;
        shareQuantTokenStateTensor.SetGlobalBuffer(
            (__gm__ int32_t*)(statusDataSpaceGm + SHARE_QUANT_SOFT_SYNC_OFFSET));
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::SetAtomicAdd<int32_t>();
        AscendC::DataCopy(shareQuantTokenStateTensor, tmpLocalTensor, INT32_COUNT_PER_BLOCK);
        AscendC::SetAtomicNone();
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // EP16 owns 24 experts per rank, above the 16-group split-prefix limit.
    CATLASS_DEVICE
    void RecvCountLegacy(int64_t ubOffset)
    {
        auto status = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        AscendC::GlobalTensor<int32_t> windowStatus;
        windowStatus.SetGlobalBuffer((__gm__ int32_t *)GetWindStateAddrByRankId(epRankId));
        const AscendC::DataCopyParams copyParams{static_cast<uint16_t>(expertCntUp), 1U,
            static_cast<uint16_t>(stateOffset / UB_BLOCK_SIZE - 1), 0U};
        const int32_t expectedFlag = state == 0 ? 0x3F800000 : 0;
        uint32_t readyPrefix = 0;

        while (readyPrefix < expertCntUp) {
            AscendC::DataCopy(status, windowStatus, copyParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            for (readyPrefix = 0; readyPrefix < expertCntUp; ++readyPrefix) {
                if (status.GetValue(readyPrefix * INT32_COUNT_PER_BLOCK) != expectedFlag) {
                    break;
                }
            }
            if (readyPrefix < expertCntUp) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
                SPIN_WAIT_CYCLES();
            }
        }
    }

    __aicore__ inline uint32_t PrefixGroupStride() const
    {
        return (epRankSize + INT32_COUNT_PER_BLOCK - 1) / INT32_COUNT_PER_BLOCK * INT32_COUNT_PER_BLOCK;
    }

    __aicore__ inline uint32_t PrefixIndex(uint32_t index) const
    {
        return (index / epRankSize) * PrefixGroupStride() + index % epRankSize;
    }

    CATLASS_DEVICE
    void GetCumSumLegacy(AscendC::LocalTensor<int32_t> &tokenPrefix, int64_t ubOffset)
    {
        auto statusTensor = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
        int32_t tokenCount = 0;
        for (uint32_t index = 0; index < expertCntUp; ++index) {
            tokenCount += statusTensor.GetValue(index * INT32_COUNT_PER_BLOCK + 1);
            tokenPrefix.SetValue(PrefixIndex(index), tokenCount);
        }
    }

    __aicore__ inline uint32_t PrefixCopyInts() const
    {
        return (RECV_PREFIX_DATA_INDEX + epRankSize + INT32_COUNT_PER_BLOCK - 1) /
               INT32_COUNT_PER_BLOCK * INT32_COUNT_PER_BLOCK;
    }

    __aicore__ inline uint32_t PrefixReplicateBytes() const
    {
        return recvCoreNum * PrefixCopyInts() * static_cast<uint32_t>(sizeof(int32_t));
    }

    __aicore__ inline int64_t PrefixRecordBytes() const
    {
        return static_cast<int64_t>(PrefixCopyInts()) * static_cast<int64_t>(sizeof(int32_t));
    }

    __aicore__ inline int64_t PrefixExtraRecordBytes() const
    {
        int64_t heads = CEIL_UP(static_cast<int64_t>(expertCntUp) * UB_BLOCK_SIZE);
        int64_t recordInGap = static_cast<int64_t>(epRankSize) * UB_BLOCK_SIZE;
        return (recordInGap + PrefixRecordBytes() <= heads) ? 0 : PrefixRecordBytes();
    }

    __aicore__ inline int64_t RecvTokenUbBytes() const
    {
        int64_t cursor = CEIL_UP(static_cast<int64_t>(epRankSize) * sizeof(int32_t));
        int64_t payload = 2 * CEIL_UP(static_cast<int64_t>(blockCntPerToken) * SPLIT_BLOCK_DATA_SIZE);
        int64_t flags = CEIL_UP(static_cast<int64_t>(blockCntPerToken) * UB_BLOCK_SIZE);
        int64_t gathered = CEIL_UP(static_cast<int64_t>(blockCntPerToken) * sizeof(float));
        return cursor + payload + flags + gathered + CEIL_UP(UB_BLOCK_SIZE) + CEIL_UP(UB_BLOCK_SIZE * 8) +
               CEIL_UP(UB_BLOCK_SIZE);
    }

    CATLASS_DEVICE
    void InitRecvRankCursor(AscendC::LocalTensor<int32_t> &rankCursor,
                            AscendC::LocalTensor<int32_t> &tokenPrefix, uint32_t startRankId,
                            uint32_t startTokenIdx, uint32_t endTokenIdx)
    {
        for (uint32_t rank = 0; rank < epRankSize; ++rank) {
            uint32_t index = startRankId + rank;
            uint32_t bucketBegin = index == 0 ? 0 : tokenPrefix.GetValue(PrefixIndex(index - 1));
            uint32_t bucketEnd = tokenPrefix.GetValue(PrefixIndex(index));
            uint32_t begin = startTokenIdx > bucketBegin ? startTokenIdx : bucketBegin;
            uint32_t end = endTokenIdx < bucketEnd ? endTokenIdx : bucketEnd;
            rankCursor.SetValue(rank, begin < end ? begin - bucketBegin : bucketEnd - bucketBegin);
        }
    }

    CATLASS_DEVICE
    bool TokenBlocksReady(GM_ADDR tokAddr, AscendC::LocalTensor<float> &flagBuf,
                          AscendC::LocalTensor<float> &gatherBuf,
                          AscendC::LocalTensor<uint32_t> &flagPattern,
                          AscendC::LocalTensor<float> &reduceWork, AscendC::LocalTensor<float> &sumOut)
    {
        AscendC::GlobalTensor<float> flagGlobal;
        flagGlobal.SetGlobalBuffer((__gm__ float *)(tokAddr + SPLIT_BLOCK_DATA_SIZE));

        AscendC::DataCopyParams flagParams{static_cast<uint16_t>(blockCntPerToken), 1U,
                                           static_cast<uint16_t>(SPLIT_BLOCK_DATA_INTS / INT32_COUNT_PER_BLOCK),
                                           0U};
        AscendC::DataCopy(flagBuf, flagGlobal, flagParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        uint64_t rsvdCnt = 0;
        AscendC::GatherMask(gatherBuf, flagBuf, flagPattern, true, 1,
                            {1, static_cast<uint16_t>(blockCntPerToken), 1, 0}, rsvdCnt);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum(sumOut, gatherBuf, reduceWork, static_cast<int32_t>(blockCntPerToken));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        float arrived = sumOut.GetValue(0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        return arrived == blockFlagSum;
    }

    CATLASS_DEVICE
    void LayoutRecvTokenScratch(int64_t ubOffset, AscendC::LocalTensor<int32_t> &rankCursor,
                                AscendC::LocalTensor<int8_t> (&dataBuf)[BUFFER_NUM],
                                AscendC::LocalTensor<float> &flagBuf, AscendC::LocalTensor<float> &gatherBuf,
                                AscendC::LocalTensor<uint32_t> &flagPattern, AscendC::LocalTensor<float> &reduceWork,
                                AscendC::LocalTensor<float> &sumOut)
    {
        int64_t subUbOffset = ubOffset;
        rankCursor = resource.ubBuf.template GetBufferByByte<int32_t>(subUbOffset);
        subUbOffset += CEIL_UP(epRankSize * sizeof(int32_t));
        for (int32_t bufIdx = 0; bufIdx < BUFFER_NUM; ++bufIdx) {
            dataBuf[bufIdx] = resource.ubBuf.template GetBufferByByte<int8_t>(subUbOffset);
            subUbOffset += CEIL_UP(blockCntPerToken * SPLIT_BLOCK_DATA_SIZE);
        }

        flagBuf = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(blockCntPerToken * UB_BLOCK_SIZE);
        gatherBuf = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(blockCntPerToken * sizeof(float));
        flagPattern = resource.ubBuf.template GetBufferByByte<uint32_t>(subUbOffset);
        subUbOffset += CEIL_UP(UB_BLOCK_SIZE);
        reduceWork = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(UB_BLOCK_SIZE * 8);
        sumOut = resource.ubBuf.template GetBufferByByte<float>(subUbOffset);
    }

    CATLASS_DEVICE
    bool RecvReadyRanks(GM_ADDR gmX1, uint32_t groupId, uint32_t startRankId, uint32_t endTokenIdx,
                        uint32_t &curRecvTokenCount, AscendC::LocalTensor<int32_t> &rankCursor,
                        AscendC::LocalTensor<int32_t> &tokenPrefix,
                        AscendC::LocalTensor<int8_t> (&dataBuf)[BUFFER_NUM],
                        AscendC::LocalTensor<float> &flagBuf, AscendC::LocalTensor<float> &gatherBuf,
                        AscendC::LocalTensor<uint32_t> &flagPattern, AscendC::LocalTensor<float> &reduceWork,
                        AscendC::LocalTensor<float> &sumOut, AscendC::GlobalTensor<int8_t> &tokGlobal,
                        AscendC::GlobalTensor<int8_t> &expandXOutGlobal,
                        AscendC::GlobalTensor<float> &scaleOut, AscendC::DataCopyExtParams &scaleParams,
                        AscendC::DataCopyParams &payloadParams)
    {
        bool progressed = false;
        for (uint32_t rank = 0; rank < epRankSize; ++rank) {
            uint32_t index = startRankId + rank;
            uint32_t bucketBegin = index == 0 ? 0 : tokenPrefix.GetValue(PrefixIndex(index - 1));
            uint32_t bucketEnd = tokenPrefix.GetValue(PrefixIndex(index));
            uint32_t end = endTokenIdx < bucketEnd ? endTokenIdx : bucketEnd;
            uint32_t ordinalEnd = end > bucketBegin ? end - bucketBegin : 0;
            uint32_t winOffset = rank * moeExpertNumPerRank + groupId;
            GM_ADDR wAddr = (__gm__ uint8_t *)GetWindAddrByRankId(epRankId) + winOffset * expertPerSizeOnWin;
            for (uint32_t j = static_cast<uint32_t>(rankCursor.GetValue(rank)); j < ordinalEnd; ++j) {
                GM_ADDR tokAddr = wAddr + j * hCommuSize;
                if (!TokenBlocksReady(tokAddr, flagBuf, gatherBuf, flagPattern, reduceWork, sumOut)) {
                    break;
                }
                uint32_t outputRow = bucketBegin + j;
                uint32_t bufIdx = curRecvTokenCount & 1U;
                auto dense = dataBuf[bufIdx];
                auto denseFp32 = dense.template ReinterpretCast<float>();
                expandXOutGlobal.SetGlobalBuffer((__gm__ int8_t *)gmX1 + outputRow * tokenLength, tokenLength);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(bufIdx);
                tokGlobal.SetGlobalBuffer((__gm__ int8_t *)tokAddr);
                AscendC::DataCopy(dense, tokGlobal, payloadParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(bufIdx);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(bufIdx);
                // Unpack dequantScale (byte 5120) and 32B-aligned routeWeight (byte 5152) from the Dispatch record.
                AscendC::DataCopyPad(scaleOut[outputRow], denseFp32[tokenLength / sizeof(float)], scaleParams);
                AscendC::GlobalTensor<float> routeOut;
                routeOut.SetGlobalBuffer(window_.receivedWeights());
                AscendC::DataCopyPad(routeOut[outputRow], denseFp32[tokenLength / sizeof(float) + 8], scaleParams);
                AscendC::DataCopy(expandXOutGlobal, dense, tokenLength);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(bufIdx);
                rankCursor.SetValue(rank, j + 1);
                ++curRecvTokenCount;
                progressed = true;
            }
        }
        return progressed;
    }

    CATLASS_DEVICE
    void GetRecvAssignment(uint32_t expertStart, uint32_t expertEnd, uint32_t startCoreIdx,
                           uint32_t &startTokenIdx, uint32_t &coreTokenCount)
    {
        uint32_t currentM = expertEnd - expertStart;
        uint32_t logicalCoreIdx = (recvCoreIdx + recvCoreNum - startCoreIdx) % recvCoreNum;
        uint32_t tokensPerCore = currentM / recvCoreNum;
        uint32_t remainder = currentM % recvCoreNum;
        startTokenIdx = expertStart + logicalCoreIdx * tokensPerCore +
                        (logicalCoreIdx < remainder ? logicalCoreIdx : remainder);
        coreTokenCount = tokensPerCore + (logicalCoreIdx < remainder ? 1 : 0);
    }

    CATLASS_DEVICE
    void ClearRecvTokenFlags(AscendC::LocalTensor<int32_t> &tokenPrefix, int64_t ubOffset)
    {
        int64_t flagOffset = ubOffset + CEIL_UP(epRankSize * sizeof(int32_t)) +
                             BUFFER_NUM * CEIL_UP(blockCntPerToken * SPLIT_BLOCK_DATA_SIZE);
        auto zeros = resource.ubBuf.template GetBufferByByte<float>(flagOffset);
        AscendC::Duplicate<float>(zeros, 0.0f, blockCntPerToken * UB_BLOCK_SIZE / sizeof(float));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopyParams clearParams{static_cast<uint16_t>(blockCntPerToken), 1U, 0U,
                                             static_cast<uint16_t>(SPLIT_BLOCK_DATA_SIZE / UB_BLOCK_SIZE)};
        AscendC::GlobalTensor<float> flags;
        uint32_t expertStart = 0;
        uint32_t startCoreIdx = 0;
        for (uint32_t groupId = 0; groupId < localExpertNum; ++groupId) {
            uint32_t expertEnd = static_cast<uint32_t>(
                tokenPrefix.GetValue(PrefixIndex((groupId + 1) * epRankSize - 1)));
            uint32_t startTokenIdx;
            uint32_t coreTokenCount;
            GetRecvAssignment(expertStart, expertEnd, startCoreIdx, startTokenIdx, coreTokenCount);
            uint32_t endTokenIdx = startTokenIdx + coreTokenCount;
            for (uint32_t rank = 0; rank < epRankSize; ++rank) {
                uint32_t index = groupId * epRankSize + rank;
                uint32_t bucketBegin = index == 0 ? 0
                    : static_cast<uint32_t>(tokenPrefix.GetValue(PrefixIndex(index - 1)));
                uint32_t bucketEnd = static_cast<uint32_t>(tokenPrefix.GetValue(PrefixIndex(index)));
                uint32_t begin = startTokenIdx > bucketBegin ? startTokenIdx : bucketBegin;
                uint32_t end = endTokenIdx < bucketEnd ? endTokenIdx : bucketEnd;
                if (begin >= end) {
                    continue;
                }
                uint32_t winOffset = rank * moeExpertNumPerRank + groupId;
                GM_ADDR wAddr = GetWindAddrByRankId(epRankId) + winOffset * expertPerSizeOnWin;
                for (uint32_t j = begin - bucketBegin; j < end - bucketBegin; ++j) {
                    flags.SetGlobalBuffer((__gm__ float *)(wAddr + j * hCommuSize + SPLIT_BLOCK_DATA_SIZE));
                    AscendC::DataCopy(flags, zeros, clearParams);
                }
            }
            startCoreIdx = (startCoreIdx + expertEnd - expertStart) % recvCoreNum;
            expertStart = expertEnd;
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
    }

    CATLASS_DEVICE
    void RecvToken(GM_ADDR gmX1, GM_ADDR gmX1Scale, uint32_t groupId, uint32_t startTokenIdx,
                   uint32_t coreTokenCount, AscendC::LocalTensor<int32_t> &tokenPrefix, int64_t ubOffset)
    {
        AscendC::LocalTensor<int32_t> rankCursor;
        AscendC::LocalTensor<int8_t> dataBuf[BUFFER_NUM];
        AscendC::LocalTensor<float> flagBuf;
        AscendC::LocalTensor<float> gatherBuf;
        AscendC::LocalTensor<uint32_t> flagPattern;
        AscendC::LocalTensor<float> reduceWork;
        AscendC::LocalTensor<float> sumOut;
        LayoutRecvTokenScratch(ubOffset, rankCursor, dataBuf, flagBuf, gatherBuf, flagPattern, reduceWork, sumOut);
        uint32_t endTokenIdx = startTokenIdx + coreTokenCount;
        uint32_t startRankId = groupId * epRankSize;
        InitRecvRankCursor(rankCursor, tokenPrefix, startRankId, startTokenIdx, endTokenIdx);
        AscendC::DataCopyExtParams scaleParams = {1U, sizeof(float), 0U, 0U, 0U};

        AscendC::DataCopyParams payloadParams{static_cast<uint16_t>(blockCntPerToken),
                                              static_cast<uint16_t>(SPLIT_BLOCK_DATA_INTS / INT32_COUNT_PER_BLOCK),
                                              1U, 0U};
        AscendC::GlobalTensor<int8_t> tokGlobal;
        AscendC::GlobalTensor<int8_t> expandXOutGlobal;
        AscendC::GlobalTensor<float> scaleOut;
        scaleOut.SetGlobalBuffer((__gm__ float *)gmX1Scale);
        flagPattern.SetValue(0, 1);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        uint32_t curRecvTokenCount = 0;
        while (curRecvTokenCount < coreTokenCount) {
            if (!RecvReadyRanks(gmX1, groupId, startRankId, endTokenIdx, curRecvTokenCount, rankCursor, tokenPrefix,
                                dataBuf, flagBuf, gatherBuf, flagPattern, reduceWork, sumOut, tokGlobal,
                                expandXOutGlobal, scaleOut, scaleParams, payloadParams)) {
                SPIN_WAIT_CYCLES();
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    void NotifyExpertTokens(AscendC::LocalTensor<int32_t> &notifyTensor, uint32_t groupId,
                            uint32_t coreTokenCount)
    {
        for (uint32_t field = 0; field < INT32_COUNT_PER_BLOCK; ++field) {
            notifyTensor.SetValue(field, 0);
        }
        notifyTensor.SetValue(CV_FLAG_INDEX, vToCFlag);
        notifyTensor.SetValue(GROUP_ID_INDEX, groupId);
        notifyTensor.SetValue(SELF_COUNT_INDEX, coreTokenCount);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<int32_t> groupTokenNumStateTensor;
        groupTokenNumStateTensor.SetGlobalBuffer((__gm__ int32_t *)(statusDataSpaceGm + GROUP_TOKEN_NUM_OFFSET));
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::SetAtomicAdd<int32_t>();
        AscendC::DataCopy(groupTokenNumStateTensor[groupId * GROUP_INFO_SIZE], notifyTensor,
                          INT32_COUNT_PER_BLOCK);
        AscendC::SetAtomicNone();
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    void NotifyExpertArrival(AscendC::LocalTensor<int32_t> &notifyTensor, uint32_t groupId,
                             uint32_t coreTokenCount)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        NotifyExpertTokens(notifyTensor, groupId, coreTokenCount);
    }

    CATLASS_DEVICE
    void PublishEpSendCount(GM_ADDR gmEpSendCount, AscendC::LocalTensor<int32_t> &tokenPrefix)
    {
        AscendC::GlobalTensor<int32_t> sendCountsGlobal;
        sendCountsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(gmEpSendCount));
        AscendC::DataCopyExtParams copyParams = {
            1U, static_cast<uint32_t>(epRankSize * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        for (uint32_t group = 0; group < localExpertNum; ++group) {
            AscendC::DataCopyPad(sendCountsGlobal[group * epRankSize],
                                 tokenPrefix[group * PrefixGroupStride()], copyParams);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Receive rows in expert order. Publish each group only after the payload and its scale have landed.
    CATLASS_DEVICE
    void RecvCoreFunc(GM_ADDR gmX1, GM_ADDR gmX1Scale, GM_ADDR gmEpSendCount)
    {
        ubOffset = 0;

        int64_t subUbOffset = CEIL_UP(static_cast<int64_t>(expertCntUp) * UB_BLOCK_SIZE) +
                              CEIL_UP(static_cast<int64_t>(PrefixReplicateBytes())) +
                              PrefixExtraRecordBytes() + CEIL_UP(RECV_FLAG_STAGE_BYTES);
        auto tokenPrefix = resource.ubBuf.template GetBufferByByte<int32_t>(subUbOffset);
        subUbOffset += static_cast<int64_t>(localExpertNum) * PrefixGroupStride() * sizeof(int32_t);
        subUbOffset += CEIL_UP(RECV_PREFIX_GROUP_STRIDE);
        RecvCountLegacy(ubOffset);
        AscendC::PipeBarrier<PIPE_ALL>();
        GetCumSumLegacy(tokenPrefix, ubOffset);
        AscendC::PipeBarrier<PIPE_ALL>();
        int64_t notifyUbOffset = subUbOffset + RecvTokenUbBytes();
        auto notifyTensor = resource.ubBuf.template GetBufferByByte<int32_t>(notifyUbOffset);
        uint32_t startCoreIdx = 0;
        uint32_t expertStart = 0;
        for (uint32_t groupId = 0; groupId < localExpertNum; ++groupId) {
            uint32_t expertEnd;
            expertEnd = tokenPrefix.GetValue(PrefixIndex((groupId + 1) * epRankSize - 1));
            uint32_t currentM = expertEnd - expertStart;
            uint32_t startTokenIdx;
            uint32_t coreTokenCount;
            GetRecvAssignment(expertStart, expertEnd, startCoreIdx, startTokenIdx, coreTokenCount);
            if (coreTokenCount > 0) {
                RecvToken(gmX1, gmX1Scale, groupId, startTokenIdx, coreTokenCount, tokenPrefix, subUbOffset);
            }

            NotifyExpertArrival(notifyTensor, groupId, coreTokenCount);
            startCoreIdx = (startCoreIdx + currentM) % recvCoreNum;
            expertStart = expertEnd;
        }
        ClearRecvTokenFlags(tokenPrefix, subUbOffset);
        if (recvCoreIdx == 0) {
            PublishEpSendCount(gmEpSendCount, tokenPrefix);
        }
    }

    CATLASS_DEVICE
    void CompCoreFunc(GM_ADDR gmCVSwapBuff, __gm__ ElementScale *gmShareMm1Scale, __gm__ ElementScale *gmScale,
                __gm__ ElementPerTokenScale *gmShareTokenScale, __gm__ ElementPerTokenScale *gmTokenScale,
                __gm__ float *gmShareSwigluOutput, __gm__ float *gmSwigluOutput, __gm__ ElementGroupList *gmGroupList,
                uint32_t shareN, uint32_t n, uint32_t k, LayoutScale layoutShareScale, LayoutScale layoutScale,
                LayoutPerTokenScale wholeLayoutPerTokenScale,
                __gm__ ElementDequantScale *gmDequantScale, LayoutDequantScale layoutDequantScale,
                __gm__ ElementOutput *gmOutput, LayoutOutput layoutOutput,
                __gm__ ElementDequantScale *gmShareX2Scale, __gm__ ElementOutput *gmShareX2,
                LayoutOutput layoutShareOutput)
    {
        uint32_t coreNumPerGroup = recvCoreNum;
        int64_t gmGroupOffsetC = 0;
        int64_t gmGroupOffsetScale = 0;
        int64_t gmGroupOffsetPerTokenScale = 0;
        int64_t gmGroupOffsetD = 0;
        int64_t gmPtrOutputOffset = 0;
        int64_t gmDequantScaleOffset = 0;
        int64_t gmSwigluOutputOffset = 0;

        {
            BlockScheduler blockScheduler;
            size_t ubOffset = 0;
            BlockEpilogue blockEpilogue(resource, EpilogueParams{}, &ubOffset);
            int64_t notifyUbOffset = static_cast<int64_t>((ubOffset + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
            int64_t quantWaitUbOffset = 140 * 1024;

            int64_t rowStagingUbOffset =
                notifyUbOffset + 2 * NOTIFY_TABLE_CELLS * INT32_COUNT_PER_BLOCK *
                                    static_cast<int64_t>(sizeof(int32_t));
            uint32_t target = 1;
            uint32_t currentM = 0;
            uint32_t startCoreIdx = 0;
            uint32_t quantStartCoreIdx = 0;
            AscendC::GlobalTensor<ElementGroupList> groupList;
            groupList.SetGlobalBuffer(gmGroupList);
            AscendC::GlobalTensor<int32_t> groupTokenNumStateTensor;
            {
                currentM = axisBS;
                GemmCoord inGroupProblemShape{currentM, shareN, k};
                layout::RowMajor layoutC = {currentM, shareN};
                LayoutPerTokenScale layoutPerTokenScale =
                    wholeLayoutPerTokenScale.GetTileLayout(inGroupProblemShape.template GetCoordByAxis<0>());
                LayoutD layoutD = layout::RowMajor{currentM, shareN};

                EpilogueParams epilogueParams{
                    reinterpret_cast<__gm__ ElementC *>(gmCVSwapBuff) + gmGroupOffsetC,
                    gmShareMm1Scale, layoutShareScale,
                    gmShareTokenScale, layoutPerTokenScale,
                    gmShareSwigluOutput, layoutD
                };

                blockScheduler.Update(inGroupProblemShape, L1TileShape::ToCoordMN());
                blockEpilogue.UpdateParams(epilogueParams);
                uint32_t coreLoops = blockScheduler.GetCoreLoops();
                GemmCoord blockShapeMNK = L1TileShape::ToCoord();
                uint32_t startLoopIdx = ((compCoreIdx < startCoreIdx) ? (compCoreIdx + aiCoreGroupNum) : compCoreIdx)
                                            - startCoreIdx;
                for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aiCoreGroupNum) {
                    GemmCoord blockCoordMNK = blockScheduler.GetBlockCoord(loopIdx);
                    GemmCoord actualBlockShapeMNK = blockScheduler.GetActualBlockShape(blockCoordMNK);
                    CheckSyncFlag(statusDataSpaceGm + SOFT_SYNC_OFFSET, static_cast<uint8_t>(compCoreIdx), target,
                             resource.ubBuf.template GetBufferByByte<int32_t>(quantWaitUbOffset));
                    target += 1;
                    blockEpilogue(blockShapeMNK, blockCoordMNK, actualBlockShapeMNK, true, Callback{}, true);
                }
                startCoreIdx = (startCoreIdx + coreLoops) % aiCoreGroupNum;
                gmGroupOffsetC += currentM * shareN;

                {
                    SyncEpilogueQuantHandoff();
                    NotifySendCoreDone(NOTIFY_EVENT_SEQ_SHARED_EXPERT, notifyUbOffset);
                }
            }
            __gm__ ElementScale *gmScalePtr;
            {
                gmScalePtr = reinterpret_cast<__gm__ ElementScale *>(gmScale);
            }

            uint32_t nOut = n / 2;
            uint32_t quantRowOnce = 0;
            CalQuantRow(nOut, quantRowOnce);
            typename BlockQuant<ArchTag>::Params quantParams;
            auto swigluLayout = layout::RowMajor{quantRowOnce, n};
            quantParams = typename BlockQuant<ArchTag>::Params {
                gmSwigluOutput, swigluLayout,
                gmDequantScale, layoutDequantScale,
                gmOutput, layoutOutput,
                quantRowOnce,           nOut};
            BlockQuant<ArchTag> blockQuant(resource, quantParams);
            for (uint32_t groupIdx = 0; groupIdx < localExpertNum; ++groupIdx) {
                {
                    {
                        groupTokenNumStateTensor.SetGlobalBuffer((__gm__ int32_t *)
                                                                (statusDataSpaceGm + GROUP_TOKEN_NUM_OFFSET) +
                                                                groupIdx * GROUP_INFO_SIZE);
                        uint32_t expected = coreNumPerGroup * vToCFlag;
                        WaitGroupTokenNumReady(groupTokenNumStateTensor, expected);
                        currentM = groupTokenNumStateTensor.GetValue(GROUP_TOKEN_COUNT);
                    }
                }
                GemmCoord inGroupProblemShape{currentM, n, k};
                LayoutPerTokenScale layoutPerTokenScale =
                    wholeLayoutPerTokenScale.GetTileLayout(inGroupProblemShape.template GetCoordByAxis<0>());
                LayoutD layoutD = layout::RowMajor{currentM, n};
                EpilogueParams epilogueParams;
                {
                    epilogueParams = EpilogueParams {
                                                reinterpret_cast<__gm__ ElementC *>(gmCVSwapBuff) + gmGroupOffsetC,
                                                    gmScalePtr + gmGroupOffsetScale,
                                                    layoutScale,
                                                    gmTokenScale + gmGroupOffsetPerTokenScale,
                                                    layoutPerTokenScale,
                                                    gmSwigluOutput + gmGroupOffsetD,
                                                    layoutD};
                    }
                    blockScheduler.Update(inGroupProblemShape, L1TileShape::ToCoordMN());
                    blockEpilogue.UpdateParams(epilogueParams);
                    uint32_t coreLoops = blockScheduler.GetCoreLoops();
                    GemmCoord blockShapeMNK = L1TileShape::ToCoord();
                    uint32_t startLoopIdx =
                        ((compCoreIdx < startCoreIdx) ? (compCoreIdx + aiCoreGroupNum) : compCoreIdx) - startCoreIdx;
                    for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aiCoreGroupNum) {
                        GemmCoord blockCoordMNK = blockScheduler.GetBlockCoord(loopIdx);
                        GemmCoord actualBlockShapeMNK = blockScheduler.GetActualBlockShape(blockCoordMNK);
                        CheckSyncFlag(statusDataSpaceGm + SOFT_SYNC_OFFSET, static_cast<uint8_t>(compCoreIdx), target,
                                 resource.ubBuf.template GetBufferByByte<int32_t>(quantWaitUbOffset));
                        target += 1;
                    blockEpilogue(blockShapeMNK, blockCoordMNK, actualBlockShapeMNK, true, Callback{}, true);
                }

                gmGroupOffsetC += currentM * n;
                gmGroupOffsetScale += inGroupProblemShape.n();
                gmGroupOffsetPerTokenScale += inGroupProblemShape.m();
                gmGroupOffsetD += currentM * n;
                startCoreIdx = (startCoreIdx + coreLoops) % aiCoreGroupNum;

                {
                    SyncEpilogueQuantHandoff();

                    {
                        if (compCoreIdx == aiCoreGroupNum - 1) {
                            AscendC::LocalTensor<int32_t> mRowTensor =
                                resource.ubBuf.template GetBufferByByte<int32_t>(rowStagingUbOffset);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Duplicate<int32_t>(mRowTensor, static_cast<int32_t>(currentM),
                                                        GMM2_GROUP_M_ROW_STRIDE);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_STAGING_DRAIN_EVENT_ID);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_STAGING_DRAIN_EVENT_ID);
                            AscendC::GlobalTensor<int32_t> mGm;
                            mGm.SetGlobalBuffer(Gmm2GroupMTable(gmGroupList) +
                                                static_cast<uint64_t>(groupIdx) * GMM2_GROUP_M_ROW_STRIDE);
                            AscendC::DataCopy(mGm, mRowTensor, GMM2_GROUP_M_ROW_STRIDE);
                            AscendC::PipeBarrier<PIPE_MTE3>();
                        }
                    }
                    NotifySendCoreDone(groupIdx + NOTIFY_EVENT_SEQ_ROUTED_GROUP_BASE, notifyUbOffset);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    void RecvQuantSharedExpert(Params const &params, uint32_t &quantStartCoreIdx,
                               int64_t quantWaitUbOffset, int64_t gmm2NotifyUbOffset)
    {
        {
            WaitSendCoresDone(NOTIFY_EVENT_SEQ_SHARED_EXPERT, quantWaitUbOffset);
            uint32_t currentM = params.bs;
            uint32_t nOut = params.shareN / 2;
            uint32_t quantRowOnce = 0;
            CalQuantRow(nOut, quantRowOnce);
            typename BlockQuant<ArchTag>::Params quantParams;
            auto swigluLayout = layout::RowMajor{currentM, params.shareN};
            quantParams = typename BlockQuant<ArchTag>::Params {
                reinterpret_cast<__gm__ float *>(params.gmShareSwigluOut), swigluLayout,
                (__gm__ ElementDequantScale *)params.gmShareX2Scale, params.layoutDequantScale,
                (__gm__ ElementOutput *)params.gmShareX2, params.layoutShareOutput,
                quantRowOnce,           nOut};
            BlockQuant<ArchTag> blockQuant(resource, quantParams);
            RunSwigluQuantBlocks(blockQuant, currentM, nOut, quantRowOnce, true, recvCoreIdx,
                                 quantStartCoreIdx);
            SyncEpilogueQuantHandoff();
            NotifyGmm2QuantDone(localExpertNum, gmm2NotifyUbOffset);
        }
    }

    CATLASS_DEVICE
    uint32_t ReadGroupMCell(Params const &params, uint32_t groupIdx, int64_t scratchUbOffset)
    {
        AscendC::LocalTensor<int32_t> mCellTensor =
            resource.ubBuf.template GetBufferByByte<int32_t>(scratchUbOffset);
        AscendC::GlobalTensor<int32_t> groupMTensor;
        groupMTensor.SetGlobalBuffer(
            Gmm2GroupMTable(reinterpret_cast<__gm__ ElementGroupList *>(params.ptrGroupList)) +
            static_cast<int64_t>(groupIdx) * GMM2_GROUP_M_ROW_STRIDE +
            static_cast<int64_t>(GMM2_GROUP_M_AIV_COL_BASE + aivIdx) * INT32_COUNT_PER_BLOCK);
        AscendC::DataCopy(mCellTensor, groupMTensor, INT32_COUNT_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        return static_cast<uint32_t>(mCellTensor.GetValue(0));
    }

    // Receive lanes reuse scratch only after the matching SwiGLU completion signal.
    CATLASS_DEVICE
    void RecvQuantCoreFunc(Params const &params)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        auto gmSwigluOutput = reinterpret_cast<__gm__ float *>(params.gmSwigluOut);
        uint32_t quantStartCoreIdx = 0;
        int64_t quantWaitUbOffset = 177 * 1024;
        int64_t gmm2NotifyUbOffset = 183 * 1024;
        RecvQuantSharedExpert(params, quantStartCoreIdx, quantWaitUbOffset, gmm2NotifyUbOffset);
        uint32_t n = params.problemShape.n();
        uint32_t nOut = n / 2;
        uint32_t quantRowOnce = 0;
        CalQuantRow(nOut, quantRowOnce);
        typename BlockQuant<ArchTag>::Params quantParams;
        auto swigluLayout = layout::RowMajor{quantRowOnce, n};
        quantParams = typename BlockQuant<ArchTag>::Params {
            gmSwigluOutput, swigluLayout,
            params.ptrDequantScale, params.layoutDequantScale,
            params.ptrOutput, params.layoutOutput,
            quantRowOnce,           nOut};
        BlockQuant<ArchTag> blockQuant(resource, quantParams);
        int64_t gmSwigluOutputOffset = 0;
        int64_t gmPtrOutputOffset = 0;
        int64_t gmDequantScaleOffset = 0;
        for (uint32_t groupIdx = 0; groupIdx < localExpertNum; ++groupIdx) {
            WaitSendCoresDone(groupIdx + NOTIFY_EVENT_SEQ_ROUTED_GROUP_BASE, quantWaitUbOffset);
            uint32_t currentM = ReadGroupMCell(params, groupIdx, quantWaitUbOffset);
            if (currentM > 0) {
                auto groupSwigluLayout = layout::RowMajor{currentM, n};
                quantParams = typename BlockQuant<ArchTag>::Params {
                    gmSwigluOutput + gmSwigluOutputOffset, groupSwigluLayout,
                    params.ptrDequantScale + gmDequantScaleOffset, params.layoutDequantScale,
                    params.ptrOutput + gmPtrOutputOffset, params.layoutOutput,
                    quantRowOnce,           nOut};
                quantParams.routeWeights = window_.receivedWeights() + gmDequantScaleOffset;
                blockQuant.UpdateParams(quantParams);
                RunSwigluQuantBlocks(blockQuant, currentM, nOut, quantRowOnce, true, recvCoreIdx,
                                     quantStartCoreIdx);
                gmDequantScaleOffset += currentM;
                gmPtrOutputOffset += currentM * nOut;
                gmSwigluOutputOffset += currentM * n;
                SyncEpilogueQuantHandoff();
            }

            NotifyGmm2QuantDone(groupIdx, gmm2NotifyUbOffset);
        }
    }

    CATLASS_DEVICE
    void AivInitParams(Params const &params)
    {
        moeExpertNumPerRank = params.moeExpertNumPerRank;
        epRankSize = params.epRankSize;
        epRankId = params.epRankId;
        expertCntUp = epRankSize * moeExpertNumPerRank;
        localExpertNum = moeExpertNumPerRank;
        moeExpertNum = params.moeExpertNum;
        tokenLength = params.tokenLen;
        hOutSize = tokenLength * sizeof(int8_t);
        uint32_t payloadBytes = hOutSize + static_cast<uint32_t>(sizeof(float));
        blockCntPerToken = (payloadBytes + SPLIT_BLOCK_DATA_SIZE - 1) / SPLIT_BLOCK_DATA_SIZE;
        denseTokenBytes = CEIL_UP(blockCntPerToken * SPLIT_BLOCK_DATA_SIZE);
        scaleParamPad = 0;
        hCommuSize = blockCntPerToken * SPLIT_BLOCK_SIZE;
        axisHCommu = hCommuSize / sizeof(int8_t);
        axisBS = params.bs;
        activeMaskBsCnt = axisBS;
        axisK = params.topK;
        uint32_t maxAxisBs = params.globalBs / epRankSize;
        stateOffset = expertCntUp > MAX_EXPERTS_FULL_STATE_SLOT ? STATE_OFFSET >> 1 : STATE_OFFSET;
        expertPerSizeOnWin = maxAxisBs * tokenLength * sizeof(XType);
        gmReserved_ = params.gmReserved;
    }

    CATLASS_DEVICE
    void AivInitState()
    {
        winDataSizeOffset = dataState * epRankSize * expertPerSizeOnWin * moeExpertNumPerRank;
        GM_ADDR statusSpaceGm_ = GetWindStateAddrByRankId(epRankId);
        AscendC::GlobalTensor<int32_t> selfStatusTensor;
        selfStatusTensor.SetGlobalBuffer((__gm__ int32_t *)(statusSpaceGm_ + SELF_STATE_OFFSET));
        state = LoadStateSlotByDma(selfStatusTensor, aivIdx * SELF_STATE_SLOT_INTS);
        sumTarget = state == 0 ? 1.0f : 0.0f;
        tokenFlag = state == 0 ? TOKEN_FLAG_1 : TOKEN_FLAG_2;
        blockFlagSum = 1.0f * static_cast<int32_t>(blockCntPerToken);
        StoreStateSlotByDma(selfStatusTensor, aivIdx * SELF_STATE_SLOT_INTS, state == 0 ? 0x3F800000 : 0);
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params)
    {
        AivInitParams(params);
        {
            AivInitState();
            {
                if (isShareQuantCore) {
                    shareQuantCoreFunc((GM_ADDR)params.gmX, (GM_ADDR)params.gmShareX1, (GM_ADDR)params.gmShareX1Scale);
                }
            }
            PrepareAndSendTokenCount((GM_ADDR)params.gmexpertIds);
            if (isSendCore) {
                SendCoreFunc((GM_ADDR)params.gmX, (GM_ADDR)params.gmexpertIds, (GM_ADDR)params.ptrA,
                             (GM_ADDR)params.ptrPerTokenScale, (GM_ADDR)params.gmExpandIdx);
            }
            if (isRecvCore) {
                RecvCoreFunc((GM_ADDR)params.ptrA, (GM_ADDR)params.ptrPerTokenScale, (GM_ADDR)params.gmEpSendCount);
                RecvQuantCoreFunc(params);
            }
        }

        auto gmSwigluOutput = reinterpret_cast<__gm__ float *>(params.gmSwigluOut);
        auto gmShareSwigluOutput = reinterpret_cast<__gm__ float *>(params.gmShareSwigluOut);

        if (isCompCore && isSendCore) {
            CompCoreFunc(params.ptrWorkspace, params.ptrShareScale,  params.ptrScale,
                (__gm__ float*)params.gmShareX1Scale, (__gm__ float*)params.ptrPerTokenScale,
                gmShareSwigluOutput, gmSwigluOutput, params.ptrGroupList, params.shareN, params.problemShape.n(),
                params.problemShape.k(), params.layoutShareScale, params.layoutScale, params.layoutPerTokenScale,
                params.ptrDequantScale, params.layoutDequantScale,
                params.ptrOutput, params.layoutOutput,
                (__gm__ ElementDequantScale*)params.gmShareX2Scale, (__gm__ ElementOutput*)params.gmShareX2,
                params.layoutShareOutput);
        }

        icache_preload(8);
    }

private:
    friend struct AicSetFunc;
    struct AicSetFunc {
        CATLASS_DEVICE
        AicSetFunc() = default;

        CATLASS_DEVICE
        void operator()() const
        {
            PublishSyncFlag(flagAddr, idx, ++count, scratch);
        }

        __gm__ uint8_t *flagAddr;
        uint8_t idx;
        AscendC::LocalTensor<int32_t> scratch;
        mutable int32_t count{0};
    };

    AicSetFunc aicSetFunc;
    Arch::Resource<ArchTag> resource;
    AscendC::LocalTensor<int32_t> expertIdsTensor_;
    AscendC::LocalTensor<int32_t> dstExpIdTensor_;
    AscendC::LocalTensor<int32_t> subExpIdTensor_;
    AscendC::LocalTensor<float> workLocalTensor_;
    AscendC::LocalTensor<float> xFp32TmpTensor_;
    AscendC::LocalTensor<float> xFp32AbsTensor_;
    AscendC::LocalTensor<float> xRowMaxTensor_;
    uint32_t epRankSize{0};
    uint32_t epRankId{0};
    uint32_t expertCntUp{0};
    uint32_t localExpertNum{0};
    uint32_t moeExpertNumPerRank{0};
    uint32_t moeExpertNum{0};

    uint32_t hOutSize{0};
    uint32_t scaleParamPad{0};
    uint32_t hCommuSize{0};
    uint32_t axisHCommu{0};
    uint32_t blockCntPerToken{0};
    uint32_t denseTokenBytes{0};
    uint32_t axisBS{0};
    uint32_t activeMaskBsCnt{0};
    uint32_t axisK{0};
    uint32_t expertIdsCnt{0};
    uint32_t tokenLength{0};

    int32_t tokenFlag{0};
    float blockFlagSum{0.0f};
    int32_t vToCFlag{0};
    int32_t dataState{0};
    int32_t cvDataState{0};
    int32_t state{0};
    float sumTarget{0.0};

    EpWindow window_;
    __gm__ int8_t *routedUp_;
    GM_ADDR statusDataSpaceGm;
    uint32_t stateOffset{0};
    uint64_t expertPerSizeOnWin{0};
    uint64_t winDataSizeOffset{0};

    int64_t ubOffset;
    bool isSendCore{false};
    bool isRecvCore{false};
    bool isCompCore{false};
    bool isShareQuantCore{false};
    uint32_t aiCoreGroupNum{0};
    uint32_t aiCoreGroupIdx{0};
    uint32_t subBlockNum{0};
    uint32_t aicNum{0};
    uint32_t aivNum{0};
    uint32_t sendCoreNum{0};
    uint32_t recvCoreNum{0};
    uint32_t compCoreNum{0};
    uint32_t shareQuantCoreNum{0};
    uint32_t aivIdx{0};
    uint32_t aicIdx{0};
    uint32_t sendCoreIdx{0};
    uint32_t recvCoreIdx{0};
    uint32_t compCoreIdx{0};
    uint32_t shareQuantCoreIdx{0};
    uint32_t aivStateGlobalCoreIdx{0};
    uint32_t aicStateGlobalCoreIdx{0};
    uint32_t sendToMoeAivNum{0};
    uint32_t sendToShareAivNum{0};

    int32_t ownPublishGroup{-1};
    int32_t ownPrefixTotal{0};

    uint32_t firstExpertTokenCount{0};

    GM_ADDR gmReserved_{nullptr};
};
} // namespace Catlass::Gemm::Kernel
// END UMDK port

// BEGIN UMDK port: fused_deep_moe.h
// EP16 uses deep fusion with a shared expert. Keep the UMDK Init and Process entry points.
using namespace Catlass;
using namespace Cam;
// Keep ENABLE_SHUFFLE_K=false: public CATLASS BlockMmad calls AscendC::GetBlockIdx() directly when enabled,
// whereas Gmm2DispatchPolicy uses the in-file ResidentA specialization routed through ::fdm::GetBlockIdx().
using MmadAtlasA2Custom =
    Gemm::MmadAtlasA2PreloadAsyncWithCallback<CUSTOM_PRELOAD_STAGES, CUSTOM_L1_STAGES, CUSTOM_L0A_STAGES,
                                              CUSTOM_L0B_STAGES, CUSTOM_L0C_STAGES, CUSTOM_ENABLE_UNIT_FLAG, false>;
using Gmm1L1TileShape = GemmShape<GMM1_L1M, GMM1_L1N, GMM1_L1K>;
using Gmm1L0TileShape = GemmShape<GMM1_L1M, GMM1_L1N, GMM1_L0K>;
using Gmm1EpilogueTileShape = MatrixShape<GMM1_EPIM, Gmm1L1TileShape::N>;
using Gmm1BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<GMM1_SWIZZLE_OFFSET, GMM1_SWIZZLE_DIRECTION>;
using Gmm2L1TileShape = GemmShape<GMM2_L1M, GMM2_L1N, GMM2_L1K>;
using Gmm2L0TileShape = GemmShape<Gmm2L1TileShape::M, Gmm2L1TileShape::N, GMM2_L0K>;
using Gmm2EpilogueTileShape = MatrixShape<GMM2_EPIM, Gmm2L1TileShape::N>;
using Gmm2BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<GMM2_SWIZZLE_OFFSET, GMM2_SWIZZLE_DIRECTION>;
using Gmm2DispatchPolicy =
    Gemm::MmadAtlasA2PreloadAsyncWithCallbackResidentA<CUSTOM_PRELOAD_STAGES, GMM2_L1A_STAGES, GMM2_L1B_STAGES,
                                                       GMM2_L0A_STAGES, GMM2_L0B_STAGES, CUSTOM_L0C_STAGES,
                                                       CUSTOM_ENABLE_UNIT_FLAG, CUSTOM_ENABLE_SHUFFLE_K>;

template <TemplateMC2TypeClass, class L1TileShape_, class L0TileShape_, class EpilogueTileShape_,
          class BlockScheduler_, class DispatchPolicy_ = MmadAtlasA2Custom>
CATLASS_DEVICE void GmmDeqSwigluQuant(GemmCoord problemShape, uint32_t groupCount, GM_ADDR gmGroupList, GM_ADDR gmA,
                                  layout::RowMajor layoutA, GM_ADDR gmShareB, layout::zN layoutShareB, GM_ADDR gmB,
                                  layout::zN layoutB, GM_ADDR gmShareScale, layout::VectorLayout layoutShareScale,
                                  GM_ADDR gmScale, layout::VectorLayout layoutScale, GM_ADDR gmPerTokenScale,
                                  layout::VectorLayout layoutPerTokenScale, GM_ADDR gmD, layout::RowMajor layoutD,
                                      GM_ADDR gmDequantScale, layout::VectorLayout layoutDequantScale,
                                      GM_ADDR gmShareX1, GM_ADDR gmShareX1Scale, GM_ADDR gmShareSwigluOut,
                                      GM_ADDR gmShareX2, layout::RowMajor layoutShareD, GM_ADDR gmShareX2Scale,
                                      GM_ADDR gmSwigluOut, GM_ADDR gmWorkspace, GM_ADDR gmX, GM_ADDR gmexpertIds,
                                      GM_ADDR gmExpandIdx, GM_ADDR gmEpSendCount, GM_ADDR gmReserved,
                                      GM_ADDR gmExpertTokenNums, const FusedDeepMoeInfo &fusedDeepMoeInfo)
    {
        using ArchTag = Arch::AtlasA2;
        using DispatchPolicy = DispatchPolicy_;
        using L1TileShape = L1TileShape_;
        using L0TileShape = L0TileShape_;
        using AType = Gemm::GemmType<int8_t, layout::RowMajor>;
        using BType = Gemm::GemmType<int8_t, layout::zN>;
        using CType = Gemm::GemmType<int32_t, layout::RowMajor>;
        using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
        constexpr uint32_t ubStages = 1;
        using EpilogueDispatchPolicy = Epilogue::EpilogueAtlasA2PerTokenDequantSwiglu<ubStages, 0>;
        using ScaleType = Gemm::GemmType<W1ScaleType, layout::VectorLayout>;
        using PerTokenScaleType = Gemm::GemmType<float, layout::VectorLayout>;
        using DType = Gemm::GemmType<float, layout::RowMajor>;
        using RowBroadcastMulType = Gemm::GemmType<float, layout::RowMajor>;
        using BroadcastOneBlkType = Gemm::GemmType<float, layout::RowMajor>;
        using OneBlkColumnBroadcastMulType = Gemm::GemmType<float, layout::RowMajor>;
        using EpilogueTileShape = EpilogueTileShape_;
        using TileRowBroadcastMul = Epilogue::Tile::TileRowBroadcastMul<ArchTag, RowBroadcastMulType, EpilogueTileShape>;
        using TileBroadcastOneBlk =
            Epilogue::Tile::TileBroadcastOneBlk<ArchTag, BroadcastOneBlkType, EpilogueTileShape::ROW>;
        using TileOneBlkColumnBroadcastMul =
            Epilogue::Tile::TileOneBlkColumnBroadcastMul<ArchTag, OneBlkColumnBroadcastMulType, EpilogueTileShape>;
        using TileCopy = Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, DType>;
        using TileScheduler = Epilogue::Tile::EpilogueHorizontalTileSwizzle;

        using BlockEpilogue = Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy, CType, ScaleType, PerTokenScaleType,
                                                             DType, TileRowBroadcastMul, TileBroadcastOneBlk,
                                                             TileOneBlkColumnBroadcastMul, TileCopy, TileScheduler>;
        using BlockScheduler = BlockScheduler_;
        using ElementGroupList = int64_t;

        using GemmKernel = typename Gemm::Kernel::GroupedMatmulSliceMPerTokenDequantSwigluQuantMultiStageWorkspace<
                TemplateMC2TypeFunc, BlockMmad, BlockEpilogue, BlockScheduler, WORKSPACE_STAGES, ElementGroupList>;
        typename GemmKernel::Params params{problemShape,
                                            groupCount,
                                            gmGroupList,
                                            gmA,
                                            layoutA,
                                            gmShareB,
                                            layoutShareB,
                                            gmB,
                                            layoutB,
                                            gmShareScale,
                                            layoutShareScale,
                                            gmScale,
                                            layoutScale,
                                            gmPerTokenScale,
                                            layoutPerTokenScale,
                                            gmD,
                                            layoutD,
                                            gmDequantScale,
                                            layoutDequantScale,
                                            gmWorkspace,
                                            gmX,
                                       gmexpertIds,
                                       gmExpandIdx,
                                       gmEpSendCount,
                                       gmReserved,
                                       gmExpertTokenNums,
                                       gmShareX1,
                                       gmShareX1Scale,
                                       gmShareSwigluOut,
                                       gmShareX2,
                                       layoutShareD,
                                       gmShareX2Scale,
                                       gmSwigluOut,
                                       fusedDeepMoeInfo};
    GemmKernel gemm{fusedDeepMoeInfo.window, fusedDeepMoeInfo.routedUp};
    gemm(params);
}

template <TemplateMC2TypeClass, class L1TileShape_, class L0TileShape_, class EpilogueTileShape_, class BlockScheduler_,
          class DispatchPolicy_ = MmadAtlasA2Custom>
CATLASS_DEVICE void GmmDeq(GemmCoord problemShape, uint32_t groupCount, GM_ADDR gmGroupList, GM_ADDR gmA,
                       layout::RowMajor layoutA, GM_ADDR gmB, layout::zN layoutB, GM_ADDR gmScale,
                       layout::VectorLayout layoutScale, GM_ADDR gmPerTokenScale,
                       layout::VectorLayout layoutPerTokenScale, GM_ADDR gmD, layout::RowMajor layoutD,
                       uint32_t batchSize, GemmCoord sharedGmm2ProblemShape,
                       GM_ADDR gmSharedA, GM_ADDR gmSharedB, GM_ADDR gmSharedD,
                       GM_ADDR gmSharedScale, GM_ADDR gmSharedPtrPerTokenScale,
                       layout::RowMajor sharedLayoutA, layout::zN sharedLayoutB,
                       layout::VectorLayout sharedLayoutPerTokenScale, layout::RowMajor sharedLayoutD,
                       uint32_t epRankId, GM_ADDR gmWorkspace, void *combiner,
                       GM_ADDR gmGmm2C, GM_ADDR gmGroupListI32, uint32_t epRankSize,
       GM_ADDR gmExpertTokenNums, GM_ADDR gmReserved, const EpWindow &window)
{
    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = DispatchPolicy_;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using AType = Gemm::GemmType<int8_t, layout::RowMajor>;
    using BType = Gemm::GemmType<int8_t, layout::zN>;
    using CType = Gemm::GemmType<int32_t, layout::RowMajor>;
    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    constexpr uint32_t ubStages = 1;
    using EpilogueDispatchPolicy = Epilogue::EpilogueAtlasA2PerTokenDequantCombine<ubStages, EXEC_FLAG>;
    using ScaleType = Gemm::GemmType<W2ScaleType, layout::VectorLayout>;
    using PerTokenScaleType = Gemm::GemmType<float, layout::VectorLayout>;
    using DType = Gemm::GemmType<ExpandXType, layout::RowMajor>;
    using RowBroadcastMulType = Gemm::GemmType<float, layout::RowMajor>;
    using BroadcastOneBlkType = Gemm::GemmType<float, layout::RowMajor>;
    using OneBlkColumnBroadcastMulType = Gemm::GemmType<float, layout::RowMajor>;
    using EpilogueTileShape = EpilogueTileShape_;
    using TileRowBroadcastMul = Epilogue::Tile::TileRowBroadcastMul<ArchTag, RowBroadcastMulType, EpilogueTileShape>;
    using TileBroadcastOneBlk =
        Epilogue::Tile::TileBroadcastOneBlk<ArchTag, BroadcastOneBlkType, EpilogueTileShape::ROW>;
    using TileOneBlkColumnBroadcastMul =
        Epilogue::Tile::TileOneBlkColumnBroadcastMul<ArchTag, OneBlkColumnBroadcastMulType, EpilogueTileShape>;
    using TileCopy = Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, DType>;
    using TileScheduler = Epilogue::Tile::EpilogueHorizontalTileSwizzle;

    using BlockEpilogue = Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy, CType, ScaleType, PerTokenScaleType,
                                                         DType, TileRowBroadcastMul, TileBroadcastOneBlk,
                                                         TileOneBlkColumnBroadcastMul, TileCopy, TileScheduler>;
    using BlockScheduler = BlockScheduler_;
    using ElementGroupList = int64_t;
    using GemmKernel = Gemm::Kernel::GroupedMatmulSliceMPerTokenDequantMultiStageWorkspace<
        TemplateMC2TypeFunc, BlockMmad, BlockEpilogue, BlockScheduler, WORKSPACE_STAGES, ElementGroupList>;

    typename GemmKernel::Params params{problemShape,
                                       groupCount,
                                       gmGroupList,
                                       gmA,
                                       layoutA,
                                       gmB,
                                       layoutB,
                                       gmScale,
                                       layoutScale,
                                       gmPerTokenScale,
                                       layoutPerTokenScale,
                                       gmD,
                                       layoutD,
                                       batchSize,
                                       sharedGmm2ProblemShape,
                                       gmSharedA,
                                       gmSharedB,
                                       gmSharedD,
                                       gmSharedScale,
                                       gmSharedPtrPerTokenScale,
                                       sharedLayoutA,
                                       sharedLayoutB,
                                       sharedLayoutPerTokenScale,
                                       sharedLayoutD,
                                       gmWorkspace,
                                       combiner,
                                       gmGmm2C,
                                       gmGroupListI32,
                                       epRankSize,
                                       gmExpertTokenNums,
                                       gmReserved};

    GemmKernel gemm{window};
    gemm(params);
}

// Bind both GEMMs to the same communication window and launch them in dependency order.
template <TemplateMC2TypeClass>
class FusedDeepMoe {
public:
    __aicore__ inline FusedDeepMoe()
    {
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR expert_ids, GM_ADDR gmm1_weight, GM_ADDR gmm1_weight_scale,
        GM_ADDR gmm2_weight, GM_ADDR gmm2_weight_scale, GM_ADDR expert_scales,
                                GM_ADDR share_gmm1_weight, GM_ADDR share_gmm1_weight_scale, GM_ADDR share_gmm2_weight,
                                GM_ADDR share_gmm2_weight_scale, GM_ADDR output, GM_ADDR share_output,
                                GM_ADDR expertTokenNums, GM_ADDR workspaceGM, AscendC::TPipe *pipe,
                                const FusedDeepMoeTilingData *tilingData);

    __aicore__ inline void Process();

private:
    GM_ADDR gmX_;
    GM_ADDR gmexpertIds_;
    GM_ADDR gmWeight1_;
    GM_ADDR gmScale1_;
    GM_ADDR gmWeight2_;
    GM_ADDR gmScale2_;
    GM_ADDR gmOutput_;
    GM_ADDR gmShareWeight1_;
    GM_ADDR gmShareWeight1Scale_;
    GM_ADDR gmShareWeight2_;
    GM_ADDR gmShareWeight2Scale_;
    GM_ADDR gmShareOutput_;
    GM_ADDR gmExpertTokenNums_;
    GM_ADDR workspaceGM_;
    GM_ADDR gmexpertScales_;
    uint32_t maxTokenNum_{0};
    uint32_t shareGmm1OutputDim_{0};
    uint32_t gmm1OutputDim_{0};
    uint32_t tokenHiddenSize_{0};
    uint32_t groupCount_{0};
    uint32_t gmm2OutputDim_{0};
    uint32_t shareGmm2InputDim_{0};
    uint32_t gmm2InputDim_{0};
    uint32_t blockDim_{0};
    uint32_t epRankSize_{0};
    uint32_t epRankId_{0};
    uint32_t moeExpertNumPerRank_{0};
    uint32_t globalBs_{0};
    uint32_t bs_{0};
    uint32_t maxBs_{0};
    uint32_t topK_{0};

    AscendC::TPipe *tpipe_{nullptr};
    const FusedDeepMoeTilingData *tilingData_;
};

template <TemplateMC2TypeClass>
__aicore__ inline void FusedDeepMoe<TemplateMC2TypeFunc>::Init(
    GM_ADDR x, GM_ADDR expert_ids, GM_ADDR gmm1_weight, GM_ADDR gmm1_weight_scale,
    GM_ADDR gmm2_weight, GM_ADDR gmm2_weight_scale, GM_ADDR expert_scales,
    GM_ADDR share_gmm1_weight, GM_ADDR share_gmm1_weight_scale,
    GM_ADDR share_gmm2_weight, GM_ADDR share_gmm2_weight_scale, GM_ADDR output, GM_ADDR share_output,
    GM_ADDR expertTokenNums, GM_ADDR workspaceGM, AscendC::TPipe *pipe, const FusedDeepMoeTilingData *tilingData)
{
    tpipe_ = pipe;
    blockDim_ = ::fdm::GetBlockNum();
    gmX_ = x;
    gmexpertIds_ = expert_ids;
    gmWeight1_ = gmm1_weight;
    gmScale1_ = gmm1_weight_scale;
    gmWeight2_ = gmm2_weight;
    gmScale2_ = gmm2_weight_scale;
    gmOutput_ = output;
    gmShareWeight1_ = share_gmm1_weight;
    gmShareWeight1Scale_ = share_gmm1_weight_scale;
    gmShareWeight2_ = share_gmm2_weight;
    gmShareWeight2Scale_ = share_gmm2_weight_scale;
    gmShareOutput_ = share_output;
    gmExpertTokenNums_ = expertTokenNums;
    workspaceGM_ = workspaceGM;
    gmexpertScales_ = expert_scales;
    tilingData_ = tilingData;
    epRankSize_ = tilingData->fusedDeepMoeInfo.epRankSize;
    epRankId_ = tilingData->fusedDeepMoeInfo.epRankId;
    moeExpertNumPerRank_ = tilingData->fusedDeepMoeInfo.moeExpertNumPerRank;
    globalBs_ = tilingData->fusedDeepMoeInfo.globalBs;
    bs_ = tilingData->fusedDeepMoeInfo.bs;
    topK_ = tilingData->fusedDeepMoeInfo.k;
    maxBs_ = globalBs_ / epRankSize_;
    maxTokenNum_ = maxBs_ * epRankSize_ * (topK_ < moeExpertNumPerRank_ ? topK_ : moeExpertNumPerRank_);
    shareGmm1OutputDim_ = tilingData->fusedDeepMoeInfo.shareGmm1HLen;
    gmm1OutputDim_ = tilingData->fusedDeepMoeInfo.gmm1HLen;
    tokenHiddenSize_ = tilingData->fusedDeepMoeInfo.h;
    groupCount_ = tilingData->fusedDeepMoeInfo.moeExpertNumPerRank;
    gmm2OutputDim_ = tokenHiddenSize_;
    shareGmm2InputDim_ = shareGmm1OutputDim_ / 2;
    gmm2InputDim_ = gmm1OutputDim_ / 2;
}

template <TemplateMC2TypeClass>
__aicore__ inline void FusedDeepMoe<TemplateMC2TypeFunc>::Process()
{
    GemmCoord gmm1ProblemShape{maxTokenNum_, gmm1OutputDim_, tokenHiddenSize_};
    GemmCoord gmm2ProblemShape{maxTokenNum_, gmm2OutputDim_, gmm2InputDim_};

    layout::RowMajor layoutX1{maxTokenNum_, tokenHiddenSize_};
    layout::zN layoutShareWeight1 = layout::zN::template MakeLayout<int8_t>(tokenHiddenSize_, shareGmm1OutputDim_);
    // Routed W1 and W3 live in separate [K, N/2] NZ banks selected per tile in GMM1::operator()<AIC>.
    layout::zN layoutWeight1 = layout::zN::template MakeLayout<int8_t>(tokenHiddenSize_, gmm1OutputDim_ / 2);
    layout::VectorLayout layoutShareW1Scale{shareGmm1OutputDim_};
    layout::VectorLayout layoutW1Scale{gmm1OutputDim_};
    layout::VectorLayout layoutX1Scale{maxTokenNum_};
    layout::RowMajor layoutX2{maxTokenNum_, gmm2InputDim_};
    layout::zN layoutWeight2 = layout::zN::template MakeLayout<int8_t>(gmm2InputDim_, gmm2OutputDim_);
    layout::VectorLayout layoutW2Scale{gmm2OutputDim_};
    layout::VectorLayout layoutX2Scale{maxTokenNum_};
    layout::RowMajor layoutOutput{maxTokenNum_, gmm2OutputDim_};

    layout::RowMajor layoutShareX2{bs_, shareGmm2InputDim_};
    layout::zN layoutShareWeight2 = layout::zN::template MakeLayout<int8_t>(shareGmm2InputDim_, gmm2OutputDim_);
    GemmCoord shareGmm2ProblemShape{bs_, gmm2OutputDim_, shareGmm2InputDim_};
    layout::VectorLayout layoutShareX2Scale{bs_};
    layout::RowMajor layoutShareOutput{bs_, gmm2OutputDim_};

    GM_ADDR gmShareX1 = workspaceGM_ + tilingData_->workSpaceOffset.shareX1TokenOffset;
    GM_ADDR gmShareX1Scale = workspaceGM_ + tilingData_->workSpaceOffset.shareX1ScaleOffset;
    GM_ADDR gmShareSwigluOut = workspaceGM_ + tilingData_->workSpaceOffset.shareSwigluOffset;
    GM_ADDR gmShareX2 = workspaceGM_ + tilingData_->workSpaceOffset.shareX2TokenOffset;
    GM_ADDR gmShareX2Scale = workspaceGM_ + tilingData_->workSpaceOffset.shareX2ScaleOffset;
    GM_ADDR gmX1 = workspaceGM_ + tilingData_->workSpaceOffset.x1TokenOffset;
    GM_ADDR gmX1Scale = workspaceGM_ + tilingData_->workSpaceOffset.x1ScaleOffset;
    GM_ADDR gmSwigluOut = workspaceGM_ + tilingData_->workSpaceOffset.swigluOffset;
    GM_ADDR gmX2 = workspaceGM_ + tilingData_->workSpaceOffset.x2TokenOffset;
    GM_ADDR gmX2Scale = workspaceGM_ + tilingData_->workSpaceOffset.x2ScaleOffset;
    GM_ADDR gmWorkspace = workspaceGM_ + tilingData_->workSpaceOffset.swapSpaceOffset;
    GM_ADDR gmGmm2DepOut = workspaceGM_ + tilingData_->workSpaceOffset.y2TokenOffset;
    GM_ADDR gmGroupList = workspaceGM_ + tilingData_->workSpaceOffset.groupListOffset;
    GM_ADDR gmExpandIdx = workspaceGM_ + tilingData_->workSpaceOffset.expandIdxOffset;
    GM_ADDR gmEpSendCount = workspaceGM_ + tilingData_->workSpaceOffset.epSendCountOffset;
    GM_ADDR gmReserved = workspaceGM_ + tilingData_->workSpaceOffset.reservedOffset;
    GM_ADDR gmGmm2C = workspaceGM_ + tilingData_->workSpaceOffset.gmm2COffset;
    static_assert(EXEC_FLAG == (EXEC_FLAG_DEEP_FUSE | EXEC_FLAG_SHARED_EXPERT));
    GmmDeqSwigluQuant<TemplateMC2TypeFunc, Gmm1L1TileShape, Gmm1L0TileShape, Gmm1EpilogueTileShape,
                      Gmm1BlockScheduler>(
        gmm1ProblemShape, groupCount_, gmGroupList, gmX1, layoutX1, gmShareWeight1_, layoutShareWeight1, gmWeight1_,
        layoutWeight1, gmShareWeight1Scale_, layoutShareW1Scale, gmScale1_, layoutW1Scale, gmX1Scale, layoutX1Scale,
        gmX2, layoutX2, gmX2Scale, layoutX2Scale, gmShareX1, gmShareX1Scale, gmShareSwigluOut, gmShareX2, layoutShareX2,
        gmShareX2Scale, gmSwigluOut, gmWorkspace, gmX_, gmexpertIds_, gmExpandIdx, gmEpSendCount, gmReserved,
        gmExpertTokenNums_, tilingData_->fusedDeepMoeInfo);
    AscendC::PipeBarrier<PIPE_ALL>();
    MoeDistributeCombineImpl::CamMoeDistributeCombine<TemplateMC2TypeFunc> combiner;
    if (g_coreType == AscendC::AIV) {
        combiner.Init(gmGmm2DepOut, gmexpertIds_, gmExpandIdx, gmEpSendCount, gmexpertScales_, gmOutput_, workspaceGM_,
                      nullptr, tilingData_);
    }
    GmmDeq<TemplateMC2TypeFunc, Gmm2L1TileShape, Gmm2L0TileShape, Gmm2EpilogueTileShape, Gmm2BlockScheduler,
           Gmm2DispatchPolicy>(gmm2ProblemShape, groupCount_, gmGroupList, gmX2, layoutX2, gmWeight2_, layoutWeight2,
                               gmScale2_, layoutW2Scale, gmX2Scale, layoutX2Scale, gmGmm2DepOut, layoutOutput, bs_,
                               shareGmm2ProblemShape, gmShareX2, gmShareWeight2_, gmShareOutput_, gmShareWeight2Scale_,
                               gmShareX2Scale, layoutShareX2, layoutShareWeight2, layoutShareX2Scale, layoutShareOutput,
                               epRankId_, gmWorkspace, &combiner, gmGmm2C, gmEpSendCount, epRankSize_,
                               gmExpertTokenNums_, gmReserved, tilingData_->fusedDeepMoeInfo.window);
}
// END UMDK port

// BEGIN PyPTO adapter: dynamic tiling and kernel entry
namespace {
constexpr uint64_t MiB = 1024ULL * 1024ULL;
constexpr uint32_t peers = 16, experts = 384, local = experts / peers;
constexpr uint32_t maxSupportedRows = 64, hidden = 5120, intermediate = 2304, topk = 6;
static_assert(2 * intermediate <= hidden);
// Verify Simpler ::Tensor metadata fits in cache line 1 and dispatch packets fit hidden + tail.
static_assert(sizeof(::Tensor) == 128);
static_assert(offsetof(::Tensor, shapes) + sizeof(static_cast<::Tensor *>(nullptr)->shapes) <= 64);
static_assert(hidden + 64 <= ((hidden + 4 + 479) / 480) * 480);

// MiB-aligned partition offsets inside recv_meta (matches moe.py::_fdm_window_mib).
struct WindowLayout {
    uint64_t dataBytes;
    uint64_t stateOffset;
    uint64_t scratchOffset;
    uint64_t scratchBytes;
    uint64_t weightsOffset;
    uint64_t expertNumsOffset;
    uint64_t totalBytes;
};

// Simpler ABI argument and alignment helpers.
__aicore__ inline uint64_t align512(uint64_t n) { return (n + 511ULL) / 512ULL * 512ULL; }
__aicore__ inline uint64_t ceilMiB(uint64_t n) { return ((n + MiB - 1ULL) / MiB) * MiB; }

__aicore__ inline __gm__ ::Tensor *tensorArg(__gm__ int64_t *args, int slot) {
    return reinterpret_cast<__gm__ ::Tensor *>(args[slot]);
}

template <class T> __aicore__ inline GM_ADDR data(__gm__ int64_t *args, int slot) {
    auto *t = tensorArg(args, slot);
    return reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset);
}

__aicore__ inline uint64_t tensorNumel(__gm__ const ::Tensor *t) {
    uint64_t total = 1;
    for (uint32_t d = 0; d < t->ndims; ++d) {
        total *= t->shapes[d];
    }
    return total;
}

// Partition rank-local scratch workspace (shared rows precede routed rows).
// X2 aliases X1 and swiglu aliases swapSpace across pipeline stages; swigluOffset advances by actualRows
// to match GMM1 epilogue, while all upper-bound sizes stay parameterized by maxRows.
__aicore__ inline void setOffsets(Cam::WorkSpaceOffset &w, uint32_t actualRows, uint32_t maxRows) {
    const uint64_t count = static_cast<uint64_t>(maxRows) * peers * topk + maxRows;
    const uint64_t scales = align512(count * 4ULL);
    const uint64_t expandIdxBytes = align512(static_cast<uint64_t>(maxRows) * topk * 4ULL);
    w.reservedOffset = 0;
    w.shareX1TokenOffset = w.shareX2TokenOffset = 512ULL * 1024ULL;
    w.x1TokenOffset = w.shareX1TokenOffset + static_cast<uint64_t>(maxRows) * hidden;
    w.x2TokenOffset = w.shareX2TokenOffset + static_cast<uint64_t>(maxRows) * intermediate;
    w.shareX1ScaleOffset = w.shareX2ScaleOffset = w.shareX1TokenOffset + count * hidden;
    w.x1ScaleOffset = w.x2ScaleOffset = w.shareX1ScaleOffset + static_cast<uint64_t>(maxRows) * 4ULL;
    w.swapSpaceOffset = w.shareSwigluOffset = w.shareX1ScaleOffset + scales;
    w.swigluOffset = w.shareSwigluOffset + static_cast<uint64_t>(actualRows) * 2ULL * intermediate * 4ULL;
    // Deep-fuse writes routed GMM2 directly to Combine windows, so y2TokenOffset is unused and aliases groupList.
    w.y2TokenOffset = w.groupListOffset = w.swapSpaceOffset + count * hidden * 4ULL;
    w.expandIdxOffset = w.groupListOffset + 512ULL + static_cast<uint64_t>(local) * 72ULL * 32ULL;
    w.epSendCountOffset = w.expandIdxOffset + expandIdxBytes;
    w.gmm2COffset = w.epSendCountOffset + static_cast<uint64_t>(experts) * 4ULL;
}

// Compute MiB-aligned symmetric window partitions matching moe.py::_fdm_window_mib.
__aicore__ inline WindowLayout windowLayout(uint32_t maxRows, const Cam::WorkSpaceOffset &w) {
    const uint64_t count = static_cast<uint64_t>(maxRows) * peers * topk + maxRows;
    const uint64_t dataBytes = ceilMiB(2ULL * experts * maxRows * hidden * 2ULL + peers * 512ULL);
    const uint64_t stateOffset = dataBytes;
    const uint64_t scratchOffset = stateOffset + 2ULL * MiB;
    const uint64_t scratchBytes = ceilMiB(static_cast<uint64_t>(w.gmm2COffset) + count * hidden * 4ULL);
    const uint64_t weightsOffset = scratchOffset + scratchBytes;
    const uint64_t expertNumsOffset = weightsOffset + MiB;
    return {dataBytes, stateOffset, scratchOffset, scratchBytes, weightsOffset, expertNumsOffset,
            expertNumsOffset + MiB};
}

// Trap on malformed tensor shapes (NZ weight banks arrive blocked, so check total element count).
__aicore__ inline void validateShapes(__gm__ int64_t *args, uint32_t actualRows, uint32_t maxRows,
                                      uint64_t windowBytes) {
    for (int i = 0; i < 15; ++i) {
        auto *t = tensorArg(args, i);
        if (!t->is_contiguous || t->ndims == 0 || t->ndims > MAX_TENSOR_DIMS) {
            trap();
        }
    }
    auto *x = tensorArg(args, 0);
    auto *ids = tensorArg(args, 1);
    auto *weights = tensorArg(args, 2);
    auto *s13 = tensorArg(args, 5);
    auto *s2 = tensorArg(args, 7);
    auto *ss13 = tensorArg(args, 9);
    auto *ss2 = tensorArg(args, 11);
    auto *win = tensorArg(args, 12);
    auto *routed = tensorArg(args, 13);
    auto *shared = tensorArg(args, 14);
    if (x->ndims != 2 || x->shapes[0] < actualRows || x->shapes[1] != hidden ||
        ids->ndims != 2 || ids->shapes[0] < actualRows || ids->shapes[1] != topk ||
        weights->ndims != 2 || weights->shapes[0] < actualRows || weights->shapes[1] != topk ||
        s13->ndims != 2 || s13->shapes[0] != local || s13->shapes[1] != 2 * intermediate ||
        s2->ndims != 2 || s2->shapes[0] != local || s2->shapes[1] != hidden ||
        ss13->ndims != 2 || ss13->shapes[0] != 1 || ss13->shapes[1] != 2 * intermediate ||
        ss2->ndims != 2 || ss2->shapes[0] != 1 || ss2->shapes[1] != hidden ||
        win->ndims != 2 || static_cast<uint64_t>(win->shapes[0]) * win->shapes[1] * sizeof(int32_t) < windowBytes ||
        routed->ndims != 2 || routed->shapes[0] != maxRows || routed->shapes[1] != hidden ||
        shared->ndims != 2 || shared->shapes[0] != maxRows || shared->shapes[1] != hidden) {
        trap();
    }
    constexpr uint64_t routedUpElems = static_cast<uint64_t>(local) * hidden * intermediate;
    constexpr uint64_t routedDownElems = static_cast<uint64_t>(local) * intermediate * hidden;
    constexpr uint64_t sharedUpElems = static_cast<uint64_t>(hidden) * 2 * intermediate;
    constexpr uint64_t sharedDownElems = static_cast<uint64_t>(intermediate) * hidden;
    if (tensorNumel(tensorArg(args, 3)) != routedUpElems ||
        tensorNumel(tensorArg(args, 4)) != routedUpElems ||
        tensorNumel(tensorArg(args, 6)) != routedDownElems ||
        tensorNumel(tensorArg(args, 8)) != sharedUpElems ||
        tensorNumel(tensorArg(args, 10)) != sharedDownElems) {
        trap();
    }
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    // ABI (tensors first, scalars last): 0..2 x/ids/weights, 3..7 routed W1/W3/s13/W2/s2,
    // 8..11 shared W13/ss13/W2/ss2, 12 recv_meta window, 13..14 routed/shared outputs,
    // 15..16 actualRows/maxRows, 17 Simpler CommContext*.
    // 1. Validate row bounds and compute dynamic tiling / window partitions.
    const int32_t actualRowsSigned = static_cast<int32_t>(args[15]);
    const int32_t maxRowsSigned = static_cast<int32_t>(args[16]);
    if (maxRowsSigned < 1 || maxRowsSigned > static_cast<int32_t>(maxSupportedRows) ||
        actualRowsSigned < 0 || actualRowsSigned > maxRowsSigned)
        trap();
    const uint32_t actualRows = static_cast<uint32_t>(actualRowsSigned);
    const uint32_t maxRows = static_cast<uint32_t>(maxRowsSigned);
    Cam::FusedDeepMoeTilingData tiling{};
    setOffsets(tiling.workSpaceOffset, actualRows, maxRows);
    const WindowLayout layout = windowLayout(maxRows, tiling.workSpaceOffset);

    // 2. Invalidate descriptor and CommContext cache lines before reading metadata.
    for (int i = 0; i < 15; ++i) {
        dcci(reinterpret_cast<__gm__ void *>(args[i]), SINGLE_CACHE_LINE);
    }
    validateShapes(args, actualRows, maxRows, layout.totalBytes);
    auto *ctx = reinterpret_cast<__gm__ CommContext *>(args[17]);
    const uintptr_t first = reinterpret_cast<uintptr_t>(ctx) & ~uintptr_t{63};
    const uintptr_t end = reinterpret_cast<uintptr_t>(&ctx->windowsIn[peers]);
    for (uintptr_t line = first; line < end; line += 64) {
        dcci(reinterpret_cast<GM_ADDR>(line), SINGLE_CACHE_LINE);
    }
    if (ctx->rankNum != peers || ctx->rankId >= peers || get_block_num(args) != 24)
        trap();
    for (uint32_t peer = 0; peer < peers; ++peer) {
        if (ctx->windowsIn[peer] == 0)
            trap();
    }

    // 3. Bind logical cluster/lane IDs and resolve this rank's symmetric window offset.
    fdm::cluster = get_block_idx(args);
    fdm::lane = 0;
#ifdef __DAV_C220_VEC__
    fdm::lane = get_sub_block_id(args);
#endif
    const uint32_t rank = ctx->rankId;
    const uint64_t winAddr = reinterpret_cast<uint64_t>(data<int32_t>(args, 12));
    if (winAddr < ctx->windowsIn[rank] || (winAddr & 511ULL) != 0)
        trap();
    const uint64_t offset = winAddr - ctx->windowsIn[rank];
    if (ctx->winSize < layout.totalBytes || offset > ctx->winSize - layout.totalBytes)
        trap();

    // 4. Populate UMDK tiling metadata and run the fused Dispatch + GEMM + Combine pipeline.
    tiling.fusedDeepMoeInfo = {
        {ctx, offset, rank, reinterpret_cast<__gm__ float *>(data<float>(args, 2)),
         layout.stateOffset, layout.weightsOffset},
        reinterpret_cast<__gm__ int8_t *>(data<int8_t>(args, 4)),  // w3
        peers,              // epRankSize
        rank,               // epRankId
        experts,            // moeExpertNum
        local,              // localExpertNum
        0,                  // quantMode (W8A8 dynamic per-token)
        maxRows * peers,    // globalBs
        actualRows,         // bs
        topk,               // topk
        hidden,             // h
        24,                 // aicNum
        48,                 // aivNum
        0,                  // totalUbSize
        layout.dataBytes,   // totalWinSize
        2 * intermediate,   // gmm1OutputDim
        2 * intermediate,   // shareGmm1OutputDim
        false,              // isTensorList
    };
    GM_ADDR windowBase = tiling.fusedDeepMoeInfo.window.data(rank);
    constexpr uint32_t flags = Cam::EXEC_FLAG_DEEP_FUSE | Cam::EXEC_FLAG_SHARED_EXPERT;
    FusedDeepMoe<bfloat16_t, float, float, int32_t, flags> op;
    op.Init(data<bfloat16_t>(args, 0), data<int32_t>(args, 1), data<int8_t>(args, 3), data<float>(args, 5),
            data<int8_t>(args, 6), data<float>(args, 7), data<float>(args, 2), data<int8_t>(args, 8),
            data<float>(args, 9), data<int8_t>(args, 10), data<float>(args, 11), data<bfloat16_t>(args, 13),
            data<bfloat16_t>(args, 14), windowBase + layout.expertNumsOffset, windowBase + layout.scratchOffset,
            nullptr, &tiling);
    op.Process();
}
// END PyPTO adapter
