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

// A3 W8A8 & W4A8 Decode FusedDeepMoE kernel, adapted from openEuler UMDK e3363810 (dav_c220, CANN 9.0.0)
// with native Ascend C Cube/Vector primitives (zero third-party library dependencies):
// https://gitcode.com/openeuler/umdk/commit/e3363810eb140f68f67689e80905dd82173b3ff7
//
// Pipeline: EP16 Dispatch -> Shared W8A8 + Routed W8A8 NZ or W4A8 Zn+bias (mad_s4) GMM1 + SwiGLU
// + DynamicQuant + GMM2 -> Combine on 24 1C2V clusters (dual_aiv_dispatch=True, sync_start=True),
// 0 <= actualRows <= maxRows <= 64, 384 routed experts (24 local), topk=6, H=5120, M=2304.
// Top-k IDs per token must be distinct; routed weight byte size selects W8A8 vs W4A8 at entry.
//
// PyPTO adapter blocks at top/bottom bind Simpler core IDs, symmetric HCCL windows, and NZ weights.
// BEGIN PyPTO adapter: Simpler core IDs, kernel includes, and native Ascend C helpers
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
#include <platform_comm/comm_context.h>

// Native Ascend C core IDs, on-chip scratch buffers, tile schedulers, and DMA/vector helpers.
namespace fdm {
constexpr uint32_t kBlockBytes = 32U;
constexpr uint32_t kCubeM = 16U;
constexpr uint32_t kCubeK = 32U;
constexpr uint32_t kCubeKInt4 = 64U;
constexpr uint32_t kFractalBytes = 512U;
constexpr uint32_t kFractalElemsS4 = kFractalBytes * 2U;
constexpr uint32_t kSquareBytes = 1024U; // Two 16x32 INT8 fractals form one 32x32 transpose square.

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

__aicore__ inline constexpr uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1U) / b;
}
__aicore__ inline constexpr uint32_t RoundUp(uint32_t a, uint32_t align) {
    return CeilDiv(a, align) * align;
}
__aicore__ inline int64_t RowOffset(uint32_t row, uint32_t col, uint32_t stride) {
    return static_cast<int64_t>(row) * static_cast<int64_t>(stride) + static_cast<int64_t>(col);
}
// Byte offset of (k, n) in Ascend INT8 NZ [N/32, K/16, 16, 32] layout (k % 16 == 0, n % 32 == 0).
__aicore__ inline int64_t Int8NzOffset(uint32_t k, uint32_t n, uint32_t fullK) {
    return ((static_cast<int64_t>(n / 32U) * static_cast<int64_t>(fullK / 16U)) + static_cast<int64_t>(k / 16U)) *
           static_cast<int64_t>(kFractalBytes);
}
// Byte offset of (k, n) in Ascend INT4 Zn [N/16, K/64, 16_N, 64_K] layout (k % 64 == 0, n % 16 == 0).
__aicore__ inline int64_t Int4ZnByteOffset(uint32_t k, uint32_t n, uint32_t fullK) {
    return ((static_cast<int64_t>(n / kCubeM) * static_cast<int64_t>(fullK / kCubeKInt4)) +
            static_cast<int64_t>(k / kCubeKInt4)) *
           static_cast<int64_t>(kFractalBytes);
}
// Exact W4A8 decomposition for integer half values x in [-128, 127]:
//   x = 16 * hi + lo + 8,  hi = floor(x / 16) in [-8, 7],  lo = (x - 16 * hi) - 8 in [-8, 7].
__aicore__ inline void SplitHalfToS4Pair(const AscendC::LocalTensor<int4b_t> &dstHiS4,
                                         const AscendC::LocalTensor<int4b_t> &dstLoS4,
                                         const AscendC::LocalTensor<half> &srcHalf,
                                         const AscendC::LocalTensor<half> &tmpHalf,
                                         uint32_t count) {
    AscendC::Muls(tmpHalf, srcHalf, static_cast<half>(0.0625f), count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dstHiS4, tmpHalf, AscendC::RoundMode::CAST_FLOOR, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(tmpHalf, dstHiS4, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Axpy(srcHalf, tmpHalf, static_cast<half>(-16.0f), count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(srcHalf, srcHalf, static_cast<half>(-8.0f), count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dstLoS4, srcHalf, AscendC::RoundMode::CAST_RINT, count);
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

// Direct on-chip buffer slice using Ascend C TBuffAddr (Atlas A3 physical buffer capacities).
template <AscendC::TPosition Pos, uint32_t CapacityBytes>
struct OnChipBuffer {
    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> AtByte(size_t byteOffset) const {
        AscendC::TBuffAddr addr{};
        addr.logicPos = static_cast<uint8_t>(Pos);
        addr.bufferHandle = nullptr;
        addr.bufferAddr = static_cast<uint32_t>(byteOffset);
        addr.dataLen = CapacityBytes - static_cast<uint32_t>(byteOffset);
        AscendC::LocalTensor<T> tensor;
        tensor.SetAddr(addr);
        return tensor;
    }
};

struct CoreScratch {
    static constexpr uint32_t kL1Bytes = 512U * 1024U;
    static constexpr uint32_t kL0ABytes = 64U * 1024U;
    static constexpr uint32_t kL0BBytes = 64U * 1024U;
    static constexpr uint32_t kL0CBytes = 128U * 1024U;
    static constexpr uint32_t kUbBytes = 192U * 1024U;

    __aicore__ inline CoreScratch() {
        // Release TPipe::Init()'s pre-set AIC M_MTE1(0..2) flags before Int8NzMatmul manages M_MTE1 directly.
        pipe.Destroy();
    }

    AscendC::TPipe pipe;
    OnChipBuffer<AscendC::TPosition::A1, kL1Bytes> l1;
    OnChipBuffer<AscendC::TPosition::A2, kL0ABytes> l0A;
    OnChipBuffer<AscendC::TPosition::B2, kL0BBytes> l0B;
    OnChipBuffer<AscendC::TPosition::CO1, kL0CBytes> l0C;
    OnChipBuffer<AscendC::TPosition::VECCALC, kUbBytes> ub;
};

// Swizzled M-by-N block scheduler shared by AIC and AIV to guarantee identical tile ordering.
struct TileGrid {
    uint32_t mTotal{0};
    uint32_t nTotal{0};
    uint32_t kTotal{0};
    uint32_t tileM{1};
    uint32_t tileN{1};
    uint32_t mBlocks{0};
    uint32_t nBlocks{0};

    __aicore__ inline void Reset(uint32_t m, uint32_t n, uint32_t k, uint32_t tm, uint32_t tn) {
        mTotal = m;
        nTotal = n;
        kTotal = k;
        tileM = tm;
        tileN = tn;
        mBlocks = CeilDiv(m, tm);
        nBlocks = CeilDiv(n, tn);
    }

    __aicore__ inline uint32_t Count() const {
        return mBlocks * nBlocks;
    }

    __aicore__ inline void TileAt(uint32_t idx, uint32_t &mIdx, uint32_t &nIdx,
                                  uint32_t &actualM, uint32_t &actualN) const {
        constexpr uint32_t kSwizzle = 3U;
        const uint32_t groupSize = kSwizzle * nBlocks;
        const uint32_t groupIdx = idx / groupSize;
        const uint32_t inGroup = idx % groupSize;
        const uint32_t mStart = groupIdx * kSwizzle;
        const uint32_t mSpan = (mStart + kSwizzle <= mBlocks) ? kSwizzle : (mBlocks - mStart);
        mIdx = mStart + (inGroup % mSpan);
        nIdx = inGroup / mSpan;
        const uint32_t mOff = mIdx * tileM;
        const uint32_t nOff = nIdx * tileN;
        actualM = (mOff + tileM <= mTotal) ? tileM : (mTotal - mOff);
        actualN = (nOff + tileN <= nTotal) ? tileN : (nTotal - nOff);
    }
};

// Horizontal row-strip sub-tiler for vector epilogues and dynamic quantization.
struct RowTileGrid {
    uint32_t rows{0};
    uint32_t cols{0};
    uint32_t tileM{1};
    uint32_t tileN{1};
    uint32_t mLoops{0};
    uint32_t nLoops{0};

    __aicore__ inline RowTileGrid(uint32_t rowsIn, uint32_t colsIn, uint32_t tileMIn, uint32_t tileNIn)
        : rows(rowsIn), cols(colsIn), tileM(tileMIn), tileN(tileNIn),
          mLoops(CeilDiv(rowsIn, tileMIn)), nLoops(CeilDiv(colsIn, tileNIn)) {}

    __aicore__ inline uint32_t Count() const {
        return mLoops * nLoops;
    }

    __aicore__ inline void TileAt(uint32_t idx, uint32_t &rowOff, uint32_t &colOff,
                                  uint32_t &actualM, uint32_t &actualN) const {
        const uint32_t mIdx = idx / nLoops;
        const uint32_t nIdx = idx % nLoops;
        rowOff = mIdx * tileM;
        colOff = nIdx * tileN;
        actualM = (rowOff + tileM <= rows) ? tileM : (rows - rowOff);
        actualN = (colOff + tileN <= cols) ? tileN : (cols - colOff);
    }
};

// 2D and 1D GM <-> UB DataCopyPad helpers (dav_c220: GM stride in bytes, UB stride in 32B blocks).
template <typename T>
__aicore__ inline void CopyGm2Ub2D(const AscendC::LocalTensor<T> &ubDst, const AscendC::GlobalTensor<T> &gmSrc,
                                   uint32_t rows, uint32_t cols, uint32_t ubRowStride, uint32_t gmRowStride) {
    const uint32_t rowBytes = cols * static_cast<uint32_t>(sizeof(T));
    const uint32_t srcStrideBytes = (gmRowStride - cols) * static_cast<uint32_t>(sizeof(T));
    const uint32_t ubRowBlocks = ubRowStride * static_cast<uint32_t>(sizeof(T)) / kBlockBytes;
    const uint32_t dstStrideBlocks = ubRowBlocks - CeilDiv(rowBytes, kBlockBytes);
    AscendC::DataCopyExtParams copyParams(static_cast<uint16_t>(rows), rowBytes, srcStrideBytes, dstStrideBlocks, 0U);
    AscendC::DataCopyPadExtParams<T> padParams{false, 0U, 0U, static_cast<T>(0)};
    AscendC::DataCopyPad(ubDst, gmSrc, copyParams, padParams);
}

template <typename T>
__aicore__ inline void CopyUb2Gm2D(const AscendC::GlobalTensor<T> &gmDst, const AscendC::LocalTensor<T> &ubSrc,
                                   uint32_t rows, uint32_t cols, uint32_t gmRowStride, uint32_t ubRowStride) {
    const uint32_t rowBytes = cols * static_cast<uint32_t>(sizeof(T));
    const uint32_t ubRowBlocks = ubRowStride * static_cast<uint32_t>(sizeof(T)) / kBlockBytes;
    const uint32_t srcStrideBlocks = ubRowBlocks - CeilDiv(rowBytes, kBlockBytes);
    const uint32_t dstStrideBytes = (gmRowStride - cols) * static_cast<uint32_t>(sizeof(T));
    AscendC::DataCopyExtParams copyParams(static_cast<uint16_t>(rows), rowBytes, srcStrideBlocks, dstStrideBytes, 0U);
    AscendC::DataCopyPad(gmDst, ubSrc, copyParams);
}

template <typename T>
__aicore__ inline void CopyGm2Ub1D(const AscendC::LocalTensor<T> &ubDst, const AscendC::GlobalTensor<T> &gmSrc,
                                   uint32_t count) {
    AscendC::DataCopyExtParams copyParams(1U, count * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U);
    AscendC::DataCopyPadExtParams<T> padParams{false, 0U, 0U, static_cast<T>(0)};
    AscendC::DataCopyPad(ubDst, gmSrc, copyParams, padParams);
}

template <typename T>
__aicore__ inline void CopyUb2Gm1D(const AscendC::GlobalTensor<T> &gmDst, const AscendC::LocalTensor<T> &ubSrc,
                                   uint32_t count) {
    AscendC::DataCopyExtParams copyParams(1U, count * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U);
    AscendC::DataCopyPad(gmDst, ubSrc, copyParams);
}

// Multiply each row of [rows, cols] FP32 UB tile by rowVec[0..cols) (cols multiple of 64, rows <= 64).
__aicore__ inline void RowBroadcastMul(const AscendC::LocalTensor<float> &dst,
                                       const AscendC::LocalTensor<float> &src,
                                       const AscendC::LocalTensor<float> &rowVec,
                                       uint32_t rows, uint32_t cols) {
    const uint8_t rowBlocks = static_cast<uint8_t>(cols / 8U);
    AscendC::BinaryRepeatParams params(1U, 1U, 1U, rowBlocks, rowBlocks, 0U);
    for (uint32_t col = 0; col < cols; col += 64U) {
        AscendC::Mul(dst[col], src[col], rowVec[col], 64ULL, static_cast<uint8_t>(rows), params);
    }
}

// Add rowVec[0..cols) to each row of [rows, cols] FP32 UB tile (cols multiple of 64, rows <= 64).
__aicore__ inline void RowBroadcastAdd(const AscendC::LocalTensor<float> &dst,
                                       const AscendC::LocalTensor<float> &src,
                                       const AscendC::LocalTensor<float> &rowVec,
                                       uint32_t rows, uint32_t cols) {
    const uint8_t rowBlocks = static_cast<uint8_t>(cols / 8U);
    AscendC::BinaryRepeatParams params(1U, 1U, 1U, rowBlocks, rowBlocks, 0U);
    for (uint32_t col = 0; col < cols; col += 64U) {
        AscendC::Add(dst[col], src[col], rowVec[col], 64ULL, static_cast<uint8_t>(rows), params);
    }
}

// Broadcast each per-row FP32 scalar into one 32B block (8 identical floats) for ColBroadcastMul.
__aicore__ inline void BroadcastPerRow(const AscendC::LocalTensor<float> &dstBlocks,
                                       const AscendC::LocalTensor<float> &srcVec, uint32_t rows) {
    AscendC::Brcb(dstBlocks, srcVec, static_cast<uint8_t>(rows / 8U), AscendC::BrcbRepeatParams(1U, 8U));
}

// Multiply row r of [rows, cols] FP32 UB tile by the scalar replicated in block r of colBlocks.
__aicore__ inline void ColBroadcastMul(const AscendC::LocalTensor<float> &dst,
                                       const AscendC::LocalTensor<float> &src,
                                       const AscendC::LocalTensor<float> &colBlocks,
                                       uint32_t rows, uint32_t cols) {
    const uint8_t rowBlocks = static_cast<uint8_t>(cols / 8U);
    AscendC::BinaryRepeatParams params(1U, 1U, 0U, rowBlocks, rowBlocks, 1U);
    for (uint32_t col = 0; col < cols; col += 64U) {
        AscendC::Mul(dst[col], src[col], colBlocks, 64ULL, static_cast<uint8_t>(rows), params);
    }
}
} // namespace fdm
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
// Single source of truth for the recv_meta symmetric window layout (sized identically in decode_moe.py):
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
constexpr uint32_t W4_GMM1_L1M = 128;
constexpr uint32_t W4_GMM1_L1K = 1024;
constexpr uint32_t W4_GMM1_L0K = 256;
constexpr uint32_t W4_GMM1_EPIM = 32;
constexpr uint32_t W4_GMM2_L1M = 64;
constexpr uint32_t W4_GMM2_L1K = 768;
constexpr uint32_t W4_GMM2_L0K = 256;
constexpr uint32_t W4_GMM2_EPIM = 16;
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
    GlobalTensor<float> expandOutGlobal_;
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
    expandOutGlobal_.SetGlobalBuffer((__gm__ float *)XOut);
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
        // Write FP32 routed sum directly; _fused_moe_sublayer adds shared before the single BF16 round.
        SyncFunc<AscendC::HardEvent::V_MTE3>();
        DataCopy(expandOutGlobal_[tokenIndex * axisH_ + tokenOffset], sumFloatBufLocal, processLen);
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

// BEGIN PyPTO native Ascend C Cube/Vector engines and GMM2 pipeline
namespace fdm {
using namespace Cam;

// C->V tile completion notifier (replaces template callbacks with a direct inline call).
struct SyncNotifier {
    __gm__ uint8_t *flagAddr{nullptr};
    uint8_t idx{0};
    AscendC::LocalTensor<int32_t> scratch;
    mutable int32_t count{0};

    __aicore__ inline void Notify() const {
        PublishSyncFlag(flagAddr, idx, ++count, scratch);
    }
};

// Native Ascend C INT8 RowMajor x INT8 NZ -> INT32 RowMajor Cube GEMM engine (Atlas A3 / dav_c220).
// Streams K tiles through multi-stage L1/L0 buffers with hardware unit-flag Mmad->Fixpipe overlap.
template <uint32_t L1M, uint32_t L1N, uint32_t L1K, uint32_t L0K,
          uint32_t PreloadStages, uint32_t L1AStages, uint32_t L1BStages,
          uint32_t L0AStages, uint32_t L0BStages, bool ShuffleK>
class Int8NzMatmul {
public:
    static constexpr uint32_t kL1ATileBytes = L1M * L1K;
    static constexpr uint32_t kL1BTileBytes = L1N * L1K;
    static constexpr uint32_t kL0ATileBytes = L1M * L0K;
    static constexpr uint32_t kL0BTileBytes = L1N * L0K;
    static constexpr uint32_t kL0CTileBytes = L1M * L1N * sizeof(int32_t);
    static_assert(kL1ATileBytes * L1AStages + kL1BTileBytes * L1BStages <= CoreScratch::kL1Bytes);
    static_assert(kL0ATileBytes * L0AStages <= CoreScratch::kL0ABytes);
    static_assert(kL0BTileBytes * L0BStages <= CoreScratch::kL0BBytes);
    static_assert(kL0CTileBytes <= CoreScratch::kL0CBytes);
    static_assert(L1AStages + L1BStages <= 6U && L0AStages + L0BStages <= 6U);
    static_assert(L1K % L0K == 0U && L0K % kCubeK == 0U);

    __aicore__ inline explicit Int8NzMatmul(CoreScratch &scratch) {
        uint32_t off = 0;
        for (uint32_t i = 0; i < L1AStages; ++i) {
            l1ABufs_[i] = scratch.l1.template AtByte<int8_t>(off + kL1ATileBytes * i);
            l1AEvents_[i] = static_cast<int32_t>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[i]);
        }
        off += kL1ATileBytes * L1AStages;
        for (uint32_t i = 0; i < L1BStages; ++i) {
            l1BBufs_[i] = scratch.l1.template AtByte<int8_t>(off + kL1BTileBytes * i);
            l1BEvents_[i] = static_cast<int32_t>(L1AStages + i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[i]);
        }
        for (uint32_t i = 0; i < L0AStages; ++i) {
            l0ABufs_[i] = scratch.l0A.template AtByte<int8_t>(kL0ATileBytes * i);
            l0AEvents_[i] = static_cast<int32_t>(i);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[i]);
        }
        for (uint32_t i = 0; i < L0BStages; ++i) {
            l0BBufs_[i] = scratch.l0B.template AtByte<int8_t>(kL0BTileBytes * i);
            l0BEvents_[i] = static_cast<int32_t>(L0AStages + i);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[i]);
        }
        l0CBuf_ = scratch.l0C.template AtByte<int32_t>(0);
    }

    __aicore__ inline ~Int8NzMatmul() {
        Flush();
        for (uint32_t i = 0; i < L1AStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[i]);
        }
        for (uint32_t i = 0; i < L1BStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[i]);
        }
        for (uint32_t i = 0; i < L0AStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[i]);
        }
        for (uint32_t i = 0; i < L0BStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[i]);
        }
    }

    __aicore__ inline void ComputeTile(const AscendC::GlobalTensor<int8_t> &gmBlockA, uint32_t strideA,
                                       const AscendC::GlobalTensor<int8_t> &gmBlockB, uint32_t fullKB,
                                       const AscendC::GlobalTensor<int32_t> &gmBlockC, uint32_t strideC,
                                       uint32_t actualM, uint32_t actualN, uint32_t actualK,
                                       const SyncNotifier *afterFixpipe) {
        if (actualM == 0U || actualN == 0U || actualK == 0U) {
            return;
        }
        const uint32_t kTiles = CeilDiv(actualK, L1K);
        const uint32_t mRound = RoundUp(actualM, kCubeM);
        const uint32_t nRound = RoundUp(actualN, kCubeK);
        const uint32_t startTile = ShuffleK ? (static_cast<uint32_t>(::fdm::GetBlockIdx()) % kTiles) : 0U;

        for (uint32_t kLoop = 0; kLoop < kTiles; ++kLoop) {
            uint32_t kIdx = startTile + kLoop;
            if (kIdx >= kTiles) {
                kIdx -= kTiles;
            }
            const uint32_t kOff = kIdx * L1K;
            const uint32_t kActual = (kIdx + 1U < kTiles) ? L1K : (actualK - kOff);

            // GM RowMajor int8 [actualM, kActual] -> L1 zN int8 (16x32 fractals, compact mRound per K strip).
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[l1AId_]);
            AscendC::Nd2NzParams nd2nz{};
            nd2nz.ndNum = 1U;
            nd2nz.nValue = static_cast<uint16_t>(actualM);
            nd2nz.dValue = static_cast<uint16_t>(kActual);
            nd2nz.srcDValue = static_cast<uint16_t>(strideA);
            nd2nz.dstNzC0Stride = static_cast<uint16_t>(mRound);
            nd2nz.dstNzNStride = 1U;
            AscendC::DataCopy(l1ABufs_[l1AId_], gmBlockA[kOff], nd2nz);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEvents_[l1AId_]);

            // GM zN int8 [N/32, K/16, 16, 32] -> L1 zN int8 (compact kActual per 32-col N strip).
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[l1BId_]);
            AscendC::DataCopyParams copyB(static_cast<uint16_t>(nRound / kCubeK),
                                          static_cast<uint16_t>(kActual),
                                          static_cast<uint16_t>(fullKB - kActual), 0U);
            AscendC::DataCopy(l1BBufs_[l1BId_], gmBlockB[static_cast<int64_t>(kOff) * kCubeK], copyB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEvents_[l1BId_]);

            if (pendingCount_ == PreloadStages) {
                ExecuteKTile(pending_[pendingHead_]);
            }

            uint32_t slot = pendingHead_ + pendingCount_;
            if (slot >= PreloadStages) {
                slot -= PreloadStages;
            }
            PendingKTile &tile = pending_[slot];
            tile.l1AId = l1AId_;
            tile.l1BId = l1BId_;
            tile.actualM = actualM;
            tile.actualN = actualN;
            tile.mRound = mRound;
            tile.nRound = nRound;
            tile.kActual = kActual;
            tile.isFirst = (kLoop == 0U);
            tile.isLast = (kLoop + 1U == kTiles);
            if (tile.isLast) {
                tile.gmBlockC = gmBlockC;
                tile.strideC = strideC;
                tile.afterFixpipe = afterFixpipe;
            }

            if (pendingCount_ < PreloadStages) {
                ++pendingCount_;
            } else {
                pendingHead_ = (pendingHead_ + 1U < PreloadStages) ? (pendingHead_ + 1U) : 0U;
            }
            l1AId_ = (l1AId_ + 1U < L1AStages) ? (l1AId_ + 1U) : 0U;
            l1BId_ = (l1BId_ + 1U < L1BStages) ? (l1BId_ + 1U) : 0U;
        }
    }

    __aicore__ inline void Flush() {
        while (pendingCount_ > 0U) {
            ExecuteKTile(pending_[pendingHead_]);
            pendingHead_ = (pendingHead_ + 1U < PreloadStages) ? (pendingHead_ + 1U) : 0U;
            --pendingCount_;
        }
    }

private:
    struct PendingKTile {
        uint32_t l1AId{0};
        uint32_t l1BId{0};
        uint32_t actualM{0};
        uint32_t actualN{0};
        uint32_t mRound{0};
        uint32_t nRound{0};
        uint32_t kActual{0};
        bool isFirst{false};
        bool isLast{false};
        AscendC::GlobalTensor<int32_t> gmBlockC;
        uint32_t strideC{0};
        const SyncNotifier *afterFixpipe{nullptr};
    };

    __aicore__ inline void ExecuteKTile(const PendingKTile &t) {
        const uint32_t kParts = CeilDiv(t.kActual, L0K);
        const uint32_t mFracs = t.mRound / kCubeM;
        const uint32_t nSquares = t.nRound / kCubeK;
        const uint32_t kSquaresTotal = t.kActual / kCubeK;
        auto &l1A = l1ABufs_[t.l1AId];
        auto &l1B = l1BBufs_[t.l1BId];

        for (uint32_t kPart = 0; kPart < kParts; ++kPart) {
            const uint32_t kPartActual = (kPart + 1U < kParts) ? L0K : (t.kActual - kPart * L0K);
            const uint32_t kSubFracs = kPartActual / kCubeK;

            // L1 zN (16x32) -> L0A zZ (16x32), one LoadData call per 16-row M strip.
            auto &l0A = l0ABufs_[l0AId_];
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[l0AId_]);
            if (kPart == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEvents_[t.l1AId]);
            }
            const uint32_t l1ASubOff = kPart * (L0K / kCubeK) * mFracs * kFractalBytes;
            AscendC::LoadData2DParams loadA{};
            loadA.repeatTimes = static_cast<uint8_t>(kSubFracs);
            loadA.srcStride = static_cast<uint16_t>(mFracs);
            for (uint32_t mFrac = 0; mFrac < mFracs; ++mFrac) {
                AscendC::LoadData(l0A[mFrac * kSubFracs * kFractalBytes],
                                  l1A[l1ASubOff + mFrac * kFractalBytes], loadA);
            }
            if (kPart + 1U == kParts) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[t.l1AId]);
            }

            // L1 zN (two 16x32 fractals = 32x32 square) -> L0B Zn (two transposed 32x16 fractals).
            auto &l0B = l0BBufs_[l0BId_];
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[l0BId_]);
            if (kPart == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEvents_[t.l1BId]);
            }
            const uint32_t l1BSubOff = kPart * (L0K / kCubeK) * kSquareBytes;
            AscendC::LoadData2dTransposeParams loadB{};
            loadB.repeatTimes = static_cast<uint8_t>(nSquares);
            loadB.srcStride = static_cast<uint16_t>(kSquaresTotal);
            loadB.dstGap = 1U;
            loadB.dstFracGap = 0U;
            for (uint32_t k32 = 0; k32 < kSubFracs; ++k32) {
                AscendC::LoadDataWithTranspose(l0B[k32 * nSquares * kSquareBytes],
                                               l1B[l1BSubOff + k32 * kSquareBytes], loadB);
            }
            if (kPart + 1U == kParts) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[t.l1BId]);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

            AscendC::MmadParams mmad{};
            mmad.m = static_cast<uint16_t>(t.mRound);
            mmad.n = static_cast<uint16_t>(t.nRound);
            mmad.k = static_cast<uint16_t>(kPartActual);
            mmad.cmatrixInitVal = (t.isFirst && kPart == 0U);
            mmad.cmatrixSource = false;
            mmad.unitFlag = (t.isLast && kPart + 1U == kParts) ? 0b11U : 0b10U;
            AscendC::Mmad(l0CBuf_, l0A, l0B, mmad);
            if (mFracs * (t.nRound / kCubeM) < 10U) {
                AscendC::PipeBarrier<PIPE_M>();
            }

            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[l0BId_]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[l0AId_]);
            l0BId_ = (l0BId_ + 1U < L0BStages) ? (l0BId_ + 1U) : 0U;
            l0AId_ = (l0AId_ + 1U < L0AStages) ? (l0AId_ + 1U) : 0U;
        }

        if (t.isLast) {
            AscendC::FixpipeParamsV220 fix{};
            fix.nSize = static_cast<uint16_t>(t.actualN);
            fix.mSize = static_cast<uint16_t>(t.actualM);
            fix.srcStride = static_cast<uint16_t>(t.mRound);
            fix.dstStride = t.strideC;
            fix.quantPre = QuantMode_t::NoQuant;
            fix.deqScalar = 0ULL;
            fix.ndNum = 1U;
            fix.unitFlag = 0b11U;
            AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(t.gmBlockC, l0CBuf_, fix);
            if (t.afterFixpipe != nullptr) {
                t.afterFixpipe->Notify();
            }
        }
    }

    AscendC::LocalTensor<int8_t> l1ABufs_[L1AStages];
    AscendC::LocalTensor<int8_t> l1BBufs_[L1BStages];
    int32_t l1AEvents_[L1AStages];
    int32_t l1BEvents_[L1BStages];
    uint32_t l1AId_{0};
    uint32_t l1BId_{0};

    AscendC::LocalTensor<int8_t> l0ABufs_[L0AStages];
    AscendC::LocalTensor<int8_t> l0BBufs_[L0BStages];
    int32_t l0AEvents_[L0AStages];
    int32_t l0BEvents_[L0BStages];
    uint32_t l0AId_{0};
    uint32_t l0BId_{0};

    AscendC::LocalTensor<int32_t> l0CBuf_;
    PendingKTile pending_[PreloadStages];
    uint32_t pendingHead_{0};
    uint32_t pendingCount_{0};
};

// Native Ascend C INT4 (paired hi/lo rows) x INT4 Zn -> INT32 RowMajor Cube GEMM engine (dav_c220 mad_s4).
// L1M is logical token count; gmBlockA/gmBlockC store 2*actualM interleaved (hi, lo) rows so B loads once.
template <uint32_t L1M, uint32_t L1N, uint32_t L1K, uint32_t L0K,
          uint32_t PreloadStages, uint32_t L1AStages, uint32_t L1BStages,
          uint32_t L0AStages, uint32_t L0BStages, bool ShuffleK>
class Int4ZnMatmul {
public:
    static constexpr uint32_t kPackedM = 2U * L1M;
    static constexpr uint32_t kL1ATileBytes = kPackedM * (L1K / 2U);
    static constexpr uint32_t kL1BTileBytes = L1N * (L1K / 2U);
    static constexpr uint32_t kL0ATileBytes = kPackedM * (L0K / 2U);
    static constexpr uint32_t kL0BTileBytes = L1N * (L0K / 2U);
    static constexpr uint32_t kL0CTileBytes = kPackedM * L1N * sizeof(int32_t);
    static_assert(kL1ATileBytes * L1AStages + kL1BTileBytes * L1BStages <= CoreScratch::kL1Bytes);
    static_assert(kL0ATileBytes * L0AStages <= CoreScratch::kL0ABytes);
    static_assert(kL0BTileBytes * L0BStages <= CoreScratch::kL0BBytes);
    static_assert(kL0CTileBytes <= CoreScratch::kL0CBytes);
    static_assert(L1AStages + L1BStages <= 6U && L0AStages + L0BStages <= 6U);
    static_assert(L1K % L0K == 0U && L0K % kCubeKInt4 == 0U);

    __aicore__ inline explicit Int4ZnMatmul(CoreScratch &scratch) {
        uint32_t off = 0;
        for (uint32_t i = 0; i < L1AStages; ++i) {
            l1ABufs_[i] = scratch.l1.template AtByte<int8_t>(off + kL1ATileBytes * i);
            l1ABufsS4_[i] = scratch.l1.template AtByte<int4b_t>(off + kL1ATileBytes * i);
            l1AEvents_[i] = static_cast<int32_t>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[i]);
        }
        off += kL1ATileBytes * L1AStages;
        for (uint32_t i = 0; i < L1BStages; ++i) {
            l1BBufs_[i] = scratch.l1.template AtByte<int8_t>(off + kL1BTileBytes * i);
            l1BBufsS4_[i] = scratch.l1.template AtByte<int4b_t>(off + kL1BTileBytes * i);
            l1BEvents_[i] = static_cast<int32_t>(L1AStages + i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[i]);
        }
        for (uint32_t i = 0; i < L0AStages; ++i) {
            l0ABufs_[i] = scratch.l0A.template AtByte<int4b_t>(kL0ATileBytes * i);
            l0AEvents_[i] = static_cast<int32_t>(i);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[i]);
        }
        for (uint32_t i = 0; i < L0BStages; ++i) {
            l0BBufs_[i] = scratch.l0B.template AtByte<int4b_t>(kL0BTileBytes * i);
            l0BEvents_[i] = static_cast<int32_t>(L0AStages + i);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[i]);
        }
        l0CBuf_ = scratch.l0C.template AtByte<int32_t>(0);
    }

    __aicore__ inline ~Int4ZnMatmul() {
        Flush();
        for (uint32_t i = 0; i < L1AStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[i]);
        }
        for (uint32_t i = 0; i < L1BStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[i]);
        }
        for (uint32_t i = 0; i < L0AStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[i]);
        }
        for (uint32_t i = 0; i < L0BStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[i]);
        }
    }

    __aicore__ inline void ComputeTile(const AscendC::GlobalTensor<int8_t> &gmBlockA, uint32_t strideA,
                                       const AscendC::GlobalTensor<int8_t> &gmBlockB, uint32_t fullKB,
                                       const AscendC::GlobalTensor<int32_t> &gmBlockC, uint32_t strideC,
                                       uint32_t actualM, uint32_t actualN, uint32_t actualK,
                                       const SyncNotifier *afterFixpipe) {
        if (actualM == 0U || actualN == 0U || actualK == 0U) {
            return;
        }
        const uint32_t kTiles = CeilDiv(actualK, L1K);
        const uint32_t m2Actual = 2U * actualM;
        const uint32_t m2Round = RoundUp(m2Actual, kCubeM);
        const uint32_t nRound = RoundUp(actualN, kCubeM);
        const uint32_t fullKFracs = fullKB / kCubeKInt4;
        const uint32_t startTile = ShuffleK ? (static_cast<uint32_t>(::fdm::GetBlockIdx()) % kTiles) : 0U;

        for (uint32_t kLoop = 0; kLoop < kTiles; ++kLoop) {
            uint32_t kIdx = startTile + kLoop;
            if (kIdx >= kTiles) {
                kIdx -= kTiles;
            }
            const uint32_t kOff = kIdx * L1K;
            const uint32_t kActual = (kIdx + 1U < kTiles) ? L1K : (actualK - kOff);
            const uint32_t kFracs = kActual / kCubeKInt4;

            // GM RowMajor packed int4 [2*actualM, kActual/2 bytes] -> L1 zN (16x64 int4 = 512B fractals).
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[l1AId_]);
            AscendC::Nd2NzParams nd2nz{};
            nd2nz.ndNum = 1U;
            nd2nz.nValue = static_cast<uint16_t>(m2Actual);
            nd2nz.dValue = static_cast<uint16_t>(kActual / 2U);
            nd2nz.srcDValue = static_cast<uint16_t>(strideA / 2U);
            nd2nz.dstNzC0Stride = static_cast<uint16_t>(m2Round);
            nd2nz.dstNzNStride = 1U;
            AscendC::DataCopy(l1ABufs_[l1AId_], gmBlockA[kOff / 2U], nd2nz);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEvents_[l1AId_]);

            // GM Zn int4 [N/16, fullK/64, 512B] -> L1 Zn int4 (16 blocks of 32B per 512B fractal).
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[l1BId_]);
            AscendC::DataCopyParams copyB(static_cast<uint16_t>(nRound / kCubeM),
                                          static_cast<uint16_t>(kFracs * 16U),
                                          static_cast<uint16_t>((fullKFracs - kFracs) * 16U), 0U);
            AscendC::DataCopy(l1BBufs_[l1BId_],
                              gmBlockB[static_cast<int64_t>(kOff / kCubeKInt4) * kFractalBytes], copyB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEvents_[l1BId_]);

            if (pendingCount_ == PreloadStages) {
                ExecuteKTile(pending_[pendingHead_]);
            }

            uint32_t slot = pendingHead_ + pendingCount_;
            if (slot >= PreloadStages) {
                slot -= PreloadStages;
            }
            PendingKTile &tile = pending_[slot];
            tile.l1AId = l1AId_;
            tile.l1BId = l1BId_;
            tile.m2Actual = m2Actual;
            tile.actualN = actualN;
            tile.m2Round = m2Round;
            tile.nRound = nRound;
            tile.kActual = kActual;
            tile.isFirst = (kLoop == 0U);
            tile.isLast = (kLoop + 1U == kTiles);
            if (tile.isLast) {
                tile.gmBlockC = gmBlockC;
                tile.strideC = strideC;
                tile.afterFixpipe = afterFixpipe;
            }

            if (pendingCount_ < PreloadStages) {
                ++pendingCount_;
            } else {
                pendingHead_ = (pendingHead_ + 1U < PreloadStages) ? (pendingHead_ + 1U) : 0U;
            }
            l1AId_ = (l1AId_ + 1U < L1AStages) ? (l1AId_ + 1U) : 0U;
            l1BId_ = (l1BId_ + 1U < L1BStages) ? (l1BId_ + 1U) : 0U;
        }
    }

    __aicore__ inline void Flush() {
        while (pendingCount_ > 0U) {
            ExecuteKTile(pending_[pendingHead_]);
            pendingHead_ = (pendingHead_ + 1U < PreloadStages) ? (pendingHead_ + 1U) : 0U;
            --pendingCount_;
        }
    }

private:
    struct PendingKTile {
        uint32_t l1AId{0};
        uint32_t l1BId{0};
        uint32_t m2Actual{0};
        uint32_t actualN{0};
        uint32_t m2Round{0};
        uint32_t nRound{0};
        uint32_t kActual{0};
        bool isFirst{false};
        bool isLast{false};
        AscendC::GlobalTensor<int32_t> gmBlockC;
        uint32_t strideC{0};
        const SyncNotifier *afterFixpipe{nullptr};
    };

    __aicore__ inline void ExecuteKTile(const PendingKTile &t) {
        const uint32_t kParts = CeilDiv(t.kActual, L0K);
        const uint32_t mFracs = t.m2Round / kCubeM;
        const uint32_t nFracs = t.nRound / kCubeM;
        const uint32_t kFracsTotal = t.kActual / kCubeKInt4;
        auto &l1A = l1ABufsS4_[t.l1AId];
        auto &l1B = l1BBufsS4_[t.l1BId];

        for (uint32_t kPart = 0; kPart < kParts; ++kPart) {
            const uint32_t kPartActual = (kPart + 1U < kParts) ? L0K : (t.kActual - kPart * L0K);
            const uint32_t kSubFracs = kPartActual / kCubeKInt4;

            // L1 zN (16x64 int4) -> L0A Zz (16x64 int4) via load_cbuf_to_ca_s4.
            auto &l0A = l0ABufs_[l0AId_];
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[l0AId_]);
            if (kPart == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEvents_[t.l1AId]);
            }
            const uint32_t l1ASubOff = kPart * (L0K / kCubeKInt4) * mFracs * kFractalElemsS4;
            AscendC::LoadData2DParams loadA{};
            loadA.repeatTimes = static_cast<uint8_t>(kSubFracs);
            loadA.srcStride = static_cast<uint16_t>(mFracs);
            for (uint32_t mFrac = 0; mFrac < mFracs; ++mFrac) {
                AscendC::LoadData(l0A[mFrac * kSubFracs * kFractalElemsS4],
                                  l1A[l1ASubOff + mFrac * kFractalElemsS4], loadA);
            }
            if (kPart + 1U == kParts) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[t.l1AId]);
            }

            // L1 Zn (16_N x 64_K int4) -> L0B Zn (16_N x 64_K int4) via load_cbuf_to_cb_s4 (no transpose).
            auto &l0B = l0BBufs_[l0BId_];
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[l0BId_]);
            if (kPart == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEvents_[t.l1BId]);
            }
            const uint32_t l1BSubOff = kPart * (L0K / kCubeKInt4) * kFractalElemsS4;
            AscendC::LoadData2DParams loadB{};
            loadB.repeatTimes = static_cast<uint8_t>(nFracs);
            loadB.srcStride = static_cast<uint16_t>(kFracsTotal);
            loadB.dstGap = 0U;
            for (uint32_t k64 = 0; k64 < kSubFracs; ++k64) {
                AscendC::LoadData(l0B[k64 * nFracs * kFractalElemsS4],
                                  l1B[l1BSubOff + k64 * kFractalElemsS4], loadB);
            }
            if (kPart + 1U == kParts) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[t.l1BId]);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

            AscendC::MmadParams mmad{};
            mmad.m = static_cast<uint16_t>(t.m2Round);
            mmad.n = static_cast<uint16_t>(t.nRound);
            mmad.k = static_cast<uint16_t>(kPartActual);
            mmad.cmatrixInitVal = (t.isFirst && kPart == 0U);
            mmad.cmatrixSource = false;
            mmad.unitFlag = (t.isLast && kPart + 1U == kParts) ? 0b11U : 0b10U;
            AscendC::Mmad(l0CBuf_, l0A, l0B, mmad);
            if (mFracs * nFracs < 10U) {
                AscendC::PipeBarrier<PIPE_M>();
            }

            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[l0BId_]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[l0AId_]);
            l0BId_ = (l0BId_ + 1U < L0BStages) ? (l0BId_ + 1U) : 0U;
            l0AId_ = (l0AId_ + 1U < L0AStages) ? (l0AId_ + 1U) : 0U;
        }

        if (t.isLast) {
            AscendC::FixpipeParamsV220 fix{};
            fix.nSize = static_cast<uint16_t>(t.actualN);
            fix.mSize = static_cast<uint16_t>(t.m2Actual);
            fix.srcStride = static_cast<uint16_t>(t.m2Round);
            fix.dstStride = t.strideC;
            fix.quantPre = QuantMode_t::NoQuant;
            fix.deqScalar = 0ULL;
            fix.ndNum = 1U;
            fix.unitFlag = 0b11U;
            AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(t.gmBlockC, l0CBuf_, fix);
            if (t.afterFixpipe != nullptr) {
                t.afterFixpipe->Notify();
            }
        }
    }

    AscendC::LocalTensor<int8_t> l1ABufs_[L1AStages];
    AscendC::LocalTensor<int4b_t> l1ABufsS4_[L1AStages];
    AscendC::LocalTensor<int8_t> l1BBufs_[L1BStages];
    AscendC::LocalTensor<int4b_t> l1BBufsS4_[L1BStages];
    int32_t l1AEvents_[L1AStages];
    int32_t l1BEvents_[L1BStages];
    uint32_t l1AId_{0};
    uint32_t l1BId_{0};

    AscendC::LocalTensor<int4b_t> l0ABufs_[L0AStages];
    AscendC::LocalTensor<int4b_t> l0BBufs_[L0BStages];
    int32_t l0AEvents_[L0AStages];
    int32_t l0BEvents_[L0BStages];
    uint32_t l0AId_{0};
    uint32_t l0BId_{0};

    AscendC::LocalTensor<int32_t> l0CBuf_;
    PendingKTile pending_[PreloadStages];
    uint32_t pendingHead_{0};
    uint32_t pendingCount_{0};
};

// Vector epilogue for GMM1: per-token + per-channel FP32 dequant, BF16 rounding, clamped SiLU/up.
template <uint32_t EpiM, uint32_t EpiN, bool IsInt4 = false>
class SwigluDequantEpilogue {
public:
    static constexpr uint32_t kTileCount = EpiM * EpiN;
    static_assert(EpiM % 8U == 0U && EpiN % 64U == 0U);
    static_assert(kTileCount * ((IsInt4 ? 2U : 1U) * sizeof(int32_t) + 3U * sizeof(float)) +
                  ((IsInt4 ? 2U : 1U) * EpiN + EpiM) * sizeof(float) + EpiM * kBlockBytes <= CoreScratch::kUbBytes);

    struct Params {
        __gm__ int32_t *ptrC{nullptr};
        __gm__ float *ptrScale{nullptr};
        __gm__ float *ptrPerTokenScale{nullptr};
        __gm__ float *ptrD{nullptr};
        uint32_t strideN{0};
        __gm__ float *ptrBiasLeft{nullptr};
        __gm__ float *ptrBiasRight{nullptr};
    };

    __aicore__ inline SwigluDequantEpilogue(const CoreScratch &scratch, size_t *ubOffsetPtr = nullptr) {
        size_t off = (ubOffsetPtr != nullptr) ? *ubOffsetPtr : 0U;
        ubC_ = scratch.ub.template AtByte<int32_t>(off);
        off += kTileCount * sizeof(int32_t);
        if constexpr (IsInt4) {
            ubCLo_ = scratch.ub.template AtByte<int32_t>(off);
            off += kTileCount * sizeof(int32_t);
        }
        ubScale_ = scratch.ub.template AtByte<float>(off);
        off += EpiN * sizeof(float);
        if constexpr (IsInt4) {
            ubBias_ = scratch.ub.template AtByte<float>(off);
            off += EpiN * sizeof(float);
        }
        ubPerTokenScale_ = scratch.ub.template AtByte<float>(off);
        off += EpiM * sizeof(float);
        ubD_ = scratch.ub.template AtByte<float>(off);
        off += kTileCount * sizeof(float);
        ubTmp_ = scratch.ub.template AtByte<float>(off);
        off += kTileCount * sizeof(float);
        ubRowBlocks_ = scratch.ub.template AtByte<float>(off);
        off += EpiM * kBlockBytes;
        ubDenom_ = scratch.ub.template AtByte<float>(off);
        off += kTileCount * sizeof(float);
        if (ubOffsetPtr != nullptr) {
            *ubOffsetPtr = off;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        if constexpr (IsInt4) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    }

    __aicore__ inline ~SwigluDequantEpilogue() {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
        if constexpr (IsInt4) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }

    __aicore__ inline void UpdateParams(const Params &p) {
        params_ = p;
    }

    __aicore__ inline void Run(uint32_t blockRowOff, uint32_t blockColOff,
                               uint32_t actualBlockM, uint32_t actualBlockN, bool singleAiv) {
        if (actualBlockM == 0U || actualBlockN == 0U) {
            return;
        }
        const uint32_t halfN = params_.strideN >> 1U;
        const bool isLeft = blockColOff < halfN;
        AscendC::GlobalTensor<int32_t> gmC;
        gmC.SetGlobalBuffer(params_.ptrC);
        AscendC::GlobalTensor<float> gmScale;
        gmScale.SetGlobalBuffer(params_.ptrScale);
        AscendC::GlobalTensor<float> gmPerTokenScale;
        gmPerTokenScale.SetGlobalBuffer(params_.ptrPerTokenScale);
        AscendC::GlobalTensor<float> gmD;
        gmD.SetGlobalBuffer(params_.ptrD);
        AscendC::GlobalTensor<float> gmBias;
        if constexpr (IsInt4) {
            gmBias.SetGlobalBuffer(isLeft ? params_.ptrBiasLeft : params_.ptrBiasRight);
        }

        RowTileGrid subGrid(actualBlockM, actualBlockN, EpiM, EpiN);
        const uint32_t loops = subGrid.Count();
        const uint32_t subIdx = singleAiv ? 0U : static_cast<uint32_t>(::fdm::GetSubBlockIdx());
        const uint32_t subNum = singleAiv ? 1U : static_cast<uint32_t>(::fdm::GetSubBlockNum());
        for (uint32_t i = subIdx; i < loops; i += subNum) {
            uint32_t rSub = 0, cSub = 0, aM = 0, aN = 0;
            subGrid.TileAt(i, rSub, cSub, aM, aN);
            const uint32_t row = blockRowOff + rSub;
            const uint32_t col = blockColOff + cSub;
            const int64_t matOff = RowOffset(row, col, params_.strideN);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            if constexpr (IsInt4) {
                CopyGm2Ub2D(ubC_, gmC[RowOffset(2U * row, col, params_.strideN)],
                            aM, aN, EpiN, 2U * params_.strideN);
                CopyGm2Ub2D(ubCLo_, gmC[RowOffset(2U * row + 1U, col, params_.strideN)],
                            aM, aN, EpiN, 2U * params_.strideN);
            } else {
                CopyGm2Ub2D(ubC_, gmC[matOff], aM, aN, EpiN, params_.strideN);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            CopyGm2Ub1D(ubScale_, gmScale[col], aN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
            CopyGm2Ub1D(ubPerTokenScale_, gmPerTokenScale[row], aM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);

            if constexpr (IsInt4) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
                CopyGm2Ub1D(ubBias_, gmBias[isLeft ? col : (col - halfN)], aN);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
            }

            const uint32_t activeM = IsInt4 ? RoundUp(aM, 8U) : EpiM;
            const uint32_t activeCount = activeM * EpiN;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(ubTmp_, ubC_, AscendC::RoundMode::CAST_RINT, activeCount);
            if constexpr (IsInt4) {
                AscendC::Cast(ubDenom_, ubCLo_, AscendC::RoundMode::CAST_RINT, activeCount);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);

            if constexpr (IsInt4) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubTmp_, ubTmp_, 16.0f, activeCount);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubTmp_, ubTmp_, ubDenom_, activeCount);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
                AscendC::PipeBarrier<PIPE_V>();
                RowBroadcastAdd(ubTmp_, ubTmp_, ubBias_, activeM, EpiN);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
            RowBroadcastMul(ubTmp_, ubTmp_, ubScale_, activeM, EpiN);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
            BroadcastPerRow(ubRowBlocks_, ubPerTokenScale_, activeM);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);

            AscendC::PipeBarrier<PIPE_V>();
            ColBroadcastMul(ubTmp_, ubTmp_, ubRowBlocks_, activeM, EpiN);
            ::fdm::roundBF16(ubTmp_, ubDenom_, activeCount);
            if (isLeft) {
                AscendC::Mins(ubTmp_, ubTmp_, 10.0f, activeCount);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubDenom_, ubTmp_, -1.0f, activeCount);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(ubDenom_, ubDenom_, activeCount);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ubDenom_, ubDenom_, 1.0f, activeCount);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::Div(ubD_, ubTmp_, ubDenom_, activeCount);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::Maxs(ubTmp_, ubTmp_, -10.0f, activeCount);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(ubD_, ubTmp_, 10.0f, activeCount);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            CopyUb2Gm2D(gmD[matOff], ubD_, aM, aN, params_.strideN, EpiN);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        }
    }

private:
    Params params_{};
    AscendC::LocalTensor<int32_t> ubC_;
    AscendC::LocalTensor<int32_t> ubCLo_;
    AscendC::LocalTensor<float> ubScale_;
    AscendC::LocalTensor<float> ubBias_;
    AscendC::LocalTensor<float> ubPerTokenScale_;
    AscendC::LocalTensor<float> ubD_;
    AscendC::LocalTensor<float> ubTmp_;
    AscendC::LocalTensor<float> ubRowBlocks_;
    AscendC::LocalTensor<float> ubDenom_;
};

// Vector epilogue for GMM2: per-token + per-channel dequant to BF16 and fused EP combine send.
template <uint32_t EpiM, uint32_t EpiN, typename ElementD, bool IsInt4 = false>
class CombineDequantEpilogue {
public:
    static constexpr uint32_t kTileCount = EpiM * EpiN;
    static_assert(EpiM % 8U == 0U && EpiN % 64U == 0U);

    struct Params {
        __gm__ int32_t *ptrC{nullptr};
        __gm__ float *ptrScale{nullptr};
        __gm__ float *ptrPerTokenScale{nullptr};
        __gm__ ElementD *ptrD{nullptr};
        uint32_t strideN{0};
        __gm__ float *ptrBias{nullptr};
    };

    __aicore__ inline CombineDequantEpilogue(const CoreScratch &scratch,
                                             MoeDistributeCombineImpl::CombineCalcInfo &calcInfo)
        : calcInfo_(calcInfo) {
        size_t off = 0U;
        ubC_ = scratch.ub.template AtByte<int32_t>(off);
        off += kTileCount * sizeof(int32_t);
        if constexpr (IsInt4) {
            ubCLo_ = scratch.ub.template AtByte<int32_t>(off);
            off += kTileCount * sizeof(int32_t);
        }
        ubScale_ = scratch.ub.template AtByte<float>(off);
        off += EpiN * sizeof(float);
        if constexpr (IsInt4) {
            ubBias_ = scratch.ub.template AtByte<float>(off);
            off += EpiN * sizeof(float);
        }
        ubPerTokenScale_ = scratch.ub.template AtByte<float>(off);
        off += EpiM * sizeof(float);
        ubD_ = scratch.ub.template AtByte<ElementD>(off);
        off += kTileCount * sizeof(ElementD);
        ubCFp32_ = scratch.ub.template AtByte<float>(off);
        off += kTileCount * sizeof(float);
        ubMul_ = scratch.ub.template AtByte<float>(off);
        off += kTileCount * sizeof(float);
        ubRowBlocks_ = scratch.ub.template AtByte<float>(off);
        off += EpiM * kBlockBytes;
        off = RoundUp(static_cast<uint32_t>(off), MoeDistributeCombineImpl::UB_ALIGN);
        epSendCountLocal_ = scratch.ub.template AtByte<int32_t>(off);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        if constexpr (IsInt4) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    }

    __aicore__ inline ~CombineDequantEpilogue() {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
        if constexpr (IsInt4) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }

    __aicore__ inline void UpdateParams(const Params &p) {
        params_ = p;
    }

    __aicore__ inline void Run(int64_t groupOffsetD, uint32_t expertIdx,
                               uint32_t blockRowOff, uint32_t blockColOff,
                               uint32_t actualBlockM, uint32_t actualBlockN) {
        if (actualBlockM == 0U || actualBlockN == 0U) {
            return;
        }
        expertOffset_ = expertIdx * calcInfo_.epWorldSize_;
        AscendC::GlobalTensor<int32_t> gmC;
        gmC.SetGlobalBuffer(params_.ptrC);
        AscendC::GlobalTensor<float> gmScale;
        gmScale.SetGlobalBuffer(params_.ptrScale);
        AscendC::GlobalTensor<float> gmPerTokenScale;
        gmPerTokenScale.SetGlobalBuffer(params_.ptrPerTokenScale);
        AscendC::GlobalTensor<ElementD> gmD;
        gmD.SetGlobalBuffer(params_.ptrD);
        AscendC::GlobalTensor<float> gmBias;
        if constexpr (IsInt4) {
            gmBias.SetGlobalBuffer(params_.ptrBias);
        }

        RowTileGrid subGrid(actualBlockM, actualBlockN, EpiM, EpiN);
        const uint32_t loops = subGrid.Count();
        const uint32_t subIdx = (expertIdx == UINT32_MAX) ? 0U : static_cast<uint32_t>(::fdm::GetSubBlockIdx());
        const uint32_t subNum = (expertIdx == UINT32_MAX) ? 1U : static_cast<uint32_t>(::fdm::GetSubBlockNum());
        for (uint32_t i = subIdx; i < loops; i += subNum) {
            uint32_t rSub = 0, cSub = 0, aM = 0, aN = 0;
            subGrid.TileAt(i, rSub, cSub, aM, aN);
            const uint32_t row = blockRowOff + rSub;
            const uint32_t col = blockColOff + cSub;
            const int64_t tileOff = RowOffset(row, col, params_.strideN);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            if constexpr (IsInt4) {
                CopyGm2Ub2D(ubC_, gmC[RowOffset(2U * row, col, params_.strideN)],
                            aM, aN, EpiN, 2U * params_.strideN);
                CopyGm2Ub2D(ubCLo_, gmC[RowOffset(2U * row + 1U, col, params_.strideN)],
                            aM, aN, EpiN, 2U * params_.strideN);
            } else {
                CopyGm2Ub2D(ubC_, gmC[tileOff], aM, aN, EpiN, params_.strideN);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            CopyGm2Ub1D(ubScale_, gmScale[col], aN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
            CopyGm2Ub1D(ubPerTokenScale_, gmPerTokenScale[row], aM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);

            if constexpr (IsInt4) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
                CopyGm2Ub1D(ubBias_, gmBias[col], aN);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
            }

            const uint32_t activeM = IsInt4 ? RoundUp(aM, 8U) : EpiM;
            const uint32_t activeCount = activeM * EpiN;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(ubCFp32_, ubC_, AscendC::RoundMode::CAST_RINT, activeCount);
            if constexpr (IsInt4) {
                AscendC::Cast(ubMul_, ubCLo_, AscendC::RoundMode::CAST_RINT, activeCount);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);

            if constexpr (IsInt4) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubCFp32_, ubCFp32_, 16.0f, activeCount);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubCFp32_, ubCFp32_, ubMul_, activeCount);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
                AscendC::PipeBarrier<PIPE_V>();
                RowBroadcastAdd(ubCFp32_, ubCFp32_, ubBias_, activeM, EpiN);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
            RowBroadcastMul(ubMul_, ubCFp32_, ubScale_, activeM, EpiN);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
            BroadcastPerRow(ubRowBlocks_, ubPerTokenScale_, activeM);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);

            AscendC::PipeBarrier<PIPE_V>();
            ColBroadcastMul(ubCFp32_, ubMul_, ubRowBlocks_, activeM, EpiN);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::Cast(ubD_, ubCFp32_, AscendC::RoundMode::CAST_RINT, activeCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            if (expertIdx == UINT32_MAX) {
                CopyUb2Gm2D(gmD[tileOff], ubD_, aM, aN, params_.strideN, EpiN);
            } else {
                DoCombineSend(aM, aN, groupOffsetD, expertIdx, static_cast<uint32_t>(tileOff));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        }
    }

private:
    __aicore__ inline GM_ADDR GetWinAddrByRankId(int32_t rankId, uint8_t expertLocalId) {
        return calcInfo_.window.data(rankId) + calcInfo_.winDataSizeOffset_ +
               expertLocalId * calcInfo_.expertPerSizeOnWin_ + rankId * OPT_RANK_OFFSET;
    }

    __aicore__ inline void DoCombineSend(uint32_t aM, uint32_t aN, int64_t groupOffsetD,
                                         uint32_t expertIdx, uint32_t tileOffsetD) {
        if (!epSendCountLoaded_) {
            AscendC::GlobalTensor<int32_t> epSendCountGM;
            epSendCountGM.SetGlobalBuffer((__gm__ int32_t *)calcInfo_.epSendCount_);
            const AscendC::DataCopyExtParams epSendCntParams = {
                1U, static_cast<uint32_t>(calcInfo_.moeSendNum_ * sizeof(uint32_t)), 0U, 0U, 0U};
            const AscendC::DataCopyPadExtParams<int32_t> copyPadParams{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(epSendCountLocal_, epSendCountGM, epSendCntParams, copyPadParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            epSendCountLoaded_ = true;
        }

        const uint32_t rowBytes = aN * static_cast<uint32_t>(sizeof(ElementD));
        const uint32_t srcStrideBlocks =
            EpiN * static_cast<uint32_t>(sizeof(ElementD)) / kBlockBytes - CeilDiv(rowBytes, kBlockBytes);
        const uint32_t dstStrideBytes = (params_.strideN - aN) * static_cast<uint32_t>(sizeof(ElementD));
        const int64_t offsetD = groupOffsetD + tileOffsetD;
        const uint32_t startToken = static_cast<uint32_t>(offsetD / calcInfo_.axisH_);
        const uint32_t tokenOffset = static_cast<uint32_t>(offsetD - static_cast<int64_t>(startToken) * calcInfo_.axisH_);
        uint32_t itToken = startToken;
        const uint32_t endToken = startToken + aM;
        uint32_t sendCount = (expertIdx == 0U) ? 0U : static_cast<uint32_t>(epSendCountLocal_.GetValue(expertOffset_ - 1U));
        for (uint32_t epRank = 0U; epRank < calcInfo_.epWorldSize_ && itToken < endToken; ++epRank) {
            const uint32_t prevSendCount = sendCount;
            sendCount = static_cast<uint32_t>(epSendCountLocal_.GetValue(expertOffset_ + epRank));
            if (prevSendCount <= itToken && itToken < sendCount) {
                const uint32_t copyTokens = (sendCount < endToken ? sendCount : endToken) - itToken;
                AscendC::DataCopyExtParams copyParams(static_cast<uint16_t>(copyTokens), rowBytes,
                                                      srcStrideBlocks, dstStrideBytes, 0U);
                GM_ADDR rankGM = GetWinAddrByRankId(static_cast<int32_t>(epRank), static_cast<uint8_t>(expertIdx)) +
                                 calcInfo_.epRankId_ * calcInfo_.moeExpertPerRankNum_ * calcInfo_.expertPerSizeOnWin_;
                AscendC::GlobalTensor<ElementD> rankWindow;
                rankWindow.SetGlobalBuffer((__gm__ ElementD *)rankGM);
                AscendC::DataCopyPad(rankWindow[(itToken - prevSendCount) * calcInfo_.axisH_ + tokenOffset],
                                     ubD_[(itToken - startToken) * EpiN], copyParams);
                itToken += copyTokens;
            }
        }
    }

    Params params_{};
    MoeDistributeCombineImpl::CombineCalcInfo calcInfo_;
    AscendC::LocalTensor<int32_t> ubC_;
    AscendC::LocalTensor<int32_t> ubCLo_;
    AscendC::LocalTensor<float> ubScale_;
    AscendC::LocalTensor<float> ubBias_;
    AscendC::LocalTensor<float> ubPerTokenScale_;
    AscendC::LocalTensor<ElementD> ubD_;
    AscendC::LocalTensor<float> ubCFp32_;
    AscendC::LocalTensor<float> ubMul_;
    AscendC::LocalTensor<float> ubRowBlocks_;
    AscendC::LocalTensor<int32_t> epSendCountLocal_;
    bool epSendCountLoaded_{false};
    uint32_t expertOffset_{0};
};

// Multiply clamped silu(gate) and up halves from SwigluDequantEpilogue, scale routed rows by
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

__aicore__ inline void SyncEpilogueQuantHandoff() {
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EPILOGUE_QUANT_HANDOFF_EVENT_ID);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EPILOGUE_QUANT_HANDOFF_EVENT_ID);
}

__aicore__ inline void CalQuantRow(uint32_t column, uint32_t &row) {
    row = QuantSpaceInfo::QUANT_SPACE_FACTOR / column;
    row = row < QuantSpaceInfo::MAX_QUANT_ROW_ONCE ? row : QuantSpaceInfo::MAX_QUANT_ROW_ONCE;
}

template <bool IsInt4 = false>
class SwigluDynamicQuant {
public:
    struct Params {
        __gm__ float *ptrInput{nullptr};
        uint32_t inputCols{0};
        __gm__ float *ptrDequantScale{nullptr};
        __gm__ int8_t *ptrOutput{nullptr};
        uint32_t outputCols{0};
        uint32_t tileRow{0};
        uint32_t tileColumn{0};
        __gm__ float *routeWeights{nullptr};
    };

    __aicore__ inline SwigluDynamicQuant(const CoreScratch &scratch, const Params &p) : params_(p) {
        size_t off = 0U;
        tileRow_ = p.tileRow;
        tileColumn_ = p.tileColumn;
        tileCount_ = tileRow_ * tileColumn_;
        halfTileColumn_ = tileColumn_ >> 1U;
        halfTileCount_ = tileRow_ * halfTileColumn_;
        ubInput_ = scratch.ub.template AtByte<float>(off);
        off += tileCount_ * sizeof(float);
        ubDequantScale_ = scratch.ub.template AtByte<float>(off);
        off += RoundUp(tileRow_ * static_cast<uint32_t>(sizeof(float)), QuantSpaceInfo::UB_SIZE);
        ubOutput_ = scratch.ub.template AtByte<int8_t>(off);
        off += tileCount_ * sizeof(int8_t);
        ubAbs_ = scratch.ub.template AtByte<float>(off);
        off += tileCount_ * sizeof(float);
        ubMax_ = scratch.ub.template AtByte<float>(off);
        off += halfTileCount_ * sizeof(float);
        ubReduceMax_ = scratch.ub.template AtByte<float>(off);
        off += RoundUp(tileRow_ * QuantSpaceInfo::REDUCE_MAX_DST_STRIDE * static_cast<uint32_t>(sizeof(float)),
                       QuantSpaceInfo::UB_SIZE);
        ubQuantScale_ = scratch.ub.template AtByte<float>(off);
        ubInputTmp_ = ubAbs_;
        ubInputRightHalf_ = ubAbs_;
        ubQuantF32_ = ubAbs_;
        ubQuantS32_ = ubAbs_.ReinterpretCast<int32_t>();
        ubQuantF16_ = ubAbs_.ReinterpretCast<half>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_OUTPUT_EVENT_ID);
    }

    __aicore__ inline ~SwigluDynamicQuant() {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_OUTPUT_EVENT_ID);
    }

    __aicore__ inline void UpdateParams(const Params &p) {
        params_ = p;
    }

    __aicore__ inline void Run(uint32_t blockRowOff, uint32_t blockColOff,
                               uint32_t actualBlockM, uint32_t actualBlockN, bool singleAiv) {
        AscendC::GlobalTensor<float> gmInput;
        gmInput.SetGlobalBuffer(params_.ptrInput);
        AscendC::GlobalTensor<float> gmDequantScale;
        gmDequantScale.SetGlobalBuffer(params_.ptrDequantScale);
        AscendC::GlobalTensor<int8_t> gmOutput;
        gmOutput.SetGlobalBuffer(params_.ptrOutput);
        RowTileGrid subGrid(actualBlockM, actualBlockN, tileRow_, tileColumn_);
        const uint32_t loops = subGrid.Count();
        const uint32_t subIdx = singleAiv ? 0U : static_cast<uint32_t>(::fdm::GetSubBlockIdx());
        const uint32_t subNum = singleAiv ? 1U : static_cast<uint32_t>(::fdm::GetSubBlockNum());
        for (uint32_t i = subIdx; i < loops; i += subNum) {
            uint32_t rSub = 0, cSub = 0, aM = 0, aN = 0;
            subGrid.TileAt(i, rSub, cSub, aM, aN);
            const uint32_t row = blockRowOff + rSub;
            const uint32_t col = blockColOff + cSub;
            QuantTileComputeScales(row, col, aM, aN, gmInput);
            QuantTileEmitOutput(row, col, aM, aN, gmDequantScale, gmOutput);
        }
    }

private:
    __aicore__ inline void QuantTileComputeScales(uint32_t row, uint32_t col, uint32_t aM, uint32_t aN,
                                                  const AscendC::GlobalTensor<float> &gmInput) {
        const int64_t inOff = RowOffset(row, col, params_.inputCols);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
        CopyGm2Ub2D(ubInput_, gmInput[inOff], aM, aN, tileColumn_, params_.inputCols);
        CopyGm2Ub2D(ubInputRightHalf_, gmInput[inOff + static_cast<int64_t>(params_.inputCols >> 1)],
                    aM, aN, tileColumn_, params_.inputCols);
        if (params_.routeWeights != nullptr) {
            AscendC::GlobalTensor<float> weights;
            weights.SetGlobalBuffer(params_.routeWeights + row);
            CopyGm2Ub1D(ubQuantScale_, weights, aM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(BLOCK_QUANT_INPUT_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(BLOCK_QUANT_INPUT_EVENT_ID);
        }
        const uint32_t activeRows = IsInt4 ? aM : tileRow_;
        const uint32_t activeCount = activeRows * tileColumn_;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::Mul(ubInput_, ubInput_, ubInputRightHalf_, activeCount);
        AscendC::PipeBarrier<PIPE_V>();
        if (params_.routeWeights != nullptr) {
            for (uint32_t r = 0; r < aM; ++r) {
                auto values = ubInput_[r * tileColumn_];
                AscendC::Muls(values, values, ubQuantScale_.GetValue(r), tileColumn_);
            }
        }
        ::fdm::roundBF16(ubInput_, ubMax_, activeCount);
        AscendC::Abs(ubAbs_, ubInput_, activeCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(ubAbs_, ubAbs_, 127.0e-30f, activeCount);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < activeRows; ++r) {
            AscendC::Max(ubMax_[r * halfTileColumn_], ubAbs_[r * tileColumn_],
                         ubAbs_[r * tileColumn_ + halfTileColumn_], halfTileColumn_);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubInputTmp_, ubInput_, 127.0f, activeCount);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < activeRows; ++r) {
            AscendC::ReduceMax<float>(ubReduceMax_[r * QuantSpaceInfo::REDUCE_MAX_DST_STRIDE],
                                      ubMax_[r * halfTileColumn_], ubInput_[r * halfTileColumn_],
                                      halfTileColumn_, false);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceMax(ubQuantScale_, ubReduceMax_, 1, activeRows, 1, 1, 1,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::Muls(ubDequantScale_, ubQuantScale_, 1.0f / 127.0f, activeRows);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_INPUT_EVENT_ID);
    }

    __aicore__ inline void QuantTileEmitOutput(uint32_t row, uint32_t col, uint32_t aM, uint32_t aN,
                                               const AscendC::GlobalTensor<float> &gmDequantScale,
                                               const AscendC::GlobalTensor<int8_t> &gmOutput) {
        const uint32_t activeRows = IsInt4 ? aM : tileRow_;
        const uint32_t activeCount = activeRows * tileColumn_;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_INPUT_EVENT_ID);
        CopyUb2Gm1D(gmDequantScale[row], ubDequantScale_, aM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_INPUT_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(BLOCK_QUANT_INPUT_EVENT_ID);
        for (uint32_t r = 0; r < activeRows; ++r) {
            AscendC::Muls(ubQuantF32_[r * tileColumn_], ubInputTmp_[r * tileColumn_],
                          1.0f / ubReduceMax_.GetValue(r * QuantSpaceInfo::REDUCE_MAX_DST_STRIDE), tileColumn_);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubQuantS32_, ubQuantF32_, AscendC::RoundMode::CAST_RINT, activeCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetDeqScale(static_cast<half>(1.0));
        AscendC::Cast(ubQuantF16_, ubQuantS32_, AscendC::RoundMode::CAST_RINT, activeCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_OUTPUT_EVENT_ID);
        if constexpr (IsInt4) {
            auto ubHiHalf = ubInput_.ReinterpretCast<half>();
            auto ubHiS4 = ubOutput_.ReinterpretCast<int4b_t>();
            auto ubLoS4 = ubOutput_[tileCount_ >> 1U].ReinterpretCast<int4b_t>();
            SplitHalfToS4Pair(ubHiS4, ubLoS4, ubQuantF16_, ubHiHalf, activeCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_OUTPUT_EVENT_ID);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_OUTPUT_EVENT_ID);
            const uint32_t halfCols = params_.outputCols >> 1U;
            const uint32_t halfTile = tileColumn_ >> 1U;
            CopyUb2Gm2D(gmOutput[RowOffset(2U * row, col >> 1U, halfCols)],
                        ubOutput_, aM, aN >> 1U, params_.outputCols, halfTile);
            CopyUb2Gm2D(gmOutput[RowOffset(2U * row + 1U, col >> 1U, halfCols)],
                        ubOutput_[tileCount_ >> 1U], aM, aN >> 1U, params_.outputCols, halfTile);
        } else {
            AscendC::Cast(ubOutput_, ubQuantF16_, AscendC::RoundMode::CAST_RINT, tileCount_);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_OUTPUT_EVENT_ID);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(BLOCK_QUANT_INPUT_EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(BLOCK_QUANT_OUTPUT_EVENT_ID);
            CopyUb2Gm2D(gmOutput[RowOffset(row, col, params_.outputCols)], ubOutput_, aM, aN,
                        params_.outputCols, tileColumn_);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(BLOCK_QUANT_OUTPUT_EVENT_ID);
    }

    Params params_;
    uint32_t tileRow_{0};
    uint32_t tileColumn_{0};
    uint32_t tileCount_{0};
    uint32_t halfTileColumn_{0};
    uint32_t halfTileCount_{0};
    AscendC::LocalTensor<float> ubInput_;
    AscendC::LocalTensor<float> ubDequantScale_;
    AscendC::LocalTensor<int8_t> ubOutput_;
    AscendC::LocalTensor<float> ubAbs_;
    AscendC::LocalTensor<float> ubMax_;
    AscendC::LocalTensor<float> ubReduceMax_;
    AscendC::LocalTensor<float> ubQuantScale_;
    AscendC::LocalTensor<float> ubInputTmp_;
    AscendC::LocalTensor<float> ubInputRightHalf_;
    AscendC::LocalTensor<float> ubQuantF32_;
    AscendC::LocalTensor<int32_t> ubQuantS32_;
    AscendC::LocalTensor<half> ubQuantF16_;
};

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

template <TemplateMC2TypeClass, bool IsInt4 = false>
class Gmm2Pipeline {
public:
    static constexpr uint32_t kRoutedL1M = IsInt4 ? W4_GMM2_L1M : GMM2_L1M;
    static constexpr uint32_t kRoutedEpiM = IsInt4 ? W4_GMM2_EPIM : GMM2_EPIM;
    using SharedMatmul = Int8NzMatmul<GMM2_L1M, GMM2_L1N, GMM2_L1K, GMM2_L0K,
                                      CUSTOM_PRELOAD_STAGES, GMM2_L1A_STAGES, GMM2_L1B_STAGES,
                                      GMM2_L0A_STAGES, GMM2_L0B_STAGES, CUSTOM_ENABLE_SHUFFLE_K>;
    using RoutedMatmul = typename AscendC::Conditional<
        IsInt4,
        Int4ZnMatmul<W4_GMM2_L1M, GMM2_L1N, W4_GMM2_L1K, W4_GMM2_L0K,
                     CUSTOM_PRELOAD_STAGES, GMM2_L1A_STAGES, GMM2_L1B_STAGES,
                     GMM2_L0A_STAGES, GMM2_L0B_STAGES, CUSTOM_ENABLE_SHUFFLE_K>,
        SharedMatmul>::type;
    using SharedEpilogue = CombineDequantEpilogue<GMM2_EPIM, GMM2_L1N, ExpandXType, false>;
    using RoutedEpilogue = CombineDequantEpilogue<kRoutedEpiM, GMM2_L1N, ExpandXType, IsInt4>;

    struct Params {
        uint32_t problemN{0};
        uint32_t problemK{0};
        uint32_t problemCount{0};
        __gm__ int64_t *ptrGroupList{nullptr};
        __gm__ int8_t *ptrA{nullptr};
        __gm__ int8_t *ptrB{nullptr};
        __gm__ float *ptrScale{nullptr};
        __gm__ float *ptrPerTokenScale{nullptr};
        __gm__ ExpandXType *ptrD{nullptr};
        uint32_t sharedM{0};
        uint32_t sharedN{0};
        uint32_t sharedK{0};
        __gm__ int8_t *ptrSharedA{nullptr};
        __gm__ int8_t *ptrSharedB{nullptr};
        __gm__ ExpandXType *ptrSharedD{nullptr};
        __gm__ float *ptrSharedScale{nullptr};
        __gm__ float *ptrSharedPerTokenScale{nullptr};
        void *combiner{nullptr};
        GM_ADDR ptrC{nullptr};
        GM_ADDR ptrGroupListI32{nullptr};
        uint32_t epRankSize{0};
        GM_ADDR ptrExpertTokenNums{nullptr};
        GM_ADDR gmReserved{nullptr};
    };

    __aicore__ inline explicit Gmm2Pipeline(const EpWindow &window) {
        syncGmAddr_ = window.state(window.rank);
    }

    template <int32_t CORE_TYPE = g_coreType>
    __aicore__ inline void operator()(const Params &params);

    template <>
    __aicore__ inline void operator()<AscendC::AIC>(const Params &params) {
        TileGrid grid;
        AscendC::GlobalTensor<int8_t> gmA;
        gmA.SetGlobalBuffer(params.ptrA);
        AscendC::GlobalTensor<int8_t> gmB;
        gmB.SetGlobalBuffer(params.ptrB);
        AscendC::GlobalTensor<int32_t> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrC));

        const uint32_t coreIdx = static_cast<uint32_t>(::fdm::GetBlockIdx());
        const uint32_t coreNum = static_cast<uint32_t>(::fdm::GetBlockNum());
        int64_t gmGroupOffsetA = 0;
        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetC = static_cast<int64_t>(params.sharedM) * params.sharedN;
        uint32_t startCoreIdx = 0U;
        SyncNotifier notifier{syncGmAddr_ + GMM2::SOFT_SYNC_OFFSET, static_cast<uint8_t>(coreIdx),
                              scratch_.ub.template AtByte<int32_t>(180 * 1024), 0};
        const int64_t routedExpertBytes =
            IsInt4
                ? (static_cast<int64_t>(params.problemK) * params.problemN / 2 +
                   static_cast<int64_t>(params.problemN) * static_cast<int64_t>(sizeof(float)))
                : (static_cast<int64_t>(params.problemK) * params.problemN);

        __gm__ int32_t *groupMBase = Gmm2GroupMTable(params.ptrGroupList, params.problemCount);
        {
            RoutedMatmul matmul(scratch_);
            for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
                WaitGmm2QuantReady(groupIdx);
                const uint32_t currentM = GetGroupM(groupIdx, coreIdx, groupMBase);
                grid.Reset(currentM, params.problemN, params.problemK, kRoutedL1M, GMM2_L1N);
                const uint32_t coreLoops = grid.Count();
                const uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
                for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                    uint32_t mIdx = 0, nIdx = 0, aM = 0, aN = 0;
                    grid.TileAt(loopIdx, mIdx, nIdx, aM, aN);
                    const uint32_t row = mIdx * kRoutedL1M;
                    const uint32_t col = nIdx * GMM2_L1N;
                    const int64_t offA = IsInt4 ? RowOffset(2U * row, 0U, params.problemK / 2U)
                                                : RowOffset(row, 0U, params.problemK);
                    const int64_t offB = IsInt4 ? Int4ZnByteOffset(0U, col, params.problemK)
                                                : Int8NzOffset(0U, col, params.problemK);
                    const int64_t offC = IsInt4 ? RowOffset(2U * row, col, params.problemN)
                                                : RowOffset(row, col, params.problemN);
                    matmul.ComputeTile(gmA[gmGroupOffsetA + offA], params.problemK,
                                       gmB[gmGroupOffsetB + offB], params.problemK,
                                       gmC[gmGroupOffsetC + offC], params.problemN,
                                       aM, aN, params.problemK, &notifier);
                }
                gmGroupOffsetA += static_cast<int64_t>(currentM) * params.problemK;
                gmGroupOffsetC += static_cast<int64_t>(IsInt4 ? 2U : 1U) * static_cast<int64_t>(currentM) * params.problemN;
                gmGroupOffsetB += routedExpertBytes;
                startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
            }
        }

        WaitGmm2QuantReady(params.problemCount);
        gmA.SetGlobalBuffer(params.ptrSharedA);
        gmB.SetGlobalBuffer(params.ptrSharedB);
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrC));
        grid.Reset(params.sharedM, params.sharedN, params.sharedK, GMM2_L1M, GMM2_L1N);
        const uint32_t coreLoops = grid.Count();
        const uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
        {
            SharedMatmul matmul(scratch_);
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                uint32_t mIdx = 0, nIdx = 0, aM = 0, aN = 0;
                grid.TileAt(loopIdx, mIdx, nIdx, aM, aN);
                const int64_t offA = RowOffset(mIdx * GMM2_L1M, 0U, params.sharedK);
                const int64_t offB = Int8NzOffset(0U, nIdx * GMM2_L1N, params.sharedK);
                const int64_t offC = RowOffset(mIdx * GMM2_L1M, nIdx * GMM2_L1N, params.sharedN);
                matmul.ComputeTile(gmA[offA], params.sharedK, gmB[offB], params.sharedK,
                                   gmC[offC], params.sharedN, aM, aN, params.sharedK, &notifier);
            }
        }
    }

    template <>
    __aicore__ inline void operator()<AscendC::AIV>(const Params &params) {
        auto *combiner =
            reinterpret_cast<MoeDistributeCombineImpl::CamMoeDistributeCombine<TemplateMC2TypeFunc> *>(params.combiner);
        const uint32_t coreIdx = static_cast<uint32_t>(::fdm::GetBlockIdx() / ::fdm::GetSubBlockNum());
        const uint32_t coreNum = static_cast<uint32_t>(::fdm::GetBlockNum());
        {
            TileGrid grid;
            int64_t gmGroupOffsetC = static_cast<int64_t>(params.sharedM) * params.sharedN;
            int64_t gmGroupOffsetScale = 0;
            int64_t gmGroupOffsetPerTokenScale = 0;
            int64_t gmGroupOffsetD = 0;
            uint32_t target = 1U;
            uint32_t startCoreIdx = 0U;
            auto *gmCBase = reinterpret_cast<__gm__ int32_t *>(params.ptrC);
            __gm__ int32_t *groupMBase = Gmm2GroupMTable(params.ptrGroupList, params.problemCount);
            const int64_t w2FractBytes = static_cast<int64_t>(params.problemK) * params.problemN / 2;
            const int64_t w2ExpertBytes =
                w2FractBytes + static_cast<int64_t>(params.problemN) * static_cast<int64_t>(sizeof(float));

            {
                RoutedEpilogue epilogue(scratch_, combiner->GetCalcInfo());
                for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
                    if (::fdm::GetSubBlockIdx() == 1) {
                        WaitRowPublished(groupIdx);
                    }
                    const uint32_t currentM = GetGroupMAiv(
                        groupIdx, GMM2::GMM2_GROUP_M_AIV_COL_BASE + static_cast<uint32_t>(::fdm::GetBlockIdx()),
                        groupMBase);
                    __gm__ float *ptrBias =
                        IsInt4 ? reinterpret_cast<__gm__ float *>(
                                     params.ptrB + static_cast<int64_t>(groupIdx) * w2ExpertBytes + w2FractBytes)
                               : nullptr;
                    typename RoutedEpilogue::Params epParams{
                        gmCBase + gmGroupOffsetC,
                        params.ptrScale + gmGroupOffsetScale,
                        params.ptrPerTokenScale + gmGroupOffsetPerTokenScale,
                        params.ptrD + gmGroupOffsetD,
                        params.problemN,
                        ptrBias,
                    };
                    grid.Reset(currentM, params.problemN, params.problemK, kRoutedL1M, GMM2_L1N);
                    epilogue.UpdateParams(epParams);
                    const uint32_t coreLoops = grid.Count();
                    const uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
                    for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                        uint32_t mIdx = 0, nIdx = 0, aM = 0, aN = 0;
                        grid.TileAt(loopIdx, mIdx, nIdx, aM, aN);
                        CheckSyncFlag(syncGmAddr_ + GMM2::SOFT_SYNC_OFFSET, static_cast<uint8_t>(coreIdx), target,
                                      scratch_.ub.template AtByte<int32_t>(GMM2::TOP_UB_SCRATCH_OFFSET));
                        ++target;
                        epilogue.Run(gmGroupOffsetD, groupIdx, mIdx * kRoutedL1M, nIdx * GMM2_L1N, aM, aN);
                    }
                    gmGroupOffsetC += static_cast<int64_t>(IsInt4 ? 2U : 1U) * static_cast<int64_t>(currentM) * params.problemN;
                    gmGroupOffsetScale += params.problemN;
                    gmGroupOffsetPerTokenScale += currentM;
                    gmGroupOffsetD += static_cast<int64_t>(currentM) * params.problemN;
                    startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
                }
            }

            if (::fdm::GetSubBlockIdx() == 0) {
                {
                    SharedEpilogue epilogue(scratch_, combiner->GetCalcInfo());
                    typename SharedEpilogue::Params epParams{
                        gmCBase, params.ptrSharedScale, params.ptrSharedPerTokenScale, params.ptrSharedD, params.sharedN,
                        nullptr,
                    };
                    grid.Reset(params.sharedM, params.sharedN, params.sharedK, GMM2_L1M, GMM2_L1N);
                    epilogue.UpdateParams(epParams);
                    const uint32_t coreLoops = grid.Count();
                    const uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
                    for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                        uint32_t mIdx = 0, nIdx = 0, aM = 0, aN = 0;
                        grid.TileAt(loopIdx, mIdx, nIdx, aM, aN);
                        CheckSyncFlag(syncGmAddr_ + GMM2::SOFT_SYNC_OFFSET, static_cast<uint8_t>(coreIdx), target,
                                      scratch_.ub.template AtByte<int32_t>(GMM2::TOP_UB_SCRATCH_OFFSET));
                        ++target;
                        epilogue.Run(0, UINT32_MAX, mIdx * GMM2_L1M, nIdx * GMM2_L1N, aM, aN);
                    }
                }
                combiner->AnnounceEpilogueDone();
                combiner->WaitEpiloguesDone();
                if (::fdm::GetBlockIdx() == ::fdm::GetBlockNum() * ::fdm::GetSubBlockNum() - 2) {
                    LateStateCleanup(params);
                }
                AscendC::CrossCoreSetFlag<1, PIPE_MTE3>(MoeDistributeCombineImpl::RECV_SYNC_EVENT_ID);
                AscendC::CrossCoreWaitFlag<1>(MoeDistributeCombineImpl::RECV_SYNC_EVENT_ID);
            }
        }
        if (::fdm::GetSubBlockIdx() == 1) {
            combiner->AnnounceEpilogueDone();
        }
        icache_preload(4);
        if (::fdm::GetSubBlockIdx() == 1) {
            scratch_.pipe.Init();
            combiner->TPipeSet(&scratch_.pipe);
            combiner->ProcessCombine();
            combiner->TPipeSet(nullptr);
            scratch_.pipe.Destroy();
        }
    }

private:
    __aicore__ inline void WaitGmm2QuantReady(uint32_t slotIdx) {
        AscendC::GlobalTensor<int32_t> notifyTensor;
        notifyTensor.SetGlobalBuffer((__gm__ int32_t *)(syncGmAddr_ + GMM2::NOTIFY_GMM2_SOFT_SYNC_OFFSET));
        const int64_t index = static_cast<int64_t>(slotIdx) * GMM2::NOTIFY_GMM2_SLOT_STRIDE;
        const int32_t expected = static_cast<int32_t>(::fdm::GetBlockNum());
        while (FlushAndGetValue<int32_t>(notifyTensor, index) != expected) {
            SPIN_WAIT_CYCLES();
        }
    }

    __aicore__ inline __gm__ int32_t *Gmm2GroupMTable(__gm__ void *groupListGm, uint32_t problemCount) {
        const uint64_t entries = (static_cast<uint64_t>(problemCount) * sizeof(int64_t) +
                                  GMM2::GROUP_LIST_REGION_ALIGN - 1) / GMM2::GROUP_LIST_REGION_ALIGN *
                                 GMM2::GROUP_LIST_REGION_ALIGN;
        return reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__gm__ uint8_t *>(groupListGm) + entries);
    }

    __aicore__ inline uint32_t GetGroupM(uint32_t groupIdx, uint32_t colIdx, __gm__ int32_t *groupMBase) {
        AscendC::GlobalTensor<int32_t> mTensor;
        mTensor.SetGlobalBuffer(groupMBase);
        return static_cast<uint32_t>(FlushAndGetValue<int32_t>(
            mTensor, static_cast<int64_t>(groupIdx) * GMM2::GMM2_GROUP_M_ROW_STRIDE +
                     static_cast<int64_t>(colIdx) * GMM2::INT32_COUNT_PER_BLOCK));
    }

    __aicore__ inline uint32_t GetGroupMAiv(uint32_t groupIdx, uint32_t colIdx, __gm__ int32_t *groupMBase) {
        auto mCell = scratch_.ub.template AtByte<int32_t>(GMM2::TOP_UB_SCRATCH_OFFSET);
        AscendC::GlobalTensor<int32_t> mTensor;
        mTensor.SetGlobalBuffer(groupMBase + static_cast<int64_t>(groupIdx) * GMM2::GMM2_GROUP_M_ROW_STRIDE +
                                static_cast<int64_t>(colIdx) * GMM2::INT32_COUNT_PER_BLOCK);
        AscendC::DataCopy(mCell, mTensor, GMM2::INT32_COUNT_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        return static_cast<uint32_t>(mCell.GetValue(0));
    }

    __aicore__ inline void WaitRowPublished(uint32_t groupIdx) {
        const uint32_t consumerIdx = static_cast<uint32_t>(::fdm::GetBlockIdx() / ::fdm::GetSubBlockNum());
        AscendC::GlobalTensor<float> cellTensor;
        cellTensor.SetGlobalBuffer(
            (__gm__ float *)(syncGmAddr_ + GMM2::SEND_DONE_TABLE_OFFSET) +
            static_cast<uint64_t>(GMM2::NOTIFY_PUBLISH_ROW_INDEX) * GMM2::NOTIFY_TABLE_ROW_STRIDE +
            static_cast<uint64_t>(consumerIdx) * GMM2::INT32_COUNT_PER_BLOCK);
        auto flagTensor = scratch_.ub.template AtByte<float>(GMM2::TOP_UB_SCRATCH_OFFSET);
        const float target = static_cast<float>(static_cast<int32_t>(groupIdx) + 2);
        while (true) {
            AscendC::DataCopy(flagTensor, cellTensor, GMM2::INT32_COUNT_PER_BLOCK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            if (flagTensor.GetValue(0) >= target) {
                break;
            }
            SPIN_WAIT_CYCLES();
        }
    }

    __aicore__ inline void LateStateCleanup(const Params &params) {
        const uint32_t localExpertNum = params.problemCount;
        auto zeroBuf = scratch_.ub.template AtByte<int32_t>(0);
        AscendC::Duplicate(zeroBuf, static_cast<int32_t>(0), GMM2::CLEAN_CHUNK_INTS);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

        const uint16_t slotBlocks = static_cast<uint16_t>(
            ::fdm::GetBlockNum() * 2 + ((EXEC_FLAG & EXEC_FLAG_SHARED_EXPERT) ? 1 : 0));
        AscendC::GlobalTensor<int32_t> softSyncTensor;
        softSyncTensor.SetGlobalBuffer((__gm__ int32_t *)(syncGmAddr_ + GMM2::GMM1_SOFT_SYNC_OFFSET));
        AscendC::DataCopy(softSyncTensor, zeroBuf, AscendC::DataCopyParams{slotBlocks, 1, 0, 15});

        // Recv flag regions; send-done/notify tables are cleared before launch in decode_moe.py.
        const uint32_t flagGroups = (localExpertNum < GMM2::RECV_PREFIX_MAX_GROUPS)
                                        ? localExpertNum : GMM2::RECV_PREFIX_MAX_GROUPS;
        const uint32_t flagInts = flagGroups * GMM2::RECV_PERFLAG_GROUP_INTS;
        AscendC::GlobalTensor<int32_t> flagRegion;
        flagRegion.SetGlobalBuffer((__gm__ int32_t *)(params.gmReserved + GMM2::RECV_PREFIX_FLAG_BASE));
        for (uint32_t done = 0; done < flagInts; done += GMM2::CLEAN_CHUNK_INTS) {
            const uint32_t chunk = (flagInts - done < GMM2::CLEAN_CHUNK_INTS) ? (flagInts - done) : GMM2::CLEAN_CHUNK_INTS;
            AscendC::DataCopy(flagRegion[done], zeroBuf, chunk);
        }
        const uint32_t firstExpertInts = static_cast<uint32_t>(GMM2::FIRST_EXPERT_REGION_BYTES / sizeof(int32_t));
        AscendC::GlobalTensor<int32_t> firstExpertRegion;
        firstExpertRegion.SetGlobalBuffer((__gm__ int32_t *)(params.gmReserved + GMM2::FIRST_EXPERT_ACK_OFFSET),
                                          firstExpertInts);
        for (uint32_t done = 0; done < firstExpertInts; done += GMM2::CLEAN_CHUNK_INTS) {
            const uint32_t chunk = (firstExpertInts - done < GMM2::CLEAN_CHUNK_INTS)
                                       ? (firstExpertInts - done) : GMM2::CLEAN_CHUNK_INTS;
            AscendC::DataCopy(firstExpertRegion[done], zeroBuf, chunk);
        }

        AscendC::GlobalTensor<int32_t> sendCountsGlobal;
        sendCountsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrGroupListI32));
        AscendC::GlobalTensor<int64_t> expertTokenNumsTensor;
        expertTokenNumsTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(params.ptrExpertTokenNums));
        const uint64_t tokenNumsAddr = reinterpret_cast<uint64_t>(expertTokenNumsTensor.GetPhyAddr());
        const uint32_t headElems = static_cast<uint32_t>(
            (((tokenNumsAddr + 63ULL) & ~63ULL) - tokenNumsAddr) / sizeof(int64_t));
        const uint32_t clampedHead = headElems > localExpertNum ? localExpertNum : headElems;
        const uint32_t midElems = (localExpertNum - clampedHead) & ~7U;
        const uint32_t tailElems = localExpertNum - clampedHead - midElems;
        auto midLocal = scratch_.ub.template AtByte<int64_t>(GMM2::CLEAN_CHUNK_INTS * sizeof(int32_t));
        uint32_t midIdx = 0U;
        uint32_t prevCount = 0U;
        for (uint32_t e = 0; e < localExpertNum; ++e) {
            const uint32_t count = FlushAndGetValue<int32_t>(sendCountsGlobal, e * params.epRankSize + params.epRankSize - 1);
            const int64_t delta = static_cast<int64_t>(count) - static_cast<int64_t>(prevCount);
            prevCount = count;
            if (e < clampedHead || e >= clampedHead + midElems) {
                expertTokenNumsTensor.SetValue(e, delta);
            } else {
                midLocal.SetValue(midIdx++, delta);
            }
        }
        if (midElems > 0U) {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(expertTokenNumsTensor[clampedHead], midLocal, midElems);
        }
        if (clampedHead > 0U) {
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(expertTokenNumsTensor[0]);
        }
        if (tailElems > 0U) {
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(
                expertTokenNumsTensor[clampedHead + midElems]);
        }
    }

    GM_ADDR syncGmAddr_{nullptr};
    CoreScratch scratch_;
};
} // namespace fdm
// END PyPTO native Ascend C Cube/Vector engines and GMM2 pipeline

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
// Dispatch and gate/up. Send lanes run dequantization while receive lanes quantize the next GEMM input.
namespace fdm {
template <TemplateMC2TypeClass, bool IsInt4 = false>
class Gmm1Pipeline {
public:
    static constexpr uint32_t kRoutedL1M = IsInt4 ? W4_GMM1_L1M : GMM1_L1M;
    static constexpr uint32_t kRoutedEpiM = IsInt4 ? W4_GMM1_EPIM : GMM1_EPIM;
    using SharedMatmul = Int8NzMatmul<GMM1_L1M, GMM1_L1N, GMM1_L1K, GMM1_L0K,
                                      CUSTOM_PRELOAD_STAGES, CUSTOM_L1_STAGES, CUSTOM_L1_STAGES,
                                      CUSTOM_L0A_STAGES, CUSTOM_L0B_STAGES, false>;
    using RoutedMatmul = typename AscendC::Conditional<
        IsInt4,
        Int4ZnMatmul<W4_GMM1_L1M, GMM1_L1N, W4_GMM1_L1K, W4_GMM1_L0K,
                     CUSTOM_PRELOAD_STAGES, CUSTOM_L1_STAGES, CUSTOM_L1_STAGES,
                     CUSTOM_L0A_STAGES, CUSTOM_L0B_STAGES, false>,
        SharedMatmul>::type;
    using SharedEpilogue = SwigluDequantEpilogue<GMM1_EPIM, GMM1_L1N, false>;
    using RoutedEpilogue = SwigluDequantEpilogue<kRoutedEpiM, GMM1_L1N, IsInt4>;
    using XType = ExpandXType;

    struct Params {
        uint32_t problemN{0};
        uint32_t problemK{0};
        uint32_t problemCount{0};
        __gm__ int64_t *ptrGroupList{nullptr};
        __gm__ int8_t *ptrA{nullptr};
        __gm__ int8_t *ptrShareB{nullptr};
        __gm__ int8_t *ptrB{nullptr};
        __gm__ float *ptrShareScale{nullptr};
        __gm__ float *ptrScale{nullptr};
        __gm__ float *ptrPerTokenScale{nullptr};
        __gm__ int8_t *ptrOutput{nullptr};
        __gm__ float *ptrDequantScale{nullptr};
        GM_ADDR ptrWorkspace{nullptr};
        GM_ADDR gmX{nullptr};
        GM_ADDR gmexpertIds{nullptr};
        GM_ADDR gmShareX1{nullptr};
        GM_ADDR gmShareX1Scale{nullptr};
        GM_ADDR gmShareSwigluOut{nullptr};
        GM_ADDR gmShareX2{nullptr};
        GM_ADDR gmShareX2Scale{nullptr};
        GM_ADDR gmSwigluOut{nullptr};
        GM_ADDR gmExpandIdx{nullptr};
        GM_ADDR gmEpSendCount{nullptr};
        GM_ADDR gmReserved{nullptr};
        GM_ADDR gmExpertTokenNums{nullptr};
        uint32_t epRankSize{0};
        uint32_t epRankId{0};
        uint32_t moeExpertNum{0};
        uint32_t moeExpertNumPerRank{0};
        uint32_t quantMode{0};
        uint32_t globalBs{0};
        uint32_t bs{0};
        uint32_t topK{0};
        uint32_t tokenLen{0};
        uint32_t shareN{0};
    };

    __aicore__ inline Gmm1Pipeline(const EpWindow &window, __gm__ int8_t *routedUp) {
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
    __aicore__ inline void operator()(const Params &params);

    __aicore__ inline int32_t LoadStateSlotByDma(AscendC::GlobalTensor<int32_t> &stateTensor, uint64_t index) {
        auto readBuf = scratch.ub.template AtByte<int32_t>(STATE_SLOT_DMA_READ_UB_OFFSET);
        AscendC::DataCopyParams oneBlock{1U, 1U, 0U, 0U};
        AscendC::DataCopy(readBuf, stateTensor[index], oneBlock);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        return readBuf.GetValue(0);
    }

    __aicore__ inline void StoreStateSlotByDma(AscendC::GlobalTensor<int32_t> &stateTensor, uint64_t index, int32_t value) {
        auto writeBuf = scratch.ub.template AtByte<int32_t>(STATE_SLOT_DMA_WRITE_UB_OFFSET);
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

    __aicore__ inline void WaitGroupTokenNumReady(AscendC::GlobalTensor<int32_t> &groupTokenNumStateTensor,
                                                  uint32_t expected) {
        while (FlushAndGetValue<int32_t>(groupTokenNumStateTensor, 0) != static_cast<int32_t>(expected)) {
            SPIN_WAIT_CYCLES();
        }
    }

    __aicore__ inline void NotifySendCoreDone(uint32_t eventSeq, int64_t notifyDoneUbOffset) {
        auto notifyTensor = scratch.ub.template AtByte<float>(notifyDoneUbOffset);
        const bool isPublishCore = (aiCoreGroupIdx == aiCoreGroupNum - 1);
        const uint32_t publishCells = isPublishCore ? 2 : 1;
        AscendC::Duplicate<float>(notifyTensor, static_cast<float>(static_cast<int32_t>(eventSeq)),
                                  publishCells * NOTIFY_TABLE_CELLS * INT32_COUNT_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_STAGING_DRAIN_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_STAGING_DRAIN_EVENT_ID);
        AscendC::GlobalTensor<float> rowTensor;
        rowTensor.SetGlobalBuffer((__gm__ float *)(statusDataSpaceGm + SEND_DONE_TABLE_OFFSET) +
                                  static_cast<uint64_t>(aiCoreGroupIdx) * NOTIFY_TABLE_ROW_STRIDE);
        AscendC::DataCopy(rowTensor, notifyTensor, publishCells * NOTIFY_TABLE_CELLS * INT32_COUNT_PER_BLOCK);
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

    __aicore__ inline void WaitSendCoresDone(uint32_t eventSeq, int64_t waitUbOffset) {
        SwigluDoneWaitScratch ws;
        const uint32_t coreCount = aiCoreGroupNum;
        int64_t subOff = waitUbOffset;
        ws.statusTensor = scratch.ub.template AtByte<float>(subOff);
        subOff += coreCount * INT32_COUNT_PER_BLOCK * sizeof(int32_t);
        ws.gatherTensor = scratch.ub.template AtByte<float>(subOff);
        subOff += coreCount * sizeof(float);
        ws.sumTensor = scratch.ub.template AtByte<float>(subOff);
        subOff += INT32_COUNT_PER_BLOCK * sizeof(int32_t);
        ws.gatherTmpTensor = scratch.ub.template AtByte<uint32_t>(subOff);
        subOff += INT32_COUNT_PER_BLOCK * sizeof(int32_t);
        ws.sumTmpTensor = scratch.ub.template AtByte<uint8_t>(subOff);
        ws.gatherTmpTensor.SetValue(0, 1);
        ws.colTensor.SetGlobalBuffer((__gm__ float *)(statusDataSpaceGm + SEND_DONE_TABLE_OFFSET) +
                                     static_cast<uint64_t>(aiCoreGroupIdx) * INT32_COUNT_PER_BLOCK);

        AscendC::DataCopyParams intriParams{static_cast<uint16_t>(coreCount), 1,
                                            NOTIFY_TABLE_ROW_STRIDE / INT32_COUNT_PER_BLOCK - 1, 0};
        AscendC::SumParams sumParams{1, coreCount, coreCount};
        uint64_t rsvdCnt = 0;
        const float target = static_cast<float>(static_cast<int32_t>(eventSeq));
        const float targetSum = target * static_cast<float>(static_cast<int32_t>(coreCount));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        while (true) {
            AscendC::DataCopy(ws.statusTensor, ws.colTensor, intriParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::GatherMask(ws.gatherTensor, ws.statusTensor, ws.gatherTmpTensor,
                                true, 1U, {1, static_cast<uint16_t>(coreCount), 1, 0}, rsvdCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(ws.gatherTensor, ws.gatherTensor, target, coreCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sum(ws.sumTensor, ws.gatherTensor, ws.sumTmpTensor, sumParams);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            if (ws.sumTensor.GetValue(0) >= targetSum) {
                break;
            }
            SPIN_WAIT_CYCLES();
        }
    }

    __aicore__ inline __gm__ int32_t *Gmm2GroupMTable(__gm__ int64_t *groupListGm) {
        const uint64_t entries = (static_cast<uint64_t>(localExpertNum) * sizeof(int64_t) +
                                  GROUP_LIST_REGION_ALIGN - 1) / GROUP_LIST_REGION_ALIGN * GROUP_LIST_REGION_ALIGN;
        return reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__gm__ uint8_t *>(groupListGm) + entries);
    }

    __aicore__ inline void NotifyGmm2QuantDone(uint32_t slotIdx, int64_t notifyUbOffset) {
        auto notifyTensor = scratch.ub.template AtByte<int32_t>(notifyUbOffset);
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
        AscendC::DataCopy(slotTensor[slotIdx * NOTIFY_GMM2_SLOT_STRIDE], notifyTensor, INT32_COUNT_PER_BLOCK);
        AscendC::SetAtomicNone();
    }

    template <bool QuantInt4>
    __aicore__ inline void RunSwigluQuantBlocks(SwigluDynamicQuant<QuantInt4> &blockQuant, uint32_t rows, uint32_t nOut,
                                                uint32_t quantRowOnce, bool singleAiv, uint32_t coreIdx,
                                                uint32_t &startCoreIdx) {
        const uint32_t blockRows = singleAiv ? quantRowOnce : (subBlockNum * quantRowOnce);
        RowTileGrid quantGrid(rows, nOut, blockRows, nOut);
        const uint32_t coreLoops = quantGrid.Count();
        const uint32_t startLoopIdx = ((coreIdx < startCoreIdx) ? (coreIdx + aiCoreGroupNum) : coreIdx) - startCoreIdx;
        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aiCoreGroupNum) {
            uint32_t rOff = 0, cOff = 0, aM = 0, aN = 0;
            quantGrid.TileAt(loopIdx, rOff, cOff, aM, aN);
            blockQuant.Run(rOff, cOff, aM, aN, singleAiv);
        }
        startCoreIdx = (startCoreIdx + coreLoops) % aiCoreGroupNum;
    }

    __aicore__ inline GM_ADDR GetWindStateAddrByRankId(int64_t rankId) {
        return window_.state(rankId) + dataState * WIN_STATE_OFFSET;
    }

    __aicore__ inline GM_ADDR GetWindAddrByRankId(int64_t rankId) {
        return window_.data(rankId) + winDataSizeOffset + rankId * OPT_RANK_OFFSET;
    }

    __aicore__ inline GM_ADDR GetCombineRecvBaseAddr() {
        const uint32_t combineDataState = (dataState == 0) ? 1 : 0;
        const uint64_t halfStride = static_cast<uint64_t>(epRankSize) * moeExpertNumPerRank * expertPerSizeOnWin;
        const int64_t halfDelta = static_cast<int64_t>(combineDataState) - static_cast<int64_t>(dataState);
        return GetWindAddrByRankId(epRankId) + static_cast<int64_t>(halfDelta * halfStride);
    }

    template <>
    __aicore__ inline void operator()<AscendC::AIC>(const Params &params) {
        moeExpertNumPerRank = params.moeExpertNumPerRank;
        localExpertNum = moeExpertNumPerRank;
        epRankSize = params.epRankSize;
        gmReserved_ = params.gmReserved;
        const uint32_t coreNumPerGroup = recvCoreNum;
        TileGrid grid;
        AscendC::GlobalTensor<int8_t> gmA;
        AscendC::GlobalTensor<int8_t> gmB;
        AscendC::GlobalTensor<int32_t> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.ptrWorkspace));
        uint32_t startCoreIdx = 0U;
        SyncNotifier notifier{statusDataSpaceGm + SOFT_SYNC_OFFSET, static_cast<uint8_t>(::fdm::GetBlockIdx()),
                              scratch.ub.template AtByte<int32_t>(180 * 1024), 0};
        int64_t gmGroupOffsetC = 0;

        // Shared expert gate/up (native shared_w13 interleaves 64-col gate and 64-col up NZ panels).
        {
            SharedMatmul matmul(scratch);
            gmA.SetGlobalBuffer((__gm__ int8_t *)params.gmShareX1);
            gmB.SetGlobalBuffer(params.ptrShareB);
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            const uint32_t currentM = params.bs;
            grid.Reset(currentM, params.shareN, params.problemK, GMM1_L1M, GMM1_L1N);
            const uint32_t coreLoops = grid.Count();
            const uint32_t startLoopIdx = ((aicIdx < startCoreIdx) ? (aicIdx + aicNum) : aicIdx) - startCoreIdx;

            AscendC::GlobalTensor<int32_t> shareQuantState;
            const uint32_t waitCount = params.bs < shareQuantCoreNum ? params.bs : shareQuantCoreNum;
            shareQuantState.SetGlobalBuffer((__gm__ int32_t *)(statusDataSpaceGm + SHARE_QUANT_SOFT_SYNC_OFFSET));
            WaitGroupTokenNumReady(shareQuantState, waitCount * vToCFlag);

            constexpr uint32_t panel = 64U;
            static_assert(GMM1_L1N == 2U * panel);
            const uint32_t projectionWidth = params.shareN / 2U;
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicNum) {
                uint32_t mIdx = 0, nIdx = 0, aM = 0, aN = 0;
                grid.TileAt(loopIdx, mIdx, nIdx, aM, aN);
                const uint32_t row = mIdx * GMM1_L1M;
                const uint32_t col = nIdx * GMM1_L1N;
                const uint32_t nzCol = 2U * (col % projectionWidth) + (col / projectionWidth) * panel;
                auto a = gmA[RowOffset(row, 0U, params.problemK)];
                for (uint32_t i = 0; i < 2U; ++i) {
                    const int64_t offB = Int8NzOffset(0U, nzCol + i * 2U * panel, params.problemK);
                    const int64_t offC = RowOffset(row, col + i * panel, params.shareN);
                    matmul.ComputeTile(a, params.problemK, gmB[offB], params.problemK,
                                       gmC[offC], params.shareN, aM, panel, params.problemK,
                                       i == 0U ? nullptr : &notifier);
                }
            }
            startCoreIdx = (startCoreIdx + coreLoops) % aicNum;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * params.shareN;
        }

        // Routed experts gate/up (separate W1 gate and W3 up banks; INT8 NZ or INT4 Zn+bias).
        {
            RoutedMatmul matmul(scratch);
            gmA.SetGlobalBuffer(params.ptrA);
            gmB.SetGlobalBuffer(params.ptrB);
            AscendC::GlobalTensor<int32_t> groupTokenNumStateTensor;
            int64_t gmGroupOffsetA = 0;
            int64_t gmGroupOffsetB = 0;
            const uint32_t projectionWidth = params.problemN / 2U;
            const int64_t routedExpertBytes =
                IsInt4
                    ? (static_cast<int64_t>(params.problemK) * projectionWidth / 2 +
                       static_cast<int64_t>(projectionWidth) * static_cast<int64_t>(sizeof(float)))
                    : (static_cast<int64_t>(params.problemK) * projectionWidth);
            for (uint32_t groupIdx = 0; groupIdx < localExpertNum; ++groupIdx) {
                groupTokenNumStateTensor.SetGlobalBuffer(
                    (__gm__ int32_t *)(statusDataSpaceGm + GROUP_TOKEN_NUM_OFFSET) + groupIdx * GROUP_INFO_SIZE);
                WaitGroupTokenNumReady(groupTokenNumStateTensor, coreNumPerGroup * vToCFlag);
                const uint32_t currentM = static_cast<uint32_t>(groupTokenNumStateTensor.GetValue(GROUP_TOKEN_COUNT));
                grid.Reset(currentM, params.problemN, params.problemK, kRoutedL1M, GMM1_L1N);
                const uint32_t coreLoops = grid.Count();
                const uint32_t startLoopIdx = ((aicIdx < startCoreIdx) ? (aicIdx + aicNum) : aicIdx) - startCoreIdx;
                for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aicNum) {
                    uint32_t mIdx = 0, nIdx = 0, aM = 0, aN = 0;
                    grid.TileAt(loopIdx, mIdx, nIdx, aM, aN);
                    const uint32_t row = mIdx * kRoutedL1M;
                    const uint32_t col = nIdx * GMM1_L1N;
                    gmB.SetGlobalBuffer(col < projectionWidth ? params.ptrB : routedUp_);
                    const int64_t offA = IsInt4 ? RowOffset(2U * row, 0U, params.problemK / 2U)
                                                : RowOffset(row, 0U, params.problemK);
                    const int64_t offB = IsInt4 ? Int4ZnByteOffset(0U, col % projectionWidth, params.problemK)
                                                : Int8NzOffset(0U, col % projectionWidth, params.problemK);
                    const int64_t offC = IsInt4 ? RowOffset(2U * row, col, params.problemN)
                                                : RowOffset(row, col, params.problemN);
                    matmul.ComputeTile(gmA[gmGroupOffsetA + offA], params.problemK,
                                       gmB[gmGroupOffsetB + offB], params.problemK,
                                       gmC[gmGroupOffsetC + offC], params.problemN,
                                       aM, aN, params.problemK, &notifier);
                }
                gmGroupOffsetA += static_cast<int64_t>(currentM) * params.problemK;
                gmGroupOffsetB += routedExpertBytes;
                gmGroupOffsetC += static_cast<int64_t>(IsInt4 ? 2U : 1U) * static_cast<int64_t>(currentM) * params.problemN;
                startCoreIdx = (startCoreIdx + coreLoops) % aicNum;
            }
        }
    }

    __aicore__ inline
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

    __aicore__ inline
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

        AscendC::LocalTensor<int32_t> statusTensor_ = scratch.ub.template AtByte<int32_t>(ubOffset);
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

    __aicore__ inline
    void CountOwnedExperts(AscendC::LocalTensor<int32_t> &records, uint32_t first, uint32_t end)
    {
        const uint32_t n = expertIdsCnt;
        if (n == 0) {
            return;
        }
        const uint32_t lanes = CEIL(n, 64U) * 64U;
        const uint32_t maskBytes = CEIL_UP(lanes / 8U);
        auto routesF = scratch.ub.template AtByte<float>(ubOffset);
        auto idsF = scratch.ub.template AtByte<float>(ubOffset + lanes * sizeof(float));
        const int64_t masks = ubOffset + 2 * lanes * sizeof(float);
        auto lo = scratch.ub.template AtByte<uint8_t>(masks);
        auto hi = scratch.ub.template AtByte<uint8_t>(masks + maskBytes);
        auto keep = scratch.ub.template AtByte<uint16_t>(masks + 2 * maskBytes);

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

    __aicore__ inline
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

    __aicore__ inline void PrepareAndSendTokenCount(GM_ADDR gmExpertIds)
    {
        ubOffset = 0;
        expertIdsCnt = activeMaskBsCnt * axisK;
        AscendC::GlobalTensor<int32_t> expertIdsGMTensor_;
        expertIdsGMTensor_.SetGlobalBuffer((__gm__ int32_t *)gmExpertIds);
        expertIdsTensor_ = (scratch.ub.template AtByte<int32_t>(ubOffset));
        ubOffset += CEIL_UP(expertIdsCnt * sizeof(int32_t));
        dstExpIdTensor_ = (scratch.ub.template AtByte<int32_t>(ubOffset));
        subExpIdTensor_ = (scratch.ub.template AtByte<int32_t>(ubOffset));
        workLocalTensor_ = (scratch.ub.template AtByte<float>(ubOffset));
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

    __aicore__ inline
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

    __aicore__ inline void QuantTokenFp32(AscendC::LocalTensor<int8_t> &yInt8Tensor, int32_t syncFlag,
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

    __aicore__ inline void QuantToken(AscendC::LocalTensor<XType> &xInTensor, AscendC::LocalTensor<int8_t> &yInt8Tensor,
                                   int32_t syncFlag = 0)
    {
        AscendC::Cast(xFp32TmpTensor_, xInTensor, AscendC::RoundMode::CAST_NONE, tokenLength);
        AscendC::PipeBarrier<PIPE_V>();
        QuantTokenFp32(yInt8Tensor, syncFlag);
    }

    // Send INT8 rows, activation scales and routing weights to the owning ranks.
    __aicore__ inline void SendToMoeExprt(GM_ADDR gmX, GM_ADDR gmExpandIdx)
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
        auto routeWeights = scratch.ub.template AtByte<float>(ubOffset);
        ubOffset += CEIL_UP(expertIdsCnt * sizeof(float));
        AscendC::GlobalTensor<float> routeGM;
        routeGM.SetGlobalBuffer(window_.weights);
        AscendC::DataCopyExtParams routeCopy{1U, expertIdsCnt * 4U, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<float> routePad{false, 0U, 0U, 0U};
        AscendC::DataCopyPad(routeWeights, routeGM, routeCopy, routePad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::LocalTensor<int32_t> expertCountTensor = (scratch.ub.template AtByte<int32_t>(ubOffset));
        ubOffset += CEIL_UP(expertIdsCnt * sizeof(int32_t));
        AscendC::Duplicate(expertCountTensor, (int32_t)0, expertIdsCnt);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(1);
        AscendC::LocalTensor<XType> xInTensor[BUFFER_NUM];
        AscendC::LocalTensor<float> yFp32Tensor[BUFFER_NUM];
        AscendC::GlobalTensor<XType> srcWinGMTensor;
        srcWinGMTensor.SetGlobalBuffer((__gm__ XType *)gmX);
        xInTensor[0] = scratch.ub.template AtByte<XType>(ubOffset);
        ubOffset += CEIL_UP(tokenLength * sizeof(XType));
        xInTensor[1] = scratch.ub.template AtByte<XType>(ubOffset);
        ubOffset += CEIL_UP(tokenLength * sizeof(XType));
        xFp32TmpTensor_ = scratch.ub.template AtByte<float>(ubOffset);
        ubOffset += CEIL_UP(tokenLength * sizeof(float));
        xFp32AbsTensor_ = scratch.ub.template AtByte<float>(ubOffset);
        ubOffset += CEIL_UP(tokenLength * sizeof(float));
        xRowMaxTensor_ = scratch.ub.template AtByte<float>(ubOffset);
        ubOffset += CEIL_UP(UB_BLOCK_SIZE);
        AscendC::LocalTensor<int8_t> yDenseTensor;
        if (CEIL_UP(tokenLength * sizeof(float)) >= denseTokenBytes) {
            yDenseTensor = xFp32AbsTensor_.template ReinterpretCast<int8_t>();
        } else {
            yDenseTensor = scratch.ub.template AtByte<int8_t>(ubOffset);
            ubOffset += CEIL_UP(denseTokenBytes);
        }

        const uint32_t combineSentinelBlocks = tokenLength / CombineDataAsFlag::BLOCK_ELEMS;
        const uint32_t combineSentinelBytes = combineSentinelBlocks * CombineDataAsFlag::TAIL_BYTES;
        AscendC::LocalTensor<int32_t> combineSentinel = scratch.ub.template AtByte<int32_t>(ubOffset);
        ubOffset += CEIL_UP(combineSentinelBytes);
        int32_t outBufferNum = (UB_SIZE - ubOffset) / hCommuSize;
        if (outBufferNum > MAX_OUT_BUFFER_NUM) {
            outBufferNum = MAX_OUT_BUFFER_NUM;
        }
        AscendC::LocalTensor<int8_t> yInt8Tensor[MAX_OUT_BUFFER_NUM];
        for (int i = 0; i < outBufferNum; ++i) {
            yInt8Tensor[i] = scratch.ub.template AtByte<int8_t>(ubOffset);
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

    __aicore__ inline void SendCoreFunc(GM_ADDR gmX, GM_ADDR gmExpertIds, GM_ADDR gmX1, GM_ADDR gmX1Scale,
                                     GM_ADDR gmExpandIdx)
    {
        sendToMoeAivNum = sendCoreNum;
        AscendC::SetDeqScale((half)1.000000e+00f);
        SendToMoeExprt(gmX, gmExpandIdx);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void shareQuantCoreFunc(GM_ADDR gmX, GM_ADDR gmShareX1Token, GM_ADDR gmShareX1Scale)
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
        xInTensor[0] = scratch.ub.template AtByte<XType>(subUbOffset);
        subUbOffset += CEIL_UP(tokenLength * sizeof(XType));
        xInTensor[1] = scratch.ub.template AtByte<XType>(subUbOffset);
        subUbOffset += CEIL_UP(tokenLength * sizeof(XType));
        xFp32TmpTensor_ = scratch.ub.template AtByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(tokenLength * sizeof(float));
        xFp32AbsTensor_ = scratch.ub.template AtByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(tokenLength * sizeof(float));
        xRowMaxTensor_ = scratch.ub.template AtByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(UB_BLOCK_SIZE);
        int32_t outBufferNum = (UB_SIZE - subUbOffset) / hCommuSize;
        if (outBufferNum > MAX_OUT_BUFFER_NUM) {
            outBufferNum = MAX_OUT_BUFFER_NUM;
        }
        AscendC::LocalTensor<int8_t> yInt8Tensor[MAX_OUT_BUFFER_NUM];
        AscendC::LocalTensor<float> yFp32Tensor[MAX_OUT_BUFFER_NUM];
        for (int i = 0; i < outBufferNum; ++i) {
            yInt8Tensor[i] = scratch.ub.template AtByte<int8_t>(subUbOffset);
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
        AscendC::LocalTensor<int32_t> tmpLocalTensor = scratch.ub.template AtByte<int32_t>(subUbOffset);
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
    __aicore__ inline
    void RecvCountLegacy(int64_t ubOffset)
    {
        auto status = scratch.ub.template AtByte<int32_t>(ubOffset);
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

    __aicore__ inline
    void GetCumSumLegacy(AscendC::LocalTensor<int32_t> &tokenPrefix, int64_t ubOffset)
    {
        auto statusTensor = scratch.ub.template AtByte<int32_t>(ubOffset);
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
        int64_t s4Extra = 0;
        if constexpr (IsInt4) {
            s4Extra = 2 * CEIL_UP(static_cast<int64_t>(tokenLength) * sizeof(half)) +
                      BUFFER_NUM * CEIL_UP(static_cast<int64_t>(tokenLength));
        }
        return cursor + payload + flags + gathered + CEIL_UP(UB_BLOCK_SIZE) + CEIL_UP(UB_BLOCK_SIZE * 8) +
               CEIL_UP(UB_BLOCK_SIZE) + s4Extra;
    }

    __aicore__ inline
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

    __aicore__ inline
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

    __aicore__ inline
    void LayoutRecvTokenScratch(int64_t ubOffset, AscendC::LocalTensor<int32_t> &rankCursor,
                                AscendC::LocalTensor<int8_t> (&dataBuf)[BUFFER_NUM],
                                AscendC::LocalTensor<float> &flagBuf, AscendC::LocalTensor<float> &gatherBuf,
                                AscendC::LocalTensor<uint32_t> &flagPattern, AscendC::LocalTensor<float> &reduceWork,
                                AscendC::LocalTensor<float> &sumOut,
                                AscendC::LocalTensor<half> &s4HalfTmp, AscendC::LocalTensor<half> &s4HalfHi,
                                AscendC::LocalTensor<int8_t> (&s4OutBuf)[BUFFER_NUM])
    {
        int64_t subUbOffset = ubOffset;
        rankCursor = scratch.ub.template AtByte<int32_t>(subUbOffset);
        subUbOffset += CEIL_UP(epRankSize * sizeof(int32_t));
        for (int32_t bufIdx = 0; bufIdx < BUFFER_NUM; ++bufIdx) {
            dataBuf[bufIdx] = scratch.ub.template AtByte<int8_t>(subUbOffset);
            subUbOffset += CEIL_UP(blockCntPerToken * SPLIT_BLOCK_DATA_SIZE);
        }

        flagBuf = scratch.ub.template AtByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(blockCntPerToken * UB_BLOCK_SIZE);
        gatherBuf = scratch.ub.template AtByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(blockCntPerToken * sizeof(float));
        flagPattern = scratch.ub.template AtByte<uint32_t>(subUbOffset);
        subUbOffset += CEIL_UP(UB_BLOCK_SIZE);
        reduceWork = scratch.ub.template AtByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(UB_BLOCK_SIZE * 8);
        sumOut = scratch.ub.template AtByte<float>(subUbOffset);
        subUbOffset += CEIL_UP(UB_BLOCK_SIZE);
        if constexpr (IsInt4) {
            s4HalfTmp = scratch.ub.template AtByte<half>(subUbOffset);
            subUbOffset += CEIL_UP(static_cast<int64_t>(tokenLength) * sizeof(half));
            s4HalfHi = scratch.ub.template AtByte<half>(subUbOffset);
            subUbOffset += CEIL_UP(static_cast<int64_t>(tokenLength) * sizeof(half));
            for (int32_t bufIdx = 0; bufIdx < BUFFER_NUM; ++bufIdx) {
                s4OutBuf[bufIdx] = scratch.ub.template AtByte<int8_t>(subUbOffset);
                subUbOffset += CEIL_UP(static_cast<int64_t>(tokenLength));
            }
        }
    }

    __aicore__ inline
    bool RecvReadyRanks(GM_ADDR gmX1, uint32_t groupId, uint32_t startRankId, uint32_t endTokenIdx,
                        uint32_t &curRecvTokenCount, AscendC::LocalTensor<int32_t> &rankCursor,
                        AscendC::LocalTensor<int32_t> &tokenPrefix,
                        AscendC::LocalTensor<int8_t> (&dataBuf)[BUFFER_NUM],
                        AscendC::LocalTensor<float> &flagBuf, AscendC::LocalTensor<float> &gatherBuf,
                        AscendC::LocalTensor<uint32_t> &flagPattern, AscendC::LocalTensor<float> &reduceWork,
                        AscendC::LocalTensor<float> &sumOut,
                        AscendC::LocalTensor<half> &s4HalfTmp, AscendC::LocalTensor<half> &s4HalfHi,
                        AscendC::LocalTensor<int8_t> (&s4OutBuf)[BUFFER_NUM],
                        AscendC::GlobalTensor<int8_t> &tokGlobal,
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
                if constexpr (IsInt4) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bufIdx + 2);
                }
                tokGlobal.SetGlobalBuffer((__gm__ int8_t *)tokAddr);
                AscendC::DataCopy(dense, tokGlobal, payloadParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(bufIdx);
                if constexpr (IsInt4) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bufIdx + 2);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(bufIdx);
                // Unpack dequantScale (byte 5120) and 32B-aligned routeWeight (byte 5152) from the Dispatch record.
                AscendC::DataCopyPad(scaleOut[outputRow], denseFp32[tokenLength / sizeof(float)], scaleParams);
                AscendC::GlobalTensor<float> routeOut;
                routeOut.SetGlobalBuffer(window_.receivedWeights());
                AscendC::DataCopyPad(routeOut[outputRow], denseFp32[tokenLength / sizeof(float) + 8], scaleParams);
                if constexpr (IsInt4) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bufIdx + 2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bufIdx + 2);
                    AscendC::Cast(s4HalfTmp, dense, AscendC::RoundMode::CAST_NONE, tokenLength);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bufIdx + 2);
                    AscendC::PipeBarrier<PIPE_V>();
                    auto hiS4 = s4OutBuf[bufIdx].template ReinterpretCast<int4b_t>();
                    auto loS4 = s4OutBuf[bufIdx][tokenLength >> 1U].template ReinterpretCast<int4b_t>();
                    SplitHalfToS4Pair(hiS4, loS4, s4HalfTmp, s4HalfHi, tokenLength);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bufIdx + 2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bufIdx + 2);
                    AscendC::DataCopy(expandXOutGlobal, s4OutBuf[bufIdx], tokenLength);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bufIdx + 2);
                } else {
                    AscendC::DataCopy(expandXOutGlobal, dense, tokenLength);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(bufIdx);
                rankCursor.SetValue(rank, j + 1);
                ++curRecvTokenCount;
                progressed = true;
            }
        }
        return progressed;
    }

    __aicore__ inline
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

    __aicore__ inline
    void ClearRecvTokenFlags(AscendC::LocalTensor<int32_t> &tokenPrefix, int64_t ubOffset)
    {
        int64_t flagOffset = ubOffset + CEIL_UP(epRankSize * sizeof(int32_t)) +
                             BUFFER_NUM * CEIL_UP(blockCntPerToken * SPLIT_BLOCK_DATA_SIZE);
        auto zeros = scratch.ub.template AtByte<float>(flagOffset);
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

    __aicore__ inline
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
        AscendC::LocalTensor<half> s4HalfTmp;
        AscendC::LocalTensor<half> s4HalfHi;
        AscendC::LocalTensor<int8_t> s4OutBuf[BUFFER_NUM];
        LayoutRecvTokenScratch(ubOffset, rankCursor, dataBuf, flagBuf, gatherBuf, flagPattern, reduceWork, sumOut,
                               s4HalfTmp, s4HalfHi, s4OutBuf);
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
        if constexpr (IsInt4) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        }
        uint32_t curRecvTokenCount = 0;
        while (curRecvTokenCount < coreTokenCount) {
            if (!RecvReadyRanks(gmX1, groupId, startRankId, endTokenIdx, curRecvTokenCount, rankCursor, tokenPrefix,
                                dataBuf, flagBuf, gatherBuf, flagPattern, reduceWork, sumOut,
                                s4HalfTmp, s4HalfHi, s4OutBuf, tokGlobal,
                                expandXOutGlobal, scaleOut, scaleParams, payloadParams)) {
                SPIN_WAIT_CYCLES();
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        if constexpr (IsInt4) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline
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

    __aicore__ inline
    void NotifyExpertArrival(AscendC::LocalTensor<int32_t> &notifyTensor, uint32_t groupId,
                             uint32_t coreTokenCount)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        NotifyExpertTokens(notifyTensor, groupId, coreTokenCount);
    }

    __aicore__ inline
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
    __aicore__ inline
    void RecvCoreFunc(GM_ADDR gmX1, GM_ADDR gmX1Scale, GM_ADDR gmEpSendCount)
    {
        ubOffset = 0;

        int64_t subUbOffset = CEIL_UP(static_cast<int64_t>(expertCntUp) * UB_BLOCK_SIZE) +
                              CEIL_UP(static_cast<int64_t>(PrefixReplicateBytes())) +
                              PrefixExtraRecordBytes() + CEIL_UP(RECV_FLAG_STAGE_BYTES);
        auto tokenPrefix = scratch.ub.template AtByte<int32_t>(subUbOffset);
        subUbOffset += static_cast<int64_t>(localExpertNum) * PrefixGroupStride() * sizeof(int32_t);
        subUbOffset += CEIL_UP(RECV_PREFIX_GROUP_STRIDE);
        RecvCountLegacy(ubOffset);
        AscendC::PipeBarrier<PIPE_ALL>();
        GetCumSumLegacy(tokenPrefix, ubOffset);
        AscendC::PipeBarrier<PIPE_ALL>();
        int64_t notifyUbOffset = subUbOffset + RecvTokenUbBytes();
        auto notifyTensor = scratch.ub.template AtByte<int32_t>(notifyUbOffset);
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

    __aicore__ inline void CompCoreFunc(const Params &params) {
        const uint32_t coreNumPerGroup = recvCoreNum;
        int64_t gmGroupOffsetC = 0;
        int64_t gmGroupOffsetScale = 0;
        int64_t gmGroupOffsetPerTokenScale = 0;
        int64_t gmGroupOffsetD = 0;
        auto *gmCBase = reinterpret_cast<__gm__ int32_t *>(params.ptrWorkspace);
        auto *gmShareSwigluOutput = reinterpret_cast<__gm__ float *>(params.gmShareSwigluOut);
        auto *gmSwigluOutput = reinterpret_cast<__gm__ float *>(params.gmSwigluOut);

        TileGrid grid;
        const int64_t quantWaitUbOffset = 140 * 1024;
        uint32_t target = 1U;
        uint32_t startCoreIdx = 0U;
        AscendC::GlobalTensor<int32_t> groupTokenNumStateTensor;

        {
            size_t shareEpUbOff = 0U;
            SharedEpilogue epilogue(scratch, &shareEpUbOff);
            const int64_t shareNotifyUbOff = static_cast<int64_t>(RoundUp(static_cast<uint32_t>(shareEpUbOff), UB_ALIGN));
            const uint32_t currentM = axisBS;
            typename SharedEpilogue::Params epParams{
                gmCBase + gmGroupOffsetC, params.ptrShareScale,
                reinterpret_cast<__gm__ float *>(params.gmShareX1Scale),
                gmShareSwigluOutput, params.shareN,
                nullptr, nullptr,
            };
            grid.Reset(currentM, params.shareN, params.problemK, GMM1_L1M, GMM1_L1N);
            epilogue.UpdateParams(epParams);
            const uint32_t coreLoops = grid.Count();
            const uint32_t startLoopIdx =
                ((compCoreIdx < startCoreIdx) ? (compCoreIdx + aiCoreGroupNum) : compCoreIdx) - startCoreIdx;
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aiCoreGroupNum) {
                uint32_t mIdx = 0, nIdx = 0, aM = 0, aN = 0;
                grid.TileAt(loopIdx, mIdx, nIdx, aM, aN);
                CheckSyncFlag(statusDataSpaceGm + SOFT_SYNC_OFFSET, static_cast<uint8_t>(compCoreIdx), target,
                              scratch.ub.template AtByte<int32_t>(quantWaitUbOffset));
                ++target;
                epilogue.Run(mIdx * GMM1_L1M, nIdx * GMM1_L1N, aM, aN, true);
            }
            startCoreIdx = (startCoreIdx + coreLoops) % aiCoreGroupNum;
            gmGroupOffsetC += static_cast<int64_t>(currentM) * params.shareN;
            SyncEpilogueQuantHandoff();
            NotifySendCoreDone(NOTIFY_EVENT_SEQ_SHARED_EXPERT, shareNotifyUbOff);
        }

        const uint32_t n = params.problemN;
        const uint32_t projectionWidth = n / 2U;
        const int64_t w1FractBytes = static_cast<int64_t>(params.problemK) * projectionWidth / 2;
        const int64_t w1ExpertBytes =
            w1FractBytes + static_cast<int64_t>(projectionWidth) * static_cast<int64_t>(sizeof(float));
        {
            size_t epUbOff = 0U;
            RoutedEpilogue epilogue(scratch, &epUbOff);
            const int64_t notifyUbOffset = static_cast<int64_t>(RoundUp(static_cast<uint32_t>(epUbOff), UB_ALIGN));
            const int64_t rowStagingUbOffset =
                notifyUbOffset + 2 * NOTIFY_TABLE_CELLS * INT32_COUNT_PER_BLOCK * static_cast<int64_t>(sizeof(int32_t));
            for (uint32_t groupIdx = 0; groupIdx < localExpertNum; ++groupIdx) {
                groupTokenNumStateTensor.SetGlobalBuffer(
                    (__gm__ int32_t *)(statusDataSpaceGm + GROUP_TOKEN_NUM_OFFSET) + groupIdx * GROUP_INFO_SIZE);
                WaitGroupTokenNumReady(groupTokenNumStateTensor, coreNumPerGroup * vToCFlag);
                const uint32_t currentM = static_cast<uint32_t>(groupTokenNumStateTensor.GetValue(GROUP_TOKEN_COUNT));
                __gm__ float *ptrBiasLeft =
                    IsInt4 ? reinterpret_cast<__gm__ float *>(
                                 params.ptrB + static_cast<int64_t>(groupIdx) * w1ExpertBytes + w1FractBytes)
                           : nullptr;
                __gm__ float *ptrBiasRight =
                    IsInt4 ? reinterpret_cast<__gm__ float *>(
                                 routedUp_ + static_cast<int64_t>(groupIdx) * w1ExpertBytes + w1FractBytes)
                           : nullptr;
                typename RoutedEpilogue::Params epParams{
                    gmCBase + gmGroupOffsetC,
                    params.ptrScale + gmGroupOffsetScale,
                    params.ptrPerTokenScale + gmGroupOffsetPerTokenScale,
                    gmSwigluOutput + gmGroupOffsetD,
                    n,
                    ptrBiasLeft,
                    ptrBiasRight,
                };
                grid.Reset(currentM, n, params.problemK, kRoutedL1M, GMM1_L1N);
                epilogue.UpdateParams(epParams);
                const uint32_t coreLoops = grid.Count();
                const uint32_t startLoopIdx =
                    ((compCoreIdx < startCoreIdx) ? (compCoreIdx + aiCoreGroupNum) : compCoreIdx) - startCoreIdx;
                for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += aiCoreGroupNum) {
                    uint32_t mIdx = 0, nIdx = 0, aM = 0, aN = 0;
                    grid.TileAt(loopIdx, mIdx, nIdx, aM, aN);
                    CheckSyncFlag(statusDataSpaceGm + SOFT_SYNC_OFFSET, static_cast<uint8_t>(compCoreIdx), target,
                                  scratch.ub.template AtByte<int32_t>(quantWaitUbOffset));
                    ++target;
                    epilogue.Run(mIdx * kRoutedL1M, nIdx * GMM1_L1N, aM, aN, true);
                }
                gmGroupOffsetC += static_cast<int64_t>(IsInt4 ? 2U : 1U) * static_cast<int64_t>(currentM) * n;
                gmGroupOffsetScale += n;
                gmGroupOffsetPerTokenScale += currentM;
                gmGroupOffsetD += static_cast<int64_t>(currentM) * n;
                startCoreIdx = (startCoreIdx + coreLoops) % aiCoreGroupNum;

                SyncEpilogueQuantHandoff();
                if (compCoreIdx == aiCoreGroupNum - 1U) {
                    auto mRowTensor = scratch.ub.template AtByte<int32_t>(rowStagingUbOffset);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Duplicate<int32_t>(mRowTensor, static_cast<int32_t>(currentM), GMM2_GROUP_M_ROW_STRIDE);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_STAGING_DRAIN_EVENT_ID);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(V_MTE3_STAGING_DRAIN_EVENT_ID);
                    AscendC::GlobalTensor<int32_t> mGm;
                    mGm.SetGlobalBuffer(Gmm2GroupMTable(params.ptrGroupList) +
                                        static_cast<uint64_t>(groupIdx) * GMM2_GROUP_M_ROW_STRIDE);
                    AscendC::DataCopy(mGm, mRowTensor, GMM2_GROUP_M_ROW_STRIDE);
                    AscendC::PipeBarrier<PIPE_MTE3>();
                }
                NotifySendCoreDone(groupIdx + NOTIFY_EVENT_SEQ_ROUTED_GROUP_BASE, notifyUbOffset);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RecvQuantSharedExpert(const Params &params, uint32_t &quantStartCoreIdx,
                                                 int64_t quantWaitUbOffset, int64_t gmm2NotifyUbOffset) {
        WaitSendCoresDone(NOTIFY_EVENT_SEQ_SHARED_EXPERT, quantWaitUbOffset);
        const uint32_t currentM = params.bs;
        const uint32_t nOut = params.shareN / 2U;
        uint32_t quantRowOnce = 0U;
        CalQuantRow(nOut, quantRowOnce);
        SwigluDynamicQuant<false>::Params qp{
            reinterpret_cast<__gm__ float *>(params.gmShareSwigluOut), params.shareN,
            reinterpret_cast<__gm__ float *>(params.gmShareX2Scale),
            reinterpret_cast<__gm__ int8_t *>(params.gmShareX2), nOut,
            quantRowOnce, nOut, nullptr,
        };
        SwigluDynamicQuant<false> blockQuant(scratch, qp);
        RunSwigluQuantBlocks(blockQuant, currentM, nOut, quantRowOnce, true, recvCoreIdx, quantStartCoreIdx);
        SyncEpilogueQuantHandoff();
        NotifyGmm2QuantDone(localExpertNum, gmm2NotifyUbOffset);
    }

    __aicore__ inline uint32_t ReadGroupMCell(const Params &params, uint32_t groupIdx, int64_t scratchUbOffset) {
        auto mCell = scratch.ub.template AtByte<int32_t>(scratchUbOffset);
        AscendC::GlobalTensor<int32_t> groupMTensor;
        groupMTensor.SetGlobalBuffer(
            Gmm2GroupMTable(params.ptrGroupList) +
            static_cast<int64_t>(groupIdx) * GMM2_GROUP_M_ROW_STRIDE +
            static_cast<int64_t>(GMM2_GROUP_M_AIV_COL_BASE + aivIdx) * INT32_COUNT_PER_BLOCK);
        AscendC::DataCopy(mCell, groupMTensor, INT32_COUNT_PER_BLOCK);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        return static_cast<uint32_t>(mCell.GetValue(0));
    }

    // Receive lanes reuse scratch only after the matching SwiGLU completion signal.
    __aicore__ inline void RecvQuantCoreFunc(const Params &params) {
        AscendC::PipeBarrier<PIPE_ALL>();
        auto *gmSwigluOutput = reinterpret_cast<__gm__ float *>(params.gmSwigluOut);
        uint32_t quantStartCoreIdx = 0U;
        const int64_t quantWaitUbOffset = 177 * 1024;
        const int64_t gmm2NotifyUbOffset = 183 * 1024;
        RecvQuantSharedExpert(params, quantStartCoreIdx, quantWaitUbOffset, gmm2NotifyUbOffset);

        const uint32_t n = params.problemN;
        const uint32_t nOut = n / 2U;
        uint32_t quantRowOnce = 0U;
        CalQuantRow(nOut, quantRowOnce);
        using RoutedQuant = SwigluDynamicQuant<IsInt4>;
        typename RoutedQuant::Params qp{
            gmSwigluOutput, n, params.ptrDequantScale, params.ptrOutput, nOut, quantRowOnce, nOut, nullptr,
        };
        RoutedQuant blockQuant(scratch, qp);
        int64_t gmSwigluOutputOffset = 0;
        int64_t gmPtrOutputOffset = 0;
        int64_t gmDequantScaleOffset = 0;
        for (uint32_t groupIdx = 0; groupIdx < localExpertNum; ++groupIdx) {
            WaitSendCoresDone(groupIdx + NOTIFY_EVENT_SEQ_ROUTED_GROUP_BASE, quantWaitUbOffset);
            const uint32_t currentM = ReadGroupMCell(params, groupIdx, quantWaitUbOffset);
            if (currentM > 0U) {
                qp = typename RoutedQuant::Params{
                    gmSwigluOutput + gmSwigluOutputOffset, n,
                    params.ptrDequantScale + gmDequantScaleOffset,
                    params.ptrOutput + gmPtrOutputOffset, nOut,
                    quantRowOnce, nOut, window_.receivedWeights() + gmDequantScaleOffset,
                };
                blockQuant.UpdateParams(qp);
                RunSwigluQuantBlocks(blockQuant, currentM, nOut, quantRowOnce, true, recvCoreIdx, quantStartCoreIdx);
                gmDequantScaleOffset += currentM;
                gmPtrOutputOffset += static_cast<int64_t>(currentM) * nOut;
                gmSwigluOutputOffset += static_cast<int64_t>(currentM) * n;
                SyncEpilogueQuantHandoff();
            }
            NotifyGmm2QuantDone(groupIdx, gmm2NotifyUbOffset);
        }
    }

    __aicore__ inline void AivInitParams(const Params &params) {
        moeExpertNumPerRank = params.moeExpertNumPerRank;
        epRankSize = params.epRankSize;
        epRankId = params.epRankId;
        expertCntUp = epRankSize * moeExpertNumPerRank;
        localExpertNum = moeExpertNumPerRank;
        moeExpertNum = params.moeExpertNum;
        tokenLength = params.tokenLen;
        hOutSize = tokenLength * sizeof(int8_t);
        const uint32_t payloadBytes = hOutSize + static_cast<uint32_t>(sizeof(float));
        blockCntPerToken = (payloadBytes + SPLIT_BLOCK_DATA_SIZE - 1) / SPLIT_BLOCK_DATA_SIZE;
        denseTokenBytes = CEIL_UP(blockCntPerToken * SPLIT_BLOCK_DATA_SIZE);
        scaleParamPad = 0;
        hCommuSize = blockCntPerToken * SPLIT_BLOCK_SIZE;
        axisHCommu = hCommuSize / sizeof(int8_t);
        axisBS = params.bs;
        activeMaskBsCnt = axisBS;
        axisK = params.topK;
        const uint32_t maxAxisBs = params.globalBs / epRankSize;
        stateOffset = expertCntUp > MAX_EXPERTS_FULL_STATE_SLOT ? (STATE_OFFSET >> 1) : STATE_OFFSET;
        expertPerSizeOnWin = maxAxisBs * tokenLength * sizeof(XType);
        gmReserved_ = params.gmReserved;
    }

    __aicore__ inline void AivInitState() {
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
    __aicore__ inline void operator()<AscendC::AIV>(const Params &params) {
        AivInitParams(params);
        AivInitState();
        if (isShareQuantCore) {
            shareQuantCoreFunc(params.gmX, params.gmShareX1, params.gmShareX1Scale);
        }
        PrepareAndSendTokenCount(params.gmexpertIds);
        if (isSendCore) {
            SendCoreFunc(params.gmX, params.gmexpertIds, reinterpret_cast<GM_ADDR>(params.ptrA),
                         reinterpret_cast<GM_ADDR>(params.ptrPerTokenScale), params.gmExpandIdx);
        }
        if (isRecvCore) {
            RecvCoreFunc(reinterpret_cast<GM_ADDR>(params.ptrA),
                         reinterpret_cast<GM_ADDR>(params.ptrPerTokenScale), params.gmEpSendCount);
            RecvQuantCoreFunc(params);
        }
        if (isCompCore && isSendCore) {
            CompCoreFunc(params);
        }
        icache_preload(8);
    }

private:
    CoreScratch scratch;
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
    __gm__ int8_t *routedUp_{nullptr};
    GM_ADDR statusDataSpaceGm{nullptr};
    uint32_t stateOffset{0};
    uint64_t expertPerSizeOnWin{0};
    uint64_t winDataSizeOffset{0};

    int64_t ubOffset{0};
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

// Bind both GEMMs to the same communication window and launch them in dependency order.
template <TemplateMC2TypeClass, bool IsInt4 = false>
class FusedDeepMoe {
public:
    __aicore__ inline FusedDeepMoe() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR expert_ids, GM_ADDR gmm1_weight, GM_ADDR gmm1_weight_scale,
        GM_ADDR gmm2_weight, GM_ADDR gmm2_weight_scale, GM_ADDR expert_scales,
        GM_ADDR share_gmm1_weight, GM_ADDR share_gmm1_weight_scale, GM_ADDR share_gmm2_weight,
        GM_ADDR share_gmm2_weight_scale, GM_ADDR output, GM_ADDR share_output,
        GM_ADDR expertTokenNums, GM_ADDR workspaceGM, AscendC::TPipe *pipe,
        const FusedDeepMoeTilingData *tilingData) {
        (void)pipe;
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
        bs_ = tilingData->fusedDeepMoeInfo.bs;
        shareGmm1OutputDim_ = static_cast<uint32_t>(tilingData->fusedDeepMoeInfo.shareGmm1HLen);
        gmm1OutputDim_ = static_cast<uint32_t>(tilingData->fusedDeepMoeInfo.gmm1HLen);
        tokenHiddenSize_ = tilingData->fusedDeepMoeInfo.h;
        groupCount_ = tilingData->fusedDeepMoeInfo.moeExpertNumPerRank;
        gmm2OutputDim_ = tokenHiddenSize_;
        shareGmm2InputDim_ = shareGmm1OutputDim_ / 2U;
        gmm2InputDim_ = gmm1OutputDim_ / 2U;
    }

    __aicore__ inline void Process() {
        static_assert(EXEC_FLAG == (EXEC_FLAG_DEEP_FUSE | EXEC_FLAG_SHARED_EXPERT));
        const auto &w = tilingData_->workSpaceOffset;
        const auto &info = tilingData_->fusedDeepMoeInfo;
        GM_ADDR gmShareX1 = workspaceGM_ + w.shareX1TokenOffset;
        GM_ADDR gmShareX1Scale = workspaceGM_ + w.shareX1ScaleOffset;
        GM_ADDR gmShareSwigluOut = workspaceGM_ + w.shareSwigluOffset;
        GM_ADDR gmShareX2 = workspaceGM_ + w.shareX2TokenOffset;
        GM_ADDR gmShareX2Scale = workspaceGM_ + w.shareX2ScaleOffset;
        GM_ADDR gmX1 = workspaceGM_ + w.x1TokenOffset;
        GM_ADDR gmX1Scale = workspaceGM_ + w.x1ScaleOffset;
        GM_ADDR gmSwigluOut = workspaceGM_ + w.swigluOffset;
        GM_ADDR gmX2 = workspaceGM_ + w.x2TokenOffset;
        GM_ADDR gmX2Scale = workspaceGM_ + w.x2ScaleOffset;
        GM_ADDR gmWorkspace = workspaceGM_ + w.swapSpaceOffset;
        GM_ADDR gmGmm2DepOut = workspaceGM_ + w.y2TokenOffset;
        GM_ADDR gmGroupList = workspaceGM_ + w.groupListOffset;
        GM_ADDR gmExpandIdx = workspaceGM_ + w.expandIdxOffset;
        GM_ADDR gmEpSendCount = workspaceGM_ + w.epSendCountOffset;
        GM_ADDR gmReserved = workspaceGM_ + w.reservedOffset;
        GM_ADDR gmGmm2C = workspaceGM_ + w.gmm2COffset;

        {
            using Gmm1 = Gmm1Pipeline<TemplateMC2TypeFunc, IsInt4>;
            typename Gmm1::Params p1{
                gmm1OutputDim_, tokenHiddenSize_, groupCount_,
                reinterpret_cast<__gm__ int64_t *>(gmGroupList),
                reinterpret_cast<__gm__ int8_t *>(gmX1),
                reinterpret_cast<__gm__ int8_t *>(gmShareWeight1_),
                reinterpret_cast<__gm__ int8_t *>(gmWeight1_),
                reinterpret_cast<__gm__ float *>(gmShareWeight1Scale_),
                reinterpret_cast<__gm__ float *>(gmScale1_),
                reinterpret_cast<__gm__ float *>(gmX1Scale),
                reinterpret_cast<__gm__ int8_t *>(gmX2),
                reinterpret_cast<__gm__ float *>(gmX2Scale),
                gmWorkspace, gmX_, gmexpertIds_, gmShareX1, gmShareX1Scale, gmShareSwigluOut,
                gmShareX2, gmShareX2Scale, gmSwigluOut, gmExpandIdx, gmEpSendCount, gmReserved,
                gmExpertTokenNums_, info.epRankSize, info.epRankId, info.moeExpertNum,
                info.moeExpertNumPerRank, info.quantMode, info.globalBs, info.bs, info.k, info.h,
                shareGmm1OutputDim_,
            };
            Gmm1 gmm1(info.window, info.routedUp);
            gmm1(p1);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        MoeDistributeCombineImpl::CamMoeDistributeCombine<TemplateMC2TypeFunc> combiner;
        if (g_coreType == AscendC::AIV) {
            combiner.Init(gmGmm2DepOut, gmexpertIds_, gmExpandIdx, gmEpSendCount, gmexpertScales_,
                          gmOutput_, workspaceGM_, nullptr, tilingData_);
        }

        {
            using Gmm2 = Gmm2Pipeline<TemplateMC2TypeFunc, IsInt4>;
            typename Gmm2::Params p2{
                gmm2OutputDim_, gmm2InputDim_, groupCount_,
                reinterpret_cast<__gm__ int64_t *>(gmGroupList),
                reinterpret_cast<__gm__ int8_t *>(gmX2),
                reinterpret_cast<__gm__ int8_t *>(gmWeight2_),
                reinterpret_cast<__gm__ float *>(gmScale2_),
                reinterpret_cast<__gm__ float *>(gmX2Scale),
                reinterpret_cast<__gm__ ExpandXType *>(gmGmm2DepOut),
                bs_, gmm2OutputDim_, shareGmm2InputDim_,
                reinterpret_cast<__gm__ int8_t *>(gmShareX2),
                reinterpret_cast<__gm__ int8_t *>(gmShareWeight2_),
                reinterpret_cast<__gm__ ExpandXType *>(gmShareOutput_),
                reinterpret_cast<__gm__ float *>(gmShareWeight2Scale_),
                reinterpret_cast<__gm__ float *>(gmShareX2Scale),
                &combiner, gmGmm2C, gmEpSendCount, epRankSize_, gmExpertTokenNums_, gmReserved,
            };
            Gmm2 gmm2(info.window);
            gmm2(p2);
        }
    }

private:
    GM_ADDR gmX_{nullptr};
    GM_ADDR gmexpertIds_{nullptr};
    GM_ADDR gmWeight1_{nullptr};
    GM_ADDR gmScale1_{nullptr};
    GM_ADDR gmWeight2_{nullptr};
    GM_ADDR gmScale2_{nullptr};
    GM_ADDR gmOutput_{nullptr};
    GM_ADDR gmShareWeight1_{nullptr};
    GM_ADDR gmShareWeight1Scale_{nullptr};
    GM_ADDR gmShareWeight2_{nullptr};
    GM_ADDR gmShareWeight2Scale_{nullptr};
    GM_ADDR gmShareOutput_{nullptr};
    GM_ADDR gmExpertTokenNums_{nullptr};
    GM_ADDR workspaceGM_{nullptr};
    GM_ADDR gmexpertScales_{nullptr};
    uint32_t shareGmm1OutputDim_{0};
    uint32_t gmm1OutputDim_{0};
    uint32_t tokenHiddenSize_{0};
    uint32_t groupCount_{0};
    uint32_t gmm2OutputDim_{0};
    uint32_t shareGmm2InputDim_{0};
    uint32_t gmm2InputDim_{0};
    uint32_t epRankSize_{0};
    uint32_t epRankId_{0};
    uint32_t bs_{0};
    const FusedDeepMoeTilingData *tilingData_{nullptr};
};
} // namespace fdm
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

// MiB-aligned partition offsets inside recv_meta (matches decode_moe.py::_fdm_window_mib).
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
// In W8A8, swiglu aliases swapSpace in-place; in W4A8, 2-row (hi/lo) INT32 outputs stay disjoint from swiglu.
__aicore__ inline void setOffsets(Cam::WorkSpaceOffset &w, uint32_t actualRows, uint32_t maxRows, bool isInt4) {
    const uint64_t count = static_cast<uint64_t>(maxRows) * peers * topk + maxRows;
    const uint64_t scales = align512(count * 4ULL);
    const uint64_t expandIdxBytes = align512(static_cast<uint64_t>(maxRows) * topk * 4ULL);
    w.reservedOffset = 0;
    w.shareX1TokenOffset = w.shareX2TokenOffset = 512ULL * 1024ULL;
    w.x1TokenOffset = w.shareX1TokenOffset + static_cast<uint64_t>(maxRows) * hidden;
    w.x2TokenOffset = w.shareX2TokenOffset + static_cast<uint64_t>(maxRows) * intermediate;
    w.shareX1ScaleOffset = w.shareX2ScaleOffset = w.shareX1TokenOffset + count * hidden;
    w.x1ScaleOffset = w.x2ScaleOffset = w.shareX1ScaleOffset + static_cast<uint64_t>(maxRows) * 4ULL;
    w.swapSpaceOffset = w.shareX1ScaleOffset + scales;
    if (isInt4) {
        w.shareSwigluOffset = w.swapSpaceOffset + 2ULL * count * (2ULL * intermediate) * 4ULL;
        w.swigluOffset = w.shareSwigluOffset + static_cast<uint64_t>(actualRows) * 2ULL * intermediate * 4ULL;
        w.y2TokenOffset = w.groupListOffset = w.shareSwigluOffset + count * (2ULL * intermediate) * 4ULL;
    } else {
        w.shareSwigluOffset = w.swapSpaceOffset;
        w.swigluOffset = w.shareSwigluOffset + static_cast<uint64_t>(actualRows) * 2ULL * intermediate * 4ULL;
        // Deep-fuse writes routed GMM2 directly to Combine windows, so y2TokenOffset is unused and aliases groupList.
        w.y2TokenOffset = w.groupListOffset = w.swapSpaceOffset + count * hidden * 4ULL;
    }
    w.expandIdxOffset = w.groupListOffset + 512ULL + static_cast<uint64_t>(local) * 72ULL * 32ULL;
    w.epSendCountOffset = w.expandIdxOffset + expandIdxBytes;
    w.gmm2COffset = w.epSendCountOffset + static_cast<uint64_t>(experts) * 4ULL;
}

// Compute MiB-aligned symmetric window partitions matching decode_moe.py::_fdm_window_mib.
__aicore__ inline WindowLayout windowLayout(uint32_t maxRows, const Cam::WorkSpaceOffset &w, bool isInt4) {
    const uint64_t count = static_cast<uint64_t>(maxRows) * peers * topk + maxRows;
    const uint64_t dataBytes = ceilMiB(2ULL * experts * maxRows * hidden * 2ULL + peers * 512ULL);
    const uint64_t stateOffset = dataBytes;
    const uint64_t scratchOffset = stateOffset + 2ULL * MiB;
    const uint64_t gmm2CBytes = (isInt4 ? 2ULL : 1ULL) * count * hidden * 4ULL;
    const uint64_t scratchBytes = ceilMiB(static_cast<uint64_t>(w.gmm2COffset) + gmm2CBytes);
    const uint64_t weightsOffset = scratchOffset + scratchBytes;
    const uint64_t expertNumsOffset = weightsOffset + MiB;
    return {dataBytes, stateOffset, scratchOffset, scratchBytes, weightsOffset, expertNumsOffset,
            expertNumsOffset + MiB};
}

// Trap on malformed tensor shapes (NZ/Zn weight banks arrive blocked, so check total element count).
__aicore__ inline void validateShapes(__gm__ int64_t *args, uint32_t actualRows, uint32_t maxRows,
                                      uint64_t windowBytes, bool isInt4) {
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
    constexpr uint64_t routedUpI4Elems =
        static_cast<uint64_t>(local) * ((static_cast<uint64_t>(hidden) * intermediate) / 2ULL + intermediate * 4ULL);
    constexpr uint64_t routedDownI4Elems =
        static_cast<uint64_t>(local) * ((static_cast<uint64_t>(intermediate) * hidden) / 2ULL + hidden * 4ULL);
    constexpr uint64_t sharedUpElems = static_cast<uint64_t>(hidden) * 2 * intermediate;
    constexpr uint64_t sharedDownElems = static_cast<uint64_t>(intermediate) * hidden;
    const uint64_t expectedUp = isInt4 ? routedUpI4Elems : routedUpElems;
    const uint64_t expectedDown = isInt4 ? routedDownI4Elems : routedDownElems;
    if (tensorNumel(tensorArg(args, 3)) != expectedUp ||
        tensorNumel(tensorArg(args, 4)) != expectedUp ||
        tensorNumel(tensorArg(args, 6)) != expectedDown ||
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
    // 1. Validate row bounds, invalidate descriptors, detect W8A8 vs W4A8 routed bank, and compute tiling.
    const int32_t actualRowsSigned = static_cast<int32_t>(args[15]);
    const int32_t maxRowsSigned = static_cast<int32_t>(args[16]);
    if (maxRowsSigned < 1 || maxRowsSigned > static_cast<int32_t>(maxSupportedRows) ||
        actualRowsSigned < 0 || actualRowsSigned > maxRowsSigned)
        trap();
    const uint32_t actualRows = static_cast<uint32_t>(actualRowsSigned);
    const uint32_t maxRows = static_cast<uint32_t>(maxRowsSigned);

    // 2. Invalidate descriptor and CommContext cache lines before reading metadata.
    for (int i = 0; i < 15; ++i) {
        dcci(reinterpret_cast<__gm__ void *>(args[i]), SINGLE_CACHE_LINE);
    }
    constexpr uint64_t routedUpI4Elems =
        static_cast<uint64_t>(local) * ((static_cast<uint64_t>(hidden) * intermediate) / 2ULL + intermediate * 4ULL);
    const bool isInt4 = (tensorNumel(tensorArg(args, 3)) == routedUpI4Elems);
    Cam::FusedDeepMoeTilingData tiling{};
    setOffsets(tiling.workSpaceOffset, actualRows, maxRows, isInt4);
    const WindowLayout layout = windowLayout(maxRows, tiling.workSpaceOffset, isInt4);
    validateShapes(args, actualRows, maxRows, layout.totalBytes, isInt4);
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
        0,                  // quantMode (W8A8/W4A8 dynamic per-token)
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
    if (isInt4) {
        fdm::FusedDeepMoe<bfloat16_t, float, float, int32_t, flags, true> op;
        op.Init(data<bfloat16_t>(args, 0), data<int32_t>(args, 1), data<int8_t>(args, 3), data<float>(args, 5),
                data<int8_t>(args, 6), data<float>(args, 7), data<float>(args, 2), data<int8_t>(args, 8),
                data<float>(args, 9), data<int8_t>(args, 10), data<float>(args, 11), data<float>(args, 13),
                data<bfloat16_t>(args, 14), windowBase + layout.expertNumsOffset, windowBase + layout.scratchOffset,
                nullptr, &tiling);
        op.Process();
    } else {
        fdm::FusedDeepMoe<bfloat16_t, float, float, int32_t, flags, false> op;
        op.Init(data<bfloat16_t>(args, 0), data<int32_t>(args, 1), data<int8_t>(args, 3), data<float>(args, 5),
                data<int8_t>(args, 6), data<float>(args, 7), data<float>(args, 2), data<int8_t>(args, 8),
                data<float>(args, 9), data<int8_t>(args, 10), data<float>(args, 11), data<float>(args, 13),
                data<bfloat16_t>(args, 14), windowBase + layout.expertNumsOffset, windowBase + layout.scratchOffset,
                nullptr, &tiling);
        op.Process();
    }
}
// END PyPTO adapter
