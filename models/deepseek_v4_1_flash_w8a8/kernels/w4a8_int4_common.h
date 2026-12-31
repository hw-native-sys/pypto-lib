// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Shared dav_c220 W4A8 primitives: INT4 Zn mad_s4 Cube GEMM, S4 activation split, and midpoint-even INT8 quant.
#pragma once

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

namespace w4int4 {
constexpr uint32_t kCubeM = 16U;
constexpr uint32_t kCubeKInt4 = 64U;
constexpr uint32_t kFractalBytes = 512U;
constexpr uint32_t kFractalElemsS4 = kFractalBytes * 2U;
constexpr uint32_t kMidpointQuantTile = 256U;
constexpr uint32_t kMidpointQuantScratchFloats = 3U * kMidpointQuantTile;

__aicore__ inline constexpr uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1U) / b;
}

__aicore__ inline constexpr uint32_t RoundUp(uint32_t a, uint32_t align) {
    return CeilDiv(a, align) * align;
}

__aicore__ inline int64_t RowOffset(uint32_t row, uint32_t col, uint32_t stride) {
    return static_cast<int64_t>(row) * static_cast<int64_t>(stride) + static_cast<int64_t>(col);
}

// Byte offset of (k, n) in Ascend INT4 Zn [N/16, K/64, 16_N, 64_K] layout (k % 64 == 0, n % 16 == 0).
__aicore__ inline int64_t Int4ZnByteOffset(uint32_t k, uint32_t n, uint32_t fullK) {
    return ((static_cast<int64_t>(n / kCubeM) * static_cast<int64_t>(fullK / kCubeKInt4)) +
            static_cast<int64_t>(k / kCubeKInt4)) *
           static_cast<int64_t>(kFractalBytes);
}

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
__aicore__ inline void RoundBf16(const AscendC::LocalTensor<float> &vals,
                                 const AscendC::LocalTensor<float> &scratch,
                                 uint32_t count) {
    auto bf = scratch.template ReinterpretCast<bfloat16_t>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(bf, vals, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(vals, bf, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Quantize BF16-rounded FP32 values to signed INT8 codes in half [-127, 127], resolving exact midpoints
// against the original row peak so half-way ratios round to even regardless of reciprocal rounding.
// Requires disjoint `dstHalf`, `srcVal`, and `scratch768` (>= kMidpointQuantScratchFloats FP32 elements).
__aicore__ inline void QuantizeFp32ToHalfRoundToEven(const AscendC::LocalTensor<half> &dstHalf,
                                                     const AscendC::LocalTensor<float> &srcVal,
                                                     const AscendC::LocalTensor<float> &scratch768,
                                                     float peak,
                                                     uint32_t count) {
    const float denom = peak * (1.0f / 128.0f);
    const float invDenom = 128.0f / peak;
    auto s0 = scratch768[0];
    auto s1 = scratch768[kMidpointQuantTile];
    auto s2 = scratch768[2U * kMidpointQuantTile];
    auto s0I32 = s0.template ReinterpretCast<int32_t>();
    auto s1I32 = s1.template ReinterpretCast<int32_t>();
    auto s2I32 = s2.template ReinterpretCast<int32_t>();
    auto s1U16 = s1.template ReinterpretCast<uint16_t>();
    auto s2U16 = s2.template ReinterpretCast<uint16_t>();
    auto srcI32 = srcVal.template ReinterpretCast<int32_t>();

    for (uint32_t off = 0U; off < count; off += kMidpointQuantTile) {
        const uint32_t n = (off + kMidpointQuantTile <= count) ? kMidpointQuantTile : (count - off);
        AscendC::Abs(s0, srcVal[off], n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(s0, s0, 127.0f / 128.0f, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(s1, s0, invDenom, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(s1, s1, 127.0f, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(s2I32, s1, AscendC::RoundMode::CAST_FLOOR, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(s1, s2I32, AscendC::RoundMode::CAST_RINT, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(s1, s1, 0.5f, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(s1, s1, denom, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(s0I32, s1I32, s0I32, n);
        AscendC::Duplicate<int32_t>(s1I32, 1, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(s1U16, s2U16, s1U16, n * 2U);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(s0I32, s0I32, s1I32, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(s0I32, s0I32, 0, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(s0I32, s0I32, -1, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(s2I32, s2I32, s0I32, n);
        AscendC::Mins(s0I32, srcI32[off], 0, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(s0I32, s0I32, -1, n);
        AscendC::Cast(s1, s2I32, AscendC::RoundMode::CAST_RINT, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(s2, s0I32, AscendC::RoundMode::CAST_RINT, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(s2, s2, 2.0f, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(s2, s2, 1.0f, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(s1, s1, s2, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dstHalf[off], s1, AscendC::RoundMode::CAST_RINT, n);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

struct NullSyncNotifier {
    __aicore__ inline void Notify() const {}
};

// Native Ascend C INT4 (paired hi/lo rows) x INT4 Zn -> INT32 RowMajor Cube GEMM engine (dav_c220 mad_s4).
// L1M is logical token count; gmBlockA/gmBlockC store 2*actualM interleaved (hi, lo) rows so B loads once.
// Callers must invoke Flush() (or end the Int4ZnMatmul lifetime) before any kernel-exit PipeBarrier<PIPE_ALL>().
template <uint32_t L1M, uint32_t L1N, uint32_t L1K, uint32_t L0K,
          uint32_t PreloadStages, uint32_t L1AStages, uint32_t L1BStages,
          uint32_t L0AStages, uint32_t L0BStages, bool ShuffleK,
          typename Notifier = NullSyncNotifier>
class Int4ZnMatmul {
public:
    static constexpr uint32_t kPackedM = 2U * L1M;
    static constexpr uint32_t kL1ATileBytes = kPackedM * (L1K / 2U);
    static constexpr uint32_t kL1BTileBytes = L1N * (L1K / 2U);
    static constexpr uint32_t kL0ATileBytes = kPackedM * (L0K / 2U);
    static constexpr uint32_t kL0BTileBytes = L1N * (L0K / 2U);
    static constexpr uint32_t kL0CTileBytes = kPackedM * L1N * sizeof(int32_t);
    static_assert(PreloadStages >= 1U);
    static_assert(L1AStages + L1BStages <= 6U && L0AStages + L0BStages <= 6U);
    static_assert(L1K % L0K == 0U && L0K % kCubeKInt4 == 0U);

    template <typename ScratchT>
    __aicore__ inline explicit Int4ZnMatmul(ScratchT &scratch, uint32_t blockIdx = 0U)
        : blockIdx_(blockIdx) {
        static_assert(kL1ATileBytes * L1AStages + kL1BTileBytes * L1BStages <= ScratchT::kL1Bytes);
        static_assert(kL0ATileBytes * L0AStages <= ScratchT::kL0ABytes);
        static_assert(kL0BTileBytes * L0BStages <= ScratchT::kL0BBytes);
        static_assert(kL0CTileBytes <= ScratchT::kL0CBytes);
        uint32_t off = 0U;
        for (uint32_t i = 0U; i < L1AStages; ++i) {
            l1ABufs_[i] = scratch.l1.template AtByte<int8_t>(off + kL1ATileBytes * i);
            l1ABufsS4_[i] = scratch.l1.template AtByte<int4b_t>(off + kL1ATileBytes * i);
            l1AEvents_[i] = static_cast<int32_t>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[i]);
        }
        off += kL1ATileBytes * L1AStages;
        for (uint32_t i = 0U; i < L1BStages; ++i) {
            l1BBufs_[i] = scratch.l1.template AtByte<int8_t>(off + kL1BTileBytes * i);
            l1BBufsS4_[i] = scratch.l1.template AtByte<int4b_t>(off + kL1BTileBytes * i);
            l1BEvents_[i] = static_cast<int32_t>(L1AStages + i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[i]);
        }
        for (uint32_t i = 0U; i < L0AStages; ++i) {
            l0ABufs_[i] = scratch.l0A.template AtByte<int4b_t>(kL0ATileBytes * i);
            l0AEvents_[i] = static_cast<int32_t>(i);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[i]);
        }
        for (uint32_t i = 0U; i < L0BStages; ++i) {
            l0BBufs_[i] = scratch.l0B.template AtByte<int4b_t>(kL0BTileBytes * i);
            l0BEvents_[i] = static_cast<int32_t>(L0AStages + i);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[i]);
        }
        l0CBuf_ = scratch.l0C.template AtByte<int32_t>(0);
    }

    __aicore__ inline ~Int4ZnMatmul() {
        Flush();
        for (uint32_t i = 0U; i < L1AStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[i]);
        }
        for (uint32_t i = 0U; i < L1BStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[i]);
        }
        for (uint32_t i = 0U; i < L0AStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[i]);
        }
        for (uint32_t i = 0U; i < L0BStages; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[i]);
        }
    }

    __aicore__ inline void ComputeTile(const AscendC::GlobalTensor<int8_t> &gmBlockA, uint32_t strideA,
                                       const AscendC::GlobalTensor<int8_t> &gmBlockB, uint32_t fullKB,
                                       const AscendC::GlobalTensor<int32_t> &gmBlockC, uint32_t strideC,
                                       uint32_t actualM, uint32_t actualN, uint32_t actualK,
                                       const Notifier *afterFixpipe = nullptr) {
        if (actualM == 0U || actualN == 0U || actualK == 0U) {
            return;
        }
        const uint32_t kTiles = CeilDiv(actualK, L1K);
        const uint32_t m2Actual = 2U * actualM;
        const uint32_t m2Round = RoundUp(m2Actual, kCubeM);
        const uint32_t nRound = RoundUp(actualN, kCubeM);
        const uint32_t fullKFracs = fullKB / kCubeKInt4;
        const uint32_t startTile = ShuffleK ? (blockIdx_ % kTiles) : 0U;

        for (uint32_t kLoop = 0U; kLoop < kTiles; ++kLoop) {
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
        const Notifier *afterFixpipe{nullptr};
    };

    __aicore__ inline void ExecuteKTile(const PendingKTile &t) {
        const uint32_t kParts = CeilDiv(t.kActual, L0K);
        const uint32_t mFracs = t.m2Round / kCubeM;
        const uint32_t nFracs = t.nRound / kCubeM;
        const uint32_t kFracsTotal = t.kActual / kCubeKInt4;
        auto &l1A = l1ABufsS4_[t.l1AId];
        auto &l1B = l1BBufsS4_[t.l1BId];

        for (uint32_t kPart = 0U; kPart < kParts; ++kPart) {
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
            for (uint32_t mFrac = 0U; mFrac < mFracs; ++mFrac) {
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
            for (uint32_t k64 = 0U; k64 < kSubFracs; ++k64) {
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

    uint32_t blockIdx_{0};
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
} // namespace w4int4
