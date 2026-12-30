// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Shared pure-AIC dav_c220 mad_s4 GEMM primitives for grouped W4A8 routed experts.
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

namespace w4ga {
constexpr uint32_t kLocalExperts = 24U;
constexpr uint32_t kD = 5120U;
constexpr uint32_t kInter = 2304U;
constexpr uint32_t kInter2 = 2U * kInter;
constexpr uint32_t kCubeM = 16U;
constexpr uint32_t kCubeKInt4 = 64U;
constexpr uint32_t kFractalBytes = 512U;
constexpr uint32_t kFractalElemsS4 = kFractalBytes * 2U;

constexpr int64_t kW1ExpertBytes =
    static_cast<int64_t>(kD) * kInter / 2 + static_cast<int64_t>(kInter) * sizeof(float);
constexpr int64_t kW2ExpertBytes =
    static_cast<int64_t>(kInter) * kD / 2 + static_cast<int64_t>(kD) * sizeof(float);

__aicore__ inline constexpr uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1U) / b;
}
__aicore__ inline constexpr uint32_t RoundUp(uint32_t a, uint32_t align) {
    return CeilDiv(a, align) * align;
}
__aicore__ inline int64_t RowOffset(uint32_t row, uint32_t col, uint32_t stride) {
    return static_cast<int64_t>(row) * static_cast<int64_t>(stride) + static_cast<int64_t>(col);
}
__aicore__ inline int64_t Int4ZnByteOffset(uint32_t k, uint32_t n, uint32_t fullK) {
    return ((static_cast<int64_t>(n / kCubeM) * static_cast<int64_t>(fullK / kCubeKInt4)) +
            static_cast<int64_t>(k / kCubeKInt4)) *
           static_cast<int64_t>(kFractalBytes);
}

template <class T> __aicore__ inline __gm__ T *tensorData(__gm__ int64_t *args, int slot) {
    auto *t = reinterpret_cast<__gm__ ::Tensor *>(args[slot]);
    return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}

__aicore__ inline uint32_t LoadActiveExperts(__gm__ int64_t *args, int countSlot,
                                             uint32_t (&counts)[kLocalExperts],
                                             uint32_t (&compactOff)[kLocalExperts],
                                             uint32_t (&activeList)[kLocalExperts]) {
    AscendC::GlobalTensor<int32_t> gmCnt;
    gmCnt.SetGlobalBuffer(tensorData<int32_t>(args, countSlot));
    for (uint32_t off = 0U; off < 48U; off += 16U) {
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(gmCnt[off]);
    }
    __asm__ __volatile__("");

    uint32_t activeNum = 0U;
    uint32_t cOff = 0U;
    for (uint32_t e = 0U; e < kLocalExperts; ++e) {
        const int32_t cs = gmCnt.GetValue(2U * e);
        const uint32_t c = (cs > 0) ? static_cast<uint32_t>(cs) : 0U;
        counts[e] = c;
        compactOff[e] = cOff;
        cOff += RoundUp(c, 16U);
        if (c > 0U) activeList[activeNum++] = e;
    }
    return activeNum;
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

struct CoreScratch {
    static constexpr uint32_t kL1Bytes = 512U * 1024U;
    static constexpr uint32_t kL0ABytes = 64U * 1024U;
    static constexpr uint32_t kL0BBytes = 64U * 1024U;
    static constexpr uint32_t kL0CBytes = 128U * 1024U;

    __aicore__ inline CoreScratch() { pipe.Destroy(); }

    AscendC::TPipe pipe;
    OnChipBuffer<AscendC::TPosition::A1, kL1Bytes> l1;
    OnChipBuffer<AscendC::TPosition::A2, kL0ABytes> l0A;
    OnChipBuffer<AscendC::TPosition::B2, kL0BBytes> l0B;
    OnChipBuffer<AscendC::TPosition::CO1, kL0CBytes> l0C;
};

template <uint32_t L1M, uint32_t L1N, uint32_t L1K, uint32_t L0K,
          uint32_t L1AStages, uint32_t L1BStages, uint32_t L0AStages, uint32_t L0BStages>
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

    __aicore__ inline explicit Int4ZnMatmul(CoreScratch &scratch, uint32_t blockIdx) : blockIdx_(blockIdx) {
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
        for (uint32_t i = 0; i < L1AStages; ++i) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[i]);
        for (uint32_t i = 0; i < L1BStages; ++i) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[i]);
        for (uint32_t i = 0; i < L0AStages; ++i) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[i]);
        for (uint32_t i = 0; i < L0BStages; ++i) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[i]);
    }

    __aicore__ inline void ComputeTile(const AscendC::GlobalTensor<int8_t> &gmBlockA, uint32_t strideA,
                                       const AscendC::GlobalTensor<int8_t> &gmBlockB, uint32_t fullKB,
                                       const AscendC::GlobalTensor<int32_t> &gmBlockC, uint32_t strideC,
                                       uint32_t actualM, uint32_t actualN, uint32_t actualK) {
        if (actualM == 0U || actualN == 0U || actualK == 0U) return;
        const uint32_t kTiles = CeilDiv(actualK, L1K);
        const uint32_t m2Actual = 2U * actualM;
        const uint32_t m2Round = RoundUp(m2Actual, kCubeM);
        const uint32_t nRound = RoundUp(actualN, kCubeM);
        const uint32_t fullKFracs = fullKB / kCubeKInt4;
        const uint32_t startTile = blockIdx_ % kTiles;

        for (uint32_t kLoop = 0; kLoop < kTiles; ++kLoop) {
            uint32_t kIdx = startTile + kLoop;
            if (kIdx >= kTiles) kIdx -= kTiles;
            const uint32_t kOff = kIdx * L1K;
            const uint32_t kActual = (kIdx + 1U < kTiles) ? L1K : (actualK - kOff);
            const uint32_t kFracs = kActual / kCubeKInt4;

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

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[l1BId_]);
            AscendC::DataCopyParams copyB(static_cast<uint16_t>(nRound / kCubeM),
                                          static_cast<uint16_t>(kFracs * 16U),
                                          static_cast<uint16_t>((fullKFracs - kFracs) * 16U), 0U);
            AscendC::DataCopy(l1BBufs_[l1BId_],
                              gmBlockB[static_cast<int64_t>(kOff / kCubeKInt4) * kFractalBytes], copyB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEvents_[l1BId_]);

            if (hasPending_) {
                ExecuteKTile(pending_);
            }
            pending_.l1AId = l1AId_;
            pending_.l1BId = l1BId_;
            pending_.m2Actual = m2Actual;
            pending_.actualN = actualN;
            pending_.m2Round = m2Round;
            pending_.nRound = nRound;
            pending_.kActual = kActual;
            pending_.isFirst = (kLoop == 0U);
            pending_.isLast = (kLoop + 1U == kTiles);
            if (pending_.isLast) {
                pending_.gmBlockC = gmBlockC;
                pending_.strideC = strideC;
            }
            hasPending_ = true;
            l1AId_ = (l1AId_ + 1U < L1AStages) ? (l1AId_ + 1U) : 0U;
            l1BId_ = (l1BId_ + 1U < L1BStages) ? (l1BId_ + 1U) : 0U;
        }
    }

    __aicore__ inline void Flush() {
        if (hasPending_) {
            ExecuteKTile(pending_);
            hasPending_ = false;
        }
    }

private:
    struct PendingKTile {
        uint32_t l1AId{0}, l1BId{0}, m2Actual{0}, actualN{0}, m2Round{0}, nRound{0}, kActual{0};
        bool isFirst{false}, isLast{false};
        AscendC::GlobalTensor<int32_t> gmBlockC;
        uint32_t strideC{0};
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

            auto &l0A = l0ABufs_[l0AId_];
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEvents_[l0AId_]);
            if (kPart == 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEvents_[t.l1AId]);
            const uint32_t l1ASubOff = kPart * (L0K / kCubeKInt4) * mFracs * kFractalElemsS4;
            AscendC::LoadData2DParams loadA{};
            loadA.repeatTimes = static_cast<uint8_t>(kSubFracs);
            loadA.srcStride = static_cast<uint16_t>(mFracs);
            for (uint32_t mFrac = 0; mFrac < mFracs; ++mFrac) {
                AscendC::LoadData(l0A[mFrac * kSubFracs * kFractalElemsS4],
                                  l1A[l1ASubOff + mFrac * kFractalElemsS4], loadA);
            }
            if (kPart + 1U == kParts) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvents_[t.l1AId]);

            auto &l0B = l0BBufs_[l0BId_];
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEvents_[l0BId_]);
            if (kPart == 0U) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEvents_[t.l1BId]);
            const uint32_t l1BSubOff = kPart * (L0K / kCubeKInt4) * kFractalElemsS4;
            AscendC::LoadData2DParams loadB{};
            loadB.repeatTimes = static_cast<uint8_t>(nFracs);
            loadB.srcStride = static_cast<uint16_t>(kFracsTotal);
            loadB.dstGap = 0U;
            for (uint32_t k64 = 0; k64 < kSubFracs; ++k64) {
                AscendC::LoadData(l0B[k64 * nFracs * kFractalElemsS4],
                                  l1B[l1BSubOff + k64 * kFractalElemsS4], loadB);
            }
            if (kPart + 1U == kParts) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEvents_[t.l1BId]);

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
            if (mFracs * nFracs < 10U) AscendC::PipeBarrier<PIPE_M>();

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
        }
    }

    uint32_t blockIdx_{0};
    AscendC::LocalTensor<int8_t> l1ABufs_[L1AStages];
    AscendC::LocalTensor<int4b_t> l1ABufsS4_[L1AStages];
    AscendC::LocalTensor<int8_t> l1BBufs_[L1BStages];
    AscendC::LocalTensor<int4b_t> l1BBufsS4_[L1BStages];
    int32_t l1AEvents_[L1AStages], l1BEvents_[L1BStages];
    uint32_t l1AId_{0}, l1BId_{0};
    AscendC::LocalTensor<int4b_t> l0ABufs_[L0AStages], l0BBufs_[L0BStages];
    int32_t l0AEvents_[L0AStages], l0BEvents_[L0BStages];
    uint32_t l0AId_{0}, l0BId_{0};
    AscendC::LocalTensor<int32_t> l0CBuf_;
    PendingKTile pending_{};
    bool hasPending_{false};
};
} // namespace w4ga
