// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Shared pure-AIV UB helpers and 16-row-block scheduler for grouped W4A8 routed experts.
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

namespace w4gv {
constexpr uint32_t kLocalExperts = 24U;
constexpr uint32_t kD = 5120U;
constexpr uint32_t kInter = 2304U;
constexpr uint32_t kInter2 = 2U * kInter;
constexpr uint32_t kUbBytes = 192U * 1024U;

constexpr int64_t kW1FractBytes = static_cast<int64_t>(kD) * kInter / 2;
constexpr int64_t kW1ExpertBytes = kW1FractBytes + static_cast<int64_t>(kInter) * sizeof(float);
constexpr int64_t kW2FractBytes = static_cast<int64_t>(kInter) * kD / 2;
constexpr int64_t kW2ExpertBytes = kW2FractBytes + static_cast<int64_t>(kD) * sizeof(float);

__aicore__ inline constexpr uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1U) / b;
}
__aicore__ inline constexpr uint32_t RoundUp(uint32_t a, uint32_t align) {
    return CeilDiv(a, align) * align;
}

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAt(size_t byteOffset) {
    AscendC::TBuffAddr addr{};
    addr.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECCALC);
    addr.bufferHandle = nullptr;
    addr.bufferAddr = static_cast<uint32_t>(byteOffset);
    addr.dataLen = kUbBytes - static_cast<uint32_t>(byteOffset);
    AscendC::LocalTensor<T> tensor;
    tensor.SetAddr(addr);
    return tensor;
}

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

__aicore__ inline void RoundBf16(const AscendC::LocalTensor<float> &vals,
                                 const AscendC::LocalTensor<float> &scratch, uint32_t count) {
    auto bf = scratch.ReinterpretCast<bfloat16_t>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(bf, vals, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(vals, bf, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
}

template <class T> __aicore__ inline __gm__ T *tensorData(__gm__ int64_t *args, int slot) {
    auto *t = reinterpret_cast<__gm__ ::Tensor *>(args[slot]);
    return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}

struct ExpertBlockSchedule {
    uint32_t counts[kLocalExperts];
    uint32_t srcOff[kLocalExperts];
    uint32_t compactOff[kLocalExperts];
    uint32_t blkPrefix[kLocalExperts + 1U];
    uint32_t blkBegin{0U};
    uint32_t blkEnd{0U};

    __aicore__ inline bool Load(__gm__ int64_t *args, int countSlot) {
        const uint32_t aivIdx = static_cast<uint32_t>(get_block_idx(args));
        const uint32_t aivNum = static_cast<uint32_t>(get_block_num(args));

        AscendC::GlobalTensor<int32_t> gmCnt;
        gmCnt.SetGlobalBuffer(tensorData<int32_t>(args, countSlot));
        for (uint32_t off = 0U; off < 48U; off += 16U) {
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(gmCnt[off]);
        }
        __asm__ __volatile__("");

        uint32_t cOff = 0U;
        uint32_t totalBlks = 0U;
        blkPrefix[0] = 0U;
        for (uint32_t e = 0U; e < kLocalExperts; ++e) {
            const int32_t cs = gmCnt.GetValue(2U * e);
            const int32_t ss = gmCnt.GetValue(2U * e + 1U);
            const uint32_t c = (cs > 0) ? static_cast<uint32_t>(cs) : 0U;
            counts[e] = c;
            srcOff[e] = (ss > 0) ? static_cast<uint32_t>(ss) : 0U;
            compactOff[e] = cOff;
            const uint32_t nBlks = (c > 0U) ? CeilDiv(c, 16U) : 0U;
            cOff += nBlks * 16U;
            totalBlks += nBlks;
            blkPrefix[e + 1U] = totalBlks;
        }
        if (totalBlks == 0U) return false;
        blkBegin = (totalBlks * aivIdx) / aivNum;
        blkEnd = (totalBlks * (aivIdx + 1U)) / aivNum;
        return blkBegin < blkEnd;
    }

    __aicore__ inline uint32_t SliceRows(uint32_t e, uint32_t &rStartOut) const {
        const uint32_t eb0 = blkPrefix[e];
        const uint32_t eb1 = blkPrefix[e + 1U];
        if (eb1 <= blkBegin || eb0 >= blkEnd) return 0U;
        const uint32_t b0 = (eb0 > blkBegin) ? eb0 : blkBegin;
        const uint32_t b1 = (eb1 < blkEnd) ? eb1 : blkEnd;
        const uint32_t rStart = (b0 - eb0) * 16U;
        const uint32_t rEndRaw = (b1 - eb0) * 16U;
        const uint32_t rEnd = (rEndRaw < counts[e]) ? rEndRaw : counts[e];
        rStartOut = rStart;
        return (rEnd > rStart) ? (rEnd - rStart) : 0U;
    }
};
} // namespace w4gv
