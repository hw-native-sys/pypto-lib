// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Shared pure-AIC scheduling and scratch helpers for grouped W4A8 routed experts.
#pragma once

#include "w4a8_int4_common.h"

namespace w4ga {
using w4int4::CeilDiv;
using w4int4::Int4ZnByteOffset;
using w4int4::kCubeKInt4;
using w4int4::kCubeM;
using w4int4::kFractalBytes;
using w4int4::kFractalElemsS4;
using w4int4::OnChipBuffer;
using w4int4::RoundUp;
using w4int4::RowOffset;

constexpr uint32_t kLocalExperts = 24U;
constexpr uint32_t kD = 5120U;
constexpr uint32_t kInter = 2304U;
constexpr uint32_t kInter2 = 2U * kInter;

constexpr int64_t kW1ExpertBytes =
    static_cast<int64_t>(kD) * kInter / 2 + static_cast<int64_t>(kInter) * sizeof(float);
constexpr int64_t kW2ExpertBytes =
    static_cast<int64_t>(kInter) * kD / 2 + static_cast<int64_t>(kD) * sizeof(float);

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
using Int4ZnMatmul = w4int4::Int4ZnMatmul<L1M, L1N, L1K, L0K, 1U,
                                          L1AStages, L1BStages, L0AStages, L0BStages, true>;
} // namespace w4ga
