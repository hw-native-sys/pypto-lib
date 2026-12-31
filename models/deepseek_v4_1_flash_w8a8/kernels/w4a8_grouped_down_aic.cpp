// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Pure-AIC grouped dav_c220 mad_s4 Down GEMM across 24 local W4A8 routed experts.
#include "w4a8_grouped_aic_common.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    // ABI: 0: x2_s4 [2*batch_pad, 1152], 1: w2 [24, ...],
    //      2: recv_count [24, 2], 3: c2_out [2*batch_pad, 5120]
    for (int i = 0; i < 4; ++i) {
        dcci(reinterpret_cast<__gm__ void *>(args[i]), SINGLE_CACHE_LINE);
    }
    const uint32_t blockIdx = static_cast<uint32_t>(get_block_idx(args));
    const uint32_t blockNum = static_cast<uint32_t>(get_block_num(args));

    uint32_t counts[w4ga::kLocalExperts];
    uint32_t compactOff[w4ga::kLocalExperts];
    uint32_t activeList[w4ga::kLocalExperts];
    const uint32_t activeNum = w4ga::LoadActiveExperts(args, 2, counts, compactOff, activeList);
    if (activeNum == 0U) return;

    w4ga::CoreScratch scratch;
    AscendC::GlobalTensor<int8_t> gmA, gmW2;
    AscendC::GlobalTensor<int32_t> gmC;
    gmA.SetGlobalBuffer(w4ga::tensorData<int8_t>(args, 0));
    gmW2.SetGlobalBuffer(w4ga::tensorData<int8_t>(args, 1));
    gmC.SetGlobalBuffer(w4ga::tensorData<int32_t>(args, 3));

    constexpr uint32_t K = w4ga::kInter, NTot = w4ga::kD;
    constexpr uint32_t L1M = 64U, L1N = 256U, kNTiles = NTot / L1N;
    const uint32_t totalJobs = activeNum * kNTiles;
    {
        w4ga::Int4ZnMatmul<L1M, L1N, 768U, 256U, 4U, 2U, 4U, 2U> mm(scratch, blockIdx);
        for (uint32_t job = blockIdx; job < totalJobs; job += blockNum) {
            const uint32_t e = activeList[job / kNTiles];
            const uint32_t col = (job % kNTiles) * L1N;
            const int64_t offB =
                static_cast<int64_t>(e) * w4ga::kW2ExpertBytes + w4ga::Int4ZnByteOffset(0U, col, K);
            const uint32_t cnt = counts[e];
            const uint32_t baseRow = compactOff[e];
            for (uint32_t r = 0U; r < cnt; r += L1M) {
                const uint32_t aM = (r + L1M <= cnt) ? L1M : (cnt - r);
                const int64_t offA = w4ga::RowOffset(2U * (baseRow + r), 0U, K / 2U);
                const int64_t offC = w4ga::RowOffset(2U * (baseRow + r), col, NTot);
                mm.ComputeTile(gmA[offA], K, gmW2[offB], K, gmC[offC], NTot, aM, L1N, K);
            }
        }
        mm.Flush();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
