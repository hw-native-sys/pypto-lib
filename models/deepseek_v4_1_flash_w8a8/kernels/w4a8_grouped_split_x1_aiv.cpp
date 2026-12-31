// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Pure-AIV grouped INT8 -> S4 (hi/lo) input activation split across 24 local W4A8 routed experts.
#include "w4a8_grouped_aiv_common.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    // ABI: 0: recv_x [recv_cap, 5120] int8, 1: recv_count [24, 2] int32,
    //      2: x1_s4_out [2*batch_pad, 2560] int8
    for (int i = 0; i < 3; ++i) {
        dcci(reinterpret_cast<__gm__ void *>(args[i]), SINGLE_CACHE_LINE);
    }

    AscendC::TPipe pipe;
    pipe.Destroy();

    w4gv::ExpertBlockSchedule sched;
    if (!sched.Load(args, 1)) return;

    AscendC::GlobalTensor<int8_t> gmIn, gmOut;
    gmIn.SetGlobalBuffer(w4gv::tensorData<int8_t>(args, 0));
    gmOut.SetGlobalBuffer(w4gv::tensorData<int8_t>(args, 2));

    constexpr size_t kStageBytes = 32U * 1024U;
    AscendC::LocalTensor<int8_t> inI8[2], outS4[2];
    AscendC::LocalTensor<half> halfTmp[2], halfHi[2];
    for (int s = 0; s < 2; ++s) {
        const size_t base = static_cast<size_t>(s) * kStageBytes;
        inI8[s] = w4gv::UbAt<int8_t>(base);
        halfTmp[s] = w4gv::UbAt<half>(base + 6U * 1024U);
        halfHi[s] = w4gv::UbAt<half>(base + 16U * 1024U);
        outS4[s] = w4gv::UbAt<int8_t>(base + 26U * 1024U);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(s);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
    }

    for (uint32_t e = 0U; e < w4gv::kLocalExperts; ++e) {
        uint32_t rStart = 0U;
        const uint32_t nRows = sched.SliceRows(e, rStart);
        if (nRows == 0U) continue;

        const uint32_t sBase = sched.srcOff[e] + rStart;
        const uint32_t dBase = sched.compactOff[e] + rStart;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::DataCopy(inI8[0], gmIn[static_cast<int64_t>(sBase) * w4gv::kD], w4gv::kD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

        int slot = 0;
        for (uint32_t i = 0U; i < nRows; ++i, slot ^= 1) {
            if (i + 1U < nRows) {
                const int nxt = slot ^ 1;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt);
                AscendC::DataCopy(inI8[nxt], gmIn[static_cast<int64_t>(sBase + i + 1U) * w4gv::kD], w4gv::kD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(slot);
            AscendC::Cast(halfTmp[slot], inI8[slot], AscendC::RoundMode::CAST_NONE, w4gv::kD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
            AscendC::PipeBarrier<PIPE_V>();
            w4gv::SplitHalfToS4Pair(outS4[slot].template ReinterpretCast<int4b_t>(),
                                    outS4[slot][w4gv::kD / 2U].template ReinterpretCast<int4b_t>(),
                                    halfTmp[slot], halfHi[slot], w4gv::kD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(slot);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(slot);
            AscendC::DataCopy(gmOut[static_cast<int64_t>(dBase + i) * w4gv::kD], outS4[slot], w4gv::kD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(slot);
        }
    }
    for (int s = 0; s < 2; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
