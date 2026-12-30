// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Pure-AIV grouped Down projection dequant -> BF16 across 24 local W4A8 routed experts.
#include "w4a8_grouped_aiv_common.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    // ABI: 0: c2 [2*batch_pad, 5120] int32, 1: w2 [24, ...], 2: scale2 [24, 5120],
    //      3: x2_scale [batch_pad, 1] fp32, 4: recv_count [24, 2],
    //      5: out_bf16 [batch_pad, 5120] bf16
    for (int i = 0; i < 6; ++i) {
        dcci(reinterpret_cast<__gm__ void *>(args[i]), SINGLE_CACHE_LINE);
    }

    AscendC::TPipe pipe;
    pipe.Destroy();

    w4gv::ExpertBlockSchedule sched;
    if (!sched.Load(args, 4)) return;

    constexpr uint32_t kD = w4gv::kD;
    constexpr uint32_t kScaleChunk = 256U;
    constexpr size_t kDBytes = kD * sizeof(float);
    AscendC::GlobalTensor<int32_t> gmC;
    AscendC::GlobalTensor<float> gmS2, gmX2Scale;
    AscendC::GlobalTensor<bfloat16_t> gmOut;
    gmC.SetGlobalBuffer(w4gv::tensorData<int32_t>(args, 0));
    gmS2.SetGlobalBuffer(w4gv::tensorData<float>(args, 2));
    gmX2Scale.SetGlobalBuffer(w4gv::tensorData<float>(args, 3));
    gmOut.SetGlobalBuffer(w4gv::tensorData<bfloat16_t>(args, 5));

    size_t off = 0U;
    auto ubBias2 = w4gv::UbAt<float>(off); off += kDBytes;
    auto ubS2 = w4gv::UbAt<float>(off); off += kDBytes;
    AscendC::LocalTensor<int32_t> ubHiI32[2], ubLoI32[2];
    AscendC::LocalTensor<bfloat16_t> ubOutBf[2];
    for (int s = 0; s < 2; ++s) {
        ubHiI32[s] = w4gv::UbAt<int32_t>(off); off += kDBytes;
        ubLoI32[s] = w4gv::UbAt<int32_t>(off); off += kDBytes;
        ubOutBf[s] = w4gv::UbAt<bfloat16_t>(off); off += kD * sizeof(bfloat16_t);
    }
    auto ubHiF = w4gv::UbAt<float>(off); off += kDBytes;
    auto ubLoF = w4gv::UbAt<float>(off); off += kDBytes;
    auto ubX2Scale = w4gv::UbAt<float>(off); off += kScaleChunk * sizeof(float);

    for (int s = 0; s < 2; ++s) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(s);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(s);
    }

    for (uint32_t e = 0U; e < w4gv::kLocalExperts; ++e) {
        uint32_t rStart = 0U;
        const uint32_t totalE = sched.SliceRows(e, rStart);
        if (totalE == 0U) continue;

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
        AscendC::GlobalTensor<float> gmBias2;
        gmBias2.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            w4gv::tensorData<int8_t>(args, 1) + static_cast<int64_t>(e) * w4gv::kW2ExpertBytes +
            w4gv::kW2FractBytes));
        AscendC::DataCopy(ubBias2, gmBias2, kD);
        AscendC::DataCopy(ubS2, gmS2[static_cast<int64_t>(e) * kD], kD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);

        for (uint32_t ch = 0U; ch < totalE; ch += kScaleChunk) {
            const uint32_t nR = (ch + kScaleChunk <= totalE) ? kScaleChunk : (totalE - ch);
            const uint32_t dBase = sched.compactOff[e] + rStart + ch;
            AscendC::DataCopyExtParams scCopy{1U, static_cast<uint32_t>(nR * sizeof(float)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<float> padZero{false, 0U, 0U, 0.0f};
            AscendC::DataCopyPad(ubX2Scale, gmX2Scale[dBase], scCopy, padZero);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(4);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(ubHiI32[0], gmC[static_cast<int64_t>(2U * dBase) * kD], kD);
            AscendC::DataCopy(ubLoI32[0], gmC[static_cast<int64_t>(2U * dBase + 1U) * kD], kD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

            int slot = 0;
            for (uint32_t i = 0U; i < nR; ++i, slot ^= 1) {
                if (i + 1U < nR) {
                    const int nxt = slot ^ 1;
                    const uint32_t nRow = dBase + i + 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt);
                    AscendC::DataCopy(ubHiI32[nxt], gmC[static_cast<int64_t>(2U * nRow) * kD], kD);
                    AscendC::DataCopy(ubLoI32[nxt], gmC[static_cast<int64_t>(2U * nRow + 1U) * kD], kD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt);
                }
                const float x2Scale = ubX2Scale.GetValue(i);
                const uint32_t cRow = dBase + i;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
                AscendC::Cast(ubHiF, ubHiI32[slot], AscendC::RoundMode::CAST_RINT, kD);
                AscendC::Cast(ubLoF, ubLoI32[slot], AscendC::RoundMode::CAST_RINT, kD);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubHiF, ubHiF, 16.0f, kD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubHiF, ubHiF, ubLoF, kD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubHiF, ubHiF, ubBias2, kD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubHiF, ubHiF, ubS2, kD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubHiF, ubHiF, x2Scale, kD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(slot);
                AscendC::Cast(ubOutBf[slot], ubHiF, AscendC::RoundMode::CAST_RINT, kD);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(slot);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(slot);
                AscendC::DataCopy(gmOut[static_cast<int64_t>(cRow) * kD], ubOutBf[slot], kD);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(slot);
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
