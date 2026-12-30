// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Pure-AIV grouped Gate/Up dequant + clamped SwiGLU + dynamic INT8 quant + S4 split across 24 experts.
#include "w4a8_grouped_aiv_common.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    // ABI: 0: c13 [2*batch_pad, 4608] int32, 1: w1 [24, ...], 2: w3 [24, ...],
    //      3: scale1 [24, 2304], 4: scale3 [24, 2304], 5: row_scale [recv_cap, 1],
    //      6: route_w [1, recv_cap], 7: recv_count [24, 2],
    //      8: x2_s4_out [2*batch_pad, 1152] int8, 9: x2_scale_out [batch_pad, 1] fp32
    for (int i = 0; i < 10; ++i) {
        dcci(reinterpret_cast<__gm__ void *>(args[i]), SINGLE_CACHE_LINE);
    }

    AscendC::TPipe pipe;
    pipe.Destroy();

    w4gv::ExpertBlockSchedule sched;
    if (!sched.Load(args, 7)) return;

    constexpr uint32_t kN = w4gv::kInter;
    constexpr uint32_t kN2 = w4gv::kInter2;
    constexpr uint32_t kHalf = kN / 2U;
    constexpr uint32_t kScaleChunk = 256U;
    AscendC::GlobalTensor<int32_t> gmC;
    AscendC::GlobalTensor<float> gmS1, gmS3, gmXScale, gmRoute, gmOutScale;
    AscendC::GlobalTensor<int8_t> gmOutS4;
    gmC.SetGlobalBuffer(w4gv::tensorData<int32_t>(args, 0));
    gmS1.SetGlobalBuffer(w4gv::tensorData<float>(args, 3));
    gmS3.SetGlobalBuffer(w4gv::tensorData<float>(args, 4));
    gmXScale.SetGlobalBuffer(w4gv::tensorData<float>(args, 5));
    gmRoute.SetGlobalBuffer(w4gv::tensorData<float>(args, 6));
    gmOutS4.SetGlobalBuffer(w4gv::tensorData<int8_t>(args, 8));
    gmOutScale.SetGlobalBuffer(w4gv::tensorData<float>(args, 9));

    constexpr size_t kVecBytes = kN * sizeof(float);
    size_t off = 0U;
    auto ubBias13 = w4gv::UbAt<float>(off); off += 2U * kVecBytes;
    auto ubS13 = w4gv::UbAt<float>(off); off += 2U * kVecBytes;
    AscendC::LocalTensor<int32_t> ubHiI32[2], ubLoI32[2];
    AscendC::LocalTensor<int8_t> ubOutS4[2];
    for (int s = 0; s < 2; ++s) {
        ubHiI32[s] = w4gv::UbAt<int32_t>(off); off += 2U * kVecBytes;
        ubLoI32[s] = w4gv::UbAt<int32_t>(off); off += 2U * kVecBytes;
        ubOutS4[s] = w4gv::UbAt<int8_t>(off); off += w4gv::RoundUp(kN, 256U);
    }
    auto ubGU = w4gv::UbAt<float>(off); off += 2U * kVecBytes;
    auto ubTmp4608 = w4gv::UbAt<float>(off); off += 2U * kVecBytes;
    auto ubXScales = w4gv::UbAt<float>(off); off += kScaleChunk * sizeof(float);
    auto ubRoutes = w4gv::UbAt<float>(off); off += kScaleChunk * sizeof(float);
    auto ubOutScales = w4gv::UbAt<float>(off); off += kScaleChunk * sizeof(float);
    auto ubScalar = w4gv::UbAt<float>(off); off += 64U;

    auto ubGate = ubGU[0];
    auto ubUp = ubGU[kN];
    auto ubTmp = ubTmp4608[0];
    auto ubWork = ubTmp4608[kN];

    AscendC::SetDeqScale(static_cast<half>(1.0));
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
        AscendC::GlobalTensor<float> gmBias1, gmBias3;
        gmBias1.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            w4gv::tensorData<int8_t>(args, 1) + static_cast<int64_t>(e) * w4gv::kW1ExpertBytes +
            w4gv::kW1FractBytes));
        gmBias3.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
            w4gv::tensorData<int8_t>(args, 2) + static_cast<int64_t>(e) * w4gv::kW1ExpertBytes +
            w4gv::kW1FractBytes));
        AscendC::DataCopy(ubBias13[0], gmBias1, kN);
        AscendC::DataCopy(ubBias13[kN], gmBias3, kN);
        AscendC::DataCopy(ubS13[0], gmS1[static_cast<int64_t>(e) * kN], kN);
        AscendC::DataCopy(ubS13[kN], gmS3[static_cast<int64_t>(e) * kN], kN);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);

        for (uint32_t ch = 0U; ch < totalE; ch += kScaleChunk) {
            const uint32_t nR = (ch + kScaleChunk <= totalE) ? kScaleChunk : (totalE - ch);
            const uint32_t sBase = sched.srcOff[e] + rStart + ch;
            const uint32_t dBase = sched.compactOff[e] + rStart + ch;

            AscendC::DataCopyExtParams scCopy{1U, static_cast<uint32_t>(nR * sizeof(float)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<float> padZero{false, 0U, 0U, 0.0f};
            AscendC::DataCopyPad(ubXScales, gmXScale[sBase], scCopy, padZero);
            AscendC::DataCopyPad(ubRoutes, gmRoute[sBase], scCopy, padZero);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(4);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(ubHiI32[0], gmC[static_cast<int64_t>(2U * dBase) * kN2], kN2);
            AscendC::DataCopy(ubLoI32[0], gmC[static_cast<int64_t>(2U * dBase + 1U) * kN2], kN2);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

            int slot = 0;
            for (uint32_t i = 0U; i < nR; ++i, slot ^= 1) {
                if (i + 1U < nR) {
                    const int nxt = slot ^ 1;
                    const uint32_t nRow = dBase + i + 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt);
                    AscendC::DataCopy(ubHiI32[nxt], gmC[static_cast<int64_t>(2U * nRow) * kN2], kN2);
                    AscendC::DataCopy(ubLoI32[nxt], gmC[static_cast<int64_t>(2U * nRow + 1U) * kN2], kN2);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt);
                }
                const float xScale = ubXScales.GetValue(i);
                const float rWeight = ubRoutes.GetValue(i);
                const uint32_t cRow = dBase + i;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
                AscendC::Cast(ubGU, ubHiI32[slot], AscendC::RoundMode::CAST_RINT, kN2);
                AscendC::Cast(ubTmp4608, ubLoI32[slot], AscendC::RoundMode::CAST_RINT, kN2);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubGU, ubGU, 16.0f, kN2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubGU, ubGU, ubTmp4608, kN2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ubGU, ubGU, ubBias13, kN2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubGU, ubGU, ubS13, kN2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubGU, ubGU, xScale, kN2);
                w4gv::RoundBf16(ubGU, ubTmp4608, kN2);

                AscendC::Mins(ubGate, ubGate, 10.0f, kN);
                AscendC::Maxs(ubUp, ubUp, -10.0f, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubTmp, ubGate, -1.0f, kN);
                AscendC::Mins(ubUp, ubUp, 10.0f, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(ubTmp, ubTmp, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ubTmp, ubTmp, 1.0f, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Div(ubGate, ubGate, ubTmp, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(ubGate, ubGate, ubUp, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(ubGate, ubGate, rWeight, kN);
                w4gv::RoundBf16(ubGate, ubTmp, kN);

                AscendC::Abs(ubTmp, ubGate, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(ubTmp, ubTmp, 127.0e-30f, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Max(ubWork, ubTmp, ubTmp[kHalf], kHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(ubScalar[0], ubWork, ubTmp, kHalf, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
                const float clamped = ubScalar.GetValue(0);
                ubOutScales.SetValue(i, clamped / 127.0f);
                const float invScale = 127.0f / clamped;

                AscendC::Muls(ubTmp, ubGate, invScale, kN);
                AscendC::PipeBarrier<PIPE_V>();
                auto ubS32 = ubWork.ReinterpretCast<int32_t>();
                auto ubF16 = ubUp.ReinterpretCast<half>();
                auto ubHalfTmp = ubGate.ReinterpretCast<half>();
                AscendC::Cast(ubS32, ubTmp, AscendC::RoundMode::CAST_RINT, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(ubF16, ubS32, AscendC::RoundMode::CAST_RINT, kN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(slot);
                w4gv::SplitHalfToS4Pair(ubOutS4[slot].template ReinterpretCast<int4b_t>(),
                                        ubOutS4[slot][kN / 2U].template ReinterpretCast<int4b_t>(),
                                        ubF16, ubHalfTmp, kN);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(slot);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(slot);
                AscendC::DataCopy(gmOutS4[static_cast<int64_t>(cRow) * kN], ubOutS4[slot], kN);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(slot);
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(6);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(6);
            AscendC::DataCopyPad(gmOutScale[dBase], ubOutScales, scCopy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(6);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(6);
        }
    }
    for (int s = 0; s < 2; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(s);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
