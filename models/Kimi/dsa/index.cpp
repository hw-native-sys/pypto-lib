// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <cstdint>
#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
// The Indexer has a single compile-time layout. Omit a second SDK tiling-key definition.
#define TILING_KEY_VAR 0
#include "kernel_operator.h"

struct QLIV2TilingData {
    uint32_t usedCoreNum, bSize, gSize, s2Size, s1Size, sparseMode, blockSize, maxBlockNumPerBatch;
    uint32_t sparseCount, cmpRatio, keyStride0, keyDequantScaleStride0, maxSeqlenQ, quantMode, returnValue;
};

#include "quant_lightning_indexer_v2_kernel_arch35.h"

using KimiIndex = QLIV2Common::QLIV2Type<fp8_e4m3fn_t, fp8_e4m3fn_t, float, uint16_t, int32_t, true,
    QLIV2Common::LI_LAYOUT::BSND, QLIV2Common::LI_LAYOUT::PA_BBND, fp8_e8m0_t, float, 3>;
static_assert(CVRATIO == 2 && KimiIndex::isMxFp8);

namespace vector1 {
// A5 requires ReLU in the vector path. Use two pairs of queries per AIV.
template <>
__aicore__ inline void BatchMulWeightAndReduceSumMX<float, uint16_t, float>(
    const LocalTensor<uint16_t> &out, uint32_t outStride, const LocalTensor<float> &qk,
    uint32_t vlStride, uint32_t qkStride, const LocalTensor<float> &weights,
    uint32_t wStride, const LocalTensor<float> &temp, const int gSize, const int) {
    MulWeightAndReduceSumMX2(out, outStride, qk, vlStride, qkStride, weights, wStride, temp, gSize);
    MulWeightAndReduceSumMX2(out[2 * outStride], outStride, qk[2 * qkStride], vlStride, qkStride,
                             weights[2 * wStride], wStride, temp[2 * wStride], gSize);
}
} // namespace vector1

namespace QLIV2Kernel {
__simd_vf__ void GatherCandidates(__ubuf__ uint16_t *dst, __ubuf__ uint16_t *src,
                                  __ubuf__ uint16_t *positions, uint32_t valid, uint16_t repeats) {
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> ids, values, zero;
    Reg::Duplicate(zero, uint16_t{0});
    for (uint16_t i = 0; i < repeats; ++i) {
        auto active = Reg::UpdateMask<uint16_t>(valid);
        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_NORM>(ids, positions + i * 128);
        // Explicitly zero masked indices, including every lane of a fully padded vector.
        Reg::Select(ids, ids, zero, active);
        Reg::Gather(values, src, ids, all);
        Reg::Select(values, values, zero, active);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM>(dst + i * 128, values, all);
    }
}

constexpr uint32_t Keep = 2048;
constexpr uint32_t Chunk = TRUNK_LEN_14K;
constexpr uint32_t Window = Chunk + Keep;
static_assert(Window == 16384);

// Positions below Keep refer to the previous winners. The rest index the new chunk.
__aicore__ inline void MergeChunk(LocalTensor<uint16_t> input, LocalTensor<uint16_t> output,
                                  LocalTensor<uint16_t> qk, LocalTensor<uint32_t> ids,
                                  LocalTensor<uint32_t> scratch, uint32_t count, uint32_t j, bool last) {
    // The 128 KiB QK buffer is idle after the last page. Its first quarter holds a score window.
    auto positions = qk[Window];
    auto compact = qk[2 * Window];
    auto remapped = qk[3 * Window];
    // Match the arch35 B16 TopK workspace, including its 64-word threshold slot.
    LocalTensor<uint32_t> history[2] = {ids, scratch};
    auto histogram = scratch[Keep];
    auto high = histogram[256];
    auto low = high[256];
    auto kth = low[256];
    auto chosen = kth[64].ReinterpretCast<uint16_t>();
    if (j == 1) {
        CreateVecIndex(positions.ReinterpretCast<int16_t>(), int16_t{0}, Keep);
    } else {
        // The old winners precede the new scores. A tie at the previous cutoff cannot displace one.
        topkb16gather::FindIdxGTOutputVFImpl(
            reinterpret_cast<__ubuf__ uint16_t *>(positions[Keep].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t *>(input[Keep].GetPhyAddr()), Keep,
            reinterpret_cast<__ubuf__ uint32_t *>(kth.GetPhyAddr()), (count - Keep) / 128);
        uint32_t valid = GetSpr<SpecialPurposeReg::AR>() / sizeof(uint16_t);
        uint32_t aligned = QLIV2Common::Align(valid, 256U);
        DataCopy(compact, input, Keep);
        PipeBarrier<PIPE_V>();
        if (aligned) {
            GatherCandidates(reinterpret_cast<__ubuf__ uint16_t *>(compact[Keep].GetPhyAddr()),
                             reinterpret_cast<__ubuf__ uint16_t *>(input.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ uint16_t *>(positions[Keep].GetPhyAddr()),
                             valid, aligned / 128);
        }
        count = Keep + aligned;
        input = compact;
        PipeBarrier<PIPE_V>();
    }
    if (last) {
        topkb16gather::QLiV2TopKVF<false>(chosen, output, input, histogram, high, low, kth, Keep, count);
    } else {
        topkb16gather::QLiV2TopKVF<true>(chosen, output, input, histogram, high, low, kth, Keep, count);
    }
    PipeBarrier<PIPE_V>();
    if (j == 1) {
        Cast(history[1], chosen, RoundMode::CAST_NONE, Keep);
    } else {
        // Restore each compacted position before resolving the logical ID in the full key sequence.
        topkb16gather::FindValueOutputVFImpl(
            reinterpret_cast<__ubuf__ uint16_t *>(remapped.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t *>(positions.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t *>(chosen.GetPhyAddr()), Keep / 128);
        PipeBarrier<PIPE_V>();
        topkb16gather::QLiV2TopKGatherVF(history[j % 2], output, input, remapped,
                                         history[(j + 1) % 2], Keep, (j - 1) * Chunk - Keep, count);
    }
    if (last && j % 2) {
        PipeBarrier<PIPE_V>();
        DataCopy(ids, history[1], Keep);
    }
}

template <>
__aicore__ inline void QLIV2Vector<KimiIndex>::ProcessTopK(const QLIV2Common::RunInfo &info) {
    // One or two Cubes per request write the same eight rows in logical key order.
    const bool paired = constInfo_.batchSize == 16;
    const uint32_t rows = paired ? 2 : 4;
    const uint32_t first = (blockId_ % (paired ? 4 : 2)) * rows;
    LocalTensor<uint16_t> slots[2] = {mrgValueLocal_, resMm1UB_.ReinterpretCast<uint16_t>()};
    auto ids = indicesOutLocal_.ReinterpretCast<int32_t>();
    DataCopyPadExtParams<uint16_t> pad{true, 0, 0, 0};
    SetFlag<HardEvent::MTE3_MTE2>(MTE3_MTE2_EVENT);
    WaitFlag<HardEvent::MTE3_MTE2>(MTE3_MTE2_EVENT);
    for (uint32_t row = first; row < first + rows; ++row) {
        const int32_t visible = static_cast<int32_t>(info.actS2SizeOrig) - 7 + static_cast<int32_t>(row);
        WaitFlag<HardEvent::V_MTE2>(TOPK_V_MTE2_EVENT);
        WaitFlag<HardEvent::MTE3_V>(TOPK_MTE3_V_EVENT);
        if (visible < static_cast<int32_t>(Keep)) {
            Duplicate(ids, -1, Keep);
            if (visible > 0) {
                PipeBarrier<PIPE_V>();
                CreateVecIndex(ids, 0, static_cast<uint32_t>(visible));
            }
        } else {
            const uint64_t base = static_cast<uint64_t>(row) * constInfo_.kSeqSize;
            const uint32_t chunks = (visible + Chunk - 1) / Chunk;
            uint32_t count = 0;
            // Prefetch chunk j into the suffix as the SDK writes survivors from j-1
            // into the prefix. Retain 14K chunk boundaries and the SDK tie order.
            for (uint32_t j = 0; j <= chunks; ++j) {
                auto input = slots[(j + 1) % 2];
                auto output = slots[j % 2];
                uint32_t next = 0;
                if (j > 0) {
                    WaitFlag<HardEvent::MTE2_V>(TOPK_MTE2_V_EVENT);
                }
                if (j < chunks) {
                    if (j > 1) {
                        WaitFlag<HardEvent::V_MTE2>(V_MTE2_EVENT2);
                    }
                    const uint32_t prefix = j == 0 ? 0 : Keep;
                    const uint32_t take = j + 1 < chunks ? Chunk : visible - j * Chunk;
                    next = prefix + QLIV2Common::Align(take, 256U);
                    if (take % 256) {
                        Duplicate(output[next - 256], uint16_t{0}, 256U);
                        SetFlag<HardEvent::V_MTE2>(V_MTE2_EVENT3);
                        WaitFlag<HardEvent::V_MTE2>(V_MTE2_EVENT3);
                    }
                    DataCopyExtParams copy{1, take * 2, 0, 0, 0};
                    DataCopyPad(output[prefix], scoreGm[base + j * Chunk], copy, pad);
                    SetFlag<HardEvent::MTE2_V>(TOPK_MTE2_V_EVENT);
                }
                if (j > 0) {
                    MergeChunk(input, output, slots[1], indicesOutLocal_, topkSharedTmpLocal_, count, j, j == chunks);
                    if (j + 1 < chunks) {
                        SetFlag<HardEvent::V_MTE2>(V_MTE2_EVENT2);
                    }
                    PipeBarrier<PIPE_V>();
                }
                count = next;
            }
        }
        SetFlag<HardEvent::V_MTE2>(TOPK_V_MTE2_EVENT);
        SetFlag<HardEvent::V_MTE3>(TOPK_V_MTE3_EVENT);
        WaitFlag<HardEvent::V_MTE3>(TOPK_V_MTE3_EVENT);
        DataCopy(indiceOutGm[info.indiceOutOffset + row * Keep], ids, Keep);
        SetFlag<HardEvent::MTE3_V>(TOPK_MTE3_V_EVENT);
    }
}

template <>
__aicore__ inline void QLIV2Preload<KimiIndex>::SplitCoreByAICPU(
    uint32_t core, uint32_t, GlobalTensor<uint32_t> &) {
    static_assert(M_BASE_SIZE == 256 && S2_BASE_SIZE == 128, "Expected a 128 KiB QK buffer per AIV");
    // Each request owns eight score rows. Two Cubes split their pages at R=16.
    qliV2KernelConstInfo.s1BaseSize = 8;
    qliV2KernelConstInfo.mBaseSize = 256;
    const bool paired = qliV2KernelConstInfo.batchSize == 16;
    const uint32_t request = paired ? core / 2 : core;
    uint32_t queries, keys, original;
    GetS1S2ActualSeqLen(request, queries, keys, original);
    const uint32_t pages = (keys + 127) / 128;
    const uint32_t middle = (pages + 1) / 2;
    const uint32_t start = paired && core % 2 ? middle : 0;
    const uint32_t stop = paired && !(core % 2) ? middle : pages;
    qliV2AiCoreIndex = request;
    qliV2SplitInfo.isCoreEnable = start < stop;
    qliV2SplitInfo.bN2Start = request;
    qliV2SplitInfo.bN2End = request;
    qliV2SplitInfo.gS1Start = 0;
    qliV2SplitInfo.gS1End = 0;
    qliV2SplitInfo.s2Start = start;
    qliV2SplitInfo.s2End = stop ? stop - 1 : 0;
    qliV2LoadInfo.isLdCoreEnable = false;
    qliV2LoadInfo.saveWorkSpaceIdx = 0;
}

template <>
__aicore__ inline void QLIV2Preload<KimiIndex>::ProcessBaseBlock(
    uint32_t loop, uint64_t page, QLIV2Common::RunInfo info, uint32_t qScale, uint32_t kScale) {
    // Each query has one TopK pass over its complete history, including in paired mode.
    qliV2LoopInfo.isNeedLD = false;
    CalcRunInfo(loop, page, info, qScale, kScale);
    if ASCEND_IS_AIC {
        matmulService.ComputeMm1(info);
    } else {
        qliV2VectorService.ProcessVec1(info);
        if (qliV2KernelConstInfo.batchSize != 16 && info.isLastS2InnerLoop) {
            qliV2VectorService.ProcessTopK(info);
        }
    }
}

constexpr AscendC::SyncAllConfig ScoreReady{PIPE_MTE3, PIPE_MTE2};

template <>
__aicore__ inline void QLIV2Preload<KimiIndex>::ProcessDecode() {
    if ASCEND_IS_AIV {
        if (qliV2KernelConstInfo.batchSize == 16) {
            // All 64 AIVs join, including the idle halves of single-page requests.
            AscendC::SyncAll<true, ScoreReady>();
            const uint32_t request = qliV2BlockIndex / 4;
            QLIV2Common::RunInfo info{};
            info.actS2SizeOrig = sequsedKGm.GetValue(request);
            info.indiceOutOffset = request * 8 * Keep;
            qliV2VectorService.AllocEventID();
            qliV2VectorService.ProcessTopK(info);
            qliV2VectorService.FreeEventID();
        }
    }
}
} // namespace QLIV2Kernel
#endif

__global__ __aicore__ __mix__(1, 2) void kimi_decode_index(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *weights,
    __gm__ uint8_t *qs, __gm__ uint8_t *ks, __gm__ uint8_t *sizes, __gm__ uint8_t *table,
    __gm__ uint8_t *ids, __gm__ uint8_t *scratch, uint32_t batch, uint32_t pages) {
#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
    AscendC::TPipe pipe;
    QLIV2TilingData tiling{
        static_cast<uint32_t>(get_block_num()), batch, 32, pages * 128, 8, 3, 128, pages,
        2048, 1, 128 * 128, 128 * 4, 8, 3, 0,
    };
    QLIV2Kernel::QLIV2Preload<KimiIndex> op;
    op.Init(query, key, weights, qs, ks, nullptr, nullptr, nullptr, sizes, nullptr, table,
            nullptr, nullptr, ids, nullptr, scratch, &tiling, &pipe);
    op.Process();
#endif
}

extern "C" void run_decode_index(void *stream, uint8_t *query, uint8_t *key, uint8_t *weights,
                                 uint8_t *qs, uint8_t *ks, uint8_t *sizes, uint8_t *table,
                                 uint8_t *ids, uint8_t *scratch, uint32_t batch, uint32_t pages) {
    const uint32_t grid = batch == 16 ? 32 : batch;
    kimi_decode_index<<<grid, nullptr, stream>>>(query, key, weights, qs, ks, sizes, table, ids, scratch,
                                                 batch, pages);
}
