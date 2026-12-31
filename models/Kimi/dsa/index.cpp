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
template <>
__aicore__ inline void QLIV2Preload<KimiIndex>::SplitCoreByAICPU(
    uint32_t core, uint32_t, GlobalTensor<uint32_t> &) {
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

template <>
__aicore__ inline void QLIV2Preload<KimiIndex>::ProcessDecode() {}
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

__global__ __vector__ void kimi_decode_topk(__gm__ uint8_t *sizes, __gm__ uint8_t *ids,
                                               __gm__ uint8_t *scratch, uint32_t pages) {
#if defined(__DAV_VEC__)
    using namespace AscendC;
    TPipe pipe;
    // Four AIVs per request, each reading two complete score rows.
    uint32_t group = GetBlockIdx() / 2;
    uint32_t request = group / 2;
    GlobalTensor<uint32_t> lengths;
    lengths.SetGlobalBuffer((__gm__ uint32_t *)sizes);
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer((__gm__ int32_t *)ids);
    GlobalTensor<uint16_t> scores;
    scores.SetGlobalBuffer((__gm__ uint16_t *)scratch + group * 4ULL * pages * 128);

    QLIV2Common::ConstInfo cfg{};
    cfg.batchSize = 16;
    cfg.gSize = 32;
    cfg.qHeadNum = 32;
    cfg.kHeadNum = 1;
    cfg.headDim = 128;
    cfg.sparseCount = 2048;
    cfg.kSeqSize = pages * 128;
    cfg.qSeqSize = 8;
    cfg.kCacheBlockSize = 128;
    cfg.maxBlockNumPerBatch = pages;
    cfg.s1BaseSize = 4;
    cfg.mBaseSize = 128;
    cfg.mBaseSizeMax = 256;
    cfg.s2BaseSize = 128;
    cfg.attenMaskFlag = true;
    cfg.cmpRatio = 1;
    cfg.quantMode = 3;
    cfg.returnValue = 0;
    QLIV2Kernel::QLIV2Vector<KimiIndex> op;
    op.InitVecInputTensor({}, output, {}, {}, {});
    op.InitVecWorkspaceTensor(scores, {}, {});
    op.InitParams(cfg, {}, nullptr);
    op.InitBuffers(&pipe);

    QLIV2Common::RunInfo info{};
    info.gS1Idx = group % 2;
    info.actS1Size = 8;
    info.actS2Size = lengths.GetValue(request);
    info.actS2SizeOrig = info.actS2Size;
    info.s2LoopEnd = (info.actS2Size - 1) / 128;
    info.indiceOutOffset = request * 8 * 2048;
    op.AllocEventID();
    op.ProcessTopK(info);
    op.FreeEventID();
#endif
}

extern "C" void run_decode_index(void *stream, uint8_t *query, uint8_t *key, uint8_t *weights,
                                 uint8_t *qs, uint8_t *ks, uint8_t *sizes, uint8_t *table,
                                 uint8_t *ids, uint8_t *scratch, uint32_t batch, uint32_t pages) {
    const uint32_t grid = batch == 16 ? 32 : batch;
    kimi_decode_index<<<grid, nullptr, stream>>>(query, key, weights, qs, ks, sizes, table, ids, scratch,
                                                 batch, pages);
    if (batch == 16) {
        // Same-stream launch orders all score writes before TopK, including one-page requests.
        kimi_decode_topk<<<64, nullptr, stream>>>(sizes, ids, scratch, pages);
    }
}
