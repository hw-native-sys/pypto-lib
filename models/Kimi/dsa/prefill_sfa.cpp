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
#include "kernel_operator.h"

// The 9.3 arch35 template reads these fields directly from a local object.
// No serialized host tiling record crosses the kernel boundary.
struct KvQuantSparseFlashAttentionTilingDataMla {
    struct {
        uint32_t batchSize, qSeqSize, seqSize, nNumOfQInOneGroup, sparseBlockCount, sparseMode;
        uint32_t outputLayout, dSizeVInput, blockSize, maxBlockNumPerBatch, keyStride0;
        uint32_t isActualLenDimsNull, isActualLenDimsKVNull, returnSoftmaxLse;
        float scaleValue;
    } baseParams;
    struct {
        uint32_t usedCoreNum;
    } singleCoreParams;
};

#include "kv_quant_sparse_flash_attention_kernel_mla_arch35.h"

template <template <typename, typename, typename, typename, bool, bool, QSFA_LAYOUT, QSFA_LAYOUT,
                    QSFATemplateMode, bool, bool, bool> class Service>
using Prefill = Service<bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t, false, true, QSFA_LAYOUT::TND,
                        QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, false, false, true>;

namespace BaseApi {
// Prefill maps both halves to the same contiguous prompt after the null page.
// The indexer returns exactly 2048 entries or a shorter causal prefix.
template <>
__aicore__ inline void Prefill<QSFAVectorService>::ProcessVec0(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &l1,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &scratch,
    const RunInfo &run, ConstInfo &info) {
    using KV = fp8_e4m3fn_t;
    using BF = bfloat16_t;
    constexpr int Tile = 16;
    constexpr int Bytes = 656;
    constexpr int Pitch = 672;
    constexpr int Page = 128;
    constexpr int Count = 2048;
    int token = run.boIdx * (info.s1Size / 2) + run.s1oIdx;
    int origin = token * Count + run.s2LoopCount * Page;
    int first = GetSubBlockIdx() * 64;
    // Let the SDK handle the final causal tile, including an odd last key.
    if (run.s2RealSize != Page) {
        blockSize = info.blockSize;
        maxBlockNumPerBatch = info.maxBlockNumPerBatch;
        CalSparseCalSize(run, info);
        ProcessSparseKv(l1, scratch, run, info);
        l1.SetCrossCore();
        return;
    }
    // Each DMA reads two rows in ascending physical order, like the paged
    // kernel. The aligned UB stride includes the 16 bytes of row padding.
    auto data = reinterpret_cast<__gm__ uint8_t *>(const_cast<__gm__ KV *>(keyGm.GetPhyAddr()));
    auto ids = SparseIndicesGm.GetPhyAddr() + origin + first;
    for (int tile = 0; tile < 4; ++tile) {
        auto packed = stage0InQue.AllocTensor<KV>();
        auto dst = reinterpret_cast<__ubuf__ uint8_t *>(packed.GetPhyAddr());
#pragma unroll 8
        for (int i = 0; i < Tile; i += 2) {
            int a = ids[tile * Tile + i] + Page;
            int b = ids[tile * Tile + i + 1] + Page;
            int lo = a < b ? a : b;
            int stride = (a > b ? a - b : b - a) * Bytes;
            copy_gm_to_ubuf_align_v2(dst + i * Pitch, data + lo * Bytes, 0, 2, Bytes, 0, 0, false, 0,
                                     stride, Pitch);
        }
        stage0InQue.EnQue(packed);
        auto src = stage0InQue.DeQue<KV>();
        auto unpacked = stage0OutQue.AllocTensor<BF>();
        DequantKv(unpacked, src, Tile, info);
        stage0InQue.FreeTensor(src);
        stage0OutQue.EnQue(unpacked);
        auto nz = stage0OutQue.DeQue<BF>();
        CopyOutKvUb2L1(l1, nz, Tile, first + tile * Tile, run, info);
        stage0OutQue.FreeTensor(nz);
    }
    l1.SetCrossCore();
}
}  // namespace BaseApi
#endif

extern "C" __global__ __aicore__ __mix__(1, 2) void kimi_prefill_sfa(
    __gm__ uint8_t *q, __gm__ uint8_t *kv, __gm__ uint8_t *ids, __gm__ uint8_t *table,
    __gm__ uint8_t *ends, __gm__ uint8_t *sizes, __gm__ uint8_t *out, int rows, float scale) {
#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#ifdef __DAV_CUBE__
    using Cube = Prefill<BaseApi::QSFAMatmulService>;
    using Vec = Prefill<BaseApi::QSFAVectorServiceDummy>;
#else
    using Cube = Prefill<BaseApi::QSFAMatmulServiceDummy>;
    using Vec = Prefill<BaseApi::QSFAVectorService>;
#endif
    AscendC::TPipe pipe;
    KvQuantSparseFlashAttentionTilingDataMla meta{};
    auto &base = meta.baseParams;
    base.batchSize = 2;
    base.qSeqSize = rows;
    base.seqSize = rows * 2;
    base.nNumOfQInOneGroup = 6;
    base.sparseBlockCount = 2048;
    base.sparseMode = 3;
    base.scaleValue = scale;
    base.outputLayout = 1;
    base.dSizeVInput = 656;
    base.blockSize = 128;
    base.maxBlockNumPerBatch = (rows * 2 + 127) / 128;
    base.keyStride0 = 656 * 128;
    meta.singleCoreParams.usedCoreNum = get_block_num();
    BaseApi::KvQuantSparseFlashAttentionMla<Cube, Vec> op;
    op.Init(q, kv, kv, ids, nullptr, nullptr, table, ends, sizes, out, nullptr, &meta, &pipe);
    op.Process();
#endif
}

extern "C" void run_sfa(void *stream, uint8_t *q, uint8_t *kv, uint8_t *ids, uint8_t *table, uint8_t *ends,
                        uint8_t *sizes, uint8_t *out, int rows, float scale, int grid) {
    kimi_prefill_sfa<<<grid, nullptr, stream>>>(q, kv, ids, table, ends, sizes, out, rows, scale);
}
