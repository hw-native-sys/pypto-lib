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
                    QSFATemplateMode, bool, bool, bool> class Service, bool Split>
using Sparse = Service<bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t, false, true, QSFA_LAYOUT::TND,
                       QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, Split, false, true>;

namespace BaseApi {
// Decode TND has eight Verify queries per request. The live KV length includes all eight.
template <>
__aicore__ inline void Sparse<QSFAVectorService, true>::ComputeNeedInitQSFA(CVSharedParams &params) const {
    params.needInit = 0;
}

#ifdef __DAV_CUBE__
using DecodeOp = KvQuantSparseFlashAttentionMla<Sparse<QSFAMatmulService, true>,
                                               Sparse<QSFAVectorServiceDummy, true>>;
#else
using DecodeOp = KvQuantSparseFlashAttentionMla<Sparse<QSFAMatmulServiceDummy, true>,
                                               Sparse<QSFAVectorService, true>>;
#endif

// Give each Cube pair a consecutive range of queries with 48 heads per Cube.
template <>
__aicore__ inline void DecodeOp::InitCalcParamsEach() {
    constexpr uint32_t Steps = 8;
    uint32_t total = constInfo.bSize * Steps;
    uint32_t pairs = GetBlockNum() / 2;
    uint32_t perPair = (total + pairs - 1) / pairs;
    usedCoreNum = 2 * ((total + perPair - 1) / perPair);
    // Every Vector core participates in the same number of mode-0 barriers, including idle cores.
    uint32_t keys = Min(constInfo.sparseBlockCount, constInfo.s2Size);
    maxS2LoopCnt = perPair * ((keys + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize);
    if (aicIdx >= usedCoreNum) {
        return;
    }
    uint32_t first = (aicIdx / 2) * perPair;
    uint32_t last = Min(first + perPair, total) - 1;
    constInfo.bN2Start = first / Steps;
    constInfo.gS1Start = first % Steps;
    constInfo.bN2End = last / Steps;
    constInfo.gS1End = last % Steps;
    constInfo.s2Start = 0;
    constInfo.s2End = 0;
}

// Prefill maps both halves to the same contiguous prompt after the null page.
// The indexer returns exactly 2048 entries or a shorter causal prefix.
template <>
__aicore__ inline void Sparse<QSFAVectorService, false>::ProcessVec0(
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

// Decode UB contains 512 FP8 codes, 64 BF16 auxiliaries and four FP32 scales.
// Store all 576 channels in the SDK's 17-row NZ layout in one vector function.
__simd_vf__ void DecodeKvVF(__ubuf__ int8_t *packed, __ubuf__ bfloat16_t *nz, uint16_t rows) {
    using KV = fp8_e4m3fn_t;
    using BF = bfloat16_t;
    constexpr uint32_t Pitch = 672;
    constexpr uint32_t Stride = 17;
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto full = Reg::CreateMask<BF, Reg::MaskPattern::ALL>();
    auto halfRow = Reg::CreateMask<uint16_t, Reg::MaskPattern::VL64>();
    Reg::RegTensor<KV> lo, hi;
    Reg::RegTensor<float> scale, x, y;
    Reg::RegTensor<BF> a, b, output, unused;
    Reg::RegTensor<uint16_t> aux, bits;
    for (uint16_t i = 0; i < rows; ++i) {
        auto src = packed + i * Pitch;
        auto dst = nz + i * 16;
        auto scales = reinterpret_cast<__ubuf__ float *>(src + 640);
#pragma unroll 4
        for (uint16_t j = 0; j < 4; ++j) {
            Reg::LoadAlign<int8_t, Reg::LoadDist::DIST_UNPACK4_B8>(
                reinterpret_cast<Reg::RegTensor<int8_t> &>(lo), src + j * 128);
            Reg::LoadAlign<int8_t, Reg::LoadDist::DIST_UNPACK4_B8>(
                reinterpret_cast<Reg::RegTensor<int8_t> &>(hi), src + j * 128 + 64);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, scales + j);
            Reg::Cast<float, KV, castTraitFp8_1>(x, lo, all);
            Reg::Cast<float, KV, castTraitFp8_1>(y, hi, all);
            Reg::Mul<float, Reg::MaskMergeMode::ZEROING>(x, x, scale, all);
            Reg::Mul<float, Reg::MaskMergeMode::ZEROING>(y, y, scale, all);
            Reg::Cast<BF, float, castTraitFp8_3>(a, x, all);
            Reg::Cast<BF, float, castTraitFp8_3>(b, y, all);
            Reg::DeInterleave(output, unused, a, b);
            Reg::StoreAlign<BF, Reg::DataCopyMode::DATA_BLOCK_COPY>(dst + j * 128 * Stride, output, Stride, full);
        }
        // Read exactly 128 bytes and preserve the BF16 bit patterns.
        auto rope = reinterpret_cast<__ubuf__ uint16_t *>(src + 512);
        auto target = reinterpret_cast<__ubuf__ uint16_t *>(dst + 512 * Stride);
        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_UNPACK_B16>(aux, rope);
        Reg::Pack<uint16_t, uint32_t>(bits, reinterpret_cast<Reg::RegTensor<uint32_t> &>(aux));
        Reg::StoreAlign<uint16_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(target, bits, Stride, halfRow);
    }
}

// Two Cubes handle 48 heads each. Their four Vector cores gather one
// 128-key tile into a shared buffer, 32 rows per Vector core.
template <>
__aicore__ inline void Sparse<QSFAVectorService, true>::ProcessVec0(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &scratch,
    const RunInfo &run, ConstInfo &info) {
    using KV = fp8_e4m3fn_t;
    using BF = bfloat16_t;
    constexpr int Tile = 16;
    constexpr int Bytes = 656;
    constexpr int Pitch = 672;
    constexpr int Page = 128;
    constexpr int Count = 2048;
    int token = run.boIdx * 8 + run.s1oIdx;
    int origin = token * Count + run.s2LoopCount * Page;
    int first = (info.aivIdx % 4) * 32;
    // Resolve page offsets in 64 bits, preserving the Indexer order on partial tiles.
    auto data = reinterpret_cast<__gm__ uint8_t *>(const_cast<__gm__ KV *>(keyGm.GetPhyAddr()));
    auto ids = SparseIndicesGm.GetPhyAddr() + origin + first;
    auto table = blockTableGm.GetPhyAddr() + run.boIdx * info.maxBlockNumPerBatch;
    for (int tile = 0; tile < 2; ++tile) {
        int count = Min(int(run.s2RealSize) - first - tile * Tile, Tile);
        if (count <= 0) {
            break;
        }
        auto packed = stage0InQue.AllocTensor<KV>();
        auto dst = reinterpret_cast<__ubuf__ uint8_t *>(packed.GetPhyAddr());
#pragma unroll 16
        for (int i = 0; i < Tile; ++i) {
            if (i >= count) {
                break;
            }
            int id = ids[tile * Tile + i];
            int64_t row = int64_t(table[id >> 7]) * Page + (id & 127);
            copy_gm_to_ubuf_align_v2(dst + i * Pitch, data + row * Bytes, 0, 1, Bytes, 0, 0,
                                     false, 0, 0, Pitch);
        }
        stage0InQue.EnQue(packed);
        auto src = stage0InQue.DeQue<KV>();
        auto unpacked = stage0OutQue.AllocTensor<BF>();
        DecodeKvVF(reinterpret_cast<__ubuf__ int8_t *>(src.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ BF *>(unpacked.GetPhyAddr()), count);
        stage0InQue.FreeTensor(src);
        stage0OutQue.EnQue(unpacked);
        auto nz = stage0OutQue.DeQue<BF>();
        CopyOutKvUb2Gm(scratch, nz, count, first + tile * Tile, run, info);
        stage0OutQue.FreeTensor(nz);
    }
    // Publish the tile only after all four contributions are visible.
    CrossCoreSetFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15);
    CrossCoreWaitFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15);
    scratch.SetCrossCore();
}
}  // namespace BaseApi
#endif

template <bool Decode>
__global__ __aicore__ __mix__(1, 2) void kimi_sfa(
    __gm__ uint8_t *q, __gm__ uint8_t *kv, __gm__ uint8_t *ids, __gm__ uint8_t *table,
    __gm__ uint8_t *ends, __gm__ uint8_t *sizes, __gm__ uint8_t *out, __gm__ uint8_t *scratch,
    int rows, int pages, float scale) {
#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#ifdef __DAV_CUBE__
    using Cube = Sparse<BaseApi::QSFAMatmulService, Decode>;
    using Vec = Sparse<BaseApi::QSFAVectorServiceDummy, Decode>;
#else
    using Cube = Sparse<BaseApi::QSFAMatmulServiceDummy, Decode>;
    using Vec = Sparse<BaseApi::QSFAVectorService, Decode>;
#endif
    AscendC::TPipe pipe;
    KvQuantSparseFlashAttentionTilingDataMla meta{};
    auto &base = meta.baseParams;
    base.batchSize = Decode ? rows / 8 : 2;
    base.qSeqSize = rows;
    base.seqSize = Decode ? pages * 128 : rows * 2;
    base.nNumOfQInOneGroup = Decode ? 96 : 6;
    base.sparseBlockCount = 2048;
    base.sparseMode = 3;
    base.scaleValue = scale;
    base.outputLayout = 1;
    base.dSizeVInput = 656;
    base.blockSize = 128;
    base.maxBlockNumPerBatch = pages;
    base.keyStride0 = 656 * 128;
    meta.singleCoreParams.usedCoreNum = get_block_num();
    BaseApi::KvQuantSparseFlashAttentionMla<Cube, Vec> op;
    op.Init(q, kv, kv, ids, nullptr, nullptr, table, ends, sizes, out, scratch, &meta, &pipe);
    op.Process();
#endif
}

extern "C" void run_sfa(void *stream, uint8_t *q, uint8_t *kv, uint8_t *ids, uint8_t *table, uint8_t *ends,
                        uint8_t *sizes, uint8_t *out, int rows, float scale, int grid) {
    int pages = (rows * 2 + 127) / 128;
    kimi_sfa<false><<<grid, nullptr, stream>>>(q, kv, ids, table, ends, sizes, out, nullptr, rows,
                                               pages, scale);
}

extern "C" void run_decode_sfa(void *stream, uint8_t *q, uint8_t *kv, uint8_t *ids, uint8_t *table,
                               uint8_t *ends, uint8_t *sizes, uint8_t *out, uint8_t *scratch,
                               int rows, int pages, float scale, int grid) {
    kimi_sfa<true><<<grid, nullptr, stream>>>(q, kv, ids, table, ends, sizes, out, scratch, rows,
                                              pages, scale);
}
