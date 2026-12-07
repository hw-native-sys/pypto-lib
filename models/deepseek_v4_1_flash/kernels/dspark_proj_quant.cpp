// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <cstdint>
#include <c_api/asc_simd.h>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

namespace {
using namespace pto;

constexpr int InputWidth = 15360;
constexpr int RowTile = 32;
constexpr int KTile = 1024;
constexpr int VectorCols = 256;
constexpr int ScaleRowStride = 64;
constexpr int TileElements = RowTile * KTile;
constexpr int ScaleElements = RowTile * ScaleRowStride;
constexpr int InputBytes = TileElements * sizeof(bfloat16_t);
constexpr int Payload = 2 * InputBytes;
constexpr int Maxima = Payload + 2 * TileElements;
constexpr int Inverse = Maxima + 2 * ScaleElements * sizeof(float);
constexpr int RowScales = Inverse + 2 * ScaleElements * sizeof(bfloat16_t);
constexpr int PairScales = RowScales + 2 * ScaleElements;
constexpr int Indices = PairScales + RowTile * (KTile / 32);
constexpr int UnitPairScale = 0x7f7f;

using Fp8 = float8_e4m3_t;

__simd_vf__ inline void makePairIndices(__ubuf__ uint16_t* indices) {
    vector_s16 lane, group;
    vector_u16 rowMask, row, result;
    const auto mask = asc_create_mask_b16(PAT_ALL);
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(rowMask, static_cast<uint16_t>(RowTile - 1), mask);
    asc_and(row, reinterpret_cast<vector_u16&>(lane), rowMask, mask);
    asc_shiftright_scalar(group, lane, 5, mask);
    asc_mul_scalar(row, row, ScaleRowStride / 2, mask);
    asc_add(result, row, reinterpret_cast<vector_u16&>(group), mask);
    asc_storealign(indices, result, 0, mask);
}

__simd_vf__ inline void quantize(
    __ubuf__ bfloat16_t* input, __ubuf__ float* maxima, __ubuf__ bfloat16_t* inverse,
    __ubuf__ uint8_t* rowScales, __ubuf__ Fp8* payload, int rows) {
    const auto mask8 = asc_create_mask_b8(PAT_ALL);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    const auto mask8Groups = asc_create_mask_b32(PAT_VL8);
    vector_u16 absMask;
    vector_bf16 zero;
    asc_duplicate_scalar(absMask, static_cast<uint16_t>(0x7fff), mask16);
    asc_duplicate_scalar(zero, 0.0f, mask16);
    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < KTile; k += VectorCols) {
            vector_bf16 even, odd, low, high;
            vector_u16 evenAbs, oddAbs, pairMax, groupMax;
            asc_loadalign_deintlv(even, odd, input + row * KTile + k);
            asc_and(evenAbs, reinterpret_cast<vector_u16&>(even), absMask, mask16);
            asc_and(oddAbs, reinterpret_cast<vector_u16&>(odd), absMask, mask16);
            asc_max(pairMax, evenAbs, oddAbs, mask16);
            asc_reduce_max_datablock(groupMax, pairMax, mask16);
            asc_intlv(low, high, zero, reinterpret_cast<vector_bf16&>(groupMax));
            asc_storealign(maxima + row * ScaleRowStride + k / 32,
                           reinterpret_cast<vector_f32&>(low), 0, mask8Groups);
        }
    }
    asc_mem_bar(VST_VLD);

    // Compute the upward E8M0 exponent and its reciprocal from the FP32 exponent bits.
    vector_u32 exponentMask, reciprocalBias;
    asc_duplicate_scalar(exponentMask, 0x7f800000u, mask32);
    asc_duplicate_scalar(reciprocalBias, 0x7f000000u, mask32);
    for (int row = 0; row < rows; ++row) {
        vector_f32 amax, clamped;
        vector_u32 rounded, exponent, inverseBits, codes;
        vector_bf16 inverseBf16;
        asc_loadalign(amax, maxima + row * ScaleRowStride, 0);
        asc_max_scalar(clamped, amax, 1.0e-4f, mask32);
        asc_add_scalar(rounded, reinterpret_cast<vector_u32&>(clamped), 0xfc1fffffu, mask32);
        asc_and(exponent, rounded, exponentMask, mask32);
        asc_sub(inverseBits, reciprocalBias, exponent, mask32);
        asc_shiftright_scalar(codes, exponent, 23, mask32);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(rowScales + row * ScaleRowStride),
                                    codes, 0, mask8);
        vcvt(inverseBf16, reinterpret_cast<vector_f32&>(inverseBits), mask16,
             ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(inverse + row * ScaleRowStride),
                            reinterpret_cast<vector_u32&>(inverseBf16), 0, mask16);
    }
    asc_mem_bar(VST_VLD);

    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < KTile; k += VectorCols) {
            vector_bf16 even, odd, inv, qEven, qOdd;
            vector_f32 even0, even2, odd1, odd3;
            vector_f8e4m3 p0, p1, p2, p3;
            vector_u8 joined02, joined13, joined;
            asc_loadalign_deintlv(even, odd, input + row * KTile + k);
            asc_loadalign_brc_elem2datablock(inv, inverse + row * ScaleRowStride + k / 32, 0);
            asc_mul(qEven, even, inv, mask16);
            asc_mul(qOdd, odd, inv, mask16);
            vcvt(even0, qEven, mask16, PART_EVEN, MODE_ZEROING);
            vcvt(even2, qEven, mask16, PART_ODD, MODE_ZEROING);
            vcvt(odd1, qOdd, mask16, PART_EVEN, MODE_ZEROING);
            vcvt(odd3, qOdd, mask16, PART_ODD, MODE_ZEROING);
            vcvt(p0, even0, mask8, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
            vcvt(p2, even2, mask8, ROUND_R, RS_ENABLE, PART_P2, MODE_ZEROING);
            vcvt(p1, odd1, mask8, ROUND_R, RS_ENABLE, PART_P1, MODE_ZEROING);
            vcvt(p3, odd3, mask8, ROUND_R, RS_ENABLE, PART_P3, MODE_ZEROING);
            asc_or(joined02, reinterpret_cast<vector_u8&>(p0), reinterpret_cast<vector_u8&>(p2), mask8);
            asc_or(joined13, reinterpret_cast<vector_u8&>(p1), reinterpret_cast<vector_u8&>(p3), mask8);
            asc_or(joined, joined02, joined13, mask8);
            asc_storealign(payload + row * KTile + k, reinterpret_cast<vector_f8e4m3&>(joined), 0, mask8);
        }
    }

    if (rows < RowTile) {
        vector_u8 zeroPayload;
        vector_u16 unitScales;
        asc_duplicate_scalar(zeroPayload, static_cast<uint8_t>(0), mask8);
        const auto maskPairs = asc_create_mask_b16(PAT_VL16);
        asc_duplicate_scalar(unitScales, static_cast<uint16_t>(UnitPairScale), mask16);
        for (int row = rows; row < RowTile; ++row) {
            for (int k = 0; k < KTile; k += VectorCols) {
                asc_storealign(payload + row * KTile + k, reinterpret_cast<vector_f8e4m3&>(zeroPayload), 0, mask8);
            }
            asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(rowScales + row * ScaleRowStride),
                           unitScales, 0, maskPairs);
        }
    }
}

__simd_vf__ inline void packScales(
    __ubuf__ uint16_t* rowScales, __ubuf__ uint16_t* pairs, __ubuf__ uint16_t* indices) {
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_u16 index;
    asc_loadalign(index, indices, 0);
    for (int group = 0; group < KTile / 64; group += 4) {
        vector_u16 packed;
        asc_gather(packed, rowScales + group, index, mask);
        asc_storealign(pairs + group * RowTile, packed, 0, mask);
    }
}

template <typename T>
__aicore__ __gm__ T* data(__gm__ int64_t* args, int i) {
    const auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ void quantizeTiles(__gm__ int64_t* args, int rows, int paddedRows) {
    using InTile = Tile<TileType::Vec, bfloat16_t, RowTile, KTile, BLayout::RowMajor, DYNAMIC, KTile>;
    using QTile = Tile<TileType::Vec, Fp8, RowTile, KTile, BLayout::RowMajor>;
    using ScaleTile = Tile<TileType::Vec, uint8_t, KTile / 64, RowTile * 2, BLayout::RowMajor>;
    using InShape = Shape<1, 1, 1, DYNAMIC, KTile>;
    using QShape = Shape<1, 1, 1, RowTile, KTile>;
    using QStride = pto::Stride<1, 1, 1, InputWidth, 1>;
    using ScaleShape = Shape<1, 1, 1, KTile / 64, RowTile * 2>;
    using ScaleStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    constexpr int ColTiles = InputWidth / KTile;
    const int workers = get_block_num(args);
    auto* hidden = data<bfloat16_t>(args, 0);
    auto* payload = data<Fp8>(args, 1);
    auto* scales = data<uint8_t>(args, 2);
    auto* indices = reinterpret_cast<__ubuf__ uint16_t*>(Indices);
    auto* pairScales = reinterpret_cast<__ubuf__ uint16_t*>(PairScales);

    asc_init();
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
    makePairIndices(indices);
    int bank = 0;
    for (int tile = get_block_idx(args); tile < paddedRows / RowTile * ColTiles; tile += workers) {
        const int row = tile / ColTiles * RowTile;
        const int k = tile % ColTiles * KTile;
        const int64_t offset = static_cast<int64_t>(row) * InputWidth + k;
        const int remaining = rows - row;
        const int live = remaining >= RowTile ? RowTile : (remaining > 0 ? remaining : 0);
        const auto event = static_cast<event_t>(bank);
        const unsigned inputAddr = bank * InputBytes;
        const unsigned payloadAddr = Payload + bank * TileElements;
        const unsigned scaleAddr = RowScales + bank * ScaleElements;
        asc_sync_wait(PIPE_V, PIPE_MTE2, event);
        if (live > 0) {
            InTile input(live);
            TASSIGN(input, inputAddr);
            GlobalTensor<bfloat16_t, InShape, QStride> src(hidden + offset, InShape(live));
            TLOAD(input, src);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, event);
        asc_sync_wait(PIPE_MTE2, PIPE_V, event);
        quantize(reinterpret_cast<__ubuf__ bfloat16_t*>(inputAddr),
                 reinterpret_cast<__ubuf__ float*>(Maxima + bank * ScaleElements * sizeof(float)),
                 reinterpret_cast<__ubuf__ bfloat16_t*>(Inverse + bank * ScaleElements * sizeof(bfloat16_t)),
                 reinterpret_cast<__ubuf__ uint8_t*>(scaleAddr),
                 reinterpret_cast<__ubuf__ Fp8*>(payloadAddr), live);
        asc_sync_notify(PIPE_V, PIPE_MTE3, event);
        asc_sync_notify(PIPE_V, PIPE_MTE2, event);
        asc_sync_wait(PIPE_V, PIPE_MTE3, event);
        QTile qt;
        TASSIGN(qt, payloadAddr);
        GlobalTensor<Fp8, QShape, QStride> q(payload + offset);
        TSTORE<TStoreL2Hint::NotAllocClean>(q, qt);

        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
        packScales(reinterpret_cast<__ubuf__ uint16_t*>(scaleAddr), pairScales, indices);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        ScaleTile sf;
        TASSIGN(sf, PairScales);
        const int scaleStride = paddedRows * 2;
        GlobalTensor<uint8_t, ScaleShape, ScaleStride> s(
            scales + k / 64 * scaleStride + row * 2, ScaleShape(), ScaleStride(scaleStride));
        TSTORE<TStoreL2Hint::NotAllocClean>(s, sf);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
        bank ^= 1;
    }
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int rows = reinterpret_cast<__gm__ Tensor*>(args[0])->shapes[0];
    const int paddedRows = reinterpret_cast<__gm__ Tensor*>(args[1])->shapes[0];
    quantizeTiles(args, rows, paddedRows);
}
