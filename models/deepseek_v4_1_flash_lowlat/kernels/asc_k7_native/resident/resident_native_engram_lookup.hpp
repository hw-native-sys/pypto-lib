// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernels/activation_mxfp8_m16.hpp"

#ifdef __DAV_VEC__
namespace resident::engram_lookup {
using namespace dsv41;
using F8Row = Tile<TileType::Vec, F, 1, KTile>;
using BfRow = Tile<TileType::Vec, bfloat16_t, 1, KTile>;

__tf__ __aicore__ inline void restore_scaled(
    F8Row::TileDType __in__ raw_arg, BfRow::TileDType __out__ bf_arg, float factor0, float factor1)
{
    auto *source = (__ubuf__ uint8_t *)__cce_get_tile_ptr(raw_arg);
    auto *destination = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(bf_arg);
    __VEC_SCOPE__ {
        const auto fp32 = pset_b32(PAT_ALL);
        const auto first_group = pset_b32(PAT_VL32);
        const auto bytes = pset_b8(PAT_ALL);
        vector_f8e4m3 raw;
        RegTensor<float> value, s0, s1;
        RegTensor<bfloat16_t> result;
        vlds((RegTensor<uint8_t> &)raw, source, 0, UNPK4_B8);
        vcvt(value, raw, bytes, PART_P0);
        vbr(s0, factor0);
        vbr(s1, factor1);
        vsel(s0, s0, s1, first_group);
        vmul(value, value, s0, fp32, MODE_ZEROING);
        vcvt(result, value, fp32, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(result, destination, 0, PK_B32, fp32);
    }
}

__aicore__ inline float decode_scale(uint8_t code)
{
    const uint32_t bits = code == 0 ? 0x00400000u : code == 255 ? 0x7fc00000u : uint32_t(code) << 23;
    return __builtin_bit_cast(float, bits);
}

template <int VerifyRows>
__aicore__ inline void run_lookup(
    __gm__ int32_t *hashes, __gm__ F *values, __gm__ uint8_t *table_scales,
    __gm__ int32_t *active, __gm__ F *payload, __gm__ uint8_t *scales, int bank)
{
    static_assert(VerifyRows <= M);
    constexpr int Width = 6144, FeatureWidth = 256, TableRows = 1024;
    constexpr int Features = Width / FeatureWidth, Work = Width / KTile;
    constexpr int Raw = 0, Widened = 1024, Payload = 3072, Scales = 4096, Unused = 4160;
    dcci(active, SINGLE_CACHE_LINE);
    const int rows = *active;
    const int worker = 2 * get_block_idx() + get_subblockid();
    for (int task = worker; task < Work; task += 64) {
        const int col = task * KTile;
        const int feature = col / FeatureWidth;
        const int offset = col % FeatureWidth;
        Vec64<bfloat16_t> widened;
        Vec64<F> out;
        ScalePair codes;
        Tile<TileType::Vec, float, 1, M> unused;
        TASSIGN(widened, Widened);
        TASSIGN(out, Payload);
        TASSIGN(codes, Scales);
        TASSIGN(unused, Unused);
        TEXPANDS(widened, static_cast<bfloat16_t>(0));
        int keys[VerifyRows];
        for (int row = 0; row < rows && row < VerifyRows; ++row) {
            auto *hash = hashes + row * Features + feature;
            dcci(hash, SINGLE_CACHE_LINE);
            const int key = *hash;
            keys[row] = key >= 0 && key < TableRows ? bank * TableRows + key : -1;
            if (keys[row] >= 0) {
                F8Row tile;
                TASSIGN(tile, Raw + row * KTile);
                dsv41::GM<F, 1, KTile> input(values + keys[row] * FeatureWidth + offset);
                TLOAD(tile, input);
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_ALL);
        for (int row = 0; row < rows && row < VerifyRows; ++row) {
            if (keys[row] >= 0) {
                auto *pair = table_scales + keys[row] * 32 + offset / Group;
                dcci(pair, SINGLE_CACHE_LINE);
                F8Row raw;
                BfRow expanded;
                TASSIGN(raw, Raw + row * KTile);
                TASSIGN(expanded, Widened + row * KTile * sizeof(bfloat16_t));
                restore_scaled(raw.data(), expanded.data(), decode_scale(pair[0]), decode_scale(pair[1]));
            }
        }
        pipe_barrier(PIPE_ALL);
        quantize_panel<false, false>(out.data(), codes.data(), widened.data(), widened.data(), unused.data(), rows, KTile);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        dsv41::GM<F, M, KTile> dst(payload + col, {M, KTile}, {M, Width});
        dsv41::GM<uint8_t, 1, M * Groups> scale_dst(scales + task * M * Groups);
        TSTORE(dst, out);
        TSTORE(scale_dst, codes);
        pipe_barrier(PIPE_ALL);
    }
}
__aicore__ inline void run(__gm__ int64_t *lookup, __gm__ int64_t *quant, int bank)
{
    run_lookup<6>(data<int32_t>(lookup, 0), data<F>(lookup, 1), data<uint8_t>(lookup, 2),
                  data<int32_t>(quant, 3), data<F>(quant, 4), data<uint8_t>(quant, 5), bank);
}
} // namespace resident::engram_lookup
#endif
