// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <cstdint>

namespace {
using BF = bfloat16_t;
using Bytes = __gm__ uint8_t *;
using Buffer = __ubuf__ uint8_t *;

constexpr int Page = 128;
constexpr int Latent = 512;
constexpr int Extra = 64;
constexpr int Group = 128;
constexpr int Key = 128;
constexpr int KeyScales = Key / 32;
constexpr int ScaleOffset = Latent + Extra * sizeof(BF);
constexpr int RowBytes = ScaleOffset + Latent / Group * sizeof(float);

__aicore__ inline void quantize(__ubuf__ BF *kv, Buffer packed) {
    auto descales = reinterpret_cast<__ubuf__ float *>(packed + ScaleOffset);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
#pragma unroll 4
        for (uint16_t i = 0; i < Latent / Group; ++i) {
            vector_bf16 a, b;
            vector_f32 x, y, abs_x, abs_y, maximum, scale;
            vlds(a, kv, i * Group, UNPK_B16);
            vlds(b, kv, i * Group + 64, UNPK_B16);
            vcvt(x, a, all, PART_EVEN);
            vcvt(y, b, all, PART_EVEN);
            vabs(abs_x, x, all, MODE_ZEROING);
            vabs(abs_y, y, all, MODE_ZEROING);
            vmax(maximum, abs_x, abs_y, all, MODE_ZEROING);
            vcmax(maximum, maximum, all, MODE_ZEROING);
            vdup(scale, maximum, all, POS_LOWEST, MODE_ZEROING);
            // Match the FP32 reciprocal multiply in Torch scalar division.
            vmuls(scale, scale, 1.f / 448.f, all, MODE_ZEROING);
            vmaxs(scale, scale, 1.e-30f, all, MODE_ZEROING);
            vsts(scale, descales, i, ONEPT_B32, first);
            vdiv(x, x, scale, all, MODE_ZEROING);
            vdiv(y, y, scale, all, MODE_ZEROING);
            vector_f8e4m3 lo, hi;
            vcvt(lo, x, all, ROUND_R, RS_ENABLE, PART_P0);
            vcvt(hi, y, all, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8 &)lo, packed, i * Group, PK4_B32, all);
            vsts((vector_u8 &)hi, packed, i * Group + 64, PK4_B32, all);
        }
    }
}

__aicore__ inline void load(Buffer dst, Bytes src, int bytes) {
    copy_gm_to_ubuf_align_v2(dst, src, 0, 1, bytes, 0, 0, false, 0, bytes, bytes);
}

__aicore__ inline void store(Bytes dst, Buffer src, int bytes) {
    copy_ubuf_to_gm_align_v2(dst, src, 0, 1, bytes, 0, bytes, bytes);
}
}  // namespace

extern "C" __global__ __vector__ void kimi_dsa_pack(
    __gm__ BF *kv, __gm__ BF *aux, __gm__ uint8_t *keys, __gm__ uint8_t *scales, __gm__ int64_t *slots,
    __gm__ uint8_t *kv_cache, __gm__ uint8_t *key_cache, __gm__ uint8_t *scale_cache, int rows, uint64_t capacity) {
    int workers = get_block_num();
    int bank = 0;
    for (int row = get_block_idx(); row < rows; row += workers) {
        auto slot = ld_dev((__gm__ uint64_t *)(slots + row), 0);
        auto ev = static_cast<event_t>(bank);
        auto input = reinterpret_cast<Buffer>(bank * 2048);
        auto packed = input + Latent * sizeof(BF);
        auto key = packed + ((RowBytes + 31) & ~31);
        auto scale = key + Key;
        if (row >= 2 * workers)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        load(input, (Bytes)(kv + row * Latent), Latent * sizeof(BF));
        // The extra channels are a strided view of the full KVA projection.
        load(packed + Latent, (Bytes)(aux + row * (Latent + Extra)), Extra * sizeof(BF));
        load(key, keys + row * Key, Key);
        load(scale, scales + row * KeyScales, KeyScales);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        quantize((__ubuf__ BF *)input, packed);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        if (slot >= Page && slot < capacity) {
            store(kv_cache + slot * RowBytes, packed, RowBytes);
            store(key_cache + slot * Key, key, Key);
            store(scale_cache + slot * KeyScales, scale, KeyScales);
        }
        if (row + 2 * workers < rows)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        bank ^= 1;
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_pack(void *stream, BF *kv, BF *aux, uint8_t *keys, uint8_t *scales, int64_t *slots,
                         uint8_t *out_kv, uint8_t *out_k, uint8_t *out_s, int rows, uint64_t capacity, int grid) {
    kimi_dsa_pack<<<grid, nullptr, stream>>>(kv, aux, keys, scales, slots, out_kv, out_k, out_s, rows, capacity);
}
