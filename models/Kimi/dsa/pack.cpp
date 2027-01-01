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

__aicore__ inline void quantize(__ubuf__ BF *kv, __ubuf__ BF *gamma, Buffer packed) {
    auto descales = reinterpret_cast<__ubuf__ float *>(packed + ScaleOffset);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        vector_f32 total;
        vbr(total, 0.f);
        // Accumulate eight partial sums in order over the latent channels.
#pragma unroll
        for (uint16_t i = 0; i < Latent / 64; ++i) {
            vector_bf16 raw;
            vector_f32 value, square, sum;
            vlds(raw, kv, i * 64, UNPK_B16);
            vcvt(value, raw, all, PART_EVEN);
            vmul(square, value, value, all, MODE_ZEROING);
            vcadd(sum, square, all, MODE_ZEROING);
            vadd(total, total, sum, all, MODE_ZEROING);
        }
        vector_f32 root, divisor, limit;
        vmuls(root, total, 1.f / Latent, all, MODE_ZEROING);
        vadds(root, root, 1.e-6f, all, MODE_ZEROING);
        vsqrt(root, root, all, MODE_ZEROING);
        vdup(divisor, root, all, POS_LOWEST, MODE_ZEROING);
        vbr(limit, 448.f);
#pragma unroll 4
        for (uint16_t i = 0; i < Latent / Group; ++i) {
            // Keep both halves of this group in FP32 through the FP8 cast.
            vector_bf16 a, b, ga, gb;
            vector_f32 x, y, gx, gy;
            vlds(a, kv, i * Group, UNPK_B16);
            vlds(b, kv, i * Group + 64, UNPK_B16);
            vlds(ga, gamma, i * Group, UNPK_B16);
            vlds(gb, gamma, i * Group + 64, UNPK_B16);
            vcvt(x, a, all, PART_EVEN);
            vcvt(y, b, all, PART_EVEN);
            vcvt(gx, ga, all, PART_EVEN);
            vcvt(gy, gb, all, PART_EVEN);
            bisheng::cce::simd::hp::vdiv(x, x, divisor, all, MODE_ZEROING);
            bisheng::cce::simd::hp::vdiv(y, y, divisor, all, MODE_ZEROING);
            vmul(x, x, gx, all, MODE_ZEROING);
            vmul(y, y, gy, all, MODE_ZEROING);

            vector_f32 abs_x, abs_y, maximum, scale;
            vabs(abs_x, x, all, MODE_ZEROING);
            vabs(abs_y, y, all, MODE_ZEROING);
            vmax(maximum, abs_x, abs_y, all, MODE_ZEROING);
            vcmax(maximum, maximum, all, MODE_ZEROING);
            vmaxs(maximum, maximum, 1.e-4f, first, MODE_ZEROING);
            bisheng::cce::simd::hp::vdiv(scale, maximum, limit, first, MODE_ZEROING);
            vsts(scale, descales, i, ONEPT_B32, first);
            vdup(scale, scale, all, POS_LOWEST, MODE_ZEROING);
            // The division correction can add positive zero to negative zero.
            // A positive descale must preserve the sign of each normalized value.
            vector_f32 sign, sx, sy;
            vbr(sign, -0.0f);
            vand(sx, x, sign, all, MODE_ZEROING);
            vand(sy, y, sign, all, MODE_ZEROING);
            bisheng::cce::simd::hp::vdiv(x, x, scale, all, MODE_ZEROING);
            bisheng::cce::simd::hp::vdiv(y, y, scale, all, MODE_ZEROING);
            vor(x, x, sx, all, MODE_ZEROING);
            vor(y, y, sy, all, MODE_ZEROING);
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

extern "C" __global__ __vector__ void kimi_dsa_pack_rms(
    __gm__ BF *kva, __gm__ BF *gamma, __gm__ uint8_t *keys, __gm__ uint8_t *scales, __gm__ int64_t *slots,
    __gm__ uint8_t *kv_cache, __gm__ uint8_t *key_cache, __gm__ uint8_t *scale_cache, int rows, uint64_t capacity) {
    int workers = get_block_num();
    auto weights = reinterpret_cast<Buffer>(4096);
    load(weights, (Bytes)gamma, Latent * sizeof(BF));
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
        auto src = kva + row * (Latent + Extra);
        load(input, (Bytes)src, Latent * sizeof(BF));
        load(packed + Latent, (Bytes)(src + Latent), Extra * sizeof(BF));
        load(key, keys + row * Key, Key);
        load(scale, scales + row * KeyScales, KeyScales);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        quantize((__ubuf__ BF *)input, (__ubuf__ BF *)weights, packed);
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

extern "C" void run_pack_rms(void *stream, BF *kva, BF *gamma, uint8_t *keys, uint8_t *scales, int64_t *slots,
                         uint8_t *out_kv, uint8_t *out_k, uint8_t *out_s, int rows, uint64_t capacity, int grid) {
    kimi_dsa_pack_rms<<<grid, nullptr, stream>>>(kva, gamma, keys, scales, slots, out_kv, out_k, out_s, rows, capacity);
}
