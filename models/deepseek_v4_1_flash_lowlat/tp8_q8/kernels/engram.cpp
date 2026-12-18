// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "core.hpp"

namespace fast::engram {
constexpr int H = 256, V = 129280;
constexpr int Raw = 0, Codes = 1024, Decoded = 1152;
#ifdef __DAV_VEC__
__aicore__ inline void decode(row x, __ubuf__ uint32_t *scale, __ubuf__ bfloat16_t *y) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto all8 = pset_b8(PAT_ALL);
        auto lo = pset_b32(PAT_VL32);
        vector_u32 mask, subnormal;
        vbr(mask, 255u);
        vbr(subnormal, 0x00400000u);
        for (uint16_t i = 0; i < 3; ++i) {
            for (uint16_t j = 0; j < 4; ++j) {
                vector_f8e4m3 low;
                vector_f32 f;
                vector_u32 a, b;
                vector_bf16 r;
                vlds((vector_u8 &)low, x, i * H + j * 64, UNPK4_B8);
                vlds(a, scale, i * 8 + j / 2, BRC_B32);
                if ((j & 1) != 0)
                    vshrs(a, a, (uint16_t)16, all, MODE_ZEROING);
                vshrs(b, a, (uint16_t)8, all, MODE_ZEROING);
                vsel(a, a, b, lo);
                vand(a, a, mask, all, MODE_ZEROING);
                MaskReg zero;
                vcmps_eq(zero, a, 0u, all);
                vshls(a, a, (uint16_t)23, all, MODE_ZEROING);
                vsel(a, subnormal, a, zero);
                vcvt(f, low, all8, PART_P0);
                vmul(f, f, (vector_f32 &)a, all, MODE_ZEROING);
                vcvt(r, f, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(r, y, i * H + j * 64, PK_B32, all);
            }
        }
    }
}
__aicore__ inline void zeros(__ubuf__ bfloat16_t *y) {
    __VEC_SCOPE__ {
        auto p = pset_b16(PAT_ALL);
        vector_u16 z;
        vbr(z, (uint16_t)0);
        for (uint16_t i = 0; i < 6; ++i)
            vsts(z, (__ubuf__ uint16_t *)y, i * 128, NORM_B16, p);
    }
}

__aicore__ inline void work(args_t args) {
    int job = get_block_idx(args);
    int which = job / 16, q = job % 16, rank = (int)args[8];
    auto header = arg<int32_t>(args, 1);
    auto ids = arg<int64_t>(args, 0);
    auto map = arg<int32_t>(args, 2);
    auto out = (bytes)arg<bfloat16_t>(args, 7);
    dcci((__gm__ void *)header, cache_line_t::SINGLE_CACHE_LINE);
    dcci((__gm__ void *)ids, cache_line_t::SINGLE_CACHE_LINE);
    auto dst = (__ubuf__ bfloat16_t *)Decoded;
    if (q < 8 && q <= header[4]) {
        auto emb = arg(args, 3 + 2 * which);
        auto sf = arg(args, 4 + 2 * which);
        auto mult = (__gm__ int64_t *)(map + V) + 4 * which;
        auto primes = map + V + 16 + 24 * which;
        auto offs = map + V + 64 + 24 * which;
        int id0 = (int)ids[q];
        int id1 = q >= 1 ? (int)ids[q - 1] : header[6];
        int id2 = q >= 2 ? (int)ids[q - 2] : header[7 - q];
        int id3 = q >= 3 ? (int)ids[q - 3] : header[8 - q];
        // A short prefix can have fewer than three history entries.
        // The checkpoint pads the first missing token and all older ones.
        constexpr int pad = 2;
        int seen = header[2] + q;
        if (seen < 1 || id1 < 0)
            id1 = id2 = id3 = pad;
        else if (seen < 2 || id2 < 0)
            id2 = id3 = pad;
        else if (seen < 3 || id3 < 0)
            id3 = pad;
        // Multiply modulo 2^64, then interpret the hash as signed for
        // the same nonnegative remainder as the device hash operator.
        uint64_t h2 = uint64_t(mult[0]) * map[id0] ^ uint64_t(mult[1]) * map[id1];
        uint64_t h3 = h2 ^ uint64_t(mult[2]) * map[id2];
        uint64_t h4 = h3 ^ uint64_t(mult[3]) * map[id3];
        for (int j = 0; j < 3; ++j) {
            int c = 3 * rank + j;
            int64_t hash = int64_t(c < 8 ? h2 : (c < 16 ? h3 : h4));
            int64_t bucket = hash % primes[c];
            if (bucket < 0)
                bucket += primes[c];
            int64_t key = bucket + offs[c] - rank * 48000000;
            // Test and CPU-staging mode store the exact current rows only.
            if (map[V + 112])
                key = q * 3 + j;
            to_ub(Raw + j * 256, emb + key * 256, 256);
            to_ub(Codes + j * 32, sf + key * 8, 8);
        }
        order<PIPE_MTE2, PIPE_V>();
        decode((row)Raw, (__ubuf__ uint32_t *)Codes, dst);
    } else {
        zeros(dst);
    }
    order<PIPE_V, PIPE_MTE3>();
    to_gm(out + job * 3 * H * 2, Decoded, 1, 3 * H * 2, 3 * H * 2);
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace fast::engram
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    fast::engram::work(args);
#endif
}
