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
// Each stripe has two read operands. Reuse the value buffer only after
// sigmoid has rounded to BF16 and the current output has reached GM.
constexpr int Tile = 8192;
constexpr int Slots = 3;
static_assert(Tile * 2 * sizeof(BF) * Slots <= 192 * 1024);

__aicore__ inline void activate(__ubuf__ BF *x, __ubuf__ BF *gate, uint16_t groups) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one;
        vbr(one, 1.f);
        for (uint16_t i = 0; i < groups; ++i) {
            vector_bf16 a, b, v;
            vector_f32 g, value, neg, exponent, denom, sigmoid;
            vlds(a, x, i * 64, UNPK_B16);
            vlds(b, gate, i * 64, UNPK_B16);
            vcvt(value, a, all, PART_EVEN);
            vcvt(g, b, all, PART_EVEN);
            vmuls(neg, g, -1.f, all, MODE_ZEROING);
            vexp(exponent, neg, all, MODE_ZEROING);
            vadd(denom, exponent, one, all, MODE_ZEROING);
            vdiv(sigmoid, one, denom, all, MODE_ZEROING);
            vcvt(b, sigmoid, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(g, b, all, PART_EVEN);
            vmul(value, value, g, all, MODE_ZEROING);
            vcvt(v, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(v, x, i * 64, PK_B32, all);
        }
    }
}
}  // namespace

extern "C" __global__ __vector__ void kimi_dsa_gate(__gm__ BF *x, __gm__ BF *gate, __gm__ BF *out, int size) {
    int workers = get_block_num();
    int slot = 0;
    for (int at = get_block_idx() * Tile; at < size; at += workers * Tile) {
        int count = size - at < Tile ? size - at : Tile;
        int bytes = count * sizeof(BF);
        auto ev = static_cast<event_t>(slot);
        auto tile = reinterpret_cast<__ubuf__ BF *>(slot * Tile * 2 * sizeof(BF));
        if (at >= workers * Tile * Slots)
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)tile, (__gm__ uint8_t *)(x + at), 0, 1, bytes, 0, 0,
                                 false, 0, bytes, bytes);
        copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t *)(tile + Tile), (__gm__ uint8_t *)(gate + at), 0, 1,
                                 bytes, 0, 0, false, 0, bytes, bytes);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        activate(tile, tile + Tile, count / 64);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm_align_v2((__gm__ uint8_t *)(out + at), (__ubuf__ uint8_t *)tile, 0, 1, bytes, 0,
                                 bytes, bytes);
        if (at + workers * Tile * Slots < size)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        slot = slot + 1 == Slots ? 0 : slot + 1;
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_gate(void *stream, BF *x, BF *gate, BF *out, int size, int workers) {
    kimi_dsa_gate<<<workers, nullptr, stream>>>(x, gate, out, size);
}
