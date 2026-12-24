// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "decode/config.hpp"

// Each vector worker owns disjoint value stripes. A stripe stays in registers
// for all accepted time steps. Zero acceptance leaves the checkpoint untouched.
constexpr int Rows = 64, Unroll = 4;

__aicore__ inline void replay(__ubuf__ float *state, __ubuf__ half *u, __ubuf__ half *k,
                              __ubuf__ float *decay, uint16_t count) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t group = 0; group < static_cast<uint16_t>(Rows / Unroll); ++group) {
            vector_f32 lo[Unroll], hi[Unroll];
#pragma unroll
            for (uint16_t r = 0; r < static_cast<uint16_t>(Unroll); ++r) {
                vlds(lo[r], state, (Unroll * group + r) * D, NORM);
                vlds(hi[r], state, (Unroll * group + r) * D + 64, NORM);
            }
            for (uint16_t t = 0; t < count; ++t) {
                vector_f16 a, b;
                vector_f32 d0, d1, k0, k1;
                vlds(a, k, t * D, UNPK_B16);
                vlds(b, k, t * D + 64, UNPK_B16);
                vcvt(k0, a, all, PART_EVEN);
                vcvt(k1, b, all, PART_EVEN);
                vlds(d0, decay, t * D, NORM);
                vlds(d1, decay, t * D + 64, NORM);
#pragma unroll
                for (uint16_t r = 0; r < static_cast<uint16_t>(Unroll); ++r) {
                    vector_f16 h;
                    vector_f32 x;
                    vlds(h, u, t * Rows + Unroll * group + r, BRC_B16);
                    vcvt(x, h, all, PART_EVEN);
                    vmul(lo[r], lo[r], d0, all, MODE_ZEROING);
                    vmul(hi[r], hi[r], d1, all, MODE_ZEROING);
                    vmula(lo[r], x, k0, all);
                    vmula(hi[r], x, k1, all);
                }
            }
#pragma unroll
            for (uint16_t r = 0; r < static_cast<uint16_t>(Unroll); ++r) {
                vsts(lo[r], state, (Unroll * group + r) * D, NORM_B32, all);
                vsts(hi[r], state, (Unroll * group + r) * D + 64, NORM_B32, all);
            }
        }
    }
}

extern "C" __global__ __vector__ void kimi_commit(__gm__ float *state, __gm__ half *u, __gm__ half *key,
                                                  __gm__ float *decay, __gm__ int32_t *accepted, int batch) {
    constexpr int Stripes = D / Rows;
    constexpr int StateBytes = Rows * D * sizeof(float);
    constexpr int UBytes = Rows * S * sizeof(half);
    constexpr int KBytes = D * S * sizeof(half);
    constexpr int DBytes = D * S * sizeof(float);
    constexpr int Slots = 3;
    constexpr int SlotBytes = StateBytes + UBytes + KBytes + DBytes + 0;
    static_assert(Slots * SlotBytes <= 192 * 1024);
    static_assert(D % Rows == 0 && Rows % Unroll == 0);
    int workers = get_block_num();
    int items = batch * H * Stripes;
    for (int i = 0; i < Slots; ++i)
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(i));
    int next = 0;
    for (int i = get_block_idx(); i < items; i += workers) {
        int h = i / Stripes;
        int b = h / H;
        int n = accepted[b];
        if (n <= 0 || n > S)
            continue;
        int first = (i % Stripes) * Rows;
        auto dst = state + (h * D + first) * D;
        int record = b * S * P + (h % H) * D;
        int offset = next * SlotBytes;
        auto ev = static_cast<event_t>(next);
        next = next + 1 == Slots ? 0 : next + 1;
        auto acc = ub<float>(offset);
        auto vu = ub<half>(offset + StateBytes);
        auto vk = ub<half>(offset + StateBytes + UBytes);
        auto vd = ub<float>(offset + StateBytes + UBytes + KBytes);
        wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        load(acc, dst, 1, Rows * D, Rows * D);
        load(vu, u + record + first, n, Rows, P);
        load(vk, key + record, n, D, P);
        load(vd, decay + record, n, D, P);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        replay(acc, vu, vk, vd, n);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        store(dst, acc, 1, Rows * D, Rows * D);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    for (int i = 0; i < Slots; ++i)
        wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(i));
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_commit(void *stream, float *state, half *u, half *key, float *decay, int32_t *accepted,
                           int batch, int workers) {
    int blocks = workers * 2;
    kimi_commit<<<blocks, nullptr, stream>>>(state, u, key, decay, accepted, batch);
}
