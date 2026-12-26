// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "decode/config.hpp"
#include "send.hpp"

// Each vector worker owns disjoint value stripes. A stripe stays in registers
// for all accepted time steps. Zero acceptance leaves the checkpoint untouched.
constexpr int Rows = 64, Unroll = 4;

__aicore__ inline void replay(__ubuf__ float *state, __ubuf__ half *u, __ubuf__ half *k, __ubuf__ float *decay,
                              uint16_t count) {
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

// Keep the same recurrence for the standalone and fused launch.
template <bool Fused>
__aicore__ inline void update_rows(__gm__ float *state, __gm__ half *u, __gm__ half *key, __gm__ float *decay,
                                   __gm__ int32_t *accepted, int batch, int id, int workers) {
    constexpr int Stripes = D / Rows;
    constexpr int StateBytes = Rows * D * sizeof(float);
    constexpr int UBytes = Rows * S * sizeof(half);
    constexpr int KBytes = D * S * sizeof(half);
    constexpr int DBytes = D * S * sizeof(float);
    constexpr int Slots = Fused ? 3 : 4;
    constexpr int SlotBytes = StateBytes + UBytes + KBytes + DBytes;
    static_assert(Slots * SlotBytes <= 156 * 1024);
    static_assert(D % Rows == 0 && Rows % Unroll == 0);
    int items = batch * H * Stripes;
    for (int i = 0; i < Slots; ++i)
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(i));
    int next = 0;
    int lane = id;
    for (int base = 0; base < items; base += workers) {
        int i = base + lane;
        if constexpr (!Fused) {
            // Rotate the heads assigned to each worker across successive waves.
            if (++lane == workers)
                lane = 0;
        }
        if (i >= items)
            continue;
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

extern "C" __global__ __vector__ void kimi_commit(__gm__ float *state, __gm__ half *u, __gm__ half *key,
                                                  __gm__ float *decay, __gm__ int32_t *accepted, int batch) {
    update_rows<false>(state, u, key, decay, accepted, batch, get_block_idx(), get_block_num());
}
extern "C" void run_commit(void *stream, float *state, half *u, half *key, float *decay, int32_t *accepted,
                           int batch, int workers) {
    int blocks = workers * 2;
    kimi_commit<<<blocks, nullptr, stream>>>(state, u, key, decay, accepted, batch);
}

using BytePtr = __gm__ uint8_t *;

__aicore__ inline void own_copy(BytePtr x, BytePtr y, int rank, int bytes, int id, int count) {
    constexpr int MaxTile = 32768;
    int size = ((bytes + count * 128 - 1) / (count * 128)) * 128;
    int tile = size < MaxTile ? size : MaxTile;
    int step = count * tile;
    // Leave the state buffers and the Hcomm workspace untouched.
    auto data = ub<uint8_t>(160 * 1024);
    for (int offset = id * tile; offset < bytes; offset += step) {
        if (offset >= step)
            sync<PIPE_MTE3, PIPE_MTE2>();
        int n = (bytes - offset) < tile ? bytes - offset : tile;
        kimi_pair::read_rows(data, x + offset, 1, n, n);
        sync<PIPE_MTE2, PIPE_MTE3>();
        kimi_pair::write_rows(y + rank * bytes + offset, data, 1, n, n);
    }
}

// One Vector worker per channel posts nonblocking writes. All workers own
// disjoint state rows, including those that posted communication. The next
// kernel sees both the full gather and the updated FP32 checkpoint.
extern "C" __global__ __vector__ void kimi_gather_commit(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                         __gm__ float *state, __gm__ half *u, __gm__ half *k,
                                                         __gm__ float *decay, __gm__ int32_t *accepted,
                                                         __gm__ uint64_t *links, __gm__ uint64_t *ctx, int rank,
                                                         int batch, int cut0, int cut1, int channels) {
    const int id = get_block_idx();
    const int workers = get_block_num();
    const int bytes = (batch / TP) * S * Hidden * sizeof(BF);
    if (id < channels) {
        kimi_pair::Sender sender;
        if (!sender.start(links, ctx, x, rank, TP, bytes, cut0, cut1, 156 * 1024, true, true))
            return;
        pipe_barrier(PIPE_ALL);
        update_rows<true>(state, u, k, decay, accepted, batch, id, workers);
        sender.finish();
    } else {
        own_copy(x, y, rank, bytes, id - channels, workers - channels);
        update_rows<true>(state, u, k, decay, accepted, batch, id, workers);
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_gather_commit(void *stream, uint8_t *x, uint8_t *y, float *state, half *u, half *k,
                                  float *decay, int32_t *accepted, uint64_t *links, uint64_t *ctx, int rank,
                                  int batch, int cut0, int cut1, int channels, int workers) {
    kimi_gather_commit<<<2 * workers, nullptr, stream>>>(x, y, state, u, k, decay, accepted, links, ctx, rank,
                                                         batch, cut0, cut1, channels);
}
