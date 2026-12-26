// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "block.hpp"

namespace cp {
constexpr int Channels = 3 * Width;
constexpr int Tail = 3;
// Keep the next DMA read independent of the current VF and the preceding write.
constexpr int ConvTile = 92;
constexpr int ConvSlots = 5;
constexpr int ConvSlotBytes = (2 * ConvTile + Tail + 4) * Dim * sizeof(BF);
static_assert(ConvSlots * ConvSlotBytes <= 248 * 1024);
// A gate tile needs one vector of FP32 inverse scales, even on the last tile.
constexpr int GateTile = 64;
constexpr int GateSlots = 5;
constexpr int GateSlotBytes = 3 * GateTile * Dim * sizeof(BF);
constexpr int GateScales = GateSlots * GateSlotBytes;
constexpr int GateWeights = GateScales + GateTile * sizeof(float);
static_assert(GateTile == 64 && GateWeights + Dim * sizeof(float) <= 248 * 1024);
__aicore__ inline void mix(__ubuf__ BF *x, __ubuf__ BF *taps, __ubuf__ BF *mixed, uint16_t rows) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one;
        vbr(one, 1.f);
#pragma unroll
        for (uint16_t side = 0; side < 2; ++side) {
            vector_f32 history[3], filter[4];
#pragma unroll
            for (uint16_t j = 0; j < 3; ++j) {
                vector_bf16 raw;
                vlds(raw, x, j * Dim + side * 64, UNPK_B16);
                vcvt(history[j], raw, all, PART_EVEN);
            }
#pragma unroll
            for (uint16_t j = 0; j < 4; ++j) {
                vector_bf16 raw;
                vlds(raw, taps, j * Dim + side * 64, UNPK_B16);
                vcvt(filter[j], raw, all, PART_EVEN);
            }
            // Share three preceding samples across four successive convolution windows.
            // Keep each window explicit so the unrolled lanes read distinct histories.
            constexpr uint16_t Window = 4;
            for (uint16_t g = 0; g < static_cast<uint16_t>(rows / Window); ++g) {
                uint16_t start = g * Window;
                vector_f32 sample[Window + 3];
#pragma unroll
                for (uint16_t j = 0; j < 3; ++j)
                    sample[j] = history[j];
#pragma unroll
                for (uint16_t j = 3; j < Window + 3; ++j) {
                    vector_bf16 raw;
                    vlds(raw, x, (start + j) * Dim + side * 64, UNPK_B16);
                    vcvt(sample[j], raw, all, PART_EVEN);
                }
#pragma unroll
                for (uint16_t j = 0; j < Window; ++j) {
                    vector_bf16 packed;
                    vector_f32 a, b, y;
                    vmul(a, sample[j], filter[0], all, MODE_ZEROING);
                    vmula(a, sample[j + 1], filter[1], all);
                    vmul(b, sample[j + 2], filter[2], all, MODE_ZEROING);
                    vmula(b, sample[j + 3], filter[3], all);
                    vadd(y, a, b, all, MODE_ZEROING);
                    vmuls(b, y, -1.f, all, MODE_ZEROING);
                    vexp(b, b, all, MODE_ZEROING);
                    vadd(b, b, one, all, MODE_ZEROING);
                    vdiv(y, y, b, all, MODE_ZEROING);
                    vcvt(packed, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vsts(packed, mixed, (start + j) * Dim + side * 64, PK_B32, all);
                }
#pragma unroll
                for (uint16_t j = 0; j < 3; ++j)
                    history[j] = sample[Window + j];
            }
            for (uint16_t t = rows / Window * Window; t < rows; ++t) {
                vector_bf16 raw, packed;
                vector_f32 cur, a, b, y;
                vlds(raw, x, (t + 3) * Dim + side * 64, UNPK_B16);
                vcvt(cur, raw, all, PART_EVEN);
                vmul(a, history[0], filter[0], all, MODE_ZEROING);
                vmula(a, history[1], filter[1], all);
                vmul(b, history[2], filter[2], all, MODE_ZEROING);
                vmula(b, cur, filter[3], all);
                vadd(y, a, b, all, MODE_ZEROING);
                vmuls(b, y, -1.f, all, MODE_ZEROING);
                vexp(b, b, all, MODE_ZEROING);
                vadd(b, b, one, all, MODE_ZEROING);
                vdiv(y, y, b, all, MODE_ZEROING);
                vcvt(packed, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(packed, mixed, t * Dim + side * 64, PK_B32, all);
                history[0] = history[1];
                history[1] = history[2];
                history[2] = cur;
            }
        }
    }
}

__aicore__ inline void gate_output(__ubuf__ BF *x, __ubuf__ BF *g, __ubuf__ float *norm, __ubuf__ BF *out,
                                   uint16_t n, float eps) {
    // Pack the 64 independent row sums into a single FP32 vector for sqrt and division.
    auto scales = ub<float>(GateScales);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 one, weight[2];
        vbr(one, 1.f);
#pragma unroll
        for (uint16_t j = 0; j < 2; ++j) {
            vector_bf16 r;
            vlds(weight[j], norm, j * 64, NORM);
            vcvt(r, weight[j], all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(weight[j], r, all, PART_EVEN);
        }
        auto first = pset_b32(PAT_VL1);
        // Initialize inactive lanes so partial tiles do not read stale data.
        vector_f32 zeros;
        vbr(zeros, 0.f);
        vsts(zeros, scales, 0, NORM_B32, all);
        mem_bar(VST_VST);
        for (uint16_t t = 0; t < n; ++t) {
            vector_bf16 a, b;
            vector_f32 part[2], sum;
            vlds(a, x, t * Dim, UNPK_B16);
            vlds(b, x, t * Dim + 64, UNPK_B16);
            vcvt(part[0], a, all, PART_EVEN);
            vcvt(part[1], b, all, PART_EVEN);
            vmul(sum, part[0], part[0], all, MODE_ZEROING);
            vmula(sum, part[1], part[1], all);
            vcadd(sum, sum, all, MODE_ZEROING);
            vsts(sum, scales, t, ONEPT_B32, first);
        }
        mem_bar(VST_VLD);
        vector_f32 scale;
        vlds(scale, scales, 0, NORM);
        vmuls(scale, scale, 1.f / Dim, all, MODE_ZEROING);
        vadds(scale, scale, eps, all, MODE_ZEROING);
        vsqrt(scale, scale, all, MODE_ZEROING);
        vdiv(scale, one, scale, all, MODE_ZEROING);
        vsts(scale, scales, 0, NORM_B32, all);
        mem_bar(VST_VLD);
        for (uint16_t t = 0; t < n; ++t) {
            vector_bf16 a, b;
            vector_f32 part[2], inv;
            vector_bf16 left[2], right[2], normed, sigmoid, unused, result;
            vlds(a, x, t * Dim, UNPK_B16);
            vlds(b, x, t * Dim + 64, UNPK_B16);
            vcvt(part[0], a, all, PART_EVEN);
            vcvt(part[1], b, all, PART_EVEN);
            vlds(inv, scales, t, BRC_B32);
#pragma unroll
            for (uint16_t j = 0; j < 2; ++j) {
                vector_bf16 gate;
                vector_f32 z, p;
                vlds(gate, g, t * Dim + j * 64, UNPK_B16);
                vcvt(z, gate, all, PART_EVEN);
                // Compute exp(0 - z) before the original FP32 division.
                vexpdif(z, zeros, z, all, PART_EVEN);
                vadd(z, z, one, all, MODE_ZEROING);
                vdiv(z, one, z, all, MODE_ZEROING);
                vmul(p, part[j], inv, all, MODE_ZEROING);
                vmul(p, p, weight[j], all, MODE_ZEROING);
                // Preserve the two BF16 inputs to the elementwise gate.
                vcvt(left[j], z, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(right[j], p, all, ROUND_R, RS_DISABLE, PART_EVEN);
            }
            vdintlv(sigmoid, unused, left[0], left[1]);
            vdintlv(normed, unused, right[0], right[1]);
            auto full = pset_b16(PAT_ALL);
            vmul(result, sigmoid, normed, full, MODE_ZEROING);
            vsts(result, out, t * Dim, NORM_B16, full);
        }
    }
}
} // namespace cp

// Each tile reads a three-row halo. Only the first tile uses the halo
// from the preceding rank. Only the last tile exports the next halo.
extern "C" __global__ __vector__ void kimi_short_conv(__gm__ BF *x, __gm__ BF *taps, __gm__ BF *previous,
                                                      __gm__ BF *q, __gm__ BF *k, __gm__ BF *v, __gm__ BF *next,
                                                      int tokens) {
    using namespace cp;
    int tasks = ((tokens + ConvTile - 1) / ConvTile) * 3 * Heads;
    for (int i = get_block_idx(); i < tasks; i += get_block_num()) {
        int start = i / (3 * Heads) * ConvTile;
        int channel = i % (3 * Heads);
        int h = channel % Heads;
        int n = tokens - start < ConvTile ? tokens - start : ConvTile;
        int slot = (i / get_block_num()) % ConvSlots;
        auto ev = static_cast<event_t>(slot);
        auto raw = ub<BF>(slot * ConvSlotBytes);
        auto weights = raw + (ConvTile + Tail) * Dim;
        auto output = weights + 4 * Dim;
        if (i >= ConvSlots * get_block_num())
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        load(weights, taps + channel * 4 * Dim, 1, 4 * Dim, 4 * Dim);
        if (start)
            load(raw, x + (start - Tail) * Channels + channel * Dim, n + Tail, Dim, Channels);
        else {
            load(raw, previous + channel * Dim, Tail, Dim, Channels);
            load(raw + Tail * Dim, x + channel * Dim, n, Dim, Channels);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        mix(raw, weights, output, n);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        auto dst = channel < Heads ? q : (channel < 2 * Heads ? k : v);
        store(dst + start * Width + h * Dim, output, n, Dim, Width);
        if (start + n == tokens)
            store(next + channel * Dim, raw + n * Dim, Tail, Dim, Channels);
        if (i + ConvSlots * get_block_num() < tasks)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" __global__ __vector__ void kimi_gate(__gm__ BF *x, __gm__ BF *gate, __gm__ float *norm, __gm__ BF *out,
                                                int tokens, float eps) {
    using namespace cp;
    auto gamma = ub<float>(GateWeights);
    load(gamma, norm, 1, Dim, Dim);
    int count = (tokens * Heads + GateTile - 1) / GateTile;
    for (int i = get_block_idx(); i < count; i += get_block_num()) {
        int start = i * GateTile;
        int n = tokens * Heads - start < GateTile ? tokens * Heads - start : GateTile;
        int slot = (i / get_block_num()) % GateSlots;
        auto ev = static_cast<event_t>(slot);
        auto input = ub<BF>(slot * GateSlotBytes);
        auto g = input + GateTile * Dim;
        auto y = g + GateTile * Dim;
        if (i >= GateSlots * get_block_num())
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        load(input, x + start * Dim, 1, n * Dim, n * Dim);
        load(g, gate + start * Dim, 1, n * Dim, n * Dim);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        gate_output(input, g, gamma, y, n, eps);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        store(out + start * Dim, y, 1, n * Dim, n * Dim);
        if (i + GateSlots * get_block_num() < count)
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" void run_conv(void *stream, BF *x, BF *taps, BF *previous, BF *q, BF *k, BF *v, BF *next, int tokens,
                         int workers) {
    int tasks = (tokens + cp::ConvTile - 1) / cp::ConvTile * 3 * cp::Heads;
    int blocks = tasks < workers * 2 ? tasks : workers * 2;
    kimi_short_conv<<<blocks, nullptr, stream>>>(x, taps, previous, q, k, v, next, tokens);
}
extern "C" void run_gate(void *stream, BF *x, BF *gate, float *norm, BF *out, int tokens, float eps, int workers) {
    int tasks = (tokens * cp::Heads + cp::GateTile - 1) / cp::GateTile;
    int blocks = tasks < workers * 2 ? tasks : workers * 2;
    kimi_gate<<<blocks, nullptr, stream>>>(x, gate, norm, out, tokens, eps);
}
