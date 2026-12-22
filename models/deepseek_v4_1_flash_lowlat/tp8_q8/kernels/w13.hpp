// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "core.hpp"
#include "ocp.hpp"
#if defined(W2_STAGE_SHARED) && defined(__DAV_CUBE__)
namespace fast::down {
__aicore__ inline void read_shared(bytes x, bytes sx, bytes w, bytes sw, int col);
__aicore__ inline void prime_scales(bytes w, int col, int slots, index_list ids, int jobs);
}
#endif

// Every job has 64 adjacent gate and up columns. Their K tiles stay in
// sequence on one core. The next panel starts at another L0C address.
namespace fast::up {
__aicore__ inline int selected(index_list ids, int slot) {
    return ids[slot];
}
constexpr int Rows = 8;
constexpr int ActRows = Rows;
constexpr int K = 5120, N = 128, H = 64, Panels = 5, StoragePanels = 5, Step = 256;
constexpr int Steps = K / Step, B = Step * N;
// Unpack multiple adjacent K panels per transfer. L0B still ping-pongs
// two 256x128 panels, with one ready/free event per group in L1.
constexpr int Group = W13_GROUP, Depth = Group == 4 ? 3 : 4;
constexpr int Chunk = Group * B, PerJob = Steps / Group;
static_assert(Steps % Group == 0 && Depth <= 4);
#ifdef W13_PACK_K
static_assert(PerJob == 5 && Group == 4 && Depth == 3 && B == 32768);
// Lane zero also computes SwiGLU. Give the leading K panels to lane one.
constexpr int LeadLane = 1;
#endif
constexpr int L1B = 0, L1A = Depth * Chunk, L1Sa = L1A + K * 16, L1Sb = L1Sa + 16 * K / 32;
constexpr int Raw = 0, Expand = Depth * Chunk / 4, Pair = Expand + Chunk;
#ifdef STACK_INDEXED_ENTRY
// Issue three event IDs for the compressed UB ring but place the
// expanded packets at 256 KiB and 0 in alternation. One MTE1 read
// and the next pair of MTE3 writes can then use different halves.
constexpr int WeightPages = 2;
static_assert(Depth == 3 && Chunk == 131072 && L1A == 384 * 1024);
__aicore__ inline int weight_page(int packet, int ring) {
    return ((packet & 1) ^ 1) * 2;
}
#else
constexpr int WeightPages = Depth;
__aicore__ inline int weight_page(int packet, int ring) {
    return ring;
}
#endif
constexpr int Hidden = Pair + 2 * 16 * N * 4, Data = Hidden + 16 * H * 4;
constexpr int Scale = Data + 16 * H, Max = Scale + 256, Inv = Max + 256, Table = Inv + 256;
static_assert(L1Sb + 2 * K * N / 32 <= 512 * 1024 && Table + 256 <= 248 * 1024);
#ifdef W13_HEAD_START
__aicore__ inline bool prefix_owner(int group, bool draft) {
    return group < (draft ? 9 : 27);
}
#endif
// Twin-tail jobs need four scale fragments and two activation stores.
// Move these to the high-numbered workers of an early full wave. If
// there is a short final wave these workers have the fewest jobs.
__aicore__ inline int work(int worker, int j, int used) {
    int logical = j * 32 + worker;
#ifdef W13_HEAD_START
    // Each two consecutive slots use four full panels apiece and one
    // joint tail. Complete slot 6 by worker 31, so the short-wave W2
    // release remains valid. An unpaired last slot has only five jobs.
    const int pair = logical / 9, col = logical % 9;
    const int tail = (pair == 3 || pair * 2 + 1 == used) ? 4 : 8;
    if (col == tail)
        return 4 * used + pair;
    return pair * 8 + col - int(col > tail);
#else
    // Seven complete experts use 28 whole panels and four paired tails.
    // The last paired tail also produces the eighth expert's last strip.
    // All 32 workers have at least two jobs at 15 active slots.
    if (used >= 15 && used < 29) {
        if (logical < 28)
            return logical;
        if (logical < 32)
            return 4 * used + logical - 28;
        return logical < 4 * used + 4 ? logical - 4 : logical;
    }
    // Cover both panels of each twin tail during the first 63 jobs,
    // so the first 14 experts are complete after two full waves.
    if (used >= 29) {
        if (logical < 63) {
            int pair = logical / 9, index = logical % 9;
            return index == 8 ? used * 4 + pair : pair * 8 + index;
        }
        return logical < used * 4 + 7 ? logical - 7 : logical;
    }
    return logical;
#endif
}
#ifdef W2_WAVE_RELEASE
// Release up to four full W13 waves while every worker still owns
// another job. Wave three ends inside an expert pair. Its twin tail
// is not available yet, so only the first twenty slots can be used.
__aicore__ inline int completed_waves(int used) {
    return used >= 36 ? 4 : used >= 29 ? 3 : used >= 22 ? 2 : used >= 15 ? 1 : 0;
}
__aicore__ inline int early_slots(int used) {
    return used >= 36 ? 28 : used >= 29 ? 20 : used >= 22 ? 14 : used >= 15 ? 7 : 0;
}
#endif
#ifdef __DAV_CUBE__
#ifdef OVERLAP_SCALES
template <bool initial> __aicore__ inline int scale_expert(index_list route, int index) {
    // The before-scan path observes the raw top-k outputs through the
    // bypass load. The compact route uses the normal list invalidation.
    if constexpr (initial)
        return (int)ld_dev((__gm__ uint32_t *)(route + index), 0);
    return route[index];
}
template <bool initial = false>
__aicore__ inline void prefetch_scales(bytes sw, int worker, int job, index_list route, int used) {
    const int phase = job & 1;
    const int col = work(worker, job, used);
    const int sf = L1Sb + phase * (K * N / 32);
    if (job >= 2)
        take<PIPE_MTE1, PIPE_MTE2>(phase);
    if (col < used * 4) {
        const int expert = scale_expert<initial>(route, col / 4);
        to_l1(sf, sw + (expert * 5 + col % 4) * (K * N / 32), K * N / 32);
    } else {
        constexpr int Q = K * N / 128;
        int offset = (col - used * 4) * 2;
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int expert = scale_expert<initial>(route, offset + u < used ? offset + u : offset);
            auto code = sw + (expert * 5 + 4) * (K * N / 32);
            to_l1(sf + u * Q, code, Q);
            to_l1(sf + (u + 2) * Q, code + 2 * Q, Q);
        }
    }
    signal<PIPE_MTE2, PIPE_MTE1>(phase);
}
#endif
#ifdef W13_HEAD_START
// Full packets arrive as two independent 64 KiB halves. The tail of
// an expert pair still interleaves both producers in every K panel.
__aicore__ inline void wait_half(int ring, int sub, bool twin) {
    if (!sub)
        wait_intra_block(PIPE_MTE1, ring + 16 * LeadLane);
    if (sub == (twin ? 0 : 2))
        wait_intra_block(PIPE_MTE1, ring + 16 * (1 - LeadLane));
}
// The first six target slots (three in the draft) are distinct even
// before compaction. Start only work whose mapping is final. Packets
// zero and one always have successors in the three-page ring, even if
// this group has just one job. Packet two needs a second job.
constexpr int Primed = Depth;
static_assert(Group == 4 && Depth == 3 && PerJob == 5);
__aicore__ inline void begin_projection(int worker) {
    const bool twin = worker % 9 == 8;
    take<PIPE_MTE2, PIPE_MTE1>(0);
#pragma unroll
    for (int k = 0; k < Primed * Group; ++k) {
        const int p = k & 1, b = p * B, ring = k / Group, sub = k % Group;
        if (k >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        if (k == 2 * Group)
            a_packets<Step, Group>(k * Step * 16, L1A + k * Step * 16, L1Sa + k * (Step / 2));
        load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)(uint64_t)L1Sb, 0, k * (Step / 64), N / 16, Step / 64,
                           K / 64, Step / 64);
        wait_half(ring, sub, twin);
        load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b,
                        (__cbuf__ int8_t *)(uint64_t)(L1B + weight_page(ring, ring) * Chunk + sub * B),
                        0, 0, N / 16, Step / 32, N / 16, N / 16, false);
        if (sub + 1 == Group && ring + WeightPages < PerJob)
            send2<PIPE_MTE1>(ring);
        order<PIPE_MTE1, PIPE_M>(p);
        dot<Step, N>(0, k * Step * 16, b, k == 0);
        signal<PIPE_M, PIPE_MTE1>(p);
    }
}
#endif
template <bool routed = false>
__aicore__ inline void project(bytes x, bytes sx, bytes sw, int block_id, int jobs,
                               index_list route = nullptr, int used = 0
#ifdef W13_EARLY_SCALES
                               ,
                               bool first_ready = false
#endif
#ifdef W2_STAGE_SHARED
                               ,
                               args_t layer = nullptr
#endif
) {
    SetLoop3Para();
#ifndef STACK_UP_READY
    if constexpr (routed)
        nd_to_l1<K>(L1A, x);
    else
        to_l1(L1A, x, K * 16);
    to_l1(L1Sa, sx, K / 2);
#endif
#ifdef OVERLAP_SCALES
    // In the three-page layout only another job reuses page 2.
    // With two pages the first job already consumes all three credits.
    if (WeightPages == 3 && first_ready && jobs > 1)
        send2<PIPE_MTE1>(2);
    if (!first_ready && jobs)
        prefetch_scales(sw, block_id, 0, route, used);
#endif
    for (int job = 0; job < jobs; ++job) {
        int phase = job % 2;
#ifdef OVERLAP_SCALES
        if (job + 1 < jobs)
            prefetch_scales(sw, block_id, job + 1, route, used);
        else if constexpr (routed) {
            // The last job uses one MX bank. MTE1 has read the
            // other bank for the last time, so W2 may claim it.
            order<PIPE_MTE1, PIPE_MTE2>(4);
            down::prime_scales(arg(layer, 5), block_id, used, route, jobs);
        }
        const int sf = L1Sb + phase * (K * N / 32), c = phase * 16 * N * 4;
        if (job || !first_ready)
            take<PIPE_MTE2, PIPE_MTE1>(phase);
#else
        int col = work(block_id, job, used);
        bool tail = col >= 4 * used;
        int offset = (col - 4 * used) * 2;
        if (!tail)
            col = selected(route, col / 4) * 5 + col % 4;
        int sf = L1Sb + phase * (K * N / 32);
        int c = phase * 16 * N * 4;
        if (job >= 2)
            take<PIPE_MTE1, PIPE_MTE2>(phase);
        if (tail) {
            constexpr int Q = K * N / 128;
            for (int u = 0; u < 2; u++) {
                auto code =
                    sw + (selected(route, offset + u < used ? offset + u : offset) * 5 + 4) * (K * N / 32);
                to_l1(sf + u * Q, code, Q);
                to_l1(sf + (u + 2) * Q, code + 2 * Q, Q);
            }
        } else
            to_l1(sf, sw + col * (K * N / 32), K * N / 32);
        order<PIPE_MTE2, PIPE_MTE1>();
#endif
        if (job >= 2)
            take<PIPE_FIX, PIPE_M>(phase);
#ifdef W13_SEGMENTS
        static_assert(Group == 4 && Steps == 20 && Depth == 3);
        const bool twin = work(block_id, job, used) >= 4 * used;
        // Five independently released L1 packets. Each contains four
        // MADs with a fixed alternation of the two L0 banks.
        const int start = (!job && first_ready) ? Primed : 0;
#pragma unroll 1
        for (int group = start; group < PerJob; ++group) {
            const int idx = (job * PerJob + group) % Depth;
#pragma unroll
            for (int sub = 0; sub < Group; ++sub) {
                const int k = group * Group + sub, p = sub & 1;
#else
        for (int k = 0; k < Steps; k++) {
            int idx = (job * PerJob + k / Group) % Depth, p = k % 2, sub = k % Group;
#endif
                int b = p * B;
                if (job > 0 || k >= 2)
                    take<PIPE_M, PIPE_MTE1>(p);
#ifdef W13_KEEP_A
                static_assert(Group == 4 && Step == 256 && K == 5120);
                // L0A packets 0,1 are invariant. Packet 4 can reuse the
                // footprint of packet 2 after the wait for MAD 14 above.
                // Each load includes all four adjacent K panels and scales.
                int a = (k >= 16 ? k - 8 : k) * Step * 16;
                if (!sub && k >= 8)
                    a_packets<Step, 4>(a, L1A + k * Step * 16, L1Sa + k * (Step / 2));
                if constexpr (routed) {
                    // Packet 3 has now copied K=3072..4095 into L0A.
                    // Only K=4096..5119 remains live in L1. The first 64 KiB
                    // can receive the shared W2 operands during eight MADs.
                    if (!sub && k == 12 && job + 1 == jobs) {
                        order<PIPE_MTE1, PIPE_MTE2>(7);
                        down::read_shared(arg(layer, 9), arg(layer, 10), arg(layer, 11), arg(layer, 12),
                                          block_id);
                    }
                }
#else
            int a = p * Step * 16;
            a_panel<Step>(a, L1A + k * Step * 16, L1Sa + k * (Step / 2));
#endif
                load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)(uint64_t)sf, 0, k * (Step / 64), N / 16,
                                   Step / 64, K / 64, Step / 64);
#ifdef W13_PACK_K
                wait_half(idx, sub, twin);
#else
                if (sub == 0)
                    recv2<PIPE_MTE1>(idx);
#endif
                load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b,
                                (__cbuf__ int8_t *)(uint64_t)(
                                    L1B + weight_page(job * PerJob + k / Group, idx) * Chunk + sub * B),
                                0, 0, N / 16,
                                Step / 32, N / 16, N / 16, false);
                if (sub == Group - 1 && (job + 1 < jobs || k + WeightPages * Group < Steps))
                    send2<PIPE_MTE1>(idx);
                order<PIPE_MTE1, PIPE_M>(p);
                dot<Step, N>(c, a, b, k == 0);
                if (job + 1 < jobs || k + 2 < Steps)
                    signal<PIPE_M, PIPE_MTE1>(p);
            }
#ifdef W13_SEGMENTS
        }
#endif
        if (job + 2 < jobs)
            signal<PIPE_MTE1, PIPE_MTE2>(phase);
        // Lane zero has already published the preceding activation.
        // Release that prefix before the current job retires its FIX.
#ifdef W2_WAVE_RELEASE
        if (used >= 15 && job == completed_waves(used)) {
#else
        if ((used >= 29 && job == 2) || (used >= 15 && used < 29 && job == 1)) {
#endif
            wait_intra_block(PIPE_FIX, 11);
            ffts_cross_core_sync(PIPE_FIX, (13u << 8) | 1u);
        }
        order<PIPE_M, PIPE_FIX>();
        const int tag = 8 + phase;
        if (job >= 2)
            wait_intra_block(PIPE_FIX, tag);
        const int address = Pair + phase * 16 * N * 4;
#ifdef BOUND_LAYER_VIEWS
        // One lane computes SwiGLU. Round both projections to BF16
        // in the single-destination FIX transfer before activation.
        pto_copy_matrix_cc_to_ub((__ubuf__ bfloat16_t *)(uint64_t)address, (__cc__ float *)(uint64_t)c, 0, N,
                                 Rows, N, 16, 0, false, 0, 0, QuantMode_t::F322BF16, 0, false, true, 0, 0,
                                 false, false, 0, false, false, false, false, false, false);
#else
        give_result<N, Rows, 0>(address, c);
#endif
        set_intra_block(PIPE_FIX, tag);
        if (job + 2 < jobs)
            signal<PIPE_FIX, PIPE_M>(phase);
    }
    if (jobs) {
        send2<PIPE_FIX>(12);
#ifndef STACK_OPEN_SHARED
        recv2<PIPE_S>(13);
#endif
    }
}
#endif
#ifdef __DAV_VEC__
#ifdef W13_PACK_K
__aicore__ inline void transfer_half(int ring, int lane, int from) {
    const int target = L1B + ring * Chunk + (lane ^ LeadLane) * (Chunk / 2);
    copy_ubuf_to_cbuf((block)(uint64_t)target, (row)(uint64_t)from, 0, 1, Chunk / 64, 0, 0);
}
#endif
#ifdef W13_HEAD_START
// The first row contains K distinct experts and therefore fixes the
// first K slots before the global deduplication scan. Read nothing for
// a partially known pair. Raw pages are local to the two siblings.
constexpr int EarlyChunks = 3;
static_assert(EarlyChunks <= Depth && Chunk == 131072 && PerJob == 5);
__aicore__ inline void begin_weights(bytes w, index_list first, int group, int lane) {
    const int pair = group / 9, index = group % 9;
    const bool twin = index == 8;
    const int slot = pair * 2 + (twin ? lane : index / 4);
    const int expert = (int)ld_dev((__gm__ uint32_t *)(first + slot), 0);
    const int col = expert * 5 + (twin ? 4 : index % 4);
    const int slice = twin ? 0 : (lane ^ LeadLane);
    const int offset = (col * 2 + slice) * PerJob * (Chunk / 4);
    static_assert(EarlyChunks == Depth && Depth == 3 && Group == 4);
    // Both siblings have seen their own Cube's gate completion. L1B
    // ends before the W13 activation. No Cube can reuse this first
    // ring page before the normal MTE1 -> MTE3 release on event 0.
    to_ub(Raw, w + offset, Chunk / 4, ROUTED_READ_HINT);
    signal<PIPE_MTE2, PIPE_V>(0);
    to_ub(Raw + Chunk / 4, w + offset + Chunk / 4, Chunk / 2, ROUTED_READ_HINT);
    make_lut((row)Table);
    take<PIPE_MTE2, PIPE_V>(0);
    unpack<Chunk / 2>((row)Raw, (row)Table, (row)Expand);
    signal<PIPE_V, PIPE_MTE2>(0);
    order<PIPE_V, PIPE_MTE3>();
    if (twin)
        copy_ubuf_to_cbuf((block)(uint64_t)(L1B + weight_page(0, 0) * Chunk + lane * 1024),
                          (row)Expand, 0, Group * 16, 32, 0, 32);
    else
        transfer_half(weight_page(0, 0), lane, Expand);
    set_intra_block(PIPE_MTE3, 0);
    signal<PIPE_MTE3, PIPE_V>(0);
    // Once the original second DMA has finished its 64 KiB read, it
    // also covers the raw input of packet two. Keep that input in UB.
    order<PIPE_MTE2, PIPE_V>(1);
    unpack<Chunk / 2>((row)(Raw + Chunk / 4), (row)Table, (row)(Expand + Chunk / 2));
    signal<PIPE_V, PIPE_MTE2>(1);
    order<PIPE_V, PIPE_MTE3>(1);
    if (twin)
        copy_ubuf_to_cbuf((block)(uint64_t)(L1B + weight_page(1, 1) * Chunk + lane * 1024),
                          (row)(Expand + Chunk / 2), 0, Group * 16, 32, 0, 32);
    else
        transfer_half(weight_page(1, 1), lane, Expand + Chunk / 2);
    set_intra_block(PIPE_MTE3, 1);
    signal<PIPE_MTE3, PIPE_V>(1);
    // Packet two was part of packet one's 64 KiB transfer. Consume
    // it now, before reusing the first raw pages or reading coefficients.
    take<PIPE_MTE3, PIPE_V>(0);
    unpack<Chunk / 2>((row)(Raw + Chunk / 2), (row)Table, (row)Expand);
    signal<PIPE_V, PIPE_MTE2>(2);
    order<PIPE_V, PIPE_MTE3>(2);
    if constexpr (WeightPages == 2)
        wait_intra_block(PIPE_MTE3, 0);
    if (twin)
        copy_ubuf_to_cbuf((block)(uint64_t)(L1B + weight_page(2, 2) * Chunk + lane * 1024),
                          (row)Expand, 0, Group * 16, 32, 0, 32);
    else
        transfer_half(weight_page(2, 2), lane, Expand);
    set_intra_block(PIPE_MTE3, 2);
    signal<PIPE_MTE3, PIPE_V>(0);
    // The raw pages of both expanded packets can already serve the
    // end of the same 5120-channel job. No later expert ID is needed.
    take<PIPE_V, PIPE_MTE2>(0);
    take<PIPE_V, PIPE_MTE2>(1);
    to_ub(Raw, w + offset + 3 * (Chunk / 4), Chunk / 2, ROUTED_READ_HINT);
}
#endif
__aicore__ inline void swiglu(__ubuf__ float *pair, __ubuf__ float *hid, int slot0 = 0, int slot1 = 0) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_f32 one;
        vbr(one, 1.0f);
        vector_s32 packed_rows, row_ids;
        vbr(packed_rows, 0);
        vci(row_ids, 0, INC_ORDER);
#ifdef BOUND_LAYER_VIEWS
        // Keep the producer loop explicit. Folding the one full group
        // into a single straight-line VF changes CCEC scheduling.
        constexpr int Bundle = 8;
        static_assert(ActRows == Bundle);
        // One exponent for every 32 BF16-rounded activations.
        // Keep the eight rows resident until all 16 peaks are ready.
        auto low = pset_b32(PAT_VL32);
        MaskReg high;
        pnot(high, low, p);
        vector_u32 half_offset, high_index;
        vshrs(half_offset, (vector_u32 &)row_ids, (uint16_t)5, p, MODE_ZEROING);
        vshls(half_offset, half_offset, (uint16_t)3, p, MODE_ZEROING);
        vadds(high_index, (vector_u32 &)row_ids, (uint32_t)Bundle, p, MODE_ZEROING);
#else
        constexpr int Bundle = 1;
#endif
        for (uint16_t base = 0; base < ActRows; base += Bundle) {
#ifdef BOUND_LAYER_VIEWS
            vector_f32 activations[Bundle], peaks[Bundle], unused;
#endif
#pragma unroll
            for (uint16_t j = 0; j < Bundle; ++j) {
                uint16_t r = base + j;
                vector_f32 g, u, neg, den, h;
                vector_bf16 gate, up;
#ifdef BOUND_LAYER_VIEWS
                vlds(gate, (__ubuf__ bfloat16_t *)pair, r * N, UNPK_B16);
                vlds(up, (__ubuf__ bfloat16_t *)pair, r * N + N / 2, UNPK_B16);
#else
                vlds(g, pair, r * N, NORM);
                vlds(u, pair, r * N + N / 2, NORM);
                vcvt(gate, g, p, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(up, u, p, ROUND_R, RS_DISABLE, PART_EVEN);
#endif
                vcvt(g, gate, p, PART_EVEN);
                vcvt(u, up, p, PART_EVEN);
                vmins(g, g, 10.0f, p, MODE_ZEROING);
                vmins(u, u, 10.0f, p, MODE_ZEROING);
                vmaxs(u, u, -10.0f, p, MODE_ZEROING);
                vmuls(neg, g, -1.0f, p, MODE_ZEROING);
                vexp(den, neg, p, MODE_ZEROING);
                vadd(den, den, one, p, MODE_ZEROING);
                vdiv(den, one, den, p, MODE_ZEROING);
                vmul(h, g, den, p, MODE_ZEROING);
                vmul(h, h, u, p, MODE_ZEROING);
                // Each half can belong to a different expert. The coefficients
                // are already zero on rows that did not choose that expert.
                vector_f32 lo, hi, prob;
                vlds(lo, hid, slot0 * 16 + r, BRC_B32);
                vlds(hi, hid, slot1 * 16 + r, BRC_B32);
                vsel(prob, lo, hi, pset_b32(PAT_VL32));
                vmul(h, h, prob, p, MODE_ZEROING);
                vector_bf16 rounded;
                vcvt(rounded, h, p, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(h, rounded, p, PART_EVEN);
#ifdef BOUND_LAYER_VIEWS
                activations[j] = h;
                vector_f32 magnitude, lower_peak, upper_peak;
                vabs(magnitude, h, p, MODE_ZEROING);
                vcmax(lower_peak, magnitude, low, MODE_ZEROING);
                vcmax(upper_peak, magnitude, high, MODE_ZEROING);
                vintlv(peaks[j], unused, lower_peak, upper_peak);
#else
                QUANT_TWO_GROUPS(h, (row)Data, (row)Scale, r)
#endif
            }
#ifdef BOUND_LAYER_VIEWS
            // Each pair starts as [lower peak, upper peak]. Interleaving
            // by strides 4, 2 and 1 leaves all eight lower peaks first,
            // followed by the eight upper peaks in the same row order.
            vintlv(peaks[0], unused, peaks[0], peaks[4]);
            vintlv(peaks[1], unused, peaks[1], peaks[5]);
            vintlv(peaks[2], unused, peaks[2], peaks[6]);
            vintlv(peaks[3], unused, peaks[3], peaks[7]);
            vintlv(peaks[0], unused, peaks[0], peaks[2]);
            vintlv(peaks[1], unused, peaks[1], peaks[3]);
            vintlv(peaks[0], unused, peaks[0], peaks[1]);
            vector_s32 codes, bias, inverse;
            MX_CODE(codes, peaks[0], p)
            vbr(bias, 254);
            vsub(inverse, bias, codes, p, MODE_ZEROING);
            vshls(inverse, inverse, (uint16_t)23, p, MODE_ZEROING);
#pragma unroll
            for (uint16_t j = 0; j < Bundle; ++j) {
                vector_u32 index;
                vector_f32 factor, v;
                vector_f8e4m3 q;
                vadds(index, half_offset, (uint32_t)j, p, MODE_ZEROING);
                vselr((vector_u32 &)factor, (vector_u32 &)inverse, index);
                vmul(v, activations[j], factor, p, MODE_ZEROING);
                vmins(v, v, 448.f, p, MODE_ZEROING);
                vmaxs(v, v, -448.f, p, MODE_ZEROING);
                vcvt(q, v, p, ROUND_R, RS_ENABLE, PART_P0);
                vsts((vector_u8 &)q, (row)Data, 64 * (base + j), PK4_B32, p);
            }
            vector_u32 hi, word;
            vselr(hi, (vector_u32 &)codes, high_index);
            vshls(hi, hi, (uint16_t)8, p, MODE_ZEROING);
            vor(word, hi, (vector_u32 &)codes, p, MODE_ZEROING);
            // Place each packed exponent pair in its own row. Leave
            // the eight unused rows of the scale tile zero.
            vector_s32 local;
            vector_u32 out;
            vadds(local, row_ids, -(int32_t)base, p, MODE_ZEROING);
            MaskReg select;
            vcmps_lt(select, (vector_u32 &)local, (uint32_t)Bundle, p);
            vselr(out, word, (vector_u32 &)local);
            vsel(packed_rows, (vector_s32 &)out, packed_rows, select);
#endif
        }
        vsts((vector_u16 &)packed_rows, (__ubuf__ uint16_t *)Scale, 0, PK_B32, pset_b32(PAT_VL16));
        // One vector can hold the valid tail of two different experts.
        // Each half goes to its own packed scale tile, followed by zeros.
        vector_u32 mask, lower, upper;
        vbr(mask, 255U);
        vand(lower, (vector_u32 &)packed_rows, mask, p, MODE_ZEROING);
        vshrs(upper, (vector_u32 &)packed_rows, (uint16_t)8, p, MODE_ZEROING);
        // Padded MX group has a zero payload and exponent 105 (-22).
        vadds(lower, lower, (uint32_t)(105 << 8), p, MODE_ZEROING);
        vadds(upper, upper, (uint32_t)(105 << 8), p, MODE_ZEROING);
        vsts((vector_u16 &)lower, (__ubuf__ uint16_t *)(Scale + 32), 0, PK_B32, pset_b32(PAT_VL16));
        vsts((vector_u16 &)upper, (__ubuf__ uint16_t *)(Scale + 64), 0, PK_B32, pset_b32(PAT_VL16));
        vector_u8 blank;
        vbr(blank, (uint8_t)0);
        vsts(blank, (row)Max, 0, NORM_B8, pset_b8(PAT_ALL));
    }
}

__aicore__ inline void quantize() {
    Tile<TileType::Vec, float, 16, H> x;
    Tile<TileType::Vec, int8_t, 16, H> q;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> e;
    Tile<TileType::Vec, float, 1, 32> mx;
    Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 32> scale;
    TASSIGN(x, (uint64_t)Hidden);
    TASSIGN(q, (uint64_t)Data);
    TASSIGN(mx, (uint64_t)Max);
    TASSIGN(e, (uint64_t)Scale);
    TASSIGN(scale, (uint64_t)Inv);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(q, x, &e, &mx, &scale);
}
__aicore__ inline void activate(int job, int jobs, int id, bytes y, bytes sy, int used = 0, int lane = 0) {
    int phase = job % 2;
    constexpr int row0 = 0;
    if (job)
        take<PIPE_MTE3, PIPE_V>(4);
    wait_intra_block(PIPE_V, 8 + phase);
    int start = id < 4 * used ? id / 4 : (id - 4 * used) * 2;
    int next = id >= 4 * used && start + 1 < used ? start + 1 : start;
    swiglu((__ubuf__ float *)(uint64_t)(Pair + phase * 16 * N * 4), (__ubuf__ float *)Hidden + row0, start,
           next);
    if (job + 2 < jobs)
        set_intra_block(PIPE_V, 8 + phase);
    order<PIPE_V, PIPE_MTE3>(4);
#ifdef W2_ROW_INPUT
    // The private W13/W2 interface has one dense eight-row rectangle
    // at the front of each sixteen-row allocation. Only W2 consumes it.
    constexpr int Stride = 320, SlotBytes = 16 * Stride;
    static_assert(Rows == 8 && H == 64 && Panels == 5);
    if (id >= 4 * used) {
        const int first = (id - 4 * used) * 2;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (first + i < used) {
                const int slot = first + i;
                auto dst = y + slot * SlotBytes + 256;
                copy_ubuf_to_gm_align_v2(dst, (row)(uint64_t)(Data + 32 * i), 0, ActRows, 32, 0, Stride, 64);
                to_gm(dst + 32, Max, ActRows, 32, Stride);
                to_gm(sy + (slot * 5 + 4) * 32, Scale + 32 + 32 * i, 1, ActRows * 2, ActRows * 2);
            }
    } else {
        to_gm(y + (id / 4) * SlotBytes + (id % 4) * H, Data, ActRows, H, Stride);
        to_gm(sy + ((id / 4) * 5 + id % 4) * 32, Scale, 1, ActRows * 2, ActRows * 2);
    }
#else
    if (id >= 4 * used) {
        int first = (id - 4 * used) * 2;
        for (int i = 0; i < 2; ++i)
            if (first + i < used) {
                int col = (first + i) * 5 + 4;
                auto dst = y + col * 16 * H;
                copy_ubuf_to_gm_align_v2(dst, (row)(uint64_t)(Data + 32 * i), 0, ActRows, 32, 0, 32, 64);
                to_gm(dst + 512, Max, 1, ActRows * 32, ActRows * 32);
                to_gm(sy + col * 32, Scale + 32 + 32 * i, 1, ActRows * 2, ActRows * 2);
            }
    } else {
        id = (id / 4) * 5 + id % 4;
        copy_ubuf_to_gm_align_v2(y + id * 16 * H, (row)Data, 0, ActRows, 32, 0, 32, 64);
        copy_ubuf_to_gm_align_v2(y + id * 16 * H + 512, (row)(Data + 32), 0, ActRows, 32, 0, 32, 64);
        to_gm(sy + id * 32, Scale, 1, ActRows * 2, ActRows * 2);
    }
#endif
    if (job + 1 < jobs)
        signal<PIPE_MTE3, PIPE_V>(4);
}
#ifdef W2_SEED_PAIR
// The last W13 activation uses Pair, Hidden and Data above both
// expansion buffers. Reclaim buffer zero as two independent W2 tiles
// during the final W13 FIX. Each W2 lane owns 45 live fractals.
// At 15 active slots every group has a W13 job and both packed
// W2 inputs. Smaller waves keep the ordinary W2 publication path.
constexpr int FirstPush = 15;
constexpr int DownPiece = 288 * 160 / 2, DownPitch = DownPiece + 32 * 160;
static_assert(DownPiece + DownPitch == 320 * 160 && DownPiece + DownPitch <= Chunk / 2);
__aicore__ inline void seed_down(int lane, bool send) {
    static_assert(Expand == 6 * 16384 && Depth == 3 && PerJob == 5);
    take<PIPE_MTE3, PIPE_V>(7);
    // Keep the zero strip contiguous with the second sibling's bytes.
    // The other predecoded input starts just beyond that strip.
    if (send && lane) {
        __VEC_SCOPE__ {
            vector_u8 z;
            auto mask = pset_b8(PAT_ALL);
            vbr(z, (uint8_t)0);
            for (uint16_t i = 0; i < 20; ++i)
                vsts(z, (row)(Expand + DownPiece), i * 256, NORM_B8, mask);
        }
    }
    take<PIPE_MTE2, PIPE_V>(7);
    unpack<DownPiece>((row)Raw, (row)Table, (row)Expand);
    if (send) {
        // FIX 12 follows the last W13 read of the full L1 B ring.
        // Post tag zero on the same pipe as the payload and zero tail.
        wait_intra_block(PIPE_MTE3, 12);
        order<PIPE_V, PIPE_MTE3>(3);
        copy_ubuf_to_cbuf((block)(uint64_t)(lane * DownPiece), (row)Expand, 0, 1,
                          (lane ? DownPitch : DownPiece) / 32, 0, 0);
        set_intra_block(PIPE_MTE3, 0);
    }
    unpack<DownPiece>((row)(Raw + 16384), (row)Table, (row)(Expand + DownPitch));
}
#endif
template <bool routed = false>
__aicore__ inline void present(bytes w, bytes lut, bytes y, bytes sy, int block_id, int lane, int jobs,
                               index_list route = nullptr, index_list ready = nullptr, int used = 0,
                               bytes coeff = nullptr, bytes next_weight = nullptr
#ifdef W13_HEAD_START
                               ,
                               bool early = false
#endif
) {
    const int tiles = jobs * PerJob;
    if (!jobs)
        return;
    const bool launches = !lane;
    static_assert(Data - Hidden >= 48 * 64);
    if (launches)
        to_ub(Hidden, coeff, used * 64);
#ifdef W13_HEAD_START
    if (!early)
        make_lut((row)Table);
#else
    if constexpr (routed)
        make_lut((row)Table);
    else
        to_ub(Table, lut, 256);
#endif
    signal<PIPE_MTE2, PIPE_V>(5);
    constexpr int Lead = Depth - 1;
    int col = 0;
    int slice = 0;
#ifdef W13_CURSOR
    // The reader is two packets ahead of the unpacker. Keep the last
    // two logical job IDs, including the tail of the last job, so the
    // consumer never needs a second route lookup or division by five.
    static_assert(Depth == 3 && Lead == 2 && PerJob == 5);
    int next_ring = 0, next_packet = 0, next_job = 0, issued = 0, prior = 0, base = 0;
#endif
    for (int t = 0; t < tiles + Lead; ++t) {
#ifdef W13_CURSOR
        const int packet = next_packet, cursor = next_ring, read_job = next_job;
        next_ring = cursor == 2 ? 0 : cursor + 1;
        next_packet = packet == 4 ? 0 : packet + 1;
        next_job += packet == 4;
        if (!packet)
            prior = issued;
#endif
        if (t < tiles) {
#ifdef W13_CURSOR
            const int ring = cursor;
            if (!packet) {
                issued = work(block_id, read_job, used);
                col = issued;
#else
            int ring = t % Depth;
            if (t % PerJob == 0) {
                col = work(block_id, t / PerJob, used);
#endif
                if (col < 4 * used) {
                    col = selected(route, col / 4) * 5 + col % 4;
#ifdef W13_PACK_K
                    slice = lane ^ LeadLane;
#else
                    slice = lane;
#endif
                } else {
                    int off = (col - 4 * used) * 2;
                    col = selected(route, off + lane < used ? off + lane : off) * 5 + 4;
                    slice = 0;
                }
#ifdef W13_CURSOR
                base = (col * 2 + slice) * PerJob * (Chunk / 4);
#endif
            }
#ifndef W13_CURSOR
            int packet = t % PerJob;
#endif
#ifdef W13_HEAD_START
            if (t >= Depth && (!early || t >= PerJob))
                take<PIPE_V, PIPE_MTE2>(ring);
#else
            if (t >= Depth)
                take<PIPE_V, PIPE_MTE2>(ring);
#endif
#ifdef W13_CURSOR
            int offset = base + packet * (Chunk / 4);
#else
            int offset = ((col * 2 + slice) * PerJob + packet) * (Chunk / 4);
#endif
#ifdef W13_HEAD_START
            if (!early || t >= PerJob)
                to_ub(Raw + ring * Chunk / 4, w + offset, Chunk / 4, ROUTED_READ_HINT);
            if (!early || t >= EarlyChunks)
                signal<PIPE_MTE2, PIPE_V>(ring);
#else
            to_ub(Raw + ring * Chunk / 4, w + offset, Chunk / 4, ROUTED_READ_HINT);
            signal<PIPE_MTE2, PIPE_V>(ring);
#endif
        }
        if (t == 0)
            take<PIPE_MTE2, PIPE_V>(5);
        if (t >= Lead) {
#ifdef W13_CURSOR
            const int k = t - Lead, ring = next_ring, buf = k & 1;
#else
            int k = t - Lead, ring = k % Depth, buf = k % 2;
#endif
#ifdef W13_HEAD_START
            if (early && k < 2)
                continue;
            if (early && k == 2) {
                if (jobs == 1) {
                    // A single job's third raw page feeds W2 slots
                    // four and five. Consume the unused refill credit.
                    take<PIPE_V, PIPE_MTE2>(2);
                    constexpr int bytes_per_lane = 288 * 160 / 4;
#pragma unroll
                    for (int slot = 4; slot <= 5; ++slot)
                        if (slot < used) {
                            const int expert = route[slot];
                            const int offset =
                                (expert * 32 + block_id) * (320 * 160 / 2) + lane * bytes_per_lane;
                            to_ub(Raw + slot * 16384, next_weight + offset, bytes_per_lane, ROUTED_READ_HINT);
                        }
                }
                continue;
            }
#endif
            int dst = Expand + buf * Chunk / 2;
            take<PIPE_MTE2, PIPE_V>(ring);
            if (k >= 2)
                take<PIPE_MTE3, PIPE_V>(buf);
            unpack<Chunk / 2>((row)(Raw + ring * Chunk / 4), (row)Table, (row)dst);
            if (k + Depth < tiles)
                signal<PIPE_V, PIPE_MTE2>(ring);
#ifdef PREFETCH_W2_AT_TAIL
            // An expired 32 KiB W13 slot is exactly two 16 KiB W2 slots.
            // Keep it disjoint from both expanded inputs, the result pair
            // and the final activation. Only these last three input slots
            // are shared. The completion fence precedes the new consumer.
            else if constexpr (routed) {
                static_assert(Depth == 3 && Chunk / 4 == 32768 && DOWN_DEPTH == 6);
                order<PIPE_V, PIPE_MTE2>(ring);
                constexpr int bytes_per_lane = 288 * 160 / 4;
#pragma unroll
                for (int group = 0; group < 2; ++group) {
                    int slot = 2 * ring + group;
                    if (slot < used) {
                        int expert = route[slot];
                        int offset = (expert * 32 + block_id) * (320 * 160 / 2) + lane * bytes_per_lane;
                        to_ub(Raw + slot * 16384, next_weight + offset, bytes_per_lane, ROUTED_READ_HINT);
                    }
                }
#ifdef W2_SEED_PAIR
                if (!ring && used >= 2)
                    signal<PIPE_MTE2, PIPE_V>(7);
#endif
            }
#endif
            order<PIPE_V, PIPE_MTE3>(buf);
            if (k >= WeightPages) {
                // Packet k reuses the page last read by k - WeightPages.
                const int credit = WeightPages == Depth ? ring : (ring + Depth - WeightPages) % Depth;
                wait_intra_block(PIPE_MTE3, credit);
            }
#ifdef W13_CURSOR
            if ((packet < Lead ? prior : issued) >= used * 4)
#else
            if (work(block_id, k / PerJob, used) >= used * 4)
#endif
                copy_ubuf_to_cbuf((block)(L1B + weight_page(k, ring) * Chunk + lane * 1024),
                                  (row)dst, 0, Group * 16, 32, 0, 32);
            else
#ifdef W13_PACK_K
                transfer_half(weight_page(k, ring), lane, dst);
#else
                copy_ubuf_to_cbuf((block)(L1B + ring * Chunk + lane * B / 2), (row)dst, 0, Group, B / 64, 0,
                                  B / 64);
#endif
            set_intra_block(PIPE_MTE3, ring);
            if (k + 2 < tiles)
                signal<PIPE_MTE3, PIPE_V>(buf);
#ifdef W2_SEED_PAIR
            else if (!buf && used >= 2)
                signal<PIPE_MTE3, PIPE_V>(7);
#endif
#ifdef W13_CURSOR
            constexpr int Drain = Lead + 1;
            if (launches && packet == Drain && read_job) {
                const int job = read_job - 1;
                activate(job, jobs, prior, y, sy, used, lane);
#else
            if (launches && k % PerJob == 5 / Group && k >= PerJob) {
                int job = k / PerJob - 1;
                activate(job, jobs, work(block_id, job, used), y, sy, used, lane);
#endif
#ifdef W2_WAVE_RELEASE
                if (job + 1 == completed_waves(used))
                    set_intra_block(PIPE_MTE3, 11);
#else
                if (used >= 29 && job == 1)
                    set_intra_block(PIPE_MTE3, 11);
                if (used >= 15 && used < 29 && job == 0)
                    set_intra_block(PIPE_MTE3, 11);
#endif
            }
        }
    }
#ifdef W2_SEED_PAIR
    const bool sent = used >= FirstPush;
    if (used >= 2)
        seed_down(lane, sent);
#endif
    if (launches) {
#ifdef W13_CURSOR
        activate(jobs - 1, jobs, issued, y, sy, used, lane);
#else
        activate(jobs - 1, jobs, work(block_id, jobs - 1, used), y, sy, used, lane);
#endif
    }
#ifdef STACK_OPEN_SHARED
    // Both lanes acknowledge the last W13 transfer on the same pipe
    // that writes the activation. W2 can then reuse the upper expansion
    // buffer for its shared result and its local FP4 lookup table.
#ifdef W2_SEED_PAIR
    if (!sent)
#endif
        wait_intra_block(PIPE_MTE3, 12);
    set_intra_block(PIPE_MTE3, 13);
    order<PIPE_MTE3, PIPE_V>(5);
#else
    wait_intra_block(PIPE_S, 12);
    pipe_barrier(PIPE_ALL);
    set_intra_block(PIPE_S, 13);
#endif
}
#endif
__aicore__ inline void invoke(args_t args) {
    int block_id = get_block_idx(args);
    int slots = (int)args[7];
    int jobs = (slots * Panels + 31 - block_id) / 32;
    auto ctrl = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(ctrl, 51));
    project(arg(args, 0), arg(args, 1), arg(args, 3), block_id, jobs);
#elif defined(__DAV_VEC__)
    set_ctrl(sbitset1(ctrl, 60));
    present(arg(args, 2), arg(args, 4), arg(args, 5), arg(args, 6), block_id, get_sub_block_id(args), jobs);
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
} // namespace fast::up
