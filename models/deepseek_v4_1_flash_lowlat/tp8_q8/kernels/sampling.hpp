// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Common TP8 score exchange and ordered DSpark sampling primitives.
#pragma once
#include "core.hpp"
namespace fast::sample_ops {
#ifdef __DAV_VEC__
using fp = __ubuf__ float *;
using field = volatile __ubuf__ float *;
using bits = __gm__ uint32_t *;
constexpr int Vocab = 129280, Tiles = Vocab / 256;
constexpr uint32_t Proposal = 0x1d7ebc31u, Accept = 0x3569b3a9u, Correction = 0x7114a26du,
                   Target = 0x5823a79du;

template <int Tag> __aicore__ inline void sync_vector() {
    ffts_cross_core_sync(PIPE_MTE3, (Tag << 8) | 1u);
    wait_flag_dev(PIPE_S, Tag);
}
__aicore__ inline void veto(bits status) {
    st_dev(0x80000000u, status, 0);
    dsb(DSB_DDR);
}
// A single 128-byte line per sender and draw. All lanes finish writing
// before a sender posts its ticket. Reuse after the next step's vote.
__aicore__ inline void rendezvous(int worker, int rank, __gm__ uint64_t *ctx, bytes flags, bits status,
                                  uint32_t ticket) {
    sync_vector<12>();
    if (worker < 8) {
        auto ready = (bits)((uint64_t)(flags + rank * 128) + ctx[2 + worker] - ctx[2 + rank]);
        auto incoming = (bits)(flags + worker * 128);
        dsb(DSB_DDR);
        st_dev(ticket, ready, 0);
        dsb(DSB_DDR);
        auto start = get_sys_cnt();
        while (ld_dev(incoming, 0) != ticket) {
            if (get_sys_cnt() - start > 10000000UL) {
                // Complete all local barriers, but withhold the receipt.
                veto(status);
                break;
            }
        }
        st_dev(0u, incoming, 0);
        dsb(DSB_DDR);
    }
    order<PIPE_S, PIPE_MTE3>();
    sync_vector<13>();
    order<PIPE_S, PIPE_MTE2>();
}

__aicore__ inline float uniform(uint32_t seed, uint32_t position, uint32_t stream) {
    uint32_t x = seed + position * 65537u + stream;
    x = (x ^ (x >> 16)) * 0x045d9f3bu;
    x = (x ^ (x >> 16)) * 0x045d9f3bu;
    uint32_t bits23 = ((x ^ (x >> 16)) & 0x7fffffffu) >> 8;
    return (float(bits23) + .5f) * (1.f / 8388608.f);
}

// The last panel of a vocabulary shard still has 288 live columns.
// Keep the first maximum within a panel and break ties across panels
// by global token ID. A candidate occupies its own 32-byte GM line.
constexpr int Record = 32;
template <bool Markov>
__aicore__ inline void peak_pair(fp base, fp adjust, __ubuf__ uint32_t *result, int offset, int width) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_s32 ids, best_id, token;
        vector_f32 best, peak, goal;
        vci(ids, 0, INC_ORDER);
        vbr(best, -3.4028234663852886e38f);
        vbr(best_id, 0);
        const uint16_t parts = Markov ? 8 : width / 64;
        for (uint16_t i = 0; i < parts; ++i) {
            vector_bf16 rounded;
            vector_f32 x;
            if constexpr (Markov) {
                vector_f32 logits, delta;
                vlds(logits, base, i * 64, NORM);
                vcvt(rounded, logits, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(x, rounded, all, PART_EVEN);
                vlds(delta, adjust, i * 64, NORM);
                vadd(x, x, delta, all, MODE_ZEROING);
            } else {
                vlds(rounded, (__ubuf__ bfloat16_t *)base, i * 64, UNPK_B16);
                vcvt(x, rounded, all, PART_EVEN);
            }
            MaskReg better;
            if constexpr (Markov) {
                MaskReg live;
                vcmps_lt(live, ids, width, all);
                vcmp_gt(better, x, best, live);
            } else {
                vcmp_gt(better, x, best, all);
            }
            vsel(best, x, best, better);
            vsel(best_id, ids, best_id, better);
            vadds(ids, ids, 64, all, MODE_ZEROING);
        }
        vcmax(peak, best, all, MODE_ZEROING);
        vdup(goal, peak, all, POS_LOWEST, MODE_ZEROING);
        MaskReg match;
        vcmp_eq(match, best, goal, all);
        vcmin(token, best_id, match, MODE_ZEROING);
        vadds(token, token, offset, one, MODE_ZEROING);
        vsts((vector_u32 &)peak, result, 0, ONEPT_B32, one);
        vsts((vector_u32 &)token, result, 1, ONEPT_B32, one);
    }
}

// Candidates arrive in increasing vocabulary order. Each register lane
// keeps the earliest equal score across all contiguous groups of 64.
template <int Count>
__aicore__ inline void peak_of_pairs(__ubuf__ uint32_t *input, __ubuf__ uint32_t *result) {
    static_assert(Count == 8 || Count == 32 || Count == 64 || Count == 256);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        auto live = pset_b32(PAT_ALL);
        if constexpr (Count == 8)
            live = pset_b32(PAT_VL8);
        if constexpr (Count == 32)
            live = pset_b32(PAT_VL32);
        vector_s32 ids, token;
        vector_u32 offsets;
        vector_f32 best, peak, goal;
        vci((vector_s32 &)offsets, 0, INC_ORDER);
        vshls(offsets, offsets, (uint16_t)3, live, MODE_ZEROING);
        vgather2((vector_u32 &)best, input, offsets, live);
        vgather2((vector_u32 &)ids, input + 1, offsets, live);
#pragma unroll
        for (uint16_t i = 1; i < (Count + 63) / 64; ++i) {
            vector_f32 next;
            vector_s32 t;
            vgather2((vector_u32 &)next, input + 512 * i, offsets, live);
            vgather2((vector_u32 &)t, input + 512 * i + 1, offsets, live);
            MaskReg wins;
            vcmp_gt(wins, next, best, live);
            vsel(best, next, best, wins);
            vsel(ids, t, ids, wins);
        }
        vcmax(peak, best, live, MODE_ZEROING);
        vdup(goal, peak, live, POS_LOWEST, MODE_ZEROING);
        MaskReg match;
        vcmp_eq(match, best, goal, live);
        vcmin(token, ids, match, MODE_ZEROING);
        vsts((vector_u32 &)peak, result, 0, ONEPT_B32, one);
        vsts((vector_u32 &)token, result, 1, ONEPT_B32, one);
    }
}

constexpr int E = 808, Chunks = 20;
static_assert(Vocab == Chunks * 8 * E);
// The canonical normalizer adds twenty 8x808 tiles, then reduces
// each row in 64-float groups, ending with a 40-float tail. Give
// each of these eight independent rows to a separate lane.
__aicore__ inline void normalizer(fp weights, fp out) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_s32 id;
        vci(id, 0, INC_ORDER);
        MaskReg tail;
        vcmps_lt(tail, id, 40, all);
        vector_f32 total;
        vbr(total, 0.f);
        for (uint16_t j = 0; j < 13; ++j) {
            vector_f32 sum;
            vbr(sum, 0.f);
#pragma unroll
            for (uint16_t i = 0; i < Chunks; ++i) {
                vector_f32 val;
                vlds(val, weights, i * E + j * 64, NORM);
                vadd(sum, sum, val, all, MODE_ZEROING);
            }
            if (j == 12)
                vcadd(sum, sum, tail, MODE_ZEROING);
            else
                vcadd(sum, sum, all, MODE_ZEROING);
            vadd(total, total, sum, one, MODE_ZEROING);
        }
        vsts(total, out, 0, ONEPT_B32, one);
    }
}
// Skip only exact zeros. Keep the original identifier order and scalar
// FP32 recurrence for every nonzero mass, including the final tile.
constexpr int Positive = 212 * 1024;
template <int Count> __aicore__ inline void record_nonzero(fp values) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        auto group = pset_b32(PAT_VL16);
        vector_s32 id, bit, unit;
        vci(id, 0, INC_ORDER);
        vbr(unit, 1);
        vshl(bit, unit, id, group, MODE_ZEROING);
        MaskReg tail;
        vcmps_lt(tail, id, Count % 16, group);
        for (uint16_t j = 0; j < (Count + 15) / 16; ++j) {
            vector_s32 raw, mask;
            vlds(raw, (__ubuf__ int32_t *)values, j * 16, NORM);
            MaskReg positive;
            vcmps_gt(positive, raw, 0, group);
            if constexpr (Count % 16) {
                if (j == Count / 16)
                    vcmps_gt(positive, raw, 0, tail);
            }
            vcadd(mask, bit, positive, MODE_ZEROING);
            vsts(mask, (__ubuf__ int32_t *)Positive, j, ONEPT_B32, one);
        }
    }
}
__aicore__ inline int sparse_draw(__gm__ float *weights, field sums, int scratch, float draw) {
    order<PIPE_S, PIPE_V>();
    record_nonzero<Tiles>((fp)sums);
    order<PIPE_V, PIPE_S>();
    auto words = (volatile __ubuf__ uint32_t *)Positive;
    float total = 0.f;
    for (int i = 0; i < (Tiles + 15) / 16; ++i) {
        for (uint32_t mask = words[i]; mask; mask &= mask - 1)
            total += sums[i * 16 + __builtin_ctz(mask)];
    }
    float target = draw * total, cut = total, accum = 0.f;
    int start = 0;
    bool selected = false;
    for (int i = 0; i < (Tiles + 15) / 16 && !selected; ++i) {
        for (uint32_t mask = words[i]; mask; mask &= mask - 1) {
            int idx = i * 16 + __builtin_ctz(mask);
            float part = sums[idx];
            start = idx * 256;
            if (target < accum + part) {
                cut = target - accum;
                selected = true;
                break;
            }
            accum += part;
        }
    }
    to_ub(scratch, (bytes)(weights + start), 256 * 4);
    order<PIPE_MTE2, PIPE_V>();
    record_nonzero<256>((fp)(uint64_t)scratch);
    order<PIPE_V, PIPE_S>();
    auto block = (field)(uint64_t)scratch;
    int picked = start;
    accum = 0.f;
    for (int i = 0; i < 16; ++i) {
        for (uint32_t mask = words[i]; mask; mask &= mask - 1) {
            int j = i * 16 + __builtin_ctz(mask);
            accum += block[j];
            picked = start + j;
            if (cut < accum)
                return picked;
        }
    }
    return picked;
}

// Keep the ordered scalar sums. Use the last positive entry if FP32
// rounding leaves the threshold at the end of the cumulative sum.
__aicore__ inline int categorical(__gm__ float *weights, field sums, int scratch, float draw, int topk) {
    if (topk > 0 && topk <= 128)
        return sparse_draw(weights, sums, scratch, draw);
    float total = 0.f;
    for (int i = 0; i < Tiles; ++i)
        total += sums[i];
    float target = draw * total, cut = total, accum = 0.f;
    int start = 0;
    for (int i = 0; i < Tiles; ++i) {
        float part = sums[i];
        if (part > 0.f) {
            start = i * 256;
            if (target < accum + part) {
                cut = target - accum;
                break;
            }
        }
        accum += part;
    }
    to_ub(scratch, (bytes)(weights + start), 256 * 4);
    order<PIPE_MTE2, PIPE_S>();
    auto block = (field)(uint64_t)scratch;
    int picked = start;
    accum = 0.f;
    for (int i = 0; i < 256; ++i) {
        float weight = block[i];
        accum += weight;
        if (weight > 0.f) {
            picked = start + i;
            if (cut < accum)
                break;
        }
    }
    return picked;
}
#endif
} // namespace fast::sample_ops

// Cooperative temperature, nucleus and top-k filtering. Eight vector
// lanes own the eight residue classes of the 640-logit reductions. Each
// group tests a different pivot for the same target or proposal row.

namespace fast::filter {
#ifdef __DAV_VEC__
constexpr int Vocab = 129280, Block = 640, Blocks = Vocab / Block;
constexpr int X = 0, Prob = 68 * 1024, Work = 136 * 1024, Rows = 140 * 1024;
constexpr int Local = 148 * 1024, Answers = 149 * 1024, Answer = 152 * 1024;
constexpr int Buffer = 8192, Pitch = 32, Scratch = 8192;
constexpr float Negative = -3.4028234663852886e38f;
static_assert(Blocks == 202 && 26 * Block * 4 < Prob && Blocks * Pitch < Buffer);
using tile = __ubuf__ float *;
using scalar = volatile __ubuf__ float *;

__aicore__ inline float key(uint32_t u) {
    union {
        uint32_t bits;
        float value;
    } tmp;
    tmp.bits = u;
    return tmp.value;
}
__aicore__ inline void join() {
    ffts_cross_core_sync(PIPE_MTE3, (11u << 8) | 1u);
    wait_flag_dev(PIPE_MTE2, 11);
}
__aicore__ inline void local_max(tile values, tile out, int blocks) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        // Each block holds ten vectors. Keep two independent maxima
        // until both halves of every pair have been visited.
        vector_f32 peak, z, odd;
        vbr(peak, Negative);
        vbr(odd, Negative);
        for (uint16_t i = 0; i < blocks * 10; i += 2) {
            vector_f32 next;
            vlds(z, values, i * 64, NORM);
            vlds(next, values, i * 64 + 64, NORM);
            vmax(peak, peak, z, p, MODE_ZEROING);
            vmax(odd, odd, next, p, MODE_ZEROING);
        }
        vmax(peak, peak, odd, p, MODE_ZEROING);
        vcmax(peak, peak, p, MODE_ZEROING);
        vsts(peak, out, 0, ONEPT_B32, one);
    }
}
// Target rows retain their transformed values. For proposals, each
// Vector lane first contributes only its assigned block masses.
template <bool Store>
__aicore__ inline void scale(tile values, tile exp, tile sums, int blocks, float peak, float temp) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_f32 t, m;
        vbr(t, temp);
        vbr(m, peak);
        for (uint16_t i = 0; i < blocks; ++i) {
            vector_f32 sum;
            vbr(sum, 0.f);
            for (uint16_t j = 0; j < 10; ++j) {
                vector_f32 x, y;
                const int at = i * Block + j * 64;
                vlds(x, values, at, NORM);
                vsub(x, x, m, p, MODE_ZEROING);
                vdiv(x, x, t, p, MODE_ZEROING);
                if constexpr (Store)
                    vsts(x, values, at, NORM_B32, p);
                vexp(y, x, p, MODE_ZEROING);
                if constexpr (Store)
                    vsts(y, exp, at, NORM_B32, p);
                vcadd(y, y, p, MODE_ZEROING);
                vadd(sum, sum, y, one, MODE_ZEROING);
            }
            vsts(sum, sums, i * 8, ONEPT_B32, one);
        }
    }
}
// MTE2 can collect the block sums while the eight probe teams
// independently transform their logits, without a serial sum per tile.
__aicore__ inline void proposal_scores(tile values, tile prob, int blocks, float peak, float temp) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_f32 t, m;
        vbr(m, peak);
        vbr(t, temp);
        for (uint16_t j = 0; j < blocks * 10; ++j) {
            vector_f32 x, y;
            vlds(x, values, j * 64, NORM);
            vsub(x, x, m, p, MODE_ZEROING);
            vdiv(x, x, t, p, MODE_ZEROING);
            vsts(x, values, j * 64, NORM_B32, p);
            vexp(y, x, p, MODE_ZEROING);
            vsts(y, prob, j * 64, NORM_B32, p);
        }
    }
}
template <bool Packed> __aicore__ inline void normalize(tile mass, tile prob, int blocks) {
    __VEC_SCOPE__ {
        vector_f32 total, f;
        auto p = pset_b32(PAT_ALL);
        vbr(total, 0.f);
        for (uint16_t i = 0; i < Blocks; ++i) {
            vlds(f, mass, i * 8, BRC_B32);
            vadd(total, total, f, p, MODE_ZEROING);
        }
        {
            vbr(f, 1.f);
            vdiv(f, f, total, p, MODE_ZEROING);
            vsts(f, (tile)Answer, 0, ONEPT_B32, pset_b32(PAT_VL1));
        }
        if constexpr (Packed) {
            for (uint16_t j = 0; j < blocks * 10; ++j) {
                vlds(f, prob, j * 64, NORM);
                vdiv(f, f, total, p, MODE_ZEROING);
                vsts(f, prob, j * 64, NORM_B32, p);
            }
        } else {
            // Preserve the exact denominator until the Markov head
            // knows whether more than one token can survive top-p.
            vsts(total, (tile)Local, 0, ONEPT_B32, pset_b32(PAT_VL1));
        }
    }
}
__aicore__ inline void divide_row(tile prob, int blocks) {
    __VEC_SCOPE__ {
        vector_f32 f, total;
        auto p = pset_b32(PAT_ALL);
        vlds(total, (tile)Local, 0, BRC_B32);
        for (uint16_t j = 0; j < blocks * 10; ++j) {
            vlds(f, prob, j * 64, NORM);
            vdiv(f, f, total, p, MODE_ZEROING);
            vsts(f, prob, j * 64, NORM_B32, p);
        }
    }
}

// The PyPTO reduction starts each of its eight accumulators at the
// tail and then visits complete blocks in increasing address order.
template <bool Count, bool Above = false, bool Track = false>
__aicore__ inline void mass(tile data, tile part, int blocks, float pivot) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_f32 total, unit, zero, cut, lo, hi, members;
        if constexpr (Track && !Count)
            vbr(members, 0.f);
        if constexpr (Track) {
            vbr(lo, 1.f);
            vbr(hi, Count ? Negative : 0.f);
        }
        vbr(total, 0.f);
        vbr(unit, 1.f);
        vbr(zero, 0.f);
        vbr(cut, pivot);
        for (uint16_t i = 0; i < blocks; ++i) {
            const int row = blocks == 26 ? (i ? i - 1 : 25) : i;
            vector_f32 sum;
            vbr(sum, 0.f);
            for (uint16_t j = 0; j < 10; ++j) {
                vector_f32 v;
                MaskReg take;
                vlds(v, data, row * Block + j * 64, NORM);
                if constexpr (Above)
                    vcmp_gt(take, v, cut, p);
                else
                    vcmp_ge(take, v, cut, p);
                if constexpr (Track) {
                    if constexpr (!Count)
                        vadd(members, members, unit, take, MODE_MERGING);
                    MaskReg reject;
                    pnot(reject, take, p);
                    vmin(lo, lo, v, take, MODE_MERGING);
                    vmax(hi, hi, v, reject, MODE_MERGING);
                }
                if constexpr (Count) {
                    vadd(total, total, unit, take, MODE_MERGING);
                } else {
                    vsel(v, v, zero, take);
                    vcadd(v, v, p, MODE_ZEROING);
                    vadd(sum, sum, v, one, MODE_ZEROING);
                }
            }
            if constexpr (!Count)
                vadd(total, total, sum, one, MODE_ZEROING);
        }
        if constexpr (Count)
            vcadd(total, total, p, MODE_ZEROING);
        vsts(total, part, 0, ONEPT_B32, one);
        if constexpr (Track) {
            vcmin(lo, lo, p, MODE_ZEROING);
            vcmax(hi, hi, p, MODE_ZEROING);
            vsts(lo, part, 1, ONEPT_B32, one);
            vsts(hi, part, 2, ONEPT_B32, one);
            if constexpr (!Count) {
                vcadd(members, members, p, MODE_ZEROING);
                vsts(members, part, 3, ONEPT_B32, one);
            }
        }
    }
}

template <bool Count> __aicore__ inline float boundary(uint32_t u) {
    // Keys below the most negative finite float would decode as NaNs.
    // A nucleus with fewer than k entries can land on this exact edge.
    if constexpr (Count)
        return u <= 0x800000u ? Negative : -key(0x7fffffffu - u);
    return key(u);
}
// A test at t yields the exact mass at and above t. It also finds the
// smallest participating value and the largest excluded value. No cutoff
// in the open gap between t and either neighbor changes the selected set.
constexpr int Included = Answer + 256, Excluded = Included + 256;
static_assert(Excluded + 256 <= 160 * 1024);
__aicore__ inline void merge_window(tile parts) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 total, lo, hi;
        vbr(total, 0.f);
        vbr(lo, 1.f);
        vbr(hi, Negative);
        // One 256-byte load contains the results for all eight pivots.
        // Preserve the eight-way FP32 reduction in its original order.
#pragma unroll
        for (uint16_t i = 0; i < 8; ++i) {
            vector_f32 x;
            vlds(x, parts, i * 64, NORM);
            vadd(total, total, x, all, MODE_ZEROING);
            vmin(lo, lo, x, all, MODE_ZEROING);
            vmax(hi, hi, x, all, MODE_ZEROING);
        }
        vsts(total, (tile)Answer, 0, NORM_B32, all);
        vsts(lo, (tile)Included, 0, NORM_B32, all);
        vsts(hi, (tile)Excluded, 0, NORM_B32, all);
    }
}
template <bool Count> __aicore__ inline uint32_t from_value(float v) {
    union {
        float f;
        uint32_t w;
    } raw;
    raw.f = v;
    uint32_t magnitude = raw.w & 0x7fffffffu;
    if constexpr (Count)
        return 0x7fffffffu - magnitude;
    return magnitude;
}
template <bool Count>
__aicore__ inline float window_cutoff(bytes space, int worker, int blocks, float limit, int &whole,
                                      float peak) {
    // A passing nucleus probe supplies the inclusive count. The
    // first higher, failing probe supplies the strict count once
    // the bounds meet. Every count up to Vocab is exact in FP32.
    int inclusive = -1, above = -1;
    const int team = worker / 8, lane = worker % 8;
    uint32_t lo = Count ? 0x00800000u : 0u, hi = Count ? 0x7fffffffu : 0x3f800000u;
    // The initial probes are a geometric grid, then split the remaining
    // ordered FP32 keys. Extremes outside the initial grid stay eligible.
    const uint32_t first = Count ? 0x7fffffffu - ((133u - team) << 23) : ((111u + team * 2) << 23);
    for (int i = 0; i < 13 && hi > lo; ++i) {
        uint32_t q = i ? lo + 1 + uint32_t((uint64_t(hi - lo) * team) >> 3) : first;
        mass<Count, false, true>((tile)(Count ? X : Prob), (tile)Local, blocks, boundary<Count>(q));
        order<PIPE_V, PIPE_MTE3>();
        // Top-k can start immediately after the last nucleus probe.
        // Use separate mailboxes so that no late reader can see it.
        constexpr int RankBuffer = 20480, Bank = 64 * Pitch;
        static_assert(Buffer + 2 * Bank <= RankBuffer && RankBuffer + 2 * Bank <= Scratch * 4);
        auto tmp = space + (Count ? RankBuffer : Buffer) + (i & 1) * Bank;
        constexpr int bytes = Count ? 12 : 16;
        to_gm(tmp + (lane * 8 + team) * Pitch, Local, 1, bytes, bytes);
        join();
        to_ub(Answers, tmp, 64 * Pitch);
        order<PIPE_MTE2, PIPE_V>();
        merge_window((tile)Answers);
        order<PIPE_V, PIPE_S>();
        auto sum = (scalar)Answer;
        auto lower = (scalar)Included;
        auto upper = (scalar)Excluded;
        // All eight teams have the same pivot results in UB. If the
        // next pivot fails, the answer is no higher than its predecessor
        // in the actual data. Only distinct observed values survive.
        int last = -1;
        for (int j = 0; j < 8; ++j) {
            if (sum[8 * j] < limit) {
                hi = from_value<Count>(upper[8 * j + 2]);
                if constexpr (!Count)
                    above = int(sum[8 * j + 3]);
                break;
            }
            last = j;
        }
        if (last >= 0) {
            lo = from_value<Count>(lower[8 * last + 1]);
            inclusive = int(sum[8 * last + (Count ? 0 : 3)]);
            // A passing set is minimal if removing even its smallest
            // probability drops the mass below top-p in both FP32
            // orders. Up to 9/8, 2^-22 bounds each addition error. For
            // n <= 512, n * 2^-20 covers both sums and this comparison.
            bool complete = false;
            if constexpr (!Count) {
                const float mass = sum[8 * last];
                const float smallest = lower[8 * last + 1];
                complete = inclusive <= 512 && mass <= 1.125f &&
                           mass - smallest + float(inclusive) * 0x1p-20f < limit;
            }
            if ((Count && inclusive == int(limit)) ||
                (!Count && (inclusive == 1 || (inclusive == 2 && peak < limit) || complete))) {
                whole = inclusive;
                return boundary<Count>(lo);
            }
        }
    }
    if constexpr (!Count) {
        if (hi == lo && above >= 0 && inclusive == above + 1)
            whole = inclusive;
    }
    return boundary<Count>(lo);
}

// A nucleus tie is folded as eight 160-element sums per 1280 logits.
// Store four contributions and the tie count for each 640-element block.
template <bool Tally> __aicore__ inline void ties(tile data, tile dst, int blocks, float cut) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto lo = pset_b32(PAT_VL32);
        auto one = pset_b32(PAT_VL1);
        vector_f32 zero, unit, pivot;
        vbr(zero, 0.f);
        vbr(unit, 1.f);
        vbr(pivot, cut);
        for (uint16_t i = 0; i < blocks; ++i) {
            vector_f32 count, selected;
            vbr(count, 0.f);
            vbr(selected, 0.f);
            for (uint16_t part = 0; part < 4; ++part) {
                vector_f32 sum;
                vbr(sum, 0.f);
#pragma unroll
                for (uint16_t j = 0; j < 3; ++j) {
                    vector_f32 f, n;
                    MaskReg equal;
                    vlds(f, data, i * 640 + part * 160 + j * 64, NORM);
                    if constexpr (Tally) {
                        MaskReg possible;
                        if (j == 2)
                            vcmp_ge(possible, f, pivot, lo);
                        else
                            vcmp_ge(possible, f, pivot, p);
                        vsel(n, unit, zero, possible);
                        vadd(selected, selected, n, p, MODE_ZEROING);
                    }
                    if (j == 2)
                        vcmp_eq(equal, f, pivot, lo);
                    else
                        vcmp_eq(equal, f, pivot, p);
                    vsel(n, unit, zero, equal);
                    vcadd(n, n, p, MODE_ZEROING);
                    vadd(count, count, n, one, MODE_ZEROING);
                    vsel(f, f, zero, equal);
                    vcadd(f, f, p, MODE_ZEROING);
                    vadd(sum, sum, f, one, MODE_ZEROING);
                }
                vsts(sum, dst, 8 * i + part, ONEPT_B32, one);
            }
            vsts(count, dst, 8 * i + 4, ONEPT_B32, one);
            if constexpr (Tally) {
                vcadd(selected, selected, p, MODE_ZEROING);
                vsts(selected, dst, 8 * i + 5, ONEPT_B32, one);
            }
        }
    }
}

// Count only discrete vocabulary entries in parallel. Their sum is
// bounded by 129280, so every intermediate integer is exact in FP32.
// Bit j marks a pair of 640-element blocks with at least one cutoff tie.
// The scalar consumer still visits all nonempty pairs in original order.
constexpr int Pairs = Blocks / 2, Groups = (Pairs + 15) / 16;
static_assert(Blocks % 2 == 0 && Groups < 16 && Local + 128 <= Answers);
template <bool Count> __aicore__ inline void tie_groups() {
    __VEC_SCOPE__ {
        auto lanes = pset_b32(PAT_VL16);
        auto first = pset_b32(PAT_VL1);
        vector_s32 id, offset, bit, one;
        vci(id, 0, INC_ORDER);
        vshls(offset, id, (uint16_t)4, lanes, MODE_ZEROING);
        vbr(one, 1);
        vshl(bit, one, id, lanes, MODE_ZEROING);
        vector_f32 total;
        vbr(total, 0.f);
        for (uint16_t group = 0; group < Groups; ++group) {
            auto row = (__ubuf__ uint32_t *)Rows + group * 16 * 16;
            MaskReg live, active;
            vcmps_lt(live, id, Pairs - 16 * (int32_t)group, lanes);
            vector_f32 a, b, n;
            vgather2((vector_u32 &)a, row + 4, (vector_u32 &)offset, live);
            vgather2((vector_u32 &)b, row + 12, (vector_u32 &)offset, live);
            vadd(n, a, b, live, MODE_ZEROING);
            vcmps_gt(active, n, 0.f, live);
            vector_s32 word;
            vcadd(word, bit, active, MODE_ZEROING);
            vsts(word, (__ubuf__ int32_t *)Local, group, ONEPT_B32, first);
            if constexpr (!Count) {
                vgather2((vector_u32 &)a, row + 5, (vector_u32 &)offset, live);
                vgather2((vector_u32 &)b, row + 13, (vector_u32 &)offset, live);
                vadd(n, a, b, live, MODE_ZEROING);
                vcadd(n, n, live, MODE_ZEROING);
                vadd(total, total, n, first, MODE_ZEROING);
            }
        }
        if constexpr (!Count)
            vsts(total, (tile)Local, 16, ONEPT_B32, first);
    }
}

template <bool Count> __aicore__ inline int keep_until(int lane, float threshold, float limit) {
    auto top = (scalar)Answers;
    auto info = (scalar)Rows;
    auto data = (scalar)(Count ? X : Prob);
    float used = 0.f;
    for (int i = 0; i < 8; ++i)
        used += top[i * 8];
    auto pairs = (volatile __ubuf__ uint32_t *)Local;
    for (int j = 0; j < Groups; ++j)
        for (uint32_t mask = pairs[j]; mask; mask &= mask - 1) {
            int i = 2 * (16 * j + __builtin_ctz(mask));
            if (used >= limit)
                return i * Block;
            int left = int(info[i * 8 + 4]);
            int total = left + int(info[i * 8 + 12]);
            float amount = float(total);
            if constexpr (!Count) {
                amount = 0.f;
                for (int j = 0; j < 4; ++j)
                    amount += info[i * 8 + j];
                for (int j = 0; j < 4; ++j)
                    amount += info[i * 8 + 8 + j];
            }
            if (used + amount <= limit) {
                used += amount;
                continue;
            }
            int keep = 0;
            while (used < limit && keep < total) {
                used += Count ? 1.f : threshold;
                ++keep;
            }
            if (keep == total)
                continue;
            const int part = i + int(keep >= left);
            if (keep >= left)
                keep -= left;
            // Only one lane owns the crossing block. All other lanes have
            // no entries in it and can use its first address as the split.
            if (!keep || part % 8 != lane)
                return part * Block;
            for (int j = 0; j < Block; ++j) {
                if (data[part / 8 * Block + j] == threshold && --keep == 0)
                    return part * Block + j + 1;
            }
        }
    return Vocab;
}

__aicore__ inline void apply(tile scores, tile data, int lane, int blocks, float pivot, int keep) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_s32 id, last;
        vector_f32 cut, excluded;
        vbr(cut, pivot);
        vbr(excluded, Negative);
        vci(id, 0, INC_ORDER);
        vadds(id, id, lane * Block, p, MODE_ZEROING);
        vbr(last, keep);
        for (uint16_t i = 0; i < blocks; ++i) {
            for (uint16_t j = 0; j < 10; ++j) {
                auto at = i * Block + j * 64;
                vector_f32 x, y, z;
                MaskReg eligible, match, valid;
                vlds(x, scores, at, NORM);
                vlds(y, data, at, NORM);
                vcmp_lt(eligible, id, last, p);
                vcmp_ge(match, y, cut, eligible);
                vcmp_gt(valid, y, cut, p);
                vsel(z, x, excluded, valid);
                vsel(z, x, z, match);
                vsts(z, scores, at, NORM_B32, p);
                vadds(id, id, 64, p, MODE_ZEROING);
            }
            vadds(id, id, 7 * Block, p, MODE_ZEROING);
        }
    }
}

// Each of the eight teams has a copy of the same eight residue classes.
// After the last filter exactly one team needs to write each block.
struct Stripe {
    int begin;
    int count;
};
__aicore__ inline Stripe stripe(int worker) {
    const int team = worker / 8, lane = worker % 8;
    const int extra = lane < 2 ? 2 : 1;
    return {3 * team + (team < extra ? team : extra), 3 + int(team < extra)};
}
__aicore__ inline void finish_filter(tile data, int worker, float pivot, int keep) {
    auto part = stripe(worker);
    const int offset = part.begin * Block;
    apply((tile)X + offset, data + offset, worker % 8, part.count, pivot, keep - 8 * offset);
}

template <bool Count>
__aicore__ inline int filter(bytes space, int worker, int blocks, float limit, int k = 0, float peak = 0.f) {
    const int lane = worker % 8;
    int whole = 0;
    const float pivot = window_cutoff<Count>(space, worker, blocks, limit, whole, peak);
    auto src = (tile)(Count ? X : Prob);
    // A positive whole count keeps every entry at the pivot.
    // Otherwise resolve ties with the original ordered walk below.
    if (whole > 0 && (Count || pivot > 0.f)) {
        order<PIPE_S, PIPE_V>();
        if (!Count && k > 0 && k < whole)
            apply((tile)X, src, lane, blocks, pivot, Vocab);
        else
            finish_filter(src, worker, pivot, Vocab);
        order<PIPE_V, PIPE_S>();
        return Count ? Vocab : whole;
    }
    auto above = space + 12288;
    // Above-cutoff mass and boundary statistics are independent.
    // Both teams work on the same eight residue classes.
    if (worker < 8) {
        ties<!Count>(src, (tile)Work, blocks, pivot);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(space + lane * Pitch, Work, blocks, Pitch, 8 * Pitch);
    } else if (worker < 16) {
        mass<Count, true>(src, (tile)Local, blocks, pivot);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(above + lane * Pitch, Local, 1, 4, 4);
    }
    join();
    to_ub(Answers, above, 8 * Pitch);
    to_ub(Rows, space, Blocks * Pitch);
    order<PIPE_MTE2, PIPE_V>();
    tie_groups<Count>();
    order<PIPE_V, PIPE_S>();
    if (Count || pivot > 0.f) {
        const int keep = keep_until<Count>(lane, pivot, limit);
        // The upper bound includes all ties. If a top-k pass could
        // still discard a token, all eight copies must stay complete.
        const int upper = Count ? Vocab : int(((scalar)Local)[16]);
        if (!Count && k > 0 && k < upper)
            apply((tile)X, src, lane, blocks, pivot, keep);
        else
            finish_filter(src, worker, pivot, keep);
        order<PIPE_V, PIPE_S>();
        return upper;
    }
    return Vocab;
}

__aicore__ inline void widen(int blocks) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t j = 0; j < blocks * 10; ++j) {
            vector_bf16 raw;
            vector_f32 x;
            vlds(raw, (__ubuf__ bfloat16_t *)Prob, j * 64, UNPK_B16);
            vcvt(x, raw, all, PART_EVEN);
            vsts(x, (tile)X, j * 64, NORM_B32, all);
        }
    }
}
struct RowResult {
    float peak;
    bool singleton;
};
// Only positive-temperature rows need a dense distribution. The caller
// checks this row's temperature before entering the cooperative search.
template <bool Packed>
__aicore__ inline RowResult process(int worker, bytes src, bytes space, __gm__ float *ts, __gm__ int32_t *ks,
                                    __gm__ float *ps) {
    const int lane = worker % 8;
    const int blocks = 25 + int(lane < 2);
    constexpr int Width = Packed ? 2 : 4;
    copy_gm_to_ubuf_align_v2((row)(Packed ? Prob : X), src, 0, blocks, Block * Width, 0, 0, false, 0,
                             Block * 8 * Width, Block * Width);
    dcci((__gm__ void *)ts, cache_line_t::SINGLE_CACHE_LINE);
    dcci((__gm__ void *)ks, cache_line_t::SINGLE_CACHE_LINE);
    dcci((__gm__ void *)ps, cache_line_t::SINGLE_CACHE_LINE);
    // The 64 workers share one row. The target uses this rank's
    // row parameters. The single-request Markov stream uses row zero.
    const float temp = ts[0];
    const float p = ps[0];
    const int k = ks[0];
    order<PIPE_MTE2, PIPE_V>();
    if constexpr (Packed)
        widen(blocks);
    if (worker < 8) {
        local_max((tile)X, (tile)Local, blocks);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(space + 16384 + lane * Pitch, Local, 1, 4, 4);
    }
    join();
    to_ub(Answers, space + 16384, 8 * Pitch);
    order<PIPE_MTE2, PIPE_S>();
    auto peaks = (scalar)Answers;
    float peak = Negative;
    for (int i = 0; i < 8; ++i) {
        float v = peaks[i * 8];
        if (v > peak)
            peak = v;
    }
    const bool nucleus = p > 0.f && p < 1.f;
    if (Packed || !nucleus)
        scale<true>((tile)X, (tile)Prob, (tile)Work, blocks, peak, temp);
    int retained = Vocab;
    if (nucleus) {
        if constexpr (Packed) {
            order<PIPE_V, PIPE_MTE3>();
            if (worker < 8)
                to_gm(space + lane * Pitch, Work, blocks, Pitch, 8 * Pitch);
            join();
        } else {
            // Publish one sum per 640 scores at the original index.
            // The final denominator still reads all 202 sums in order.
            const auto part = stripe(worker);
            const int origin = 8 * part.begin + lane;
            scale<false>((tile)X + part.begin * Block, (tile)Prob, (tile)Work, part.count, peak, temp);
            order<PIPE_V, PIPE_MTE3>();
            to_gm(space + origin * Pitch, Work, part.count, Pitch, 8 * Pitch);
            join();
            proposal_scores((tile)X, (tile)Prob, blocks, peak, temp);
        }
        to_ub(Rows, space, Blocks * Pitch);
        order<PIPE_MTE2, PIPE_V>();
        normalize<Packed>((tile)Rows, (tile)Prob, blocks);
        order<PIPE_V, PIPE_S>();
        // exp(0) / Z uses the same ordered denominator as every
        // logit. A probability above one half has a unique owner.
        const float peak_prob = *((scalar)Answer);
        const bool singleton = peak_prob > .5f && peak_prob >= p;
        if constexpr (!Packed) {
            if (singleton)
                return {peak, true};
            order<PIPE_S, PIPE_V>();
            divide_row((tile)Prob, blocks);
        }
        if (singleton) {
            finish_filter((tile)Prob, worker, peak_prob, Vocab);
            retained = 1;
        } else {
            retained = filter<false>(space, worker, blocks, p, k, peak_prob);
        }
    }
    if (k > 0 && k < retained) {
        order<PIPE_V, PIPE_S>();
        filter<true>(space, worker, blocks, float(k));
    }
    return {peak, false};
}

#endif
} // namespace fast::filter
