// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Cooperative temperature, nucleus and top-k filtering. Eight vector
// lanes own the eight residue classes of the 640-logit reductions. In
// a one-row Markov draw the teams probe distinct pivots in parallel.
#include "core.hpp"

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
        vector_f32 peak, z;
        vbr(peak, Negative);
        for (uint16_t i = 0; i < blocks * 10; ++i) {
            vlds(z, values, i * 64, NORM);
            vmax(peak, peak, z, p, MODE_ZEROING);
        }
        vcmax(peak, peak, p, MODE_ZEROING);
        vsts(peak, out, 0, ONEPT_B32, one);
    }
}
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
                vsts(x, values, at, NORM_B32, p);
                vexp(y, x, p, MODE_ZEROING);
                vsts(y, exp, at, NORM_B32, p);
                vcadd(y, y, p, MODE_ZEROING);
                vadd(sum, sum, y, one, MODE_ZEROING);
            }
            vsts(sum, sums, i * 8, ONEPT_B32, one);
        }
    }
}
template <int Ways> __aicore__ inline void normalize(tile mass, tile prob, int blocks) {
    __VEC_SCOPE__ {
        vector_f32 total, f;
        auto p = pset_b32(PAT_ALL);
        vbr(total, 0.f);
        for (uint16_t i = 0; i < Blocks; ++i) {
            vlds(f, mass, i * 8, BRC_B32);
            vadd(total, total, f, p, MODE_ZEROING);
        }
        if constexpr (Ways == 8) {
            vbr(f, 1.f);
            vdiv(f, f, total, p, MODE_ZEROING);
            vsts(f, (tile)Answer, 0, ONEPT_B32, pset_b32(PAT_VL1));
        }
        for (uint16_t j = 0; j < blocks * 10; ++j) {
            vlds(f, prob, j * 64, NORM);
            vdiv(f, f, total, p, MODE_ZEROING);
            vsts(f, prob, j * 64, NORM_B32, p);
        }
    }
}

// The PyPTO reduction starts each of its eight accumulators at the
// tail and then visits complete blocks in increasing address order.
template <bool Count, bool Above = false>
__aicore__ inline void mass(tile data, tile part, int blocks, float pivot) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_f32 total, unit, zero, cut;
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
                if constexpr (Count)
                    vsel(v, unit, zero, take);
                else
                    vsel(v, v, zero, take);
                vcadd(v, v, p, MODE_ZEROING);
                vadd(sum, sum, v, one, MODE_ZEROING);
            }
            vadd(total, total, sum, one, MODE_ZEROING);
        }
        vsts(total, part, 0, ONEPT_B32, one);
    }
}

// Each worker consumes the same eight partials in lane order.
// Other lanes in a register evaluate the other radix-8 pivots.
template <int Ways> __aicore__ inline void combine(__ubuf__ uint32_t *parts, float target) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto one = pset_b32(PAT_VL1);
        vector_s32 lane, offset, bit, empty;
        vector_f32 total, goal;
        vci(lane, 0, INC_ORDER);
        MaskReg active;
        vcmps_lt(active, lane, Ways == 8 ? 7 : 1, p);
        vshls(offset, lane, (uint16_t)6, p, MODE_ZEROING);
        vbr(total, 0.f);
        vbr(goal, target);
        vbr(bit, 1);
        vbr(empty, 0);
#pragma unroll
        for (uint16_t j = 0; j < 8; ++j) {
            vector_f32 f;
            vgather2((vector_u32 &)f, parts + j * 8, (vector_u32 &)offset, active);
            vadd(total, total, f, active, MODE_ZEROING);
        }
        MaskReg hit;
        vcmp_ge(hit, total, goal, active);
        vsel(bit, bit, empty, hit);
        vcadd(bit, bit, p, MODE_ZEROING);
        vsts(bit, (__ubuf__ int32_t *)Answer, 0, ONEPT_B32, one);
    }
}

template <bool Count> __aicore__ inline float boundary(uint32_t u) {
    // Keys below the most negative finite float would decode as NaNs.
    // A nucleus with fewer than k entries can land on this exact edge.
    if constexpr (Count)
        return u <= 0x800000u ? Negative : -key(0x7fffffffu - u);
    return key(u);
}
// Positive FP32 probabilities have 30 searchable bits. For top-k
// reverse the magnitudes of the nonpositive logits (31 bits). One
// row can use seven simultaneous probes to resolve three bits per
// round. Eight rows each have one probe. Double-buffer the partials
// so a new write cannot overtake a peer's read of the prior round.
template <int Ways, bool Count>
__aicore__ inline float threshold(bytes space, int worker, int blocks, float limit) {
    constexpr int Bits = Count ? 31 : 30;
    constexpr int Step = Ways == 8 ? 3 : 1;
    uint32_t lo = 0;
    const int which = worker / 8;
    for (int bits = Bits; bits > 0; bits -= Step) {
        int shift = bits < Step ? 0 : bits - Step;
        uint32_t query = lo + (uint32_t(which + 1) << shift);
        if (Ways == 8 && (which == 7 || (bits == 1 && which != 0)))
            query = lo + (1u << shift);
        const float pivot = boundary<Count>(query);
        mass<Count>((tile)(Count ? X : Prob), (tile)Local, blocks, pivot);
        order<PIPE_V, PIPE_MTE3>();
        auto tmp = space + Buffer + (bits & 1) * 2048;
        to_gm(tmp + worker * Pitch, Local, 1, 4, 4);
        join();
        to_ub(Answers, tmp, Ways * 8 * Pitch);
        order<PIPE_MTE2, PIPE_V>();
        if (Ways == 8 && bits == 1)
            combine<1>((__ubuf__ uint32_t *)Answers, limit);
        else
            combine<Ways>((__ubuf__ uint32_t *)Answers, limit);
        order<PIPE_V, PIPE_S>();
        auto passed = *((volatile __ubuf__ uint32_t *)Answer);
        lo += passed << shift;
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

template <bool Count> __aicore__ inline int keep_until(int lane, float threshold, float limit) {
    auto top = (scalar)Answers;
    auto info = (scalar)Rows;
    auto data = (scalar)(Count ? X : Prob);
    float used = 0.f;
    for (int i = 0; i < 8; ++i)
        used += top[i * 8];
    for (int i = 0; i < Blocks; i += 2) {
        if (used >= limit)
            return i * Block;
        int left = int(info[i * 8 + 4]);
        int total = left + int(info[i * 8 + 12]);
        if (!total)
            continue;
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

template <int Ways, bool Count>
__aicore__ inline int filter(bytes space, int worker, int blocks, float limit, bool enabled) {
    const int lane = worker % 8;
    const float pivot = threshold<Ways, Count>(space, worker, blocks, limit);
    auto src = (tile)(Count ? X : Prob);
    auto above = space + 12288;
    if (worker < 8) {
        mass<Count, true>(src, (tile)Local, blocks, pivot);
        ties<Ways == 8 && !Count>(src, (tile)Work, blocks, pivot);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(above + lane * Pitch, Local, 1, 4, 4);
        to_gm(space + lane * Pitch, Work, blocks, Pitch, 8 * Pitch);
    }
    join();
    to_ub(Answers, above, 8 * Pitch);
    to_ub(Rows, space, Blocks * Pitch);
    order<PIPE_MTE2, PIPE_S>();
    if (enabled && (Count || pivot > 0.f)) {
        int keep = keep_until<Count>(lane, pivot, limit);
        apply((tile)X, src, lane, blocks, pivot, keep);
        // Include all boundary ties in the upper bound. Once at most
        // k logits remain, top-k cannot remove another live entry.
        if constexpr (Ways == 8 && !Count) {
            int upper = 0;
            for (int i = 0; i < Blocks; ++i)
                upper += int(((scalar)Rows)[i * 8 + 5]);
            order<PIPE_V, PIPE_S>();
            return upper;
        }
        order<PIPE_V, PIPE_S>();
    }
    return Vocab;
}

template <int Ways> __aicore__ inline void run(args_t a) {
    const int wid = get_block_idx(a);
    const int r = wid / (8 * Ways);
    const int worker = wid % (8 * Ways), lane = wid % 8;
    const int blocks = 25 + int(lane < 2);
    // Tensor view offsets count FP32 elements, including a sliced row.
    auto src = (bytes)(arg<float>(a, 0) + r * Vocab + lane * Block);
    auto dst = (bytes)(arg<float>(a, 4) + r * Vocab + lane * Block);
    auto space = (bytes)(arg<float>(a, 5) + r * Scratch);
    auto ts = arg<float>(a, 1);
    auto ks = arg<int32_t>(a, 2);
    auto ps = arg<float>(a, 3);
    copy_gm_to_ubuf_align_v2((row)X, src, 0, blocks, Block * 4, 0, 0, false, 0, Block * 8 * 4, Block * 4);
    dcci((__gm__ void *)ts, cache_line_t::SINGLE_CACHE_LINE);
    dcci((__gm__ void *)ks, cache_line_t::SINGLE_CACHE_LINE);
    dcci((__gm__ void *)ps, cache_line_t::SINGLE_CACHE_LINE);
    // All 64 workers must visit the same barriers even when the
    // caller configures different sampling policies on adjacent rows.
    bool need_p = false, need_k = false;
    for (int i = 0; i < 8 / Ways; ++i) {
        if (ts[i] >= 1.e-5f) {
            need_p |= ps[i] > 0.f && ps[i] < 1.f;
            need_k |= ks[i] > 0 && ks[i] < Vocab;
        }
    }
    const bool live = ts[r] >= 1.e-5f;
    const float temp = live ? ts[r] : 1.f;
    const float p = ps[r];
    const int k = ks[r];
    order<PIPE_MTE2, PIPE_V>();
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
    scale((tile)X, (tile)Prob, (tile)Work, blocks, live ? peak : 0.f, temp);
    if (need_p) {
        order<PIPE_V, PIPE_MTE3>();
        if (worker < 8)
            to_gm(space + lane * Pitch, Work, blocks, Pitch, 8 * Pitch);
        join();
        to_ub(Rows, space, Blocks * Pitch);
        order<PIPE_MTE2, PIPE_V>();
        normalize<Ways>((tile)Rows, (tile)Prob, blocks);
        order<PIPE_V, PIPE_S>();
        const bool enabled = live && p > 0.f && p < 1.f;
        bool search = true;
        if constexpr (Ways == 8) {
            // exp(0) / Z uses the same ordered denominator as every
            // logit. A probability above one half has a unique owner.
            const float peak_prob = *((scalar)Answer);
            if (enabled && peak_prob > .5f && peak_prob >= p) {
                apply((tile)X, (tile)Prob, lane, blocks, peak_prob, Vocab);
                search = false;
                need_k = false;
            }
        }
        if (search) {
            int upper = filter<Ways, false>(space, worker, blocks, enabled ? p : .5f, enabled);
            if constexpr (Ways == 8)
                need_k = need_k && upper > k;
        }
    }
    if (need_k) {
        order<PIPE_V, PIPE_S>();
        const bool enabled = live && k > 0 && k < Vocab;
        filter<Ways, true>(space, worker, blocks, enabled ? float(k) : 1.f, enabled);
    }
    if (worker < 8) {
        order<PIPE_V, PIPE_MTE3>();
        to_gm(dst, X, blocks, Block * 4, 8 * Block * 4);
    }
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace fast::filter

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
#ifdef __DAV_VEC__
    if (a[6] == 1)
        fast::filter::run<8>(a);
    else
        fast::filter::run<1>(a);
#endif
}
