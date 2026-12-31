/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

namespace compressed_key {
using namespace deep_gemm;

// Decode keeps the unrotated compressor result on chip. Each AIV sends
// eight or fewer rows to its half of a single Cube tile via UB -> L1.
// Fixpipe splits the result back into the same two lanes for publication.
#if defined(INDEXER_C2A_KEY)
constexpr bool kPair = true;
#else
constexpr bool kPair = false;
#endif

// Both externs share the first seven inputs and the three cache outputs.
// C2A also binds score, request IDs, span starts, block IDs and the ring.
enum Arg {
    kValues, kGamma, kIndexWeight, kIndexNorm, kAngles, kPositions, kSlots,
    kScore, kRequests, kStarts, kBlocks, kState,
    kCache = kPair ? 12 : 7, kKeys, kScales, kTokens,
};
constexpr int kInputReady = 8;
constexpr int kOutputReady = 9;
constexpr int kHistoryRead = 3;
constexpr int kBatchRows = 8;
constexpr int kEntries = 2048;  // 256 requests with up to eight decode rows each.

// Byte offsets in each AIV's UB. The first 5 KiB reuse the index epilogue's
// trig, output and gamma layout. Scratch for the ring and projection cannot
// alias the current input pairs while their transfers are in flight.
constexpr int kCosine = 2048;
constexpr int kSine = 3072;
constexpr int kPacked = 4096;
constexpr int kFactors = 4608;
constexpr int kKeyNorm = 4864;
constexpr int kNorm = 5120;
constexpr int kDuplicate = 6400;
constexpr int kNormalized = 8192;
constexpr int kCompressed = 16384;
constexpr int kPairs = 20480;
constexpr int kSlotIds = 88 * 1024;
constexpr int kPositionIds = 104 * 1024;
constexpr int kRequestIds = 112 * 1024;
constexpr int kTable = 120 * 1024;
constexpr int kSpanStarts = 128 * 1024;
constexpr int kProjection = 140 * 1024;
constexpr int kRing = 144 * 1024;
static_assert(kPairs + kBatchRows * 2048 * sizeof(float) <= kSlotIds);
static_assert(kSlotIds + kEntries * sizeof(int64_t) <= kPositionIds);
static_assert(kProjection + kBatchRows * 128 * sizeof(float) <= kRing);

constexpr l1_ptr<bfloat16_t> kLatent(16, 512, 0);

#if defined(__DAV_CUBE__)
__aicore__ inline void project_rows(__gm__ int64_t* args, int passes) {
    // One 16 x 512 tile per pair of AIVs. The model already stores Wk in NZ.
    constexpr l1_ptr<bfloat16_t, Major::MN> w(128, 512, 16 * 512 * 2);
    constexpr l0a_ptr<bfloat16_t> a(16, 128);
    constexpr l0b_ptr<bfloat16_t> b(128, 128);
    constexpr l0c_ptr<float> c(16, 128);
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2l1_loop1_stride(0, 0);
    asc_set_gm2l1_loop2_stride(0, 0);
    auto* weight = reinterpret_cast<__gm__ uint8_t*>(data<bfloat16_t>(args, kIndexWeight));
    asc_copy_gm2l1_align(w.ptr<uint8_t>(), weight, 1, 128 * 512 * 2, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    set_flags<PIPE_M, PIPE_MTE1, 2>();
    for (int pass = 0; pass < passes; ++pass) {
        wait_intra_block(PIPE_MTE1, 0, kInputReady);
        wait_intra_block(PIPE_MTE1, 1, kInputReady);
        for (int i = 0; i < 4; ++i) {
            const auto ev = static_cast<event_t>(i % 2);
            asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
            copy_l1_to_l0a(a[i % 2], kLatent, 0, i * 128);
            copy_l1_to_l0b(b[i % 2], w, 0, i * 128);
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
            asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
            mad(c, a[i % 2], b[i % 2], 16, 128, 128,
                i == 3 ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, i == 0);
            asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
        }
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        asc_copy_l0c2ub(reinterpret_cast<__ubuf__ float*>(kProjection), c.ptr(), 128, 16, 128, 16, 0,
                        asc_dual_dst_mode::DUAL_DST_SPLIT_M, asc_unit_flag_mode::ENABLE_UPDATE,
                        asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
        set_intra_block(PIPE_FIX, 0, kOutputReady);
        set_intra_block(PIPE_FIX, 1, kOutputReady);
    }
    wait_flags<PIPE_M, PIPE_MTE1, 2>();
}
#else

template <pipe_t From, pipe_t To>
__aicore__ inline void fence() {
    asc_sync_notify(From, To, EVENT_ID0);
    asc_sync_wait(From, To, EVENT_ID0);
}

// Pairwise softmax in FP32, with the same BF16 rounding as the decode compressor.
__aicore__ inline void pool(__ubuf__ bfloat16_t* dst, __ubuf__ float* p) {
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 8; ++i) {
            RegTensor<float> prev, curr, a, b, high, sum;
            vlds(a, p, 512 + i * 64, NORM);
            vlds(b, p, 1536 + i * 64, NORM);
            vmax(high, a, b, all, MODE_ZEROING);
            vsub(a, a, high, all);
            vsub(b, b, high, all);
            vexp(a, a, all, MODE_ZEROING);
            vexp(b, b, all, MODE_ZEROING);
            vadd(sum, a, b, all, MODE_ZEROING);
            vlds(prev, p, i * 64, NORM);
            vlds(curr, p, 1024 + i * 64, NORM);
            vdiv(a, a, sum, all, MODE_ZEROING);
            vdiv(b, b, sum, all, MODE_ZEROING);
            vmul(prev, prev, a, all, MODE_ZEROING);
            vmul(curr, curr, b, all, MODE_ZEROING);
            vadd(sum, prev, curr, all, MODE_ZEROING);
            RegTensor<bfloat16_t> out;
            vcvt(out, sum, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(out, dst, i * 64, PK_B32, all);
        }
    }
}

__aicore__ inline void normalize(__ubuf__ bfloat16_t* x, __ubuf__ bfloat16_t* gamma, uint16_t rows) {
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<float> total, one, inv;
            vdup(total, 0.0f, all, MODE_ZEROING);
            vdup(one, 1.f, all, MODE_ZEROING);
            if constexpr (kPair) {
                RegTensor<uint32_t> lane;
                vci((RegTensor<int32_t>&)lane, 0, INC_ORDER);
                for (uint16_t i = 0; i < 4; ++i) {
                    RegTensor<bfloat16_t> bf;
                    RegTensor<float> a, b;
                    vlds(bf, x, row * 512 + i * 64, UNPK_B16);
                    vcvt(a, bf, all, PART_EVEN);
                    vlds(bf, x, row * 512 + 256 + i * 64, UNPK_B16);
                    vcvt(b, bf, all, PART_EVEN);
                    vmul(a, a, a, all, MODE_ZEROING);
                    vmul(b, b, b, all, MODE_ZEROING);
                    vadd(a, a, b, all, MODE_ZEROING);
                    vcadd(a, a, all, MODE_ZEROING);
                    vdup(a, a, all, POS_LOWEST, MODE_ZEROING);
                    MaskReg here;
                    vcmps_eq(here, lane, uint32_t(i), all);
                    vsel(total, a, total, here);
                }
                uint32_t n = 4;
                auto valid = plt_b32(n, POST_UPDATE);
                vcadd(total, total, valid, MODE_ZEROING);
                vdup(total, total, all, POS_LOWEST, MODE_ZEROING);
                vmuls(total, total, 1.f / 512, all, MODE_ZEROING);
                vadds(total, total, 1.e-6f, all, MODE_ZEROING);
                // Match c2a_pool_normalize's refined reciprocal square root.
                RegTensor<float> reciprocal, root, factor, product, correction, error, half;
                vdiv(reciprocal, one, total, all, MODE_ZEROING);
                vsqrt(root, reciprocal, all, MODE_ZEROING);
                vmuls(product, total, -0.5f, all, MODE_ZEROING);
                vmul(product, product, root, all, MODE_ZEROING);
                vdup(factor, 1.5f, all, MODE_ZEROING);
                vmula(factor, product, root, all, MODE_ZEROING);
                vmul(inv, root, factor, all, MODE_ZEROING);
                vmuls(product, total, -1.f, all, MODE_ZEROING);
                vdup(correction, 1.f, all, MODE_ZEROING);
                vmula(correction, product, reciprocal, all, MODE_ZEROING);
                vmuls(product, inv, -1.f, all, MODE_ZEROING);
                vadds(error, reciprocal, 0.f, all, MODE_ZEROING);
                vmula(error, product, inv, all, MODE_ZEROING);
                vmula(correction, total, error, all, MODE_ZEROING);
                vmul(correction, correction, inv, all, MODE_ZEROING);
                vdup(half, 0.5f, all, MODE_ZEROING);
                vmula(inv, correction, half, all, MODE_ZEROING);
                MaskReg infinite;
                vcmps_eq(infinite, (RegTensor<uint32_t>&)total, 0x7f800000u, all);
                vdup(product, 0.f, all, MODE_ZEROING);
                vsel(inv, product, inv, infinite);
            } else {
                for (uint16_t i = 0; i < 8; ++i) {
                    RegTensor<bfloat16_t> bf;
                    RegTensor<float> a;
                    vlds(bf, x, row * 512 + i * 64, UNPK_B16);
                    vcvt(a, bf, all, PART_EVEN);
                    vmul(a, a, a, all, MODE_ZEROING);
                    vadd(total, total, a, all, MODE_ZEROING);
                }
                vcadd(total, total, all, MODE_ZEROING);
                vmuls(total, total, 1.f / 512, all, MODE_ZEROING);
                vadds(total, total, 1.e-6f, all, MODE_ZEROING);
                vsqrt(total, total, all, MODE_ZEROING);
                vdiv(inv, one, total, all, MODE_ZEROING);
                vdup(inv, inv, all, POS_LOWEST, MODE_ZEROING);
            }
            for (uint16_t i = 0; i < 8; ++i) {
                RegTensor<bfloat16_t> bf;
                RegTensor<float> a, weight;
                vlds(bf, x, row * 512 + i * 64, UNPK_B16);
                vcvt(a, bf, all, PART_EVEN);
                vlds(bf, gamma, i * 64, UNPK_B16);
                vcvt(weight, bf, all, PART_EVEN);
                vmul(a, a, inv, all, MODE_ZEROING);
                vmul(a, a, weight, all, MODE_ZEROING);
                vcvt(bf, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(bf, x, row * 512 + i * 64, PK_B32, all);
            }
        }
    }
}

// Pack 512 BF16 values and 32 E4M3 factors into one 288-byte cache row.
__aicore__ inline void pack_values(
    __ubuf__ uint8_t* packed, __ubuf__ bfloat16_t* x, __ubuf__ float* cosine, __ubuf__ float* sine, uint16_t rows) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        uint32_t n = 32;
        auto lower = plt_b32(n, POST_UPDATE);
        RegTensor<uint32_t> lane, by_group, by_segment, by_factor, three;
        vci((RegTensor<int32_t>&)lane, 0, INC_ORDER);
        vshrs(by_group, lane, 4u, all, MODE_ZEROING);
        vshrs(by_segment, lane, 2u, all, MODE_ZEROING);
        vdup(three, uint32_t(3), all, MODE_ZEROING);
        vand(by_factor, lane, three, all, MODE_ZEROING);
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<uint32_t> factors;
            vdup(factors, uint32_t(0), all, MODE_ZEROING);
            for (uint16_t segment = 0; segment < 8; ++segment) {
                RegTensor<float> values;
                RegTensor<bfloat16_t> bf;
                vlds(bf, x, row * 512 + segment * 64, UNPK_B16);
                vcvt(values, bf, all, PART_EVEN);
                if (segment == 7) {
                    RegTensor<float> cosv, sinv, even, odd, a, b, real, imag, unused;
                    vlds(cosv, cosine, row * 32, NORM);
                    vlds(sinv, sine, row * 32, NORM);
                    vdintlv(even, odd, values, values);
                    vmul(a, even, cosv, lower, MODE_ZEROING);
                    vmul(b, odd, sinv, lower, MODE_ZEROING);
                    vsub(real, a, b, lower);
                    vmul(a, even, sinv, lower, MODE_ZEROING);
                    vmul(b, odd, cosv, lower, MODE_ZEROING);
                    vadd(imag, a, b, lower, MODE_ZEROING);
                    vintlv(values, unused, real, imag);
                    vcvt(bf, values, all, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(values, bf, all, PART_EVEN);
                }
                RegTensor<float> magnitude, maxima, even, odd, scales, normalized;
                vabs(magnitude, values, all);
                vcgmax(maxima, magnitude, all, MODE_ZEROING);
                vdintlv(even, odd, maxima, maxima);
                vmax(maxima, even, odd, all, MODE_ZEROING);
                vmuls(maxima, maxima, 1.f / 6.f, all, MODE_ZEROING);
                vmaxs(maxima, maxima, 0.001953125f, all, MODE_ZEROING);
                vmins(maxima, maxima, 448.f, all, MODE_ZEROING);
                vector_f8e4m3 fp8;
                vcvt(fp8, maxima, all, ROUND_R, RS_DISABLE, PART_P0);
                RegTensor<uint32_t> codes8;
                vselr(codes8, (RegTensor<uint32_t>&)fp8, by_factor);
                MaskReg here;
                vcmps_eq(here, by_segment, uint32_t(segment), all);
                vsel(factors, codes8, factors, here);
                vcvt(maxima, fp8, pset_b8(PAT_ALL), PART_P0);
                vselr((RegTensor<uint32_t>&)scales, (RegTensor<uint32_t>&)maxima, by_group);
                vdiv(normalized, values, scales, all, MODE_ZEROING);
                vabs(magnitude, normalized, all);
                // C2A breaks midpoint ties down, C1A rounds to nearest even.
                RegTensor<int32_t> codes, level, sign, sign_mask;
                vdup(codes, 0, all, MODE_ZEROING);
                MaskReg selected;
                vcmps_gt(selected, magnitude, 0.25f, all);
                vdup(level, 1, all, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                if constexpr (kPair) vcmps_gt(selected, magnitude, 0.75f, all);
                else vcmps_ge(selected, magnitude, 0.75f, all);
                vdup(level, 2, all, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_gt(selected, magnitude, 1.25f, all);
                vdup(level, 3, all, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                if constexpr (kPair) vcmps_gt(selected, magnitude, 1.75f, all);
                else vcmps_ge(selected, magnitude, 1.75f, all);
                vdup(level, 4, all, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_gt(selected, magnitude, 2.5f, all);
                vdup(level, 5, all, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                if constexpr (kPair) vcmps_gt(selected, magnitude, 3.5f, all);
                else vcmps_ge(selected, magnitude, 3.5f, all);
                vdup(level, 6, all, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_gt(selected, magnitude, 5.0f, all);
                vdup(level, 7, all, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vshrs(sign, (RegTensor<int32_t>&)normalized, 28, all, MODE_ZEROING);
                vdup(sign_mask, 8, all, MODE_ZEROING);
                vand(sign, sign, sign_mask, all, MODE_ZEROING);
                vor(codes, codes, sign, all, MODE_ZEROING);
                RegTensor<int32_t> even_bits, odd_bits, bytes;
                vdintlv(even_bits, odd_bits, codes, codes);
                vshls(odd_bits, odd_bits, 4, lower, MODE_ZEROING);
                vor(bytes, even_bits, odd_bits, lower, MODE_ZEROING);
                vsts(bytes, (__ubuf__ int32_t*)(packed + row * 288 + segment * 32), 0, PK4_B32, lower);
            }
            vsts(factors, (__ubuf__ uint32_t*)(packed + row * 288 + 256), 0, PK4_B32, lower);
        }
    }
}

template <typename T>
__aicore__ inline __ubuf__ T* ub(int offset) {
    return reinterpret_cast<__ubuf__ T*>(offset);
}

template <typename T>
struct Metadata {
    __gm__ T* source;
    __ubuf__ T* values;
    int count;
    __aicore__ inline void load(__gm__ int64_t* args, int id, int offset, int length) {
        source = data<T>(args, id);
        values = ub<T>(offset);
        count = length;
        if (count > 0 && count <= kEntries) {
            auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(values);
            copy_gm_to_ub(dst, reinterpret_cast<__gm__ uint8_t*>(source), 1, count * sizeof(T), 0);
        }
    }
    __aicore__ inline T operator[](int i) const {
        if (count <= kEntries) return values[i];
        dcci(source + i, cache_line_t::SINGLE_CACHE_LINE);
        return source[i];
    }
};

// Cache rows can repeat across requests. Check 64 full-width slots per step
// and let only the last writer publish. The scalar fallback only handles an
// aliased C2A value followed by an invalid pair, or oversized metadata.
__aicore__ inline void last_writer(
    __ubuf__ int32_t* duplicate, __ubuf__ int32_t* words, int first, uint16_t rows, int count) {
    const uint16_t groups = (count + 63) / 64;
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        RegTensor<int32_t> one;
        vdup(one, 1, all, MODE_ZEROING);
        for (uint16_t i = 0; i < rows; ++i) {
            RegTensor<int32_t> lo, hi, any;
            vlds(lo, words, (first + i) * 2, BRC_B32);
            vlds(hi, words, (first + i) * 2 + 1, BRC_B32);
            vdup(any, 0, all, MODE_ZEROING);
            for (uint16_t block = first / 64; block < groups; ++block) {
                RegTensor<int32_t> a, b, x, y, ids;
                vlds(a, words, block * 128, NORM);
                vlds(b, words, block * 128 + 64, NORM);
                vdintlv(x, y, a, b);
                vci(ids, int32_t(block * 64), INC_ORDER);
                MaskReg active, tail, same_lo, same;
                vcmps_lt(active, ids, count, all);
                vcmps_gt(tail, ids, int32_t(first + i), active);
                vcmp_eq(same_lo, x, lo, tail);
                vcmp_eq(same, y, hi, same_lo);
                vsel(any, one, any, same);
            }
            vcmax(any, any, all, MODE_ZEROING);
            vsts(any, duplicate, i * 8, ONEPT_B32, all);
        }
    }
}

struct Plan {
    int tokens, requests, blocks, capacity;
    Metadata<int64_t> slots;
    Metadata<int32_t> pos, req, table, start;

    __aicore__ inline void init(__gm__ int64_t* args, int count) {
        tokens = count;
        slots.load(args, kSlots, kSlotIds, tokens);
        pos.load(args, kPositions, kPositionIds, tokens);
        if constexpr (kPair) {
            requests = reinterpret_cast<__gm__ Tensor*>(args[kBlocks])->shapes[0];
            blocks = reinterpret_cast<__gm__ Tensor*>(args[kState])->shapes[0];
            capacity = reinterpret_cast<__gm__ Tensor*>(args[kState])->shapes[1];
            req.load(args, kRequests, kRequestIds, tokens);
            table.load(args, kBlocks, kTable, requests);
            start.load(args, kStarts, kSpanStarts, requests + 1);
        }
        fence<PIPE_MTE2, PIPE_S>();
    }
    __aicore__ inline bool pair(int t) const {
        int q = req[t];
        if (q < 0 || q >= requests || pos[t] < 0 || !(pos[t] & 1)) return false;
        int b = table[q];
        return b >= 0 && b < blocks && t >= start[q] && t < start[q + 1];
    }
    __aicore__ inline int64_t target(int t, int row, bool compressed) const {
        const int64_t slot = slots[t];
        // Compressed KV needs a valid odd pair. Index K follows the supplied
        // slots, including a zero projected row for an invalid pair.
        if (slot < 0 || (kPair && compressed && !pair(t))) return -1;
        if (tokens <= kEntries) {
            if (!ub<int32_t>(kDuplicate)[row * 8]) return slot;
            if (!kPair || !compressed) return -1;
        }
        for (int j = t + 1; j < tokens; ++j)
            if (slots[j] == slot && (!kPair || !compressed || pair(j))) return -1;
        return slot;
    }
};

__aicore__ inline void load_pair(__gm__ int64_t* args, const Plan& plan, int t, __ubuf__ float* p) {
    const int request = plan.req[t];
    auto* kv = data<float>(args, kValues) + t * 512;
    auto* score = data<float>(args, kScore) + t * 512;
    if (t > plan.start[request]) {
        copy_gm_to_ub(p, kv - 512, 1, 512, 0);
        copy_gm_to_ub(p + 512, score - 512, 1, 512, 0);
    } else {
        int row = plan.table[request] * plan.capacity + (plan.pos[t] - 1) % plan.capacity;
        copy_gm_to_ub(p, data<float>(args, kState) + row * 1024, 1, 1024, 0);
    }
    copy_gm_to_ub(p + 1024, kv, 1, 512, 0);
    copy_gm_to_ub(p + 1536, score, 1, 512, 0);
}

// Each physical state block has one owner. Gather its retained suffix in two
// contiguous transfers, then interleave KV and scores directly on the store.
__aicore__ inline void commit(__gm__ int64_t* args, const Plan& plan, int worker, int workers) {
    asc_sync_inter_wait(PIPE_MTE3, kHistoryRead);
    auto* buffer = ub<float>(kRing);
    for (int q = 0; q < plan.requests; ++q) {
        const int block = plan.table[q];
        if (block < 0 || block >= plan.blocks || block % workers != worker) continue;
        const int end = min(plan.tokens, plan.start[q + 1]);
        const int start = max(0, max(end - plan.capacity, plan.start[q]));
        for (int first = start; first < end; first += kBatchRows) {
            const int rows = min(kBatchRows, end - first);
            copy_gm_to_ub(buffer, data<float>(args, kValues) + first * 512, 1, rows * 512, 0);
            copy_gm_to_ub(buffer + 4096, data<float>(args, kScore) + first * 512, 1, rows * 512, 0);
            fence<PIPE_MTE2, PIPE_MTE3>();
            for (int i = 0; i < rows; ++i) {
                const int pos = plan.pos[first + i];
                if (pos < 0 || plan.req[first + i] != q) continue;
                int row = block * plan.capacity + pos % plan.capacity;
                asc_copy_ub2gm_align(data<float>(args, kState) + row * 1024, buffer + i * 512, 2, 2048,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 2048, 16384);
            }
            fence<PIPE_MTE3, PIPE_MTE2>();
        }
    }
}

__aicore__ inline void zero_row(__ubuf__ bfloat16_t* row) {
    __VEC_SCOPE__ {
        RegTensor<uint16_t> zero;
        auto all = pset_b16(PAT_ALL);
        vdup(zero, uint16_t(0), all, MODE_ZEROING);
        for (uint16_t i = 0; i < 4; ++i)
            vsts(zero, (__ubuf__ uint16_t*)row, i * 128, NORM_B16, all);
    }
}

__aicore__ inline void publish(
    __gm__ int64_t* args, const Plan& plan, int lane, int first, int rows, bool commit_state) {
    Batch<float, 128> input;
    Batch<float, 32> cosine, sine;
    Batch<uint8_t, 64> packed;
    Batch<uint8_t, 32> scales;
    Vec<bfloat16_t, 128> weight;
    TASSIGN(input, kProjection);
    TASSIGN(cosine, kCosine);
    TASSIGN(sine, kSine);
    TASSIGN(packed, kPacked);
    TASSIGN(scales, kFactors);
    TASSIGN(weight, kKeyNorm);
    auto* latent = ub<bfloat16_t>(kNormalized);
    auto* compressed = ub<uint8_t>(kCompressed);
    auto* pairs = ub<float>(kPairs);
    if constexpr (!kPair) {
        if (rows) copy_gm_to_ub(latent, data<bfloat16_t>(args, kValues) + first * 512, 1, rows * 512, 0);
    }
    for (int i = 0; i < rows; ++i) {
        int t = first + i;
        if constexpr (kPair) {
            if (plan.pair(t)) load_pair(args, plan, t, pairs + i * 2048);
        }
        int pos = plan.pos[t];
        if constexpr (kPair) pos = pos > 0 && (pos & 1) ? pos - 1 : 0;
        auto* trig = data<float>(args, kAngles) + max(0, pos) * 64;
        asc_copy_gm2ub_align(cosine.data() + i * 32, trig, 2, 128, 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 128, kSine - kCosine);
    }
    // An odd starting position reads the old ring. Allow stores only
    // after every lane has retired those loads for the last tile.
    if constexpr (kPair) {
        if (commit_state) asc_sync_inter_arrive(PIPE_MTE2, kHistoryRead);
    }
    fence<PIPE_MTE2, PIPE_V>();
    if constexpr (kPair) {
        for (int i = 0; i < rows; ++i) {
            if (plan.pair(first + i)) pool(latent + i * 512, pairs + i * 2048);
            else zero_row(latent + i * 512);
        }
        pipe_barrier(PIPE_ALL);
    }
    if (rows) normalize(latent, ub<bfloat16_t>(kNorm), rows);
    fence<PIPE_V, PIPE_MTE3>();
    for (int i = 0; i < rows; ++i)
        asc_copy_ub2l1(kLatent.ptr() + (lane * 8 + i) * 16, latent + i * 512, 32, 1, 0, 15);
    set_intra_block(PIPE_MTE3, lane, kInputReady);
    // Pack the rotated cache row while Cube consumes the unrotated tile.
    if (rows) {
        if (plan.tokens <= kEntries) {
            last_writer(ub<int32_t>(kDuplicate), (__ubuf__ int32_t*)plan.slots.values, first, rows, plan.tokens);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
        }
        pack_values(compressed, latent, cosine.data(), sine.data(), rows);
    }
    if constexpr (kPair) {
        if (commit_state) commit(args, plan, get_block_idx(args) * 2 + lane, get_block_num(args) * 2);
    }
    if (rows) {
        fence<PIPE_V, PIPE_MTE3>();
        if (plan.tokens <= kEntries) asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
        for (int i = 0; i < rows; ++i) {
            int64_t slot = plan.target(first + i, i, true);
            if (slot >= 0)
                copy_ub_to_gm(data<uint8_t>(args, kCache) + slot * 288, compressed + i * 288, 1, 288, 0);
        }
    }
    // Even lanes without an active row owe the Cube both sides of the handshake.
    wait_intra_block(PIPE_V, lane, kOutputReady);
    if (rows) {
        postprocess<float>(packed.data(), scales.data(), input.data(), weight.data(), cosine.data(), sine.data(), rows);
        fence<PIPE_V, PIPE_MTE3>();
        for (int i = 0; i < rows; ++i) {
            int64_t slot = plan.target(first + i, i, false);
            if (slot >= 0) {
                copy_ub_to_gm(data<uint8_t>(args, kKeys) + slot * 64, packed.data() + i * 64, 1, 64, 0);
                asc_copy_ub2gm_align(data<uint8_t>(args, kScales) + slot * 4, scales.data() + i * 32,
                                     1, 4, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 4, 32);
            }
        }
    }
    pipe_barrier(PIPE_ALL);
}
#endif

}  // namespace compressed_key

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    using namespace compressed_key;
    asc_init();
    int groups = get_block_num(args);
    int tokens = args[kTokens];
    int workers = groups * 2;
    int tile = min(kBatchRows, (tokens + workers - 1) / workers);
    int passes = (tokens + workers * kBatchRows - 1) / (workers * kBatchRows);
#if defined(__DAV_CUBE__)
    if (tokens > 0) project_rows(args, passes);
#else
    int lane = get_sub_block_id(args);
    int worker = get_block_idx(args) * 2 + lane;
    if (tokens > 0) {
        copy_gm_to_ub(ub<bfloat16_t>(kNorm), data<bfloat16_t>(args, kGamma), 1, 512, 0);
        copy_gm_to_ub(ub<bfloat16_t>(kKeyNorm), data<bfloat16_t>(args, kIndexNorm), 1, 128, 0);
        Plan plan;
        plan.init(args, tokens);
        for (int i = 0; i < passes; ++i) {
            int first = (worker + i * workers) * tile;
            publish(args, plan, lane, first, max(0, min(tile, tokens - first)), i + 1 == passes);
        }
    }
#endif
    asc_sync_pipe(PIPE_ALL);
}
