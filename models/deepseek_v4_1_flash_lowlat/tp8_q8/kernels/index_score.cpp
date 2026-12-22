// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "core.hpp"

// Both index modes score one request with up to eight active query rows.
// Each product transfers all its 32-head rows to one Vector sibling.
// Alternate destinations so FIX can apply ReLU and BF16 rounding.
namespace fast::strip {
struct Data {
    bytes q, qs, w, k, ks, y;
    __gm__ int32_t *index;
    int stride_k, stride_ks, stride_out;
    int first, trips, count;
    bytes candidates = nullptr;
    int stride_pool = 0;
    bytes lengths = nullptr;
};
constexpr int Hidden = 128, Heads = 32, Tokens = 8;
constexpr int Tiles = 4, Tile = 32768;
constexpr int W = Tiles * Tile, Z = W + 1024;
constexpr int Q = 0, SQ = 16384, K = 32768, SK = 384 * 1024;
// Two alternating 128 KiB FP32 results occupy L0C. Every Vector
// consumer has two 64 KiB BF16 slots, read in 32 KiB halves.
constexpr int NBlock = 2, N = 256;
static_assert(Tokens * Heads * N == 2 * Tile && Tiles == 4);
static_assert(W == 128 * 1024 && K >= SQ + Tokens * Heads * 4);

#ifdef __DAV_CUBE__
template <int DstRows, int Rows> __aicore__ inline void take_rows(int dest, int scale, bytes src, bytes mx) {
    set_mte2_nz_para((uint64_t(DstRows) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)(uint64_t)dest, src, 0, Hidden / 2, 0, Rows, Hidden / 2, 0, false);
    set_mte2_nz_para((2ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)(uint64_t)scale, (__gm__ uint16_t *)mx, 0, 4, 0, 2,
                                Rows, 0, false);
}
template <int Page> __aicore__ inline void load(const Data &d, int pos, int dst, int ds) {
    // Merge a complete physical run only when both MX and key
    // strides are dense. The last page may be partly visible.
    if (pos + N - Page < d.count && d.stride_k == Page * 64 && d.stride_ks == Page * 4) {
        const int id = d.index[pos / Page];
        bool contiguous = true;
#pragma unroll
        for (int j = 1; j < N / Page; ++j)
            contiguous &= d.index[pos / Page + j] == id + j;
        if (contiguous) {
            take_rows<N, N>(dst, ds, d.k + id * d.stride_k, d.ks + id * d.stride_ks);
            return;
        }
    }
    // The last tile can straddle the table limit. Fill unused fragments
    // from the first valid page of this tile. Writeback clips the result.
#pragma unroll
    for (int j = 0; j < N / Page; ++j) {
        int id = d.index[pos + j * Page < d.count ? pos / Page + j : pos / Page];
        take_rows<N, Page>(dst + j * Page * 32, ds + j * Page * 4, d.k + id * d.stride_k,
                           d.ks + id * d.stride_ks);
    }
}
template <int Page> __aicore__ inline void project(const Data &d) {
    using f4 = float4_e2m1x2_t;
    constexpr int M = Tile / N, Groups = Tokens * Heads / M, RowGroups = M / 16;
    constexpr int Banks = 8;
    // Unit flag 3 pairs each MMAD with its FIX so the next producer
    // cannot overwrite a bank that FIX still owns.
    constexpr int Unit = 3;
    static_assert(M == 4 * Heads && Groups == 2);
    static_assert(K + Banks * N * 64 <= SK && SK + Banks * N * 4 <= 512 * 1024);
    static_assert(Tile * sizeof(float) * NBlock == 256 * 1024 && N * 64 * 2 <= 65536);
    if (!d.trips)
        return;
    SetLoop3Para();
    take_rows<256, 256>(Q, SQ, d.q, d.qs);
    order<PIPE_MTE2, PIPE_MTE1>();
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        load_cbuf_to_ca((__ca__ int8_t *)(uint64_t)(g * M * 64), (__cbuf__ int8_t *)Q, g * RowGroups, 0,
                        RowGroups, 2, 16, RowGroups, false);
        load_cbuf_to_ca_mx(g * M * 4, (__cbuf__ void *)SQ, g * RowGroups, 0, RowGroups, 2, 2, 2);
    }
    for (int i = 0; i < d.trips; ++i) {
        const int phase = i & 1;
        const int l = i % Banks;
        const int pos = (d.first + i) * N;
        if (i >= Banks)
            take<PIPE_MTE1, PIPE_MTE2>(l);
        load<Page>(d, pos, K + l * N * 64, SK + l * N * 4);
        order<PIPE_MTE2, PIPE_MTE1>(l);
        int b = phase * N * 64;
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(phase);
        load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)(uint64_t)(K + l * N * 64), 0, 0,
                        N / 16, 2, N / 16, N / 16, false);
        load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)(uint64_t)(SK + l * N * 4), 0, 0, N / 16, 2, 2, 2);
        if (i + Banks < d.trips)
            signal<PIPE_MTE1, PIPE_MTE2>(l);
        order<PIPE_MTE1, PIPE_M>(phase);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int t = i * Groups + g, slot = (t / 2) & 1;
            const int lane = t & 1;
            const int tag = slot + 16 * lane;
            auto c = (__cc__ float *)(uint64_t)(t % NBlock * Tile * 4);
            mad_mx(c, (__ca__ f4 *)(uint64_t)(g * M * 64), (__cb__ f4 *)(uint64_t)b, M, Hidden, N, Unit,
                   false, false, true);
            if (g + 1 == Groups && i + 2 < d.trips)
                signal<PIPE_M, PIPE_MTE1>(phase);
            if (t >= Tiles)
                wait_intra_block(PIPE_FIX, 2 + tag);
            pto_copy_matrix_cc_to_ub((__ubuf__ bfloat16_t *)(uint64_t)(2 * slot * Tile), c, 0, N, M, N, M, 0,
                                     bool(lane), 0, Unit, QuantMode_t::F322BF16, 1, false, true, 0, 0, false,
                                     false, 0, false, false, false, false, false, false);
            set_intra_block(PIPE_FIX, tag);
        }
    }
}
#else
__aicore__ inline void scale_weights(__ubuf__ bfloat16_t *input) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
#pragma unroll
        for (uint16_t i = 0; i < 4; ++i) {
            vector_bf16 x;
            vector_f32 wide;
            vlds(x, input, i * 64, UNPK_B16);
            vcvt(wide, x, p, PART_EVEN);
            vmuls(wide, wide, 0.015625f, p, MODE_ZEROING);
            vcvt(x, wide, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(x, input, i * 64, PK_B32, p);
        }
    }
}
__aicore__ inline void reduce(__ubuf__ bfloat16_t *part, __ubuf__ bfloat16_t *weight,
                              __ubuf__ bfloat16_t *result) {
    constexpr int S = Tile / (N * 2 * Heads);
    __VEC_SCOPE__ {
        auto p = pset_b16(PAT_ALL);
        vector_bf16 acc[4];
#pragma unroll
        for (uint16_t u = 0; u < 4; ++u)
            vdup(acc[u], (bfloat16_t)0, p, MODE_ZEROING);
        // Each sum visits the 32 heads in the original BF16 FMA order.
        for (uint16_t h = 0; h < Heads; ++h) {
#pragma unroll
            for (uint16_t r = 0; r < S; ++r) {
                vector_bf16 w;
                vlds(w, weight, r * Heads + h, BRC_B16);
#pragma unroll
                for (uint16_t j = 0; j < N / 128; ++j) {
                    uint16_t u = r * (N / 128) + j;
                    vector_bf16 x;
                    vlds(x, part, (r * Heads + h) * N + j * 128, NORM);
                    vmula(acc[u], x, w, p);
                }
            }
        }
#pragma unroll
        for (uint16_t u = 0; u < 4; ++u)
            vsts(acc[u], result, u * 128, NORM_B16, p);
    }
}
// A candidate is the maximum over eight consecutive logical keys.
// Preserve visible NaNs and force the last visible block into the pool.
constexpr int Limits = Z + Tiles * 1024, Best = Limits + 256, Temp = Best + Tiles * 256;
static_assert(Temp + 256 <= 248 * 1024);

template <bool Boundary>
__aicore__ inline void pool(__ubuf__ bfloat16_t *scores, __ubuf__ bfloat16_t *target,
                            __ubuf__ uint32_t *lengths, int first_column) {
    auto scratch = (__ubuf__ float *)Temp;
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        uint32_t take = 8;
        auto part = plt_b32(take, POST_UPDATE);
        vector_u32 lane;
        vector_f32 pin, nil, error;
        vci((vector_s32 &)lane, 0, INC_ORDER);
        vbr(pin, __builtin_inff());
        vbr(nil, -__builtin_inff());
        vbr(error, __builtin_nanf(""));
        for (uint16_t k = 0; k < 8; ++k) {
            vector_bf16 raw;
            vector_f32 values, best;
            vector_u32 length, begin;
            vlds(raw, scores, k * 64, UNPK_B16);
            vcvt(values, raw, all, PART_EVEN);
            if constexpr (Boundary) {
                vlds(length, lengths, k / (N / 64), BRC_B32);
                vector_u32 ids;
                MaskReg visible;
                vadds(ids, lane, uint32_t(first_column + (k % (N / 64)) * 64), all, MODE_ZEROING);
                vcmp_lt(visible, ids, length, all);
                vsel(values, values, nil, visible);
            }
            MaskReg clean, special;
            vcmp_eq(clean, values, values, all);
            // Ordinary +inf saturates to the largest finite BF16. Use
            // +inf for NaNs during reduction and restore them afterwards.
            vmins(values, values, 3.3895313892515355e38f, all, MODE_ZEROING);
            vsel(values, values, pin, clean);
            vcgmax(best, values, all);
            vcmp_eq(special, best, pin, part);
            if constexpr (Boundary) {
                vector_u32 last;
                MaskReg newest;
                vadds(last, length, 0xffffffffu, part, MODE_ZEROING);
                vshrs(last, last, 3, part, MODE_ZEROING);
                vadds(begin, lane, uint32_t(first_column / 8 + (k % (N / 64)) * 8), part, MODE_ZEROING);
                vcmp_eq(newest, begin, last, part);
                vsel(best, pin, best, newest);
            }
            vsel(best, error, best, special);
            vsts(best, scratch, k * 8, NORM_B32, part);
        }
        mem_bar(VST_VLD);
        vector_f32 merged;
        vector_bf16 packed;
        vlds(merged, scratch, 0, NORM);
        vcvt(packed, merged, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(packed, target, 0, PK_B32, all);
    }
}

template <bool Candidates> __aicore__ inline void consume(const Data &d, int lane) {
    constexpr int S = Tile / (N * 2 * Heads), Groups = Tokens / (2 * S);
    if (!d.trips)
        return;
    to_ub(W, d.w, 512);
    if constexpr (Candidates)
        to_ub(Limits, d.lengths, 8 * 4);
    order<PIPE_MTE2, PIPE_V>();
    auto w = (__ubuf__ bfloat16_t *)W;
    scale_weights(w);
    // One FIX transfer is 64 KiB. Each half uses a private output
    // until MTE3 acknowledges its store, independently of FIX.
    const int batches = (d.trips * Groups + 1 - lane) / 2;
    for (int batch = 0; batch < batches; ++batch) {
        const int product = 2 * batch + lane;
        const int i = product / Groups, g = product % Groups;
        // Ready tags 0 and 1 are independent for each sibling.
        // Return tags 2 and 3 only after consuming the second half.
        const int tag = (batch & 1) + 16 * lane;
        wait_intra_block(PIPE_V, tag);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int t = 2 * batch + part, slot = t % Tiles;
            const int first = (2 * g + part) * S;
            const int target = Z + slot * 1024;
            if (t >= Tiles)
                take<PIPE_MTE3, PIPE_V>(slot);
            reduce((__ubuf__ bfloat16_t *)(uint64_t)(slot * Tile), w + first * Heads,
                   (__ubuf__ bfloat16_t *)(uint64_t)target);
            if (part && batch + 2 < batches)
                set_intra_block(PIPE_V, 2 + tag);
            const int pos = (d.first + i) * N;
            const int valid = pos + N > d.count ? d.count - pos : N;
            const int id = Best + slot * 256;
            if constexpr (Candidates) {
                auto scores = (__ubuf__ bfloat16_t *)(uint64_t)target;
                auto peaks = (__ubuf__ bfloat16_t *)(uint64_t)id;
                auto rows = (__ubuf__ uint32_t *)Limits + first;
                // The visible lengths of nonempty rows differ by at
                // most seven. Only boundary tiles need per-row masks.
                if (pos + N <= d.count - Tokens)
                    pool<false>(scores, peaks, rows, pos);
                else
                    pool<true>(scores, peaks, rows, pos);
            }
            order<PIPE_V, PIPE_MTE3>(slot);
            copy_ubuf_to_gm_align_v2(d.y + first * d.stride_out + pos * 2, (row)(uint64_t)target, 0, S,
                                     valid * 2, 0, d.stride_out, N * 2);
            if constexpr (Candidates)
                copy_ubuf_to_gm_align_v2(d.candidates + first * d.stride_pool + pos / 4, (row)(uint64_t)id,
                                         0, S, ((valid + 7) / 8) * 2, 0, d.stride_pool, N / 4);
            if (batch + 2 < batches)
                signal<PIPE_MTE3, PIPE_V>(slot);
        }
    }
}
#endif

template <bool Candidates> __aicore__ inline void score(args_t a) {
    // The active prefix may be shorter than eight rows. Padding has
    // zero visible length. Both active modes use row zero of the table.
    auto lengths = arg<int32_t>(a, 7);
    // decode_prepare emits consecutive positions and pads with -1.
    // A visible eighth row is the last row. A partial request or a
    // zero-length compressed prefix still inspects every entry.
    int visible = int(ld_dev((__gm__ uint32_t *)(lengths + Tokens - 1), 0));
    if (!visible) {
        invalidate_list(lengths, Tokens);
#pragma unroll
        for (int i = 0; i < Tokens - 1; ++i) {
            int n = ((volatile __gm__ int32_t *)lengths)[i];
            visible = n > visible ? n : visible;
        }
    }
    const int blocks = get_block_num(a);
    const int rank = get_block_idx(a);
    const int jobs = (visible + N - 1) / N;
    int first = jobs * rank / blocks;
    int stop = jobs * (rank + 1) / blocks;
    if (first == stop)
        return;
    auto table = arg<int32_t>(a, 5);
    int stride = reinterpret_cast<__gm__ Tensor *>(a[9])->strides[0] * 2;
    auto old = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    constexpr int Page = Candidates ? 128 : 64;
    int last_page = ((stop * N < visible ? stop * N : visible) + Page - 1) / Page;
    invalidate_list(table + first * (N / Page), last_page - first * (N / Page));
    int payload = reinterpret_cast<__gm__ Tensor *>(a[3])->strides[0];
    int scales = reinterpret_cast<__gm__ Tensor *>(a[4])->strides[0];
    Data d{arg(a, 0), arg(a, 1), nullptr, arg(a, 3), arg(a, 4),    nullptr, table,
           payload,   scales,    stride,  first,     stop - first, visible};
    project<Page>(d);
#else
    set_ctrl(sbitset1(old, 60));
    Data d{nullptr, nullptr, (bytes)arg<bfloat16_t>(a, 2),
           nullptr, nullptr, (bytes)arg<bfloat16_t>(a, 9),
           nullptr, 0,       0,
           stride,  first,   stop - first,
           visible};
    if constexpr (Candidates) {
        d.candidates = (bytes)arg<bfloat16_t>(a, 10);
        d.stride_pool = reinterpret_cast<__gm__ Tensor *>(a[10])->strides[0] * 2;
        d.lengths = (bytes)lengths;
    }
    consume<Candidates>(d, get_sub_block_id(a));
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
} // namespace fast::strip

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    // Both entry signatures put the mode after their tensor arguments
    // and, in the score-only case, the active row count.
    constexpr int ScoreCandidates = 4;
    if (a[11] == ScoreCandidates)
        fast::strip::score<true>(a);
    else
        fast::strip::score<false>(a);
}
