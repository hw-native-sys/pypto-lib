// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// S8 query weighting and two-pass radix threshold from pure-asc-k7
// select/index_score_radix.hpp. The rank is parameterized for the L20 pool.
namespace source_task {
using F4 = float4_e2m1x2_t;
using S = float8_e8m0_t;

template <typename T, int R, int C, int BR, int BC, Layout L = Layout::ND>
using GM = GlobalTensor<T, TileShape2D<T, R, C, L>, BaseShape2D<T, BR, BC, L>, L>;
template <typename T, int R, int C>
using Vec = Tile<TileType::Vec, T, R, C>;
#if defined(__DAV_VEC__)
constexpr int WeightBase = 139264;
template <int QueryRows = 8>
__aicore__ inline void prepare_weights(__gm__ bfloat16_t* weights, int count) {
    Tile<TileType::Vec, bfloat16_t, QueryRows, 32, BLayout::RowMajor, DYNAMIC, 32> weight(count);
    Vec<bfloat16_t, 1, QueryRows * 32> weight_raw;
    Vec<float, 1, QueryRows * 32> scaled;
    Vec<bfloat16_t, 1, QueryRows * 32> rounded;
    constexpr int weight_raw_base = WeightBase - 512;
    TASSIGN(weight, weight_raw_base);
    TASSIGN(weight_raw, weight_raw_base);
    TASSIGN(scaled, WeightBase);
    TASSIGN(rounded, WeightBase + QueryRows * 32 * sizeof(float));
    GM<bfloat16_t, DYNAMIC, 32, DYNAMIC, 32> wg(weights,
        TileShape2D<bfloat16_t, DYNAMIC, 32>(count, 32), BaseShape2D<bfloat16_t, DYNAMIC, 32>(count, 32));
    // Preserve the previous fragment's vector reads before reusing weight storage.
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(weight, wg);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(scaled, weight_raw, RoundMode::CAST_RINT);
    TMULS(scaled, scaled, 0.015625f);
    TCVT(rounded, scaled, RoundMode::CAST_RINT);
}

template <typename T>
__aicore__ inline __ubuf__ T* ub(int offset) {
    Vec<T, 1, 32> tile;
    TASSIGN(tile, offset);
    return tile.data();
}
__aicore__ inline void threshold_bin(vector_u16 h0, vector_u16 h1, vector_u16& rank,
                                    vector_u16& bin, vector_u16& residual) {
    vector_u16 i0, i1, c0, c1, previous0, previous1, zero, missing;
    vector_bool ge0, ge1, before0, before1;
    auto full = pset_b16(PAT_ALL);
    vci((vector_s16&)i0, int16_t(0), INC_ORDER);
    vci((vector_s16&)i1, int16_t(128), INC_ORDER);
    vbr(zero, uint16_t(0));
    vbr(missing, uint16_t(65535));
    vcmp_ge(ge0, h0, rank, full);
    vcmp_ge(ge1, h1, rank, full);
    vsel(c0, i0, missing, ge0);
    vsel(c1, i1, missing, ge1);
    vmin(c0, c0, c1, full, MODE_ZEROING);
    vcmin(c1, c0, full, MODE_ZEROING);
    vdup(bin, c1, full, POS_LOWEST, MODE_ZEROING);
    vcmp_lt(before0, i0, bin, full);
    vcmp_lt(before1, i1, bin, full);
    vsel(previous0, h0, zero, before0);
    vsel(previous1, h1, zero, before1);
    vmax(previous0, previous0, previous1, full, MODE_ZEROING);
    vcmax(previous1, previous0, full, MODE_ZEROING);
    vdup(previous0, previous1, full, POS_LOWEST, MODE_ZEROING);
    vcmp_eq(ge0, i0, bin, full);
    vcmp_eq(ge1, i1, bin, full);
    vsel(c0, h0, zero, ge0);
    vsel(c1, h1, zero, ge1);
    vmax(c0, c0, c1, full, MODE_ZEROING);
    vcmax(c1, c0, full, MODE_ZEROING);
    vdup(c0, c1, full, POS_LOWEST, MODE_ZEROING);
    vsub(residual, c0, rank, full, MODE_ZEROING);
    vsub(rank, rank, previous0, full, MODE_ZEROING);
}
__aicore__ inline void find_threshold(__ubuf__ uint16_t* keys, int width,
                                      __ubuf__ uint16_t* scratch, int keep,
                                      vector_u16& key_cutoff, vector_u16& key_boundary) {
    vector_u16 h0, h1, h2, h3, rank, bin, residual, cutoff;
    vector_u8 lo, hi, prefix;
    vector_bool selected;
    auto full = pset_b16(PAT_ALL);
    {
        vbr(h0, uint16_t(0));
        vbr(h1, uint16_t(0));
        vbr(h2, uint16_t(0));
        vbr(h3, uint16_t(0));
        uint32_t remaining = width;
        for (uint16_t c = 0; c < (width + 255) / 256; c += 2) {
            auto mask = CreatePredicate<uint8_t>(remaining);
            vlds(lo, hi, (__ubuf__ uint8_t*)keys, c * 512, DINTLV_B8);
            chistv2(h0, hi, mask, Bin_N0);
            chistv2(h1, hi, mask, Bin_N1);
            if (c + 1 < (width + 255) / 256) {
                mask = CreatePredicate<uint8_t>(remaining);
                vlds(lo, hi, (__ubuf__ uint8_t*)keys, (c + 1) * 512, DINTLV_B8);
                chistv2(h2, hi, mask, Bin_N0);
                chistv2(h3, hi, mask, Bin_N1);
            }
        }
        vadd(h0, h0, h2, full, MODE_ZEROING);
        vadd(h1, h1, h3, full, MODE_ZEROING);
    }
    vbr(rank, uint16_t(width - keep + 1));
    threshold_bin(h0, h1, rank, bin, residual);
    vpack(prefix, bin, LOWER);
    auto full8 = pset_b8(PAT_ALL);
    vdup(prefix, prefix, full8, POS_LOWEST, MODE_ZEROING);
    vshls(cutoff, bin, 8, full, MODE_ZEROING);
    vbr(h0, uint16_t(0));
    vbr(h1, uint16_t(0));
    vbr(h2, uint16_t(0));
    vbr(h3, uint16_t(0));
    uint32_t remaining = width;
    for (uint16_t c = 0; c < (width + 255) / 256; c += 2) {
        auto mask = CreatePredicate<uint8_t>(remaining);
        vlds(lo, hi, (__ubuf__ uint8_t*)keys, c * 512, DINTLV_B8);
        vcmp_eq(selected, hi, prefix, mask);
        chistv2(h0, lo, selected, Bin_N0);
        chistv2(h1, lo, selected, Bin_N1);
        if (c + 1 < (width + 255) / 256) {
            mask = CreatePredicate<uint8_t>(remaining);
            vlds(lo, hi, (__ubuf__ uint8_t*)keys, (c + 1) * 512, DINTLV_B8);
            vcmp_eq(selected, hi, prefix, mask);
            chistv2(h2, lo, selected, Bin_N0);
            chistv2(h3, lo, selected, Bin_N1);
        }
    }
    vadd(h0, h0, h2, full, MODE_ZEROING);
    vadd(h1, h1, h3, full, MODE_ZEROING);
    threshold_bin(h0, h1, rank, bin, residual);
    vor(cutoff, cutoff, bin, full, MODE_ZEROING);
    vector_u16 key, lane, squeezed;
    vector_align align;
    auto out = scratch;
    sprclr(SPR_AR);
    remaining = width;
    for (uint16_t c = 0; c < (width + 127) / 128; ++c) {
        auto mask = CreatePredicate<uint16_t>(remaining);
        vlds(key, keys, c * 128, NORM);
        vci((vector_s16&)lane, int16_t(c * 128), INC_ORDER);
        vcmp_eq(selected, key, cutoff, mask);
        vsqz(squeezed, lane, selected, MODE_STORED);
        vstur(align, squeezed, out, POST_UPDATE);
    }
    vstar(align, out);
    mem_bar(VST_VLD);
    vector_u32 index, shift, packed;
    auto full32 = pset_b32(PAT_ALL);
    vcvt(index, residual, full, PART_EVEN);
    vbr(shift, 1u);
    vand(shift, shift, index, full32, MODE_ZEROING);
    vshls(shift, shift, 4, full32, MODE_ZEROING);
    vshrs(index, index, 1, full32, MODE_ZEROING);
    vgather2(packed, (__ubuf__ uint32_t*)scratch, index, full32);
    vshr(packed, packed, (vector_s32&)shift, full32, MODE_ZEROING);
    vpack(lane, packed, LOWER);
    key_cutoff = cutoff;
    vdup(key_boundary, lane, full, POS_LOWEST, MODE_ZEROING);
}

// Compress winning positions in scan order. Carry keys and logical IDs
// across long scans. The 16-bit positions are local to one scan only.
__tf__ __aicore__ void select_keys(__ubuf__ uint16_t* src, __ubuf__ uint16_t* scratch,
                                    __ubuf__ uint32_t* offsets, __ubuf__ uint32_t* previous,
                                    __ubuf__ uint32_t* out, __ubuf__ uint16_t* next,
                                    int width, int carry, int limit, bool more) {
    __VEC_SCOPE__ {
        vector_u16 cutoff, boundary, key, lane, squeezed, empty;
        auto full = pset_b16(PAT_ALL);
        auto all = pset_b32(PAT_ALL);
        if (width > limit) {
            find_threshold(src, width, scratch, limit, cutoff, boundary);
            mem_bar(VLD_VST);
        } else {
            vbr(cutoff, uint16_t(0));
            vbr(boundary, uint16_t(0));
        }
        vbr(empty, uint16_t(65535));
        for (uint16_t c = 0; c < limit / 128; ++c) vsts(empty, scratch, c * 128, NORM_B16, full);
        mem_bar(VST_VST);
        vector_align align;
        sprclr(SPR_AR);
        auto dst = scratch;
        uint32_t remaining = width;
        for (uint16_t c = 0; c < (width + 127) / 128; ++c) {
            auto mask = CreatePredicate<uint16_t>(remaining);
            vector_bool strict, eq, early, keep, valid;
            vlds(key, src, c * 128, NORM);
            vci((vector_s16&)lane, int16_t(c * 128), INC_ORDER);
            vcmp_gt(strict, key, cutoff, mask);
            vcmp_eq(eq, key, cutoff, mask);
            vcmp_le(early, lane, boundary, mask);
            pand(eq, eq, early, mask);
            por(keep, strict, eq, mask);
            vcmps_ne(valid, key, uint16_t(0), mask);
            pand(keep, keep, valid, mask);
            vsqz(squeezed, lane, keep, MODE_STORED);
            vstur(align, squeezed, dst, POST_UPDATE);
        }
        vstar(align, dst);
        mem_bar(VST_VLD);
        for (uint16_t c = 0; c < limit / 64; ++c) {
            vector_u32 pos, id, page, old, offset, local, invalid;
            vector_bool active, from_old, fresh;
            vlds((vector_u16&)pos, scratch, c * 64, UNPK_B16);
            vcmps_ne(active, pos, 65535u, all);
            vcmps_lt(from_old, pos, uint32_t(carry), active);
            vcmps_ge(fresh, pos, uint32_t(carry), active);
            vadds(local, pos, uint32_t(-carry), fresh, MODE_ZEROING);
            vshrs(page, local, 11, fresh, MODE_ZEROING);
            vgather2(offset, offsets, page, fresh);
            vadd(id, local, offset, fresh, MODE_ZEROING);
            if (carry) {
                vgather2(old, previous, pos, from_old);
                vsel(id, old, id, from_old);
            }
            vbr(invalid, 0xffffffffu);
            vsel(id, id, invalid, active);
            vsts(id, out, c * 64, NORM_B32, all);
            if (more) {
                vector_u32 pair, shift, bits;
                vbr(shift, 1u);
                vand(shift, pos, shift, all, MODE_ZEROING);
                vshls(shift, shift, 4, all, MODE_ZEROING);
                vshrs(pair, pos, 1, all, MODE_ZEROING);
                vbr(bits, 0u);
                vgather2(bits, (__ubuf__ uint32_t*)src, pair, active);
                vshr(bits, bits, (vector_s32&)shift, all, MODE_ZEROING);
                vsts((vector_u16&)bits, next, c * 64, PK_B32, all);
            }
        }
    }
}

// The paging ABI hashes the first two BF16 scores. The native keys include
// a sign transformation, which must be inverted before generating the seed.
__aicore__ inline unsigned original_bits(unsigned k) {
    return (k & 0x8000) ? (k ^ 0x8000) : (k ^ 0xffff);
}

struct ScanPage {
    int start;
    int count;
};

// PyPTO TopkPermGenerator. The last physical page straddles the warmup
// boundary. Keep its two pieces in the same order even across scan waves.
__aicore__ inline ScanPage scan_page(int n, int i, int warmup, uint32_t seed) {
    const int pages = (n + 2047) / 2048;
    if (!warmup || pages <= warmup)
        return {i * 2048, n - i * 2048 < 2048 ? n - i * 2048 : 2048};
    const int end = (n - 2048 + 127) & ~127;
    if (i == warmup - 1) return {end, n - end};
    if (i == pages - 1) return {(pages - 2) * 2048, end - (pages - 2) * 2048};
    const unsigned size = pages - 2;
    const unsigned pivot = (seed >> 16) % size;
    unsigned v = i < warmup - 1 ? i : i - 1;
    v = (v * 65537u + uint16_t(seed)) % size;
    v = v <= pivot ? pivot - v : size + pivot - v;
    return {int((v * 65521u + pivot) % size) * 2048, 2048};
}

constexpr int WavePages = 10, Wave = WavePages * 2048, MaxKeep = 2048;
constexpr int ScratchBase = 49152, IdBase = 98304, OffsetBase = 114688, CarryBase = 115200;
static_assert(Wave + MaxKeep < 32768 && (Wave + MaxKeep) * 2 <= ScratchBase);
static_assert(IdBase + 2 * MaxKeep * 4 == OffsetBase && CarryBase + MaxKeep * 2 < 131072);

__aicore__ inline void read_bytes(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, int size) {
    // A short shuffled page sits inside the scan. MTE2 writes a whole
    // final 32-byte block, even over a cleared gap. Replicating the first
    // byte there can turn padding into winning keys beyond the causal end.
    pto_set_tload_pad_val<TileType::Vec>(0);
    pto_copy_gm_to_ubuf_align_v2(dst, src, 0, 1, size, 0, 0, true,
                                static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep), 0, 0);
}

// Split only single-wave attention rows. Each owner keeps the stable
// top 512 of a contiguous range in the original (possibly shuffled)
// traversal. Concatenating these lists preserves the order of all global
// winners, including an arbitrarily large tie at the boundary.
__aicore__ inline int scan(__gm__ uint16_t* keys, int n, int limit, int warmup,
                           int shard = 0, int shards = 1) {
    const int pages = (n + 2047) / 2048;
    uint32_t seed = 0;
    if (warmup && pages > warmup) {
        const uint32_t first = ld_dev(reinterpret_cast<__gm__ uint32_t*>(keys), 0);
        seed = (original_bits(first & 65535) | (original_bits(first >> 16) << 16)) ^ uint32_t(n);
    }
    const int begin = pages * shard / shards;
    const int end = pages * (shard + 1) / shards;
    int result = IdBase;
    int carry = 0;
    for (int first = begin; first < end; first += WavePages) {
        const int count = end - first < WavePages ? end - first : WavePages;
        const bool more = first + count < end;
        const int previous = result;
        result = (first / WavePages & 1) ? IdBase + 8192 : IdBase;
        Vec<uint32_t, 1, 64> offsets;
        TASSIGN(offsets, OffsetBase);
        if (carry) {
            Vec<uint16_t, 1, 2048> a, b;
            TASSIGN(a, 0);
            TASSIGN(b, CarryBase);
            TMOV(a, b);
        }
        // The one short page inside warmup may leave a gap. Zero is
        // below every legal BF16 key, including negative infinity.
        if (warmup > first && warmup <= first + count && pages > warmup) {
            Vec<uint16_t, 1, 2048> gap;
            TASSIGN(gap, (warmup - 1 - first) * 4096);
            TEXPANDS(gap, uint16_t(0));
        }
        PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
        int width = carry;
        for (int j = 0; j < count; ++j) {
            const auto page = scan_page(n, first + j, warmup, seed);
            offsets.SetValue(j, uint32_t(page.start - j * 2048));
            const int pos = carry + j * 2048;
            read_bytes(ub<uint8_t>(pos * 2), reinterpret_cast<__gm__ uint8_t*>(keys + page.start), page.count * 2);
            width = pos + page.count;
        }
        PtoSetWaitFlag<PIPE_S, PIPE_V>();
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        select_keys(ub<uint16_t>(0), ub<uint16_t>(ScratchBase), offsets.data(), ub<uint32_t>(previous),
                    ub<uint32_t>(result), ub<uint16_t>(CarryBase), width, carry, limit, more || shards > 1);
        if (more) PtoSetWaitFlag<PIPE_V, PIPE_S>();
        carry = limit;
    }
    if (begin == end) {
        if (shards > 1) {
            Vec<uint16_t, 1, 512> zeros;
            TASSIGN(zeros, CarryBase);
            TEXPANDS(zeros, uint16_t(0));
        }
        Vec<uint32_t, 1, 512> empty;
        TASSIGN(empty, result);
        TEXPANDS(empty, uint32_t(-1));
    }
    return result;
}

__aicore__ inline void merge_shards(int shards) {
    // All candidates carry logical IDs. Their order, not the numerical
    // ID, breaks ties. The second scan reads at most 2048 keys.
    const int width = shards * 512;
    select_keys(ub<uint16_t>(0), ub<uint16_t>(ScratchBase), ub<uint32_t>(OffsetBase),
                ub<uint32_t>(IdBase + 8192), ub<uint32_t>(IdBase), ub<uint16_t>(CarryBase),
                width, width, 512, false);
}

__tf__ __aicore__ void map_pages(__ubuf__ uint32_t* ids, __ubuf__ uint32_t* pages, int shift) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_u32 pos, p, page, mask, offset;
        vbr(mask, uint32_t((1 << shift) - 1));
        for (uint16_t c = 0; c < 8; ++c) {
            vector_bool valid;
            vlds(pos, ids, c * 64, NORM);
            vcmps_ne(valid, pos, 0xffffffffu, all);
            vshrs(p, pos, shift, all, MODE_ZEROING);
            vgather2(page, pages, p, valid);
            vshls(page, page, shift, all, MODE_ZEROING);
            vand(offset, pos, mask, all, MODE_ZEROING);
            vadd(pos, page, offset, valid, MODE_MERGING);
            vsts(pos, ids, c * 64, NORM_B32, all);
        }
    }
}

#if K7_SOURCE == 1
__tf__ __aicore__ void mark_pool(__ubuf__ uint32_t* out, __ubuf__ uint32_t* ids, int start,
                                  int size, int count) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_u32 zeros, ones, index;
        vbr(zeros, 0u);
        vbr(ones, 1u);
        for (uint16_t c = 0; c < (size + 63) / 64; ++c) vsts(zeros, out, c * 64, NORM_B32, all);
        mem_bar(VST_VST);
        uint32_t left = count;
        for (uint16_t c = 0; c < (count + 63) / 64; ++c) {
            auto active = CreatePredicate<uint32_t>(left);
            vector_bool live;
            vlds(index, ids, c * 64, NORM);
            vadds(index, index, uint32_t(-start), all, MODE_ZEROING);
            vcmps_lt(live, index, uint32_t(size), active);
            vscatter(ones, out, index, live);
        }
    }
}
#endif
#endif
} // namespace source_task
