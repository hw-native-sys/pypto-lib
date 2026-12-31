// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// The page table covers committed and appended rows. The eight token lengths
// include the inactive suffix.
#include "index_score_radix.hpp"

namespace source_task {
constexpr int InputsReady = 9, InputsLocal = 14, ScoresReady = 10;
#if MLA_SOURCE_MODE != 0
constexpr int QueryLocal = compression::SRC_LOCAL_LATENT_READY;
#endif
constexpr int QueryHalf = 128, PanelKeys = 256, KeySlots = 4, KeySlotBytes = 65536;
constexpr int DotBytes = QueryHalf * PanelKeys * sizeof(float);
constexpr int PageRows = MLA_SOURCE_MODE == 2 ? 64 : 128;
constexpr int DotSlot = DotBytes / 2;
static_assert(65536 + KeySlots * KeySlotBytes <= 512 * 1024);
static_assert(2 * DotBytes == 256 * 1024);

__aicore__ inline int length(Raw p, int token) {
    const int n = address<int32_t>(p, Lengths)[token];
    if (n < 0 || n > tensor(p, Table)->shapes[1] * PageRows ||
        (n && address<int32_t>(p, Requests)[token] != 0)) trap();
    return n;
}
#if defined(__DAV_CUBE__)
// Only a page that can intersect the append set must wait before DMA.
// Test physical IDs so arbitrary page-table permutations remain legal.
struct Append {
    int64_t low, high;
    bool acquired;
    __aicore__ inline void acquire() {
        if (!acquired) wait_intra_block(PIPE_MTE2, InputsLocal);
        acquired = true;
    }
};

__aicore__ inline void load_key_panel(Raw p, int logical, int slot, int count, Append& append) {
    using Payload = Tile<TileType::Mat, F4, 128, PanelKeys, BLayout::RowMajor, 128, PageRows, SLayout::ColMajor>;
    using ScaleTile = Tile<TileType::Mat, S, 4, PageRows, BLayout::ColMajor, 4, PageRows, SLayout::ColMajor, 32>;
    const int base = 65536 + slot * KeySlotBytes;
    auto pages = address<int32_t>(p, Table);
    for (int part = 0; part < PanelKeys / PageRows; ++part) {
        // Each head reduces only along K. Entire pages beyond the
        // causal tail have no live columns in any of the eight rows.
        if (logical + part * PageRows >= count) break;
        const int page = pages[logical / PageRows + part];
#if MLA_SOURCE_MODE != 0
        if (page >= append.low && page <= append.high) append.acquire();
#endif
        if (unsigned(page) >= tensor(p, Keys)->shapes[0]) trap();
        Payload key;
        ScaleTile scales;
        TASSIGN(key, base + part * PageRows * 32);
        TASSIGN(scales, base + 16384 + 4096 + part * PageRows * 4);
        GM<F4, 128, PageRows, 128, PageRows, Layout::DN> key_gm(
            address<F4>(p, Keys) + int64_t(page) * PageRows * 64);
        GM<S, 4, PageRows, 4, PageRows, Layout::MX_B_DN> scale_gm(
            address<S>(p, Scales) + int64_t(page) * PageRows * 4);
        TLOAD(key, key_gm);
        TLOAD(scales, scale_gm);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot + 2));
}

__aicore__ inline void score_cube(Raw p, int worker, int first, int last, int visible) {
    using Query = Tile<TileType::Mat, F4, 256, 128, BLayout::ColMajor, 256, 128, SLayout::RowMajor>;
    using QScale = Tile<TileType::Mat, S, 256, 4, BLayout::RowMajor, 256, 4, SLayout::RowMajor, 32>;
    using A = TileLeft<F4, QueryHalf, 128>;
    using SA = TileLeftScale<S, QueryHalf, 4>;
    using Key = Tile<TileType::Mat, F4, 128, PanelKeys, BLayout::RowMajor, 128, PanelKeys, SLayout::ColMajor>;
    using KS = Tile<TileType::Mat, S, 4, PanelKeys, BLayout::ColMajor, 4, PanelKeys, SLayout::ColMajor, 32>;
    using B = TileRight<F4, 128, PanelKeys>;
    using SB = TileRightScale<S, 4, PanelKeys>;
    using Dot = TileAcc<float, QueryHalf, PanelKeys>;
    using Receipt = Tile<TileType::Vec, bfloat16_t, QueryHalf, PanelKeys>;

    Append append{INT64_MAX, -1, false};
#if MLA_SOURCE_MODE != 0
    auto slots = address<int64_t>(p, Slots);
    for (int i = 0; i < 8; ++i) {
        const int64_t page = slots[i] >> (PageRows == 64 ? 6 : 7);
        if (page >= 0 && page < append.low) append.low = page;
        if (page > append.high) append.high = page;
    }
#endif
    const int panels = last - first;
    for (int slot = 0; slot < KeySlots && slot < panels; ++slot)
        load_key_panel(p, (first + slot) * PanelKeys, slot, visible, append);
#if MLA_SOURCE_MODE == 0
    append.acquire();
#else
    // Clusters 0..3 already acquired this vote to project INDEX_WK.
    if (worker >= 4) wait_intra_block(PIPE_MTE2, QueryLocal);
    // Beyond the initial ring, a future MTE2 refill may alias an
    // appended page even when none of the prefetched pages did. Put
    // the acquire before the query DMA so it orders FIX and refills.
    if (panels > KeySlots) append.acquire();
#endif
    Query query;
    QScale scales;
    TASSIGN(query, 0);
    TASSIGN(scales, 83200 - 32768);
    GM<F4, 256, 128, 256, 128> qg(address<F4>(p, source_task::Query));
    GM<S, 256, 4, 256, 4, Layout::MX_A_ND> sg(address<S>(p, QueryScale));
    TLOAD(query, qg);
    TLOAD(scales, sg);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    A a0, a1;
    SA s0, s1;
    TASSIGN(a0, 0);
    TASSIGN(a1, 16384);
    TASSIGN(s0, GetScaleAddr(a0.data()));
    TASSIGN(s1, GetScaleAddr(a1.data()));
    TEXTRACT(a0, query, 0, 0);
    TEXTRACT(a1, query, QueryHalf, 0);
    TEXTRACT(s0, scales, 0, 0);
    TEXTRACT(s1, scales, QueryHalf, 0);

    // Delivery reuses both Vector lanes' compression scratch. Even
    // readers of immutable history must acquire the final vote once.
    if (!append.acquired) wait_intra_block(PIPE_FIX, InputsLocal);
    append.acquired = true;

    for (int item = 0; item < panels; ++item) {
        const int slot = item % KeySlots;
        const auto ready = static_cast<event_t>(slot + 2);
        const int bank = item & 1;
        const auto right_free = static_cast<event_t>(bank + 2);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
        {
            const int base = 65536 + slot * KeySlotBytes;
            Key key;
            KS ks;
            B right;
            SB scale;
            Dot d0, d1;
            TASSIGN(key, base);
            TASSIGN(ks, base + 20480);
            TASSIGN(right, bank * 16384);
            TASSIGN(scale, GetScaleAddr(right.data()));
            TASSIGN(d0, 0);
            TASSIGN(d1, DotBytes);
            if (item >= 2) wait_flag(PIPE_M, PIPE_MTE1, right_free);
            TMOV(right, key);
            TMOV(scale, ks);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            if (item > 0) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            TMATMUL_MX(d0, a0, s0, right, scale);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            if (item > 0) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            TMATMUL_MX(d1, a1, s1, right, scale);
            set_flag(PIPE_M, PIPE_MTE1, right_free);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

            Receipt receive;
            TASSIGN(receive, bank * DotSlot);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            if (item >= 2) wait_intra_block(PIPE_FIX, bank * 2 + 1);
            TMOV<Receipt, Dot, AccToVecMode::SingleModeVec0>(receive, d0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            set_intra_block(PIPE_FIX, bank * 2);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
            if (item >= 2) wait_intra_block(PIPE_FIX, bank * 2 + 17);
            TMOV<Receipt, Dot, AccToVecMode::SingleModeVec1>(receive, d1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            set_intra_block(PIPE_FIX, bank * 2 + 16);
        }
        if (item + KeySlots < panels) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ready);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
            load_key_panel(p, (first + item + KeySlots) * PanelKeys, slot, visible, append);
        }
    }
    for (int slot = 0; slot < 2 && slot < panels; ++slot) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(slot + 2));
        wait_intra_block(PIPE_FIX, slot * 2 + 1);
        wait_intra_block(PIPE_FIX, slot * 2 + 17);
    }
    if (panels != 0) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    }
}
#endif

#if defined(__DAV_VEC__)
// Reduce all 32 BF16 heads in the original FMA
// order, then encode the two halves as ordered unsigned radix keys.
__tf__ __aicore__ void score_cache_page8(__ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* weights,
                                         __ubuf__ uint16_t* keys, __ubuf__ uint32_t* pool,
                                         __ubuf__ uint16_t* maxima, int row, int valid) {
    __VEC_SCOPE__ {
        auto full = pset_b16(PAT_ALL);
        auto flags = (__ubuf__ uint16_t*)142336;
        auto reduced = (__ubuf__ uint32_t*)142592;
        vector_bf16 lo, hi, a, b, w;
        vbr(lo, bfloat16_t(0));
        vbr(hi, bfloat16_t(0));
#pragma unroll 4
        for (uint16_t h = 0; h < 32; ++h) {
            const int head = row * 32 + h;
            vlds(w, weights, head, BRC_B16);
            vlds(a, src, head * 256, NORM);
            vlds(b, src, head * 256 + 128, NORM);
            vmaxs(a, a, bfloat16_t(0), full, MODE_ZEROING);
            vmaxs(b, b, bfloat16_t(0), full, MODE_ZEROING);
            vmula(lo, a, w, full, MODE_ZEROING);
            vmula(hi, b, w, full, MODE_ZEROING);
        }
        uint32_t remaining = valid > 0 ? valid : 0;
        vector_u16 zero, sign, magnitude, absolute;
        mem_bar(VST_VLD);
        vlds(magnitude, flags, 0, NORM);
        vbr(absolute, uint16_t(0x7fff));
        vbr(zero, uint16_t(0));
        vbr(sign, uint16_t(0x8000));
#pragma unroll
        for (uint16_t piece = 0; piece < 2; ++piece) {
            vector_bf16 value = piece == 0 ? lo : hi;
            vector_u16 pos, neg, key;
            vector_bool negative;
            auto live = CreatePredicate<uint16_t>(remaining);
            vector_u16 bits;
            vand(bits, (vector_u16&)value, absolute, live, MODE_ZEROING);
            vmax(magnitude, magnitude, bits, full, MODE_ZEROING);
#if MLA_SOURCE_MODE == 0
            // The reindex path canonicalizes signed zero.
            vadds(value, value, bfloat16_t(0), full, MODE_ZEROING);
#endif
            vcmps_lt(negative, (vector_s16&)value, int16_t(0), full);
            vxor(pos, (vector_u16&)value, sign, full, MODE_ZEROING);
            vnot(neg, (vector_u16&)value, full, MODE_ZEROING);
            vsel(key, neg, pos, negative);
            vsel(key, key, zero, live);
            vsts(key, keys, piece * 128, NORM_B16, full);
        }
        vsts(magnitude, flags, 0, NORM_B16, full);
#if MLA_SOURCE_MODE != 2
        mem_bar(VST_VLD);
        auto all = pset_b32(PAT_ALL);
        for (uint16_t part = 0; part < 4; ++part) {
            vector_u32 k, lane;
            vlds((vector_u16&)k, keys, part * 64, UNPK_B16);
#if MLA_SOURCE_MODE == 1
            // Eight consecutive token keys per block. L20 reserves the
            // newest visible block by replacing its maximum with +inf.
            uint32_t count = 8;
            auto eight = CreatePredicate<uint32_t>(count);
            vector_u32 peak, infinity;
            vector_bool newest;
            vcgmax(peak, k, all);
            vci((vector_s32&)lane, int32_t(part * 8), INC_ORDER);
            vcmps_eq(newest, lane, uint32_t(valid - 1) >> 3, eight);
            vbr(infinity, 0xff80u);
            vsel(peak, infinity, peak, newest);
            vsts(peak, reduced, part * 8, NORM_B32, eight);
#else
            vector_u32 block, present, empty;
            vector_bool member;
            vci((vector_s32&)lane, int32_t(part * 64), INC_ORDER);
            vshrs(block, lane, 3, all, MODE_ZEROING);
            vgather2(present, pool, block, all);
            vcmps_ne(member, present, 0u, all);
            vbr(empty, 0u);
            vsel(k, k, empty, member);
            vsts((vector_u16&)k, keys, part * 64, PK_B32, all);
#endif
        }
#if MLA_SOURCE_MODE == 1
        mem_bar(VST_VLD);
        uint32_t cells = 32;
        vector_u32 values;
        vlds(values, reduced, 0, NORM);
        vsts((vector_u16&)values, maxima, 0, PK_B32, CreatePredicate<uint32_t>(cells));
#endif
#endif
    }
}

__tf__ __aicore__ void max_magnitude(__ubuf__ uint16_t* flags, __ubuf__ uint16_t* result) {
    __VEC_SCOPE__ {
        vector_u16 value, peak;
        vlds(value, flags, 0, NORM);
        vcmax(peak, value, pset_b16(PAT_ALL), MODE_ZEROING);
        vsts(peak, result, 0, NORM_B16, pset_b16(PAT_VL1));
    }
}

__aicore__ inline void score_vector(Raw args, int lane, int first, int last) {
    const int start = 4 * lane;
    constexpr int KeyBase = 131072, BlockBase = 135168, MaskBase = 136192;
    static_assert(2 * DotSlot == KeyBase && MaskBase + 2 * 512 <= WeightBase - 512);
    Vec<uint16_t, 1, 128> magnitude;
    TASSIGN(magnitude, 142336);
    TEXPANDS(magnitude, uint16_t(0));
    prepare_weights(address<bfloat16_t>(args, Weights), 8);
    int n[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) n[i] = address<int32_t>(args, Lengths)[start + i];
    const int pitch = tensor(args, Scores)->strides[0];
    for (int panel = first; panel < last; ++panel) {
        const int slot = (panel - first) & 1;
        const int logical = panel * PanelKeys;
        const int key = KeyBase + slot * 2048;
        const int block = BlockBase + slot * 256;
        const int mask = MaskBase + slot * 512;
        const auto event = static_cast<event_t>(slot + 2);
#if MLA_SOURCE_MODE == 0
        const int stride = tensor(args, PoolMask)->strides[0];
        if (panel >= first + 2) wait_flag(PIPE_V, PIPE_MTE2, event);
        pto_copy_gm_to_ubuf_align_v2(ub<uint8_t>(mask),
            reinterpret_cast<__gm__ uint8_t*>(address<uint32_t>(args, PoolMask) + start * stride + logical / 8),
            0, 4, 128, 0, 0, false, static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep), stride * 4, 128);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
#endif
        if (panel >= first + 2) wait_flag(PIPE_MTE3, PIPE_V, event);
        wait_intra_block(PIPE_V, slot * 2);
        for (int i = 0; i < 4; ++i) {
            score_cache_page8(ub<bfloat16_t>(slot * DotSlot), ub<bfloat16_t>(WeightBase + 1024 + start * 64),
                              ub<uint16_t>(key + i * 512), ub<uint32_t>(mask + i * 128),
                              ub<uint16_t>(block + i * 64), i, n[i] - logical);
        }
        set_intra_block(PIPE_V, slot * 2 + 1);
#if MLA_SOURCE_MODE == 0
        if (panel + 2 < last) set_flag(PIPE_V, PIPE_MTE2, event);
#endif
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
        auto scores = address<uint16_t>(args, Scores) + start * pitch + logical;
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(scores),
                                     ub<uint8_t>(key), 0, 4, 512, 0, pitch * 2, 512);
#if MLA_SOURCE_MODE == 1
        const int stride = tensor(args, Blocks)->strides[0];
        auto blocks = address<uint16_t>(args, Blocks) + start * stride + logical / 8;
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(blocks),
                                     ub<uint8_t>(block), 0, 4, 64, 0, stride * 2, 64);
#endif
        if (panel + 2 < last) set_flag(PIPE_MTE3, PIPE_V, event);
    }
    Vec<uint16_t, 1, 16> peak;
    TASSIGN(peak, 142592);
    max_magnitude(magnitude.data(), peak.data());
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    if (peak.GetValue(0) >= 0x7f80u) trap();
}

// After ScoresReady, Q-A, normalization and all compression operands
// have retired. Reuse the first 144 KiB of Scratch for 48 disjoint lists.
constexpr int ShardRows = Stripes * MergeRows, ShardBytes = Winners * 2, IdBytes = Winners * 4;
static_assert(ShardRows * (ShardBytes + IdBytes) <= CompressOffset);
__aicore__ inline __gm__ uint8_t* candidates(Raw args, int row, int shard) {
    return address<uint8_t>(args, Scratch) + (row * Stripes + shard) * ShardBytes;
}
__aicore__ inline __gm__ uint8_t* positions(Raw args, int row, int shard) {
    return address<uint8_t>(args, Scratch) + ShardRows * ShardBytes + (row * Stripes + shard) * IdBytes;
}

__aicore__ inline void select_shard(Raw args, int row, int shard, int shards) {
    const int n = address<int32_t>(args, Lengths)[row];
    auto scores = address<uint16_t>(args, Scores) + row * tensor(args, Scores)->strides[0];
    const int result = scan(scores, n, 512, MLA_SOURCE_MODE == 0 ? 0 : 2, shard, shards);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    pto_copy_ubuf_to_gm_align_v2(candidates(args, row, shard), ub<uint8_t>(CarryBase),
                                 0, 1, ShardBytes, 0, ShardBytes, ShardBytes);
    pto_copy_ubuf_to_gm_align_v2(positions(args, row, shard), ub<uint8_t>(result),
                                 0, 1, IdBytes, 0, IdBytes, IdBytes);
}

__aicore__ inline void select_attention(Raw args, int row, int shards) {
    const int n = address<int32_t>(args, Lengths)[row];
    const int pages = (n + PageRows - 1) / PageRows;
    if (pages) read_bytes(ub<uint8_t>(131072), address<uint8_t>(args, Table), pages * 4);
    const int pitch = tensor(args, Scores)->strides[0];
    auto scores = address<uint16_t>(args, Scores) + row * pitch;
    int result = IdBase;
    if (shards == 1) {
        result = scan(scores, n, 512, MLA_SOURCE_MODE == 0 ? 0 : 2);
    } else {
        read_bytes(ub<uint8_t>(0), candidates(args, row, 0), shards * ShardBytes);
        read_bytes(ub<uint8_t>(MergeIds), positions(args, row, 0), shards * IdBytes);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        merge_shards(shards);
    }
    if (pages) {
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        map_pages(ub<uint32_t>(result), ub<uint32_t>(131072), PageRows == 64 ? 6 : 7);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    auto dest = address<uint32_t>(args, Selected) + row * tensor(args, Selected)->strides[0];
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(dest), ub<uint8_t>(result),
                                 0, 1, 2048, 0, 2048, 2048);
}

#if MLA_SOURCE_MODE == 1
__aicore__ inline void select_pool(Raw args, int row, int width) {
    const int n = (length(args, row) + 7) / 8;
    auto blocks = address<uint16_t>(args, Blocks) + row * tensor(args, Blocks)->strides[0];
    const int result = scan(blocks, n, 2048, 4);
    auto pool = address<uint32_t>(args, PoolMask) + row * tensor(args, PoolMask)->strides[0];
    // Only panel-aligned words accessed by the next four Sources are live.
    for (int start = 0; start < width; start += 16384) {
        int size = width - start < 16384 ? width - start : 16384;
        if (start) PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
        mark_pool(ub<uint32_t>(131072), ub<uint32_t>(result), start, size, n < 2048 ? n : 2048);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(pool + start),
                                     ub<uint8_t>(131072), 0, 1, size * 4, 0, size * 4, size * 4);
    }
}
#endif
#endif

__aicore__ inline void run_indexer(Raw args, int worker) {
    int visible = 0;
    for (int i = 0; i < 8; ++i) {
        const int n = length(args, i);
        visible = visible < n ? n : visible;
    }
    const int panels = (visible + PanelKeys - 1) / PanelKeys;
    const int first = panels * worker / 32, last = panels * (worker + 1) / 32;
#if defined(__DAV_CUBE__)
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    if (first != last) {
        score_cube(args, worker, first, last, visible);
    } else {
#if MLA_SOURCE_MODE != 0
        if (worker >= 4) wait_intra_block(PIPE_MTE2, QueryLocal);
#endif
        wait_intra_block(PIPE_MTE2, InputsLocal);
    }
    set_ctrl(saved);
#else
    const int lane = get_sub_block_id(args);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    if (first != last) score_vector(args, lane, first, last);
    mega_sync::aiv_barrier_ddr<ScoresReady>();
    const int row = merge_row(worker);
    const bool reducer = unsigned(row) < MergeRows;
    const int shards = runs(visible);
    constexpr int CandidatesReady = 11;
    if (shards > 1) {
        if (!reducer) {
            const int leaf = leaf_index(worker, lane);
            select_shard(args, leaf % MergeRows, leaf / MergeRows, shards);
        }
        // The pool and the final score merge read disjoint ranges. Only
        // the eight V1 owners need this grant on their load queue.
        mega_sync::aiv_signal<CandidatesReady>();
        if (reducer && lane) mega_sync::aiv_wait<CandidatesReady, PIPE_MTE2>();
        else mega_sync::aiv_wait<CandidatesReady, PIPE_MTE3>();
    }
    if (reducer && lane) select_attention(args, row, shards);
#if MLA_SOURCE_MODE == 1
    if (reducer && !lane) select_pool(args, row, panels * 32);
#endif
#endif
}
} // namespace source_task
