// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "ascend_kernels/select/indexer_remap.hpp"
#include "dsv41_k7/source_local_worktrace.hpp"
#include "dsv41_k7/source_peer_layout.hpp"
#include "ascend_kernels/select/indexer_resident_plan.hpp"

namespace dsv41::aux::source_scan {

constexpr int LongKeys = 64;
constexpr int ScanRows = 8;
constexpr int ScanSplits = 4;
static_assert(ScanRows * ScanSplits <= Clusters);
constexpr int ScoreWords = 2 * Pool;
constexpr int LongPoolPrefix = 320;
constexpr int ScanPage = 128;
constexpr int PrefixWords = ScanPage + 8;
constexpr int PairKeys = 2 * ScanPage;
constexpr int PairPrefixWords = PairKeys + 16;
constexpr uint32_t InvalidPriority = 0xff800000u;
constexpr int ScanProducers = 2 * ScanSplits;
constexpr int ProducerWords = ScanProducers * Top;
constexpr int LongPoolOffset = 0;
static_assert(ProducerWords <= ScoreWords);
constexpr int CoarseTileWords = LongKeys / Coarse;
static_assert(LongPoolOffset + LongPoolPrefix <= ScoreWords);
constexpr int LongAnchorMin = 4096;
constexpr int LongAnchorMax = 18432;

__aicore__ inline bool long_scan_eligible(const __gm__ SourceArgs& args)
{
    if (args.ratio != 1 && args.ratio != 2) return false;
    if (args.rows != ScanRows || args.fine.ranks != MaxRanks || args.coarse.ranks != MaxRanks) return false;
    auto* scan = pointer<int64_t>(args.scan);
    if (scan[15] != 2 || scan[19] != MaxRanks || scan[11] != 128 / args.ratio) return false;
    const int anchor = ::dsv41::load_device_i32(pointer<int32_t>(args.request));
    return anchor >= LongAnchorMin && anchor <= LongAnchorMax;
}

struct LongScan {
    int anchor, length, row, rank_first, blocks, tiles;
    bool planned;

    __aicore__ inline LongScan(__gm__ int64_t* scan, int scan_row, int stripe = -1)
        : anchor(::dsv41::load_device_i32(phase2_data<int32_t>(scan, 5))), length(0), row(scan_row), rank_first(0),
          blocks(0), tiles(0), planned(false)
    {
        auto* request = phase2_data<int32_t>(scan, 5);
        if (row >= ::dsv41::load_device_i32(request + 1)) return;
        length = (anchor + row + 1) / static_cast<int>(scan[14]);
        // A row owner enumerates all eight key stripes. Legacy callers
        // supply a query row and use the packet's logical rank as stripe.
        rank_first = ((stripe < 0 ? static_cast<int>(scan[10]) : stripe) + row) % MaxRanks;
        int limit = (length + Coarse - 1) / Coarse;
        if (scan[16]) {
            auto* plan = phase2_data<int32_t>(scan, 6) + row * (Pool + 16);
            planned = ::dsv41::load_device_i32(plan + Pool) == 0;
            limit = ::dsv41::load_device_i32(plan + Pool + 1);
        }
        blocks = limit > rank_first ? (limit - rank_first + MaxRanks - 1) / MaxRanks : 0;
        tiles = (blocks + LongKeys / Coarse - 1) / (LongKeys / Coarse);
    }
};

__aicore__ inline __gm__ uint32_t* long_pool_slot(const __gm__ Mesh& mesh, int sender, int row)
{
    return pointer<uint32_t>(mesh.inbox) +
        ((mesh.phase * MaxRanks + sender) * ScanRows + row) * ScoreWords + LongPoolOffset;
}

__aicore__ inline __gm__ uint32_t* scan_runs(const __gm__ SourceArgs& args, int row)
{
    // At 16K C1A the eight producers may occupy all 4096 words.
    // The local pool is private and unused by the long-scan exchange.
    return pointer<uint32_t>(args.local_pool) + row * ScoreWords;
}

#ifdef __DAV_VEC__
__aicore__ inline void plan_long_scan(__gm__ int64_t* packet, int row)
{
    constexpr int PlanStride = Pool + 16;
    auto* pool = phase2_data<int32_t>(packet, 0) + row * Pool;
    auto* request = phase2_data<int32_t>(packet, 1);
    auto* out = phase2_data<int32_t>(packet, 3) + row * PlanStride;
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    const int blocks = row < req_width ? (req_anchor + row + Coarse) / Coarse : 0;
    WordTile<Pool> ids;
    WordTile<16> meta;
    TASSIGN(ids, 0);
    TASSIGN(meta, Pool * sizeof(int32_t));
    GlobalRow<Pool> from(pool);
    TLOAD(ids, from);
    TEXPANDS(meta, -1);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    // The coarse merge publishes an ascending, unique prefix and -1 padding.
    int first = 0, last = Pool;
    while (first < last) {
        const int middle = (first + last) / 2;
        const int id = ids.GetValue(middle);
        if (id >= 0 && id < blocks) first = middle + 1;
        else last = middle;
    }
    meta.SetValue(0, first == blocks);
    meta.SetValue(1, first);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    GlobalRow<Pool> to(out);
    GlobalRow<16> tail(out + Pool);
    TSTORE(to, ids);
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(tail, meta);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
}

using LongRaw = Tile<TileType::Vec, uint8_t, LongKeys, RawStride>;
using LongCodes = Tile<TileType::Vec, uint32_t, 1, LongKeys>;
using LongDots = Tile<TileType::Vec, bfloat16_t, Heads, LongKeys>;
using LongScores = Tile<TileType::Vec, bfloat16_t, 1, LongKeys>;
using LongBlocks = Tile<TileType::Vec, int32_t, 2, LongKeys / Coarse>;
using ScoreRecords = Tile<TileType::Vec, uint32_t, 1, ScoreWords>;

constexpr int LongRawUb = StagingLanes * Heads * LongKeys * sizeof(bfloat16_t);
constexpr int RawSlotBytes = LongKeys * (RawStride + sizeof(uint32_t)) + sizeof(int32_t) * 2 * LongKeys / Coarse;
constexpr int LongFactorsUb = LongRawUb + StagingLanes * RawSlotBytes;

__tf__ __aicore__ inline void gather_long_codes(
    LongCodes::TileDType __out__ targets, LongRaw::TileDType __in__ records)
{
    auto* dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(targets);
    auto* src = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        RegTensor<uint32_t> lane, group, half, key, even, odd, index, first, second, bits, mask;
        vci((RegTensor<int32_t>&)lane, 0, INC_ORDER);
        vbr(mask, 7u);
        vand(key, lane, mask, full, MODE_ZEROING);
        vshrs(group, lane, 4, full, MODE_ZEROING);
        vshls(group, group, 4, full, MODE_ZEROING);
        vshls(key, key, 1, full, MODE_ZEROING);
        vadd(key, key, group, full, MODE_ZEROING);
        vmuls(index, key, RawStride / sizeof(uint32_t), full, MODE_ZEROING);
        vadds(index, index, 64 / sizeof(uint32_t), full, MODE_ZEROING);
        vgather2(even, src, index, full);
        vadds(index, index, RawStride / sizeof(uint32_t), full, MODE_ZEROING);
        vgather2(odd, src, index, full);
        vbr(mask, 8u);
        vand(half, lane, mask, full, MODE_ZEROING);
        MaskReg high;
        vcmps_ne(high, half, 0u, full);
        vshrs(first, even, 16, full, MODE_ZEROING);
        vshrs(second, odd, 16, full, MODE_ZEROING);
        vsel(first, first, even, high);
        vsel(second, second, odd, high);
        vbr(mask, 0xffffu);
        vand(first, first, mask, full, MODE_ZEROING);
        vshls(second, second, 16, full, MODE_ZEROING);
        vor(bits, first, second, full, MODE_ZEROING);
        vsts(bits, dst, 0, NORM_B32, full);
    }
}

__tf__ __aicore__ inline void pack_long_scores(
    LongCodes::TileDType __out__ records, LongScores::TileDType __in__ scores, LongBlocks::TileDType __in__ blocks)
{
    auto* dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    auto* raw = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scores);
    auto* info = (__ubuf__ uint32_t*)__cce_get_tile_ptr(blocks);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg full = pset_b32(PAT_ALL);
        RegTensor<uint32_t> lanes, group, ids, active, within, bits, one, value, mag, mask, discard;
        RegTensor<uint16_t> score;
        vci((RegTensor<int32_t>&)lanes, 0, INC_ORDER);
        vshrs(group, lanes, 3, full, MODE_ZEROING);
        vgather2(ids, info, group, full);
        vgather2(active, info + LongKeys / Coarse, group, full);
        vbr(mask, 7u);
        vand(within, lanes, mask, full, MODE_ZEROING);
        vbr(one, 1u);
        vshl(bits, one, (RegTensor<int32_t>&)within, full, MODE_ZEROING);
        vand(active, active, bits, full, MODE_ZEROING);
        vadd(ids, ids, within, full, MODE_ZEROING);
        vshls(ids, ids, 16, full, MODE_ZEROING);
        vlds(score, raw, 0, UNPK_B16);
        vbr(mask, 0xffffu);
        vand(value, (RegTensor<uint32_t>&)score, mask, full, MODE_ZEROING);
        vbr(mask, 0x7fffu);
        vand(mag, value, mask, full, MODE_ZEROING);
        MaskReg live, finite, admissible;
        vcmps_ne(live, active, 0u, full);
        vcmps_le(finite, mag, 0x7f80u, live);
        vcmps_ne(admissible, value, 0xff80u, finite);
        vor(value, value, ids, full, MODE_ZEROING);
        vbr(discard, 0xffffffffu);
        vsel(value, value, discard, admissible);
        vsts(value, dst, 0, NORM_B32, full);
    }
}

struct LongKeyPlan {
    __gm__ uint8_t* keys;
    __gm__ int32_t* pages;
    __gm__ int32_t* plan;
    int page_rows, page_count, history, ratio;
    LongScan shape;

    __aicore__ inline void load(int tile, int base, bool present = true) const
    {
        LongBlocks blocks;
        TASSIGN(blocks, base + LongKeys * (RawStride + sizeof(uint32_t)));
        using Records = Tile<TileType::Vec, uint8_t, Coarse, RawStride, BLayout::RowMajor, DYNAMIC, 68>;
        using RecordShape = TileShape2D<uint8_t, DYNAMIC, 68>;
        using RecordStride = pto::Stride<1, 1, 1, 68, 1>;
        // Long-scan eligibility fixes the page extent to 64 or 128 rows.
        const int page_shift = ratio == 2 ? 6 : 7;
        const int page_mask = page_rows - 1;
        const int history_pages = history >> page_shift;
        // Zero only when this tile is absent or touches a partial/provisional tail.
        // Single-pass loop overlaps MTE2 TLOADs with scalar plan/page lookups.
        const int last_ord = tile * (LongKeys / Coarse) + (LongKeys / Coarse - 1);
        const int last_item = shape.rank_first + last_ord * MaxRanks;
        const int last_first = present && last_ord < shape.blocks
            ? (shape.planned ? plan[last_item] : last_item) * Coarse : -1;
        const bool fast_full = present && last_ord < shape.blocks && last_first >= 0 &&
                               (shape.length - last_first) >= Coarse &&
                               (last_first + Coarse) * ratio - 1 < shape.anchor &&
                               (!shape.planned || ((last_first >> page_shift) < page_count &&
                                                   pages[last_first >> page_shift] >= 0 &&
                                                   pages[last_first >> page_shift] < history_pages));
        if (!fast_full) {
            LongRaw raw;
            TASSIGN(raw, base);
            TEXPANDS(raw, static_cast<uint8_t>(0));
            PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
        }
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        for (int i = 0; i < LongKeys / Coarse; ++i) {
            const int ordinal = tile * (LongKeys / Coarse) + i;
            const int item = shape.rank_first + ordinal * MaxRanks;
            const int first = present && ordinal < shape.blocks ? (shape.planned ? plan[item] : item) * Coarse : -1;
            const int left = shape.length - first;
            int mask = 0;
            if (first >= 0 && left >= Coarse && (first + Coarse) * ratio - 1 < shape.anchor) {
                const int page = first >> page_shift;
                const int block = page < page_count ? pages[page] : -1;
                if (block >= 0 && block < history_pages) {
                    const int physical = (block << page_shift) + (first & page_mask);
                    Records sub(Coarse);
                    TASSIGN(sub, base + i * Coarse * RawStride);
                    GlobalTensor<uint8_t, RecordShape, RecordStride> src(keys + physical * 68, RecordShape(Coarse, 68));
                    TLOAD(sub, src);
                    mask = 255;
                }
            } else if (first >= 0) {
                int run_k = 0, run_phys = -1, run_len = 0;
                auto flush_run = [&]() __aicore__ {
                    if (run_len <= 0) return;
                    Records sub(run_len);
                    TASSIGN(sub, base + (i * Coarse + run_k) * RawStride);
                    GlobalTensor<uint8_t, RecordShape, RecordStride> src(keys + run_phys * 68, RecordShape(run_len, 68));
                    TLOAD(sub, src);
                    run_len = 0;
                };
                for (int key = 0; key < Coarse && key < left; ++key) {
                    const int physical = physical_key(first + key, shape.anchor, ratio, shape.row, page_rows,
                                                      pages, page_count, history);
                    if (physical < 0) {
                        flush_run();
                        continue;
                    }
                    mask |= 1 << key;
                    if (run_len > 0 && physical == run_phys + run_len) {
                        ++run_len;
                    } else {
                        flush_run();
                        run_k = key;
                        run_phys = physical;
                        run_len = 1;
                    }
                }
                flush_run();
            }
            blocks.SetValue(i, first);
            blocks.SetValue(LongKeys / Coarse + i, mask);
        }
    }

    __aicore__ inline void stage(int tile, int slot) const
    {
        const int base = LongRawUb + slot * RawSlotBytes;
        const auto event = static_cast<event_t>(slot);
        LongRaw raw;
        LongCodes codes;
        TASSIGN(raw, base);
        TASSIGN(codes, base + LongKeys * RawStride);
        load(tile, base);
        set_flag(PIPE_MTE2, PIPE_V, event);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        gather_long_codes(codes.data(), raw.data());
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        auto* packed = (__ubuf__ uint8_t*)raw.data();
        auto* scales = (__ubuf__ uint8_t*)codes.data();
        const int l1_slot = slot + get_subblockid() * StagingLanes;
        auto* k = reinterpret_cast<__cbuf__ uint8_t*>(KeyPayloadL1 + l1_slot * LongKeys * 64);
        auto* mx = reinterpret_cast<__cbuf__ uint8_t*>(KeyScalesL1 + l1_slot * LongKeys * 4);
        copy_ubuf_to_cbuf(k, packed, 0, LongKeys, 1, RawStride / 32 - 1, 0);
        copy_ubuf_to_cbuf(k + LongKeys * 32, packed + 32, 0, LongKeys, 1, RawStride / 32 - 1, 0);
        copy_ubuf_to_cbuf(mx, scales, 0, 1, LongKeys * 4 / 32, 0, 0);
        set_intra_block(PIPE_MTE3, DataReady + slot);
    }
};

__aicore__ inline void score_long(
    __gm__ int64_t* scan, LongScan shape, int begin, int end,
    __gm__ uint32_t* runs, __gm__ uint32_t* coarse, int split, int span);

#endif

__attribute__((noinline))
__aicore__ inline void run_long_scan(const __gm__ SourceArgs& args, int cluster)
{
    if (cluster >= ScanSplits * ScanRows) return;
    const int row = cluster % ScanRows;
    auto* scan = pointer<int64_t>(args.scan);
    const LongScan shape(scan, row);
    const int span = (shape.tiles + ScanProducers - 1) / ScanProducers;
    const int split = cluster / ScanRows;
    // Spread one extra tile to each of the first remainder owners.
    const int base = shape.tiles / ScanSplits;
    const int remainder = shape.tiles % ScanSplits;
    const int begin = split * base + (split < remainder ? split : remainder);
    const int end = begin + base + (split < remainder);
    if (begin >= end) return;
    const int middle = begin + (end - begin + 1) / 2;
#ifdef __DAV_CUBE__
    constexpr int BlockTile = LongKeys / Coarse * MaxRanks;
    const int first = shape.rank_first + begin * BlockTile;
    const int last = shape.rank_first + end * BlockTile;
    score_tiles<LongKeys, true, true>(scan, row, first, last, MaxRanks, middle - begin);
#elif defined(__DAV_VEC__)
    const int first_producers = shape.tiles < ScanSplits ? shape.tiles : ScanSplits;
    auto* coarse = args.coarse_enabled ? long_pool_slot(args.coarse, args.coarse.rank, row) : nullptr;
    if (get_subblockid() == 0) {
        score_long(scan, shape, begin, middle, scan_runs(args, row), coarse, split, span);
    } else {
        score_long(scan, shape, middle, end, scan_runs(args, row), coarse, first_producers + split, span);
    }
#endif
}

#ifdef __DAV_VEC__
__aicore__ inline int sort_width(int size)
{
    int rounded = 32;
    while (rounded < size) rounded *= 2;
    return rounded;
}

template <int SortedRun, bool Encoded = false, bool WirePrefix = false, int WirePad = 8, int FinalLimit = 0>
__tf__ __aicore__ inline void rank_scores(
    ScoreRecords::TileDType __in__ records, DenseRow::TileDType __out__ indices,
    DenseRow::TileDType __out__ priorities, DensePairs::TileDType __out__ out,
    DensePairs::TileDType __out__ temporary, uint16_t width)
{
    auto* input = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    auto* ids = (__ubuf__ uint32_t*)__cce_get_tile_ptr(indices);
    auto* keys = (__ubuf__ float*)__cce_get_tile_ptr(priorities);
    auto* a = (__ubuf__ float*)__cce_get_tile_ptr(out);
    auto* b = (__ubuf__ float*)__cce_get_tile_ptr(temporary);
    if constexpr (Encoded) {
        static_assert(SortedRun != 0);
        __VEC_SCOPE__ {
            mem_bar(VST_VLD);
            const MaskReg all = pset_b32(PAT_ALL);
            RegTensor<uint32_t> zero;
            vbr(zero, 0u);
            for (uint16_t offset = 0; offset < width; offset += 64) {
                RegTensor<uint32_t> priority, first, second;
                const uint16_t source = WirePrefix ? offset + offset / SortedRun * WirePad : offset;
                vlds(priority, input, source, NORM);
                vintlv(first, second, priority, zero);
                vsts((RegTensor<float>&)first, a, 2 * offset, NORM_B32, all);
                vsts((RegTensor<float>&)second, a, 2 * offset + 64, NORM_B32, all);
            }
        }
    } else __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        RegTensor<uint32_t> mask, low, lanes;
        vbr(mask, 0x7fffu);
        vbr(low, 32767u);
        vci((RegTensor<int32_t>&)lanes, 0, INC_ORDER);
        for (uint16_t offset = 0; offset < width; offset += 64) {
            const MaskReg all = width == 32 ? pset_b32(PAT_VL32) : pset_b32(PAT_ALL);
            RegTensor<uint32_t> value, id, mag, priority, positive, negative, tie, positions;
            vlds(value, input, offset, NORM);
            vshrs(id, value, 16, all, MODE_ZEROING);
            vand(mag, value, mask, all, MODE_ZEROING);
            RegTensor<uint32_t> sign;
            vbr(sign, 0x8000u);
            vand(sign, value, sign, all, MODE_ZEROING);
            MaskReg positive_score, zero, valid, discard;
            vcmps_eq(positive_score, sign, 0u, all);
            vcmps_eq(zero, mag, 0u, all);
            por(positive_score, positive_score, zero, all);
            vcmps_le(valid, id, 32767u, all);
            pnot(discard, valid, all);
            // Encode the order in normal FP32 numbers so the hardware sort
            // compares the BF16 score first and the smaller logical ID second.
            vsub(tie, low, id, all);
            vshls(mag, mag, 15, all, MODE_ZEROING);
            vadd(positive, mag, tie, all, MODE_ZEROING);
            vadds(positive, positive, 0x00800000u, all, MODE_ZEROING);
            vadd(negative, mag, id, all, MODE_ZEROING);
            vadds(negative, negative, 0x80800000u, all, MODE_ZEROING);
            vsel(priority, positive, negative, positive_score);
            vdup(priority, 0xff800000u, discard, MODE_MERGING);
            vadds(positions, lanes, static_cast<uint32_t>(offset), all, MODE_ZEROING);
            if constexpr (SortedRun != 0) {
                RegTensor<uint32_t> first, second;
                vintlv(first, second, priority, positions);
                vsts((RegTensor<float>&)first, a, 2 * offset, NORM_B32, all);
                vsts((RegTensor<float>&)second, a, 2 * offset + 64, NORM_B32, all);
            } else {
                vsts((RegTensor<float>&)priority, keys, offset, NORM_B32, all);
                vsts(positions, ids, offset, NORM_B32, all);
            }
        }
    }
    if constexpr (SortedRun == 0) vbitsort(a, keys, ids, width / 32);
    for (int chunk = SortedRun == 0 ? 32 : SortedRun; chunk < width; chunk *= 4) {
        const bool pair = chunk * 2 == width;
        // The first Top entries of each half already contain every
        // candidate that can appear in the final Top.
        const uint64_t span = FinalLimit != 0 && pair && chunk > FinalLimit ? FinalLimit : chunk;
        const uint64_t lengths = span | (span << 16) | (pair ? 0 : (span << 32) | (span << 48));
        const uint64_t config = pair ? (0x3u << 8) | 1 : (0xfu << 8) | (width / (4 * chunk));
        __ubuf__ float* sources[4] = {a, a + 2 * chunk, pair ? a : a + 4 * chunk, pair ? a : a + 6 * chunk};
        vmrgsort4(b, sources, lengths, config);
        auto* prior = a;
        a = b;
        b = prior;
    }
    if (a != (__ubuf__ float*)__cce_get_tile_ptr(out)) {
        const int result_width = FinalLimit != 0 && width > 2 * FinalLimit ? 2 * FinalLimit : width;
        __VEC_SCOPE__ {
            mem_bar(VST_VLD);
            const MaskReg full = pset_b32(PAT_ALL);
            for (uint16_t offset = 0; offset < 2 * result_width; offset += 64) {
                RegTensor<float> part;
                vlds(part, a, offset, NORM);
                vsts(part, b, offset, NORM_B32, full);
            }
        }
    }
}

template <int Keep, bool WithScores>
__tf__ __aicore__ inline void unpack_ranked(
    ScoreRecords::TileDType __in__ records, DensePairs::TileDType __in__ sorted,
    typename WordTile<Keep * (WithScores ? 2 : 1)>::TileDType __out__ output)
{
    auto* input = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    auto* order = (__ubuf__ uint32_t*)__cce_get_tile_ptr(sorted);
    auto* dst = (__ubuf__ int32_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        const MaskReg half = pset_b32(PAT_VL32);
        RegTensor<uint32_t> low;
        RegTensor<int32_t> invalid;
        vbr(low, 0xffffu);
        vbr(invalid, -1);
        for (uint16_t offset = 0; offset < Keep; offset += 32) {
            RegTensor<uint32_t> pair, position, priority, word, id, code;
            vlds(pair, order, 2 * offset, NORM);
            vdintlv(priority, position, pair, pair);
            vgather2(word, input, position, half);
            vshrs(id, word, 16, half, MODE_ZEROING);
            MaskReg valid;
            vcmps_le(valid, id, 32767u, half);
            vsel(id, id, (RegTensor<uint32_t>&)invalid, valid);
            if constexpr (WithScores) {
                RegTensor<uint32_t> first, second;
                RegTensor<uint32_t> pad;
                vbr(pad, 0xff80u);
                vand(code, word, low, half, MODE_ZEROING);
                vsel(code, code, pad, valid);
                vintlv(first, second, id, code);
                vsts((RegTensor<int32_t>&)first, dst, 2 * offset, NORM_B32, pset_b32(PAT_ALL));
            } else {
                vsts((RegTensor<int32_t>&)id, dst, offset, NORM_B32, half);
            }
        }
    }
}

constexpr int ScoreBytes = ScoreWords * sizeof(uint32_t);
constexpr int SelectedUb = 7 * ScoreBytes;

struct ScoreSort {
    ScoreRecords records;
    DenseRow ids, keys;
    DensePairs a, b;

    __aicore__ inline explicit ScoreSort(int base = 0)
    {
        TASSIGN(records, base);
        TASSIGN(ids, base + ScoreBytes);
        TASSIGN(keys, base + 2 * ScoreBytes);
        TASSIGN(a, base + 3 * ScoreBytes);
        TASSIGN(b, base + 5 * ScoreBytes);
    }

    template <int SortedRun = 0>
    __aicore__ inline void sort(int width)
    {
        rank_scores<SortedRun>(records.data(), ids.data(), keys.data(), a.data(), b.data(), width);
    }
};

__aicore__ inline int producer_width(int span)
{
    const int width = sort_width(span * LongKeys);
    return width < Top ? width : Top;
}

template <bool Wire = false, bool Encoded = false>
__tf__ __aicore__ inline void copy_ranked(
    ScoreRecords::TileDType __in__ records, DensePairs::TileDType __in__ sorted,
    ScoreRecords::TileDType __out__ output, uint16_t count)
{
    auto* input = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    auto* order = (__ubuf__ uint32_t*)__cce_get_tile_ptr(sorted);
    auto* dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg lanes = pset_b32(PAT_VL32);
        for (uint16_t offset = 0; offset < count; offset += 32) {
            RegTensor<uint32_t> pair, position, priority, word;
            vlds(pair, order, 2 * offset, NORM);
            vdintlv(priority, position, pair, pair);
            if constexpr (Encoded) word = priority;
            else vgather2(word, input, position, lanes);
            if constexpr (Wire) {
                const uint16_t dest = offset < ScanPage ? offset : offset + PrefixWords - ScanPage;
                vsts(word, dst, dest, NORM_B32, lanes);
                if (offset == ScanPage) vsts(word, dst, ScanPage, NORM_B32, pset_b32(PAT_VL1));
            } else {
                vsts(word, dst, offset, NORM_B32, lanes);
            }
        }
    }
}

__tf__ __aicore__ inline void reduce_coarse_tile(
    ScoreRecords::TileDType __in__ records, WordTile<CoarseTileWords>::TileDType __out__ output,
    int rank_first, int blocks, int newest)
{
    auto* input = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    auto* dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg half = pset_b32(PAT_VL8);
        RegTensor<int32_t> lanes;
        RegTensor<uint32_t> invalid;
        RegTensor<uint32_t> low;
        vbr(low, 0xffffu);
        vbr(invalid, 0xffffffffu);
        vci(lanes, 0, INC_ORDER);
        RegTensor<int32_t> id, position;
        RegTensor<uint32_t> best;
        vmuls(id, lanes, MaxRanks, half, MODE_ZEROING);
        vadds(id, id, rank_first, half, MODE_ZEROING);
        vmuls(position, lanes, Coarse, half, MODE_ZEROING);
        MaskReg valid, latest;
        vcmps_lt(valid, lanes, blocks, half);
        vcmps_eq(latest, id, newest, valid);
        vbr(best, 0xff800000u);
        for (uint16_t key = 0; key < Coarse; ++key) {
            RegTensor<uint32_t> word, code;
            RegTensor<int32_t> address;
            vadds(address, position, key, half, MODE_ZEROING);
            vgather2(word, input, (RegTensor<uint32_t>&)address, valid);
            MaskReg live, higher;
            vcmps_ne(live, word, 0xffffffffu, valid);
            vand(code, word, low, half, MODE_ZEROING);
            vshls(code, code, 16, half, MODE_ZEROING);
            vcmp_gt(higher, (RegTensor<float>&)code, (RegTensor<float>&)best, live);
            vsel(best, code, best, higher);
        }
        MaskReg kept, inf;
        vcmps_ne(kept, best, 0xff800000u, valid);
        vcmps_eq(inf, best, 0x7f800000u, kept);
        vdup(best, 0x7f7f0000u, inf, MODE_MERGING);
        vdup(best, 0x7f800000u, latest, MODE_MERGING);
        por(kept, kept, latest, half);
        vshrs(best, best, 16, half, MODE_ZEROING);
        RegTensor<uint32_t> words;
        vshls(words, (RegTensor<uint32_t>&)id, 16, half, MODE_ZEROING);
        vor(words, words, best, half, MODE_ZEROING);
        vsel(words, words, invalid, kept);
        vsts(words, dst, 0, NORM_B32, half);
    }
}

__attribute__((noinline))
__aicore__ inline void score_long(
    __gm__ int64_t* scan, LongScan shape, int begin, int end,
    __gm__ uint32_t* runs, __gm__ uint32_t* coarse, int split, int span)
{
    if (begin >= end) return;
    auto* weights = phase2_data<float>(scan, 2) + shape.row * Heads;
    WeightTile factors;
    Tile<TileType::Vec, bfloat16_t, 1, Heads> rounded;
    LongScores scores;
    constexpr int TileSortUb = 32 * 1024;
    constexpr int RunsUb = TileSortUb + SelectedUb;
    constexpr int CoarseUb = RunsUb + ScoreBytes;
    ScoreSort sort(TileSortUb);
    ScoreRecords ranked;
    TASSIGN(ranked, RunsUb);
    TEXPANDS(ranked, 0xffffffffu);
    LongDots dots;
    TASSIGN(factors, LongFactorsUb);
    TASSIGN(rounded, LongFactorsUb + Heads * sizeof(float));
    TASSIGN(scores, LongFactorsUb + Heads * (sizeof(float) + sizeof(bfloat16_t)));
    GM<float, 1, Heads> source(weights);
    TLOAD(factors, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    TCVT(rounded, factors, RoundMode::CAST_RINT);
    TCVT(factors, rounded, RoundMode::CAST_NONE);
    TMULS(factors, factors, 0.015625f);
    TCVT(rounded, factors, RoundMode::CAST_RINT);
    TCVT(factors, rounded, RoundMode::CAST_NONE);

    const LongKeyPlan keys{phase2_data<uint8_t>(scan, 3), phase2_data<int32_t>(scan, 4),
        phase2_data<int32_t>(scan, 6) + shape.row * (Pool + 16),
        static_cast<int>(scan[11]), static_cast<int>(scan[12]), static_cast<int>(scan[13]),
        static_cast<int>(scan[14]), shape};
    for (int slot = 0; slot < StagingLanes && begin + slot < end; ++slot) {
        LongRaw raw;
        TASSIGN(raw, LongRawUb + slot * RawSlotBytes);
        TEXPANDS(raw, static_cast<uint8_t>(0));
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    for (int slot = 0; slot < StagingLanes && begin + slot < end; ++slot)
        keys.stage(begin + slot, slot);
    for (int tile = begin; tile < end; ++tile) {
        const int slot = (tile - begin) % StagingLanes;
        const int base = LongRawUb + slot * RawSlotBytes;
        LongBlocks blocks;
        TASSIGN(blocks, base + LongKeys * (RawStride + sizeof(uint32_t)));
        TASSIGN(dots, Received + slot * Heads * LongKeys * sizeof(bfloat16_t));
        wait_intra_block(PIPE_V, ScoresReady + slot);
        weight_scores<LongKeys>(dots.data(), factors.data(), scores.data());
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        pack_long_scores(sort.records.data(), scores.data(), blocks.data());
        const int next = tile + StagingLanes;
        // Coarse reduction and sorting also read the records when staging ends.
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        if (next < end) {
            keys.stage(next, slot);
        }
        if (coarse) {
            WordTile<CoarseTileWords> maxima;
            TASSIGN(maxima, CoarseUb + (tile - begin) * CoarseTileWords * sizeof(int32_t));
            const int first = tile * (LongKeys / Coarse);
            const int left = shape.blocks - first;
            reduce_coarse_tile(sort.records.data(), maxima.data(), shape.rank_first + first * MaxRanks,
                               left < LongKeys / Coarse ? left : LongKeys / Coarse, (shape.length - 1) / Coarse);
        }
        sort.sort(LongKeys);
        ScoreRecords run;
        TASSIGN(run, RunsUb + (tile - begin) * LongKeys * sizeof(uint32_t));
        copy_ranked(sort.records.data(), sort.a.data(), run.data(), LongKeys);
    }
    // The final move or sort consumes the runs written by the tile loop.
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    const int width = sort_width((end - begin) * LongKeys);
    ScoreRecords output;
    TASSIGN(output, TileSortUb);
    const int keep = producer_width(span);
    if (width == LongKeys) {
        Tile<TileType::Vec, uint32_t, 1, LongKeys> first_run, destination;
        TASSIGN(first_run, RunsUb);
        TASSIGN(destination, TileSortUb);
        TMOV(destination, first_run);
    } else {
        rank_scores<LongKeys>(ranked.data(), sort.ids.data(), sort.keys.data(), sort.a.data(), sort.b.data(), width);
        copy_ranked(ranked.data(), sort.a.data(), output.data(), keep < width ? keep : width);
    }
    if (keep > width) {
        using Pad = Tile<TileType::Vec, uint32_t, 1, Top, BLayout::RowMajor, 1, DYNAMIC>;
        Pad pad(keep - width);
        TASSIGN(pad, TileSortUb + width * sizeof(uint32_t));
        TEXPANDS(pad, 0xffffffffu);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    using Run = Tile<TileType::Vec, uint32_t, 1, Top, BLayout::RowMajor, 1, DYNAMIC>;
    Run merged(keep);
    TASSIGN(merged, TileSortUb);
    GM<uint32_t, 1, DYNAMIC> producer(runs + split * keep, {1, keep}, {1, keep});
    TSTORE(producer, merged);
    if (coarse) {
        const int words = (end - begin) * CoarseTileWords;
        using Slice = Tile<TileType::Vec, uint32_t, 1, LongPoolPrefix, BLayout::RowMajor, 1, DYNAMIC>;
        Slice results(words);
        TASSIGN(results, CoarseUb);
        GM<uint32_t, 1, DYNAMIC> dst(coarse + begin * CoarseTileWords, {1, words}, {1, words});
        TSTORE(dst, results);
    }
}

template <int Run = LongKeys>
__aicore__ inline void merge_producers(ScoreSort& sort, int width)
{
    if (width == Run) sort.sort<Run>(sort_width(ScanProducers * Run));
    else if constexpr (Run < Top) merge_producers<2 * Run>(sort, width);
}

__aicore__ inline __gm__ uint32_t* fine_slot(const __gm__ Mesh& mesh, int sender, int row)
{
    return pointer<uint32_t>(mesh.inbox) + ((mesh.phase * MaxRanks + sender) * ScanRows + row) * 2 * Top;
}

__aicore__ inline int source_epoch_bank(const __gm__ Mesh& mesh)
{
    return dsv41_k7::source_peer_layout::epoch_bank(mesh.epoch, mesh.phase);
}

__aicore__ inline __gm__ uint32_t* direct_offer(const __gm__ Mesh& mesh, int row)
{
    return fine_slot(mesh, source_epoch_bank(mesh), row);
}

template <bool Direct = false>
__aicore__ inline void select_long_fine(const __gm__ SourceArgs& args, int row, int tiles)
{
    ScoreSort sort;
    CandidateRow<Top> output;
    ScoreRecords ranked;
    TASSIGN(output, SelectedUb);
    TASSIGN(ranked, SelectedUb + 2 * Top * sizeof(int32_t));
    if (tiles == 0) {
        pad_candidates<Top>(output.data());
        TEXPANDS(ranked, Direct ? InvalidPriority : 0xffffffffu);
    } else {
        const int span = (tiles + ScanProducers - 1) / ScanProducers;
        const int run = producer_width(span);
        const int splits = tiles < ScanProducers ? tiles : ScanProducers;
        constexpr int keep = Top;
        TEXPANDS(sort.records, 0xffffffffu);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
        using Input = Tile<TileType::Vec, uint32_t, 1, ProducerWords, BLayout::RowMajor, 1, DYNAMIC>;
        Input active(splits * run);
        TASSIGN(active, 0);
        GM<uint32_t, 1, DYNAMIC> source(scan_runs(args, row), {1, splits * run}, {1, splits * run});
        TLOAD(active, source);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        merge_producers(sort, run);
        if (keep < Top) {
            // Leave enough invalid records for both fixed-size outputs.
            pad_candidates<Top>(output.data());
            TEXPANDS(ranked, 0xffffffffu);
        }
        if constexpr (Direct) {
            copy_ranked<false, true>(sort.records.data(), sort.a.data(), ranked.data(), keep);
        } else {
            constexpr int BoundUb = SelectedUb + 2 * Top * sizeof(int32_t) + ScanPage * sizeof(uint32_t);
            Tile<TileType::Vec, uint32_t, 1, 8> bound;
            TASSIGN(bound, BoundUb);
            TEXPANDS(bound, 0xffffffffu);
            copy_ranked<true>(sort.records.data(), sort.a.data(), ranked.data(), keep);
            unpack_ranked<Top, true>(sort.records.data(), sort.a.data(), output.data());
        }
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    if constexpr (!Direct) store_candidates<Top>(output, pointer<int32_t>(args.local_top) + row * 2 * Top);
    constexpr int Words = Direct ? Top : Top + PrefixWords - ScanPage;
    using Ranked = Tile<TileType::Vec, uint32_t, 1, Words>;
    Ranked page;
    TASSIGN(page, SelectedUb + 2 * Top * sizeof(int32_t));
    // Each epoch bank owns a contiguous sorted offer. Legacy senders use
    // their own inbox slot with the prefix certificate embedded.
    GM<uint32_t, 1, Words> dst(Direct ? direct_offer(args.fine, row) : fine_slot(args.fine, args.fine.rank, row));
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(dst, page);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}

__aicore__ inline void pad_long_pool(const __gm__ SourceArgs& args, int row, LongScan shape)
{
    const int words = shape.tiles * CoarseTileWords;
    const int padding = LongPoolPrefix - words;
    using Slice = Tile<TileType::Vec, uint32_t, 1, LongPoolPrefix, BLayout::RowMajor, 1, DYNAMIC>;
    Slice pad(padding);
    TASSIGN(pad, 0);
    TEXPANDS(pad, 0xffffffffu);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    GM<uint32_t, 1, DYNAMIC> tail(long_pool_slot(args.coarse, args.coarse.rank, row) + words, {1, padding}, {1, padding});
    TSTORE(tail, pad);
}

__aicore__ inline void send_long_pool(const __gm__ Mesh& mesh, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    auto* own = long_pool_slot(mesh, mesh.rank, 0);
    auto* flag = peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer);
    send_aux_rows(peer_address(own, mesh, peer), own, flag, mesh.epoch,
                  ScanRows, LongPoolPrefix, ScoreWords, ScoreWords);
}

using PageRecords = Tile<TileType::Vec, uint32_t, 1, ScanPage>;
using PageBound = Tile<TileType::Vec, uint32_t, 1, 8>;

__aicore__ inline void send_long_prefix(const __gm__ Mesh& mesh, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    auto* own = fine_slot(mesh, mesh.rank, 0);
    auto* flag = peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer);
    send_aux_rows(peer_address(own, mesh, peer), own, flag, mesh.epoch,
                  ScanRows, PrefixWords, 2 * Top, 2 * Top);
}

template <bool Encoded = false, bool WirePrefix = false, bool Paired = false>
__tf__ __aicore__ inline void rank_pending(
    ScoreRecords::TileDType __in__ records_arg, DensePairs::TileDType __in__ order_arg,
    typename Tile<TileType::Vec, uint32_t, 1, MaxRanks * 8>::TileDType __in__ bounds_arg,
    typename Tile<TileType::Vec, float, 1, 8>::TileDType __out__ pending_arg)
{
    auto *records = (__ubuf__ uint32_t *)__cce_get_tile_ptr(records_arg);
    auto *order = (__ubuf__ uint32_t *)__cce_get_tile_ptr(order_arg);
    auto *bounds = (__ubuf__ uint32_t *)__cce_get_tile_ptr(bounds_arg);
    auto *pending = (__ubuf__ float *)__cce_get_tile_ptr(pending_arg);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg peers = pset_b32(PAT_VL8);
        const MaskReg one_lane = pset_b32(PAT_VL1);
        RegTensor<uint32_t> positions, threshold, bound;
        if constexpr (Encoded) vlds(threshold, order, 2 * (Top - 1), BRC_B32);
        else {
            vlds(positions, order, 2 * Top - 1, BRC_B32);
            vgather2(threshold, records, positions, peers);
        }
        vci((RegTensor<int32_t>&)positions, 0, INC_ORDER);
        if constexpr (Paired) {
            RegTensor<uint32_t> group, mask;
            vshrs(group, positions, 1, peers, MODE_ZEROING);
            vbr(mask, 1u);
            vand(positions, positions, mask, peers, MODE_ZEROING);
            vmuls(group, group, PairPrefixWords, peers, MODE_ZEROING);
            vshls(positions, positions, 3, peers, MODE_ZEROING);
            vadd(positions, positions, group, peers, MODE_ZEROING);
            vadds(positions, positions, PairKeys, peers, MODE_ZEROING);
        } else if constexpr (WirePrefix) {
            vmuls(positions, positions, PrefixWords, peers, MODE_ZEROING);
            vadds(positions, positions, ScanPage, peers, MODE_ZEROING);
        } else {
            vshls(positions, positions, 3, peers, MODE_ZEROING);
        }
        vgather2(bound, bounds, positions, peers);
        MaskReg higher;
        if constexpr (Encoded) {
            vcmp_gt(higher, (RegTensor<float>&)bound, (RegTensor<float>&)threshold, peers);
        } else {
            RegTensor<uint32_t> scores[2] = {bound, threshold};
            RegTensor<uint32_t> sign_bit, score_mask, offset;
            vbr(sign_bit, 0x8000u);
            vbr(score_mask, 0xffffu);
            vbr(offset, 0x8000u);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                RegTensor<uint32_t> raw, magnitude, sign, positive, negative;
                vand(raw, scores[i], score_mask, peers, MODE_ZEROING);
                vand(sign, raw, sign_bit, peers, MODE_ZEROING);
                vxor(magnitude, raw, sign, peers, MODE_ZEROING);
                MaskReg pos, zero;
                vcmps_eq(pos, sign, 0u, peers);
                vcmps_eq(zero, magnitude, 0u, peers);
                por(pos, pos, zero, peers);
                vadd(positive, magnitude, offset, peers, MODE_ZEROING);
                vsub(negative, score_mask, raw, peers, MODE_ZEROING);
                vsel(scores[i], positive, negative, pos);
            }
            MaskReg equal, earlier, present, sentinel;
            vcmp_gt(higher, scores[0], scores[1], peers);
            vcmp_eq(equal, scores[0], scores[1], peers);
            RegTensor<uint32_t> id_a, id_b;
            vshrs(id_a, bound, 16, peers, MODE_ZEROING);
            vshrs(id_b, threshold, 16, peers, MODE_ZEROING);
            vcmp_lt(earlier, id_a, id_b, peers);
            pand(equal, equal, earlier, peers);
            por(higher, higher, equal, peers);
            vcmps_eq(sentinel, threshold, 0xffffffffu, peers);
            por(higher, higher, sentinel, peers);
            vcmps_ne(present, bound, 0xffffffffu, peers);
            pand(higher, higher, present, peers);
        }
        RegTensor<uint32_t> ones, zeros, bits;
        vbr(ones, 1u);
        vbr(zeros, 0u);
        vci((RegTensor<int32_t>&)positions, 0, INC_ORDER);
        vshl(bits, ones, (RegTensor<int32_t>&)positions, peers, MODE_ZEROING);
        vsel(bits, bits, zeros, higher);
        RegTensor<float> fp_bits;
        vcvt(fp_bits, (RegTensor<int32_t>&)bits, peers, ROUND_R);
        vcadd(fp_bits, fp_bits, peers, MODE_ZEROING);
        vsts(fp_bits, pending, 0, ONEPT_B32, one_lane);
    }
}

__aicore__ inline void load_ranked_page(__gm__ uint32_t* src, int page_ub, int bound_ub, bool has_bound)
{
    PageRecords page;
    TASSIGN(page, page_ub);
    GM<uint32_t, 1, ScanPage> records(src);
    TLOAD<TLoadL2Hint::NotAllocKeep>(page, records);
    if (has_bound) {
        PageBound bound;
        TASSIGN(bound, bound_ub);
        GM<uint32_t, 1, 8> omitted(src + ScanPage);
        TLOAD<TLoadL2Hint::NotAllocKeep>(bound, omitted);
    }
}

__aicore__ inline void map_long_fine(__gm__ int64_t* args, int row, WordTile<Top>& result)
{
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    const int page_rows = args[9], page_count = args[10];
    const int anchor = ::dsv41::load_device_i32(request);
    if (page_count <= PageCapacity && page_count > 0) {
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        PageTile table(page_count);
        TASSIGN(table, 0);
        using Shape = TileShape2D<int32_t, 1, DYNAMIC>;
        using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        GlobalTensor<int32_t, Shape, Stride> page_view(pages, Shape(1, page_count),
                                                      Stride(1, 1, 1, page_count, 1));
        TLOAD(table, page_view);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        map_selected<Top>(result.data(), table.data(), Top, page_rows, page_count, args[11], args[12], anchor, row);
    } else {
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        for (int i = 0; i < Top && result.GetValue(i) >= 0; ++i)
            result.SetValue(i, physical_key(result.GetValue(i), anchor, args[12], row,
                                            page_rows, pages, page_count, args[11]));
        PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    }
}

struct ResidentPageCache {
    __gm__ int32_t* table;
    mutable uint32_t previous = UINT32_MAX;
    mutable int32_t block = -1;

    __aicore__ inline int32_t operator()(uint32_t page) const {
        if (page != previous) {
            block = ::dsv41::load_device_i32(table + page);
            previous = page;
        }
        return block;
    }
};

#include "source_vector_runs.hpp"

__aicore__ __attribute__((noinline)) inline void publish_long_fine(__gm__ int64_t* args, int cluster, int lane
                                                                   , bool sparse_owner = false
                                                                   )
{
    using namespace track3::indexer;
    constexpr int Chunk = ResidentPartKeys;
    constexpr int Words = 2 * ResidentPlanWords;
    static_assert(ScanRows == ResidentRows && Top == ResidentTop);
    const int worker = 2 * cluster + lane;
    const int row = worker / ResidentRows;
    constexpr int Parts = Top / Chunk;
    constexpr int ClustersPerRow = ResidentRows / 2;
    static_assert(Parts == 2 * ResidentRows);
    const int first = sparse_owner ? cluster % ClustersPerRow + lane * ClustersPerRow
                                   : 2 * (worker % ResidentRows);
    const int offset = first * Chunk;
    auto* request = phase2_data<int32_t>(args, 1);
    auto* ids_out = phase2_data<int32_t>(args, 3);
    auto* page_table = phase2_data<int32_t>(args, 2);
    const int anchor = ::dsv41::load_device_i32(request);
    const int page_rows = args[9], page_count = args[10], history = args[11], ratio = args[12];

    WordTile<2 * Chunk> ids;
    WordTile<Words> plan;
    TASSIGN(ids, 0);
    TASSIGN(plan, 2 * Chunk * sizeof(int32_t));
    TEXPANDS(plan, 0);
    const auto wire_base = ids_out + row * Top + offset;
    if (sparse_owner) {
        using Shape = TileShape2D<int32_t, 2, Chunk>;
        using Stride = pto::Stride<1, 1, 1, ResidentRows * Chunk, 1>;
        GlobalTensor<int32_t, Shape, Stride> selected(wire_base);
        Tile<TileType::Vec, int32_t, 2, Chunk> split;
        TASSIGN(split, 0);
        TLOAD(split, selected);
    } else {
        GlobalRow<2 * Chunk> selected(wire_base);
        TLOAD(ids, selected);
    }
    if (page_count > 0 && page_count <= PageCapacity) {
        PageTile pages(page_count);
        TASSIGN(pages, (2 * Chunk + Words) * sizeof(int32_t));
        using Shape = TileShape2D<int32_t, 1, DYNAMIC>;
        using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        GlobalTensor<int32_t, Shape, Stride> src(page_table, Shape(1, page_count),
                                                 Stride(1, 1, 1, page_count, 1));
        TLOAD(pages, src);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        map_selected<2 * Chunk>(ids.data(), pages.data(), 2 * Chunk, page_rows, page_count, history,
                                 ratio, anchor, row);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
    } else {
        PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        const AttentionGeometry geom{static_cast<uint32_t>(anchor), static_cast<uint32_t>(ratio),
            static_cast<uint32_t>(page_rows), static_cast<uint32_t>(page_count), static_cast<uint32_t>(history)};
        ResidentPageCache cache{page_table};
        for (int i = 0; i < 2 * Chunk; ++i)
            ids.SetValue(i, resolve_attention_id(geom, ids.GetValue(i), row, cache));
    }
    // map_selected can publish on V; plan initialization is also queued
    // on V. Issue one exact prefix composition per 32-key plan.
    static_assert(2 * Chunk == 64);
    static_assert((2 * Chunk + Words + PageCapacity) * sizeof(int32_t) <= SourceRunScratchUb);
    PtoSetWaitFlag<PIPE_S, PIPE_V>();
    map_vector_run_plans(history + 16);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    auto* plans = ids_out + ResidentIds + (row * Parts + first) * ResidentPlanWords;
    if (sparse_owner) {
        using IdShape = TileShape2D<int32_t, 2, Chunk>;
        using IdStride = pto::Stride<1, 1, 1, ResidentRows * Chunk, 1>;
        using PlanShape = TileShape2D<int32_t, 2, ResidentPlanWords>;
        using PlanStride = pto::Stride<1, 1, 1, ResidentRows * ResidentPlanWords, 1>;
        GlobalTensor<int32_t, IdShape, IdStride> selected(wire_base);
        GlobalTensor<int32_t, PlanShape, PlanStride> plan_out(plans);
        Tile<TileType::Vec, int32_t, 2, Chunk> split;
        Tile<TileType::Vec, int32_t, 2, ResidentPlanWords> split_plan;
        TASSIGN(split, 0);
        TASSIGN(split_plan, 2 * Chunk * sizeof(int32_t));
        TSTORE(selected, split);
        TSTORE(plan_out, split_plan);
    } else {
        GlobalRow<2 * Chunk> selected(wire_base);
        GlobalRow<Words> plan_out(plans);
        TSTORE(selected, ids);
        TSTORE(plan_out, plan);
    }
    pipe_barrier(PIPE_MTE3);
}

struct NoFineMergeTrace {
    __aicore__ inline uint64_t begin_peer() const { return 0; }
    __aicore__ inline void end_peer(uint64_t, bool) const {}
};

__tf__ __aicore__ inline void unpack_priorities(DensePairs::TileDType __in__ sorted,
                                                  WordTile<Top>::TileDType __out__ output)
{
    auto* order = (__ubuf__ uint32_t*)__cce_get_tile_ptr(sorted);
    auto* ids = (__ubuf__ uint32_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_VL32);
        RegTensor<uint32_t> mask, invalid;
        vbr(mask, 32767u);
        vbr(invalid, 0xffffffffu);
        for (uint16_t offset = 0; offset < Top; offset += 32) {
            RegTensor<uint32_t> pair, priority, ignored, tie, id;
            vlds(pair, order, 2 * offset, NORM);
            vdintlv(priority, ignored, pair, pair);
            vand(tie, priority, mask, lanes, MODE_ZEROING);
            vsub(id, mask, tie, lanes, MODE_ZEROING);
            MaskReg negative, valid;
            vcmps_ge(negative, priority, 0x80000000u, lanes);
            vsel(id, tie, id, negative);
            vcmps_ne(valid, priority, InvalidPriority, lanes);
            vsel(id, id, invalid, valid);
            vsts(id, ids, offset, NORM_B32, lanes);
        }
    }
}

template <typename Trace = NoFineMergeTrace>
__attribute__((noinline))
__aicore__ inline void merge_long_prefix(__gm__ int64_t* args, const __gm__ Mesh& mesh, int row,
                                          bool defer_remap = false, const Trace& trace = {})
{
    constexpr int ResultUb = SelectedUb;
    constexpr int BoundsUb = ResultUb + Top * sizeof(int32_t);
    constexpr int RetainedUb = BoundsUb + MaxRanks * 8 * sizeof(uint32_t);
    constexpr int PendingUb = RetainedUb + Top * sizeof(uint32_t);
    WordTile<Top> result;
    TASSIGN(result, ResultUb);
    if (row < ::dsv41::load_device_i32(phase2_data<int32_t>(args, 1) + 1)) {
        ScoreSort sort;
        Tile<TileType::Vec, uint32_t, 1, MaxRanks * 8> bounds;
        ScoreRecords retained;
        TASSIGN(bounds, BoundsUb);
        TASSIGN(retained, RetainedUb);
        const auto prefix_begin = trace.begin_peer();
        for (int peer = 0; peer < MaxRanks; ++peer) {
            if (peer != mesh.rank && !wait_aux_peer(mesh, mesh.phase, peer, row)) return;
            load_ranked_page(fine_slot(mesh, peer, row), peer * ScanPage * sizeof(uint32_t), BoundsUb + peer * 8 * sizeof(uint32_t), true);
        }
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        trace.end_peer(prefix_begin, false);
        const auto refine_begin = trace.begin_peer();

        Tile<TileType::Vec, float, 1, 8> pending_peers;
        TASSIGN(pending_peers, PendingUb);
        uint32_t pending = (1U << MaxRanks) - 1;
        int width = MaxRanks * ScanPage;
        for (int offset = ScanPage;; offset += ScanPage) {
            sort.sort<ScanPage>(width);
            if (offset == Top) break;

            rank_pending(sort.records.data(), sort.a.data(), bounds.data(), pending_peers.data());
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            pending &= static_cast<uint32_t>(pending_peers.GetValue(0));
            if (pending == 0) break;

            copy_ranked(sort.records.data(), sort.a.data(), retained.data(), Top);
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            Tile<TileType::Vec, uint32_t, 1, Top> prefix, saved;
            TASSIGN(prefix, 0);
            TASSIGN(saved, RetainedUb);
            TMOV(prefix, saved);
            PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
            // The initial prefix poll also acquires the owner's backing row.
            PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
            int page = Top / ScanPage;
            for (int peer = 0; peer < MaxRanks; ++peer) {
                if (!(pending & (1U << peer))) continue;
                auto* src = fine_slot(mesh, peer, row) + offset + PrefixWords - ScanPage;
                if (peer != mesh.rank) src = peer_address(src, mesh, peer);
                load_ranked_page(src, page * ScanPage * sizeof(uint32_t), BoundsUb + peer * 8 * sizeof(uint32_t),
                                 offset + ScanPage < Top);
                ++page;
            }
            width = sort_width(page * ScanPage);
            const int padding = width - page * ScanPage;
            if (padding) {
                using Pad = Tile<TileType::Vec, uint32_t, 1, MaxRanks * ScanPage, BLayout::RowMajor, 1, DYNAMIC>;
                Pad pad(padding);
                TASSIGN(pad, page * ScanPage * sizeof(uint32_t));
                TEXPANDS(pad, 0xffffffffu);
                PtoSetWaitFlag<PIPE_V, PIPE_S>();
            }
            PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        }
        unpack_ranked<Top, false>(sort.records.data(), sort.a.data(), result.data());
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        WordTile<Top> keys;
        WordTile<2 * Top> a, b;
        TASSIGN(keys, 2 * ScoreBytes);
        TASSIGN(a, 3 * ScoreBytes);
        TASSIGN(b, 5 * ScoreBytes);
        sort_selected<Top>(result.data(), keys.data(), a.data(), b.data(), Top);
        if (!defer_remap) map_long_fine(args, row, result);
        trace.end_peer(refine_begin, true);
    } else {
        TEXPANDS(result, -1);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    GlobalRow<Top> dst(phase2_data<int32_t>(args, 3) + row * Top);
    TSTORE(dst, result);
}

__tf__ __aicore__ inline void validate_dense_pool(
    ScoreRecords::TileDType __in__ records, typename WordTile<8>::TileDType __out__ summary, int row, int count)
{
    auto* src = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    auto* out = (__ubuf__ int32_t*)__cce_get_tile_ptr(summary);
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_VL32), one = pset_b32(PAT_VL1);
        RegTensor<int32_t> lane, missing, worst;
        RegTensor<uint32_t> peer_mask, score_mask, sign_bit, id_max;
        vci(lane, 0, INC_ORDER);
        vbr(missing, 0);
        vbr(worst, 0x7fffffff);
        vbr(peer_mask, MaxRanks - 1);
        vbr(score_mask, 0xffffu);
        vbr(sign_bit, 0x8000u);
        vbr(id_max, 32767u);
        for (uint16_t offset = 0; offset < count; offset += 32) {
            RegTensor<int32_t> id, peer;
            RegTensor<uint32_t> offset_in_peer, index, packed, observed, raw, sign, magnitude;
            vadds(id, lane, offset, lanes, MODE_ZEROING);
            MaskReg active, mismatch;
            vcmps_lt(active, id, count, lanes);
            vadds(peer, id, MaxRanks - row, lanes, MODE_ZEROING);
            vand((RegTensor<uint32_t>&)peer, (RegTensor<uint32_t>&)peer, peer_mask, lanes, MODE_ZEROING);
            vmuls(peer, peer, LongPoolPrefix, lanes, MODE_ZEROING);
            vshrs(offset_in_peer, (RegTensor<uint32_t>&)id, 3, lanes, MODE_ZEROING);
            vadd(index, (RegTensor<uint32_t>&)peer, offset_in_peer, lanes, MODE_ZEROING);
            vgather2(packed, src, index, active);
            vshrs(observed, packed, 16, lanes, MODE_ZEROING);
            vcmp_ne(mismatch, observed, (RegTensor<uint32_t>&)id, active);
            vdup(missing, 1, mismatch, MODE_MERGING);

            vand(raw, packed, score_mask, lanes, MODE_ZEROING);
            vand(sign, raw, sign_bit, lanes, MODE_ZEROING);
            vxor(magnitude, raw, sign, lanes, MODE_ZEROING);
            MaskReg positive, zero;
            vcmps_eq(positive, sign, 0u, lanes);
            vcmps_eq(zero, magnitude, 0u, lanes);
            por(positive, positive, zero, lanes);
            RegTensor<uint32_t> pos, neg, ordered, tie;
            vadd(pos, magnitude, sign_bit, lanes, MODE_ZEROING);
            vsub(neg, score_mask, raw, lanes, MODE_ZEROING);
            vsel(ordered, pos, neg, positive);
            vshls(ordered, ordered, 15, lanes, MODE_ZEROING);
            vsub(tie, id_max, (RegTensor<uint32_t>&)id, lanes, MODE_ZEROING);
            vor(ordered, ordered, tie, lanes, MODE_ZEROING);
            vmin(worst, worst, (RegTensor<int32_t>&)ordered, active, MODE_MERGING);
        }
        vcmax(missing, missing, lanes);
        vcmin(worst, worst, lanes);
        vsts(missing, out, 0, ONEPT_B32, one);
        vsts(worst, out, 1, ONEPT_B32, one);
    }
}

__tf__ __aicore__ inline void dense_pool_ids(typename WordTile<Pool>::TileDType __out__ result, int count, int omitted)
{
    auto* dst = (__ubuf__ int32_t*)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_ALL);
        RegTensor<int32_t> lane, invalid, one;
        vci(lane, 0, INC_ORDER);
        vbr(invalid, -1);
        vbr(one, 1);
        for (uint16_t offset = 0; offset < Pool; offset += 64) {
            RegTensor<int32_t> id;
            vadds(id, lane, offset, lanes, MODE_ZEROING);
            MaskReg live, shift;
            vcmps_lt(live, id, count, lanes);
            vcmps_ge(shift, id, omitted, live);
            vadd(id, id, one, shift, MODE_MERGING);
            vsel(id, id, invalid, live);
            vsts(id, dst, offset, NORM_B32, lanes);
        }
    }
}

template <bool Direct = false>
__attribute__((noinline))
__aicore__ inline void merge_long_pool(__gm__ int64_t* args, const __gm__ Mesh& mesh, int row)
{
    constexpr int Keep = Pool, Prefix = LongPoolPrefix;
    auto* request = phase2_data<int32_t>(args, 1);
    auto* output = phase2_data<int32_t>(args, 3) + row * Keep;
    WordTile<Keep> result;
    TASSIGN(result, SelectedUb);
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    if (row < req_width) {
        ScoreSort sort;
        TEXPANDS(sort.records, 0xffffffffu);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
        for (int peer = 0; peer < MaxRanks; ++peer) {
            if constexpr (!Direct) {
                if (peer != mesh.rank && !wait_aux_peer(mesh, mesh.phase, peer, row + 8)) return;
            }
            Tile<TileType::Vec, uint32_t, 1, Prefix> line;
            TASSIGN(line, peer * Prefix * sizeof(uint32_t));
            auto* address = long_pool_slot(mesh, peer, row);
            if constexpr (Direct) {
                if (peer != mesh.rank) address = peer_address(address, mesh, peer);
            }
            GM<uint32_t, 1, Prefix> from(address);
            TLOAD<TLoadL2Hint::NotAllocKeep>(line, from);
        }
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        bool dense = false;
        const int blocks = (req_anchor + row + Coarse) / Coarse;
        if (blocks > 0 && blocks <= Keep + 1) {
            WordTile<8> summary;
            TASSIGN(summary, SelectedUb + Keep * sizeof(int32_t));
            validate_dense_pool(sort.records.data(), summary.data(), row, blocks);
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            if (summary.GetValue(0) == 0) {
                const int loser = blocks > Keep ? 32767 - (summary.GetValue(1) & 32767) : blocks;
                dense_pool_ids(result.data(), blocks > Keep ? Keep : blocks, loser);
                dense = true;
            }
        }
        if (!dense) {
            sort.sort(ScoreWords);
            unpack_ranked<Keep, false>(sort.records.data(), sort.a.data(), result.data());
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            WordTile<Keep> keys;
            WordTile<2 * Keep> a, b;
            TASSIGN(keys, 2 * ScoreBytes);
            TASSIGN(a, 3 * ScoreBytes);
            TASSIGN(b, 5 * ScoreBytes);
            sort_selected<Keep>(result.data(), keys.data(), a.data(), b.data(), Keep);
        }
    } else {
        TEXPANDS(result, -1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    GlobalRow<Keep> dst(output);
    TSTORE(dst, result);
}

template <bool Direct = false>
__attribute__((noinline))
__aicore__ inline void finish_long_scan(const __gm__ SourceArgs& args, int row)
{
    if (row >= ScanRows) return;
    const LongScan shape(pointer<int64_t>(args.scan), row);
    if (role() == 1) select_long_fine<Direct>(args, row, shape.tiles);
    else if (args.coarse_enabled != 0) pad_long_pool(args, row, shape);
}
#endif

#include "resident_source_limit_scan.hpp"

} // namespace dsv41::aux::source_scan
