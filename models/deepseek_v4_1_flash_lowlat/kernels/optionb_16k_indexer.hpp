// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

namespace dsv41::aux::source_scan {

constexpr int LongKeys = 64;
constexpr int ScanRows = 6;
constexpr int ScanSplits = 4;
constexpr int LongStageBytes = StagingLanes * LongKeys * 68;
constexpr int ScoreWords = 2 * Pool;
constexpr int LongPoolPrefix = 320;
constexpr int LongAnchorMin = 4096;
constexpr int LongAnchorMax = 18432;

__aicore__ inline bool long_scan_eligible(const __gm__ SourceArgs& args)
{
    if (args.ratio != 1 && args.ratio != 2) return false;
    if (args.rows != ScanRows || args.fine.ranks != MaxRanks || args.coarse.ranks != MaxRanks) return false;
    auto* scan = pointer<int64_t>(args.scan);
    if (scan[15] != 2 || scan[19] != MaxRanks || scan[11] != 128 / args.ratio) return false;
    const int anchor = pointer<int32_t>(args.request)[0];
    return anchor >= LongAnchorMin && anchor <= LongAnchorMax;
}

struct LongScan {
    int anchor, length, row, rank_first, blocks, tiles;
    bool planned;

    __aicore__ inline LongScan(__gm__ int64_t* scan, int scan_row)
        : anchor(phase2_data<int32_t>(scan, 5)[0]), length(0), row(scan_row), rank_first(0), blocks(0), tiles(0),
          planned(false)
    {
        auto* request = phase2_data<int32_t>(scan, 5);
        if (row >= request[1]) return;
        length = (anchor + row + 1) / static_cast<int>(scan[14]);
        rank_first = (static_cast<int>(scan[10]) + row) % MaxRanks;
        int limit = (length + Coarse - 1) / Coarse;
        if (scan[16]) {
            auto* plan = phase2_data<int32_t>(scan, 6) + row * (Pool + 16);
            planned = plan[Pool] == 0;
            limit = plan[Pool + 1];
        }
        blocks = limit > rank_first ? (limit - rank_first + MaxRanks - 1) / MaxRanks : 0;
        tiles = (blocks + LongKeys / Coarse - 1) / (LongKeys / Coarse);
    }
};

__aicore__ inline __gm__ uint32_t* scored_row(const __gm__ SourceArgs& args, int row)
{
    // Each exchange writes remote sender slots. The unused local coarse slot
    // is large enough for all compact score records, including the tail tile.
    return pointer<uint32_t>(args.coarse.inbox) +
        ((args.coarse.phase * MaxRanks + args.coarse.rank) * ScanRows + row) * ScoreWords;
}

__aicore__ inline __gm__ uint8_t* scan_stage(const __gm__ SourceArgs& args, int cluster)
{
    constexpr int LocalStages = ScanSplits * ScanRows - 2 * MaxRanks;
    static_assert(LocalStages * LongStageBytes <= ScanRows * Pool * sizeof(IndexPair));
    static_assert(2 * LongStageBytes <= ScanRows * Top * sizeof(IndexPair));
    // Local pool storage is dead until scoring ends. Each fine phase also
    // has an unused self slot for the dense exchange.
    if (cluster < LocalStages) return pointer<uint8_t>(args.local_pool) + cluster * LongStageBytes;
    const int stage = cluster - LocalStages;
    return pointer<uint8_t>(args.fine.inbox) +
        ((stage / 2 * MaxRanks + args.fine.rank) * ScanRows * Top * sizeof(IndexPair)) + stage % 2 * LongStageBytes;
}

#ifdef __DAV_VEC__
__aicore__ inline void plan_long_scan(__gm__ int64_t* packet, int row)
{
    constexpr int PlanStride = Pool + 16;
    auto* pool = phase2_data<int32_t>(packet, 0) + row * Pool;
    auto* request = phase2_data<int32_t>(packet, 1);
    auto* out = phase2_data<int32_t>(packet, 3) + row * PlanStride;
    const int blocks = row < request[1] ? (request[0] + row + Coarse) / Coarse : 0;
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
    TSTORE(tail, meta);
}

using LongRaw = Tile<TileType::Vec, uint8_t, LongKeys, RawStride>;
using LongPayload = Tile<TileType::Vec, uint8_t, LongKeys, RawStride, BLayout::RowMajor, LongKeys, 64>;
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
        RegTensor<uint32_t> index, value;
        vci((RegTensor<int32_t>&)index, 0, INC_ORDER);
        vmuls(index, index, RawStride / sizeof(uint32_t), full, MODE_ZEROING);
        vadds(index, index, 64 / sizeof(uint32_t), full, MODE_ZEROING);
        vgather2(value, src, index, full);
        vsts(value, dst, 0, NORM_B32, full);
    }
}

__tf__ __aicore__ inline void pack_long_scores(
    LongCodes::TileDType __out__ records, LongScores::TileDType __in__ scores, LongBlocks::TileDType __in__ blocks)
{
    auto* dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    auto* raw = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scores);
    auto* info = (__ubuf__ uint32_t*)__cce_get_tile_ptr(blocks);
    __VEC_SCOPE__ {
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

    __aicore__ inline void stage(int tile, int slot, __gm__ uint8_t* output) const
    {
        const int base = LongRawUb + slot * RawSlotBytes;
        const auto event = static_cast<event_t>(slot);
        LongRaw raw;
        LongPayload payload;
        LongCodes codes;
        LongBlocks blocks;
        TASSIGN(raw, base);
        TASSIGN(payload, base);
        TASSIGN(codes, base + LongKeys * RawStride);
        TASSIGN(blocks, base + LongKeys * (RawStride + sizeof(uint32_t)));
        using Records = Tile<TileType::Vec, uint8_t, Coarse, RawStride, BLayout::RowMajor, DYNAMIC, 68>;
        using RecordShape = TileShape2D<uint8_t, DYNAMIC, 68>;
        using RecordStride = pto::Stride<1, 1, 1, 68, 1>;
        for (int i = 0; i < LongKeys / Coarse; ++i) {
            const int ordinal = tile * (LongKeys / Coarse) + i;
            const int item = shape.rank_first + ordinal * MaxRanks;
            const int first = ordinal < shape.blocks ? (shape.planned ? plan[item] : item) * Coarse : -1;
            const int left = shape.length - first;
            int mask = 0;
            if (first >= 0 && left >= Coarse && (first + Coarse) * ratio - 1 < shape.anchor) {
                const int physical = physical_key(first, shape.anchor, ratio, shape.row, page_rows,
                                                  pages, page_count, history);
                if (physical >= 0) {
                    Records sub(Coarse);
                    TASSIGN(sub, base + i * Coarse * RawStride);
                    GlobalTensor<uint8_t, RecordShape, RecordStride> src(keys + physical * 68, RecordShape(Coarse, 68));
                    TLOAD(sub, src);
                    mask = 255;
                }
            } else if (first >= 0) {
                for (int key = 0; key < Coarse && key < left; ++key) {
                    const int physical = physical_key(first + key, shape.anchor, ratio, shape.row, page_rows,
                                                      pages, page_count, history);
                    if (physical < 0) continue;
                    Tile<TileType::Vec, uint8_t, 1, RawStride, BLayout::RowMajor, 1, 68> sub;
                    TASSIGN(sub, base + (i * Coarse + key) * RawStride);
                    GM<uint8_t, 1, 68> src(keys + physical * 68);
                    TLOAD(sub, src);
                    mask |= 1 << key;
                }
            }
            blocks.SetValue(i, first);
            blocks.SetValue(LongKeys / Coarse + i, mask);
        }
        set_flag(PIPE_MTE2, PIPE_V, event);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        gather_long_codes(codes.data(), raw.data());
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        GM<uint8_t, LongKeys, 64> dest(output);
        GM<uint32_t, 1, LongKeys> scale(reinterpret_cast<__gm__ uint32_t*>(output + LongKeys * 64));
        TSTORE(dest, payload);
        TSTORE(scale, codes);
        set_intra_block(PIPE_MTE3, DataReady + slot);
    }
};

__aicore__ inline void score_long(
    __gm__ int64_t* scan, LongScan shape, int begin, int end, __gm__ uint8_t* staging, __gm__ uint32_t* output)
{
    if (begin >= end) return;
    auto* weights = phase2_data<float>(scan, 2) + shape.row * Heads;
    WeightTile factors;
    Tile<TileType::Vec, bfloat16_t, 1, Heads> rounded;
    LongScores scores;
    LongCodes records;
    LongDots dots;
    TASSIGN(factors, LongFactorsUb);
    TASSIGN(rounded, LongFactorsUb + Heads * sizeof(float));
    TASSIGN(scores, LongFactorsUb + Heads * (sizeof(float) + sizeof(bfloat16_t)));
    TASSIGN(records, LongFactorsUb + Heads * (sizeof(float) + sizeof(bfloat16_t)) + LongKeys * sizeof(bfloat16_t));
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
        keys.stage(begin + slot, slot, staging + slot * LongKeys * 68);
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
        pack_long_scores(records.data(), scores.data(), blocks.data());
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        GM<uint32_t, 1, LongKeys> dest(output + tile * LongKeys);
        TSTORE(dest, records);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        const int next = tile + StagingLanes;
        if (next < end) {
            // The next tile rewrites this slot's scalar metadata. Packing
            // must finish reading it before the scalar core reuses the slot.
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            keys.stage(next, slot, staging + slot * LongKeys * 68);
        }
    }
}
#endif

__aicore__ inline void run_long_scan(const __gm__ SourceArgs& args, int cluster)
{
    if (cluster >= ScanSplits * ScanRows || role() == 2) return;
    const int row = cluster % ScanRows;
    auto* scan = pointer<int64_t>(args.scan);
    const LongScan shape(scan, row);
    const int span = (shape.tiles + ScanSplits - 1) / ScanSplits;
    const int begin = cluster / ScanRows * span;
    const int end = begin + span < shape.tiles ? begin + span : shape.tiles;
    if (begin >= end) return;
    auto* staging = scan_stage(args, cluster);
#ifdef __DAV_CUBE__
    constexpr int BlockTile = LongKeys / Coarse * MaxRanks;
    const int first = shape.rank_first + begin * BlockTile;
    const int last = shape.rank_first + end * BlockTile;
    score_tiles<LongKeys>(scan, row, first, last, MaxRanks, staging);
#elif defined(__DAV_VEC__)
    score_long(scan, shape, begin, end, staging, scored_row(args, row));
#endif
}

#ifdef __DAV_VEC__
__aicore__ inline int sort_width(int size)
{
    int rounded = 32;
    while (rounded < size) rounded *= 2;
    return rounded;
}

template <int SortedRun>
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
    __VEC_SCOPE__ {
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
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    if constexpr (SortedRun == 0) vbitsort(a, keys, ids, width / 32);
    for (int chunk = SortedRun == 0 ? 32 : SortedRun; chunk < width; chunk *= 4) {
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        const uint64_t span = chunk;
        const bool pair = chunk * 2 == width;
        const uint64_t lengths = span | (span << 16) | (pair ? 0 : (span << 32) | (span << 48));
        const uint64_t config = pair ? (0x3u << 8) | 1 : (0xfu << 8) | (width / (4 * chunk));
        __ubuf__ float* sources[4] = {a, a + 2 * chunk, pair ? a : a + 4 * chunk, pair ? a : a + 6 * chunk};
        vmrgsort4(b, sources, lengths, config);
        auto* prior = a;
        a = b;
        b = prior;
    }
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    if (a != (__ubuf__ float*)__cce_get_tile_ptr(out)) {
        __VEC_SCOPE__ {
            const MaskReg full = pset_b32(PAT_ALL);
            for (uint16_t offset = 0; offset < 2 * width; offset += 64) {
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

    __aicore__ inline ScoreSort()
    {
        TASSIGN(records, 0);
        TASSIGN(ids, ScoreBytes);
        TASSIGN(keys, 2 * ScoreBytes);
        TASSIGN(a, 3 * ScoreBytes);
        TASSIGN(b, 5 * ScoreBytes);
    }

    template <int SortedRun = 0>
    __aicore__ inline void sort(int width)
    {
        rank_scores<SortedRun>(records.data(), ids.data(), keys.data(), a.data(), b.data(), width);
    }
};

__aicore__ inline void select_long_fine(const __gm__ SourceArgs& args, int row, int tiles)
{
    ScoreSort sort;
    CandidateRow<Top> output;
    TASSIGN(output, SelectedUb);
    if (tiles == 0) {
        pad_candidates<Top>(output.data());
    } else {
        TEXPANDS(sort.records, 0xffffffffu);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        using Input = Tile<TileType::Vec, uint32_t, 1, ScoreWords, BLayout::RowMajor, 1, DYNAMIC>;
        Input active(tiles * LongKeys);
        TASSIGN(active, 0);
        GM<uint32_t, 1, DYNAMIC> source(scored_row(args, row), {1, tiles * LongKeys}, {1, tiles * LongKeys});
        TLOAD(active, source);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const int width = sort_width(tiles * LongKeys);
        sort.sort(width < Top ? Top : width);
        unpack_ranked<Top, true>(sort.records.data(), sort.a.data(), output.data());
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    store_candidates<Top>(output, pointer<int32_t>(args.local_top) + row * 2 * Top);
}

__tf__ __aicore__ inline void reduce_coarse(
    ScoreRecords::TileDType __in__ records, WordTile<2 * LongPoolPrefix>::TileDType __out__ output,
    int rank_first, int blocks, int newest)
{
    auto* input = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    auto* dst = (__ubuf__ int32_t*)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        const MaskReg half = pset_b32(PAT_VL32);
        RegTensor<int32_t> lanes, invalid;
        RegTensor<uint32_t> low;
        vbr(low, 0xffffu);
        vbr(invalid, -1);
        vci(lanes, 0, INC_ORDER);
        for (uint16_t offset = 0; offset < LongPoolPrefix; offset += 32) {
            RegTensor<int32_t> ordinal, id, position;
            RegTensor<uint32_t> best;
            vadds(ordinal, lanes, static_cast<int>(offset), half, MODE_ZEROING);
            vmuls(id, ordinal, MaxRanks, half, MODE_ZEROING);
            vadds(id, id, rank_first, half, MODE_ZEROING);
            vmuls(position, ordinal, Coarse, half, MODE_ZEROING);
            MaskReg valid, latest;
            vcmps_lt(valid, ordinal, blocks, half);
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
            vsel(id, id, invalid, kept);
            vshrs(best, best, 16, half, MODE_ZEROING);
            RegTensor<int32_t> pair, unused;
            vintlv(pair, unused, id, (RegTensor<int32_t>&)best);
            vsts(pair, dst, 2 * offset, NORM_B32, pset_b32(PAT_ALL));
        }
    }
}

__aicore__ inline void select_long_pool(const __gm__ SourceArgs& args, int row, LongScan shape)
{
    ScoreRecords records;
    WordTile<2 * LongPoolPrefix> blocks;
    CandidateRow<LongPoolPrefix> output;
    TASSIGN(records, 0);
    TASSIGN(blocks, ScoreBytes);
    TASSIGN(output, 2 * ScoreBytes);
    pad_candidates<LongPoolPrefix>(output.data());
    if (shape.blocks > 0) {
        GM<uint32_t, 1, ScoreWords> source(scored_row(args, row));
        TLOAD(records, source);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        reduce_coarse(records.data(), blocks.data(), shape.rank_first, shape.blocks, (shape.length - 1) / Coarse);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        auto* input = reinterpret_cast<__ubuf__ IndexPair*>(blocks.data());
        auto* out = reinterpret_cast<__ubuf__ IndexPair*>(output.data());
        int count = 0;
        for (int n = 0; n < shape.blocks; ++n) {
            const IndexPair pair = read_pair(input, n);
            if (pair.id >= 0) write_pair(out, count++, pair);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    store_candidates<LongPoolPrefix>(output, pointer<int32_t>(args.local_pool) + row * 2 * Pool);
}

template <int Prefix>
__tf__ __aicore__ inline void pack_peer_scores(
    typename WordTile<2 * MaxRanks * Prefix>::TileDType __in__ pairs, ScoreRecords::TileDType __out__ records)
{
    auto* input = (__ubuf__ uint32_t*)__cce_get_tile_ptr(pairs);
    auto* dst = (__ubuf__ uint32_t*)__cce_get_tile_ptr(records);
    __VEC_SCOPE__ {
        const MaskReg half = pset_b32(PAT_VL32);
        RegTensor<uint32_t> invalid, mask;
        vbr(invalid, 0xffffffffu);
        vbr(mask, 0xffffu);
        for (uint16_t offset = 0; offset < MaxRanks * Prefix; offset += 32) {
            RegTensor<uint32_t> pairs, ids, scores;
            vlds(pairs, input, 2 * offset, NORM);
            vdintlv(ids, scores, pairs, pairs);
            MaskReg live;
            vcmps_le(live, ids, 32767u, half);
            vshls(ids, ids, 16, half, MODE_ZEROING);
            vand(scores, scores, mask, half, MODE_ZEROING);
            vor(scores, ids, scores, half, MODE_ZEROING);
            vsel(scores, scores, invalid, live);
            vsts(scores, dst, offset, NORM_B32, half);
        }
    }
}

template <int Keep, int Prefix>
__aicore__ inline void merge_long(__gm__ int64_t* args, const __gm__ Mesh& mesh, int row)
{
    auto* request = phase2_data<int32_t>(args, 1);
    auto* output = phase2_data<int32_t>(args, 3) + row * Keep;
    const int rows = args[6];
    WordTile<Keep> result;
    TASSIGN(result, SelectedUb);
    if (row < request[1]) {
        ScoreSort sort;
        auto* own = phase2_data<int32_t>(args, 0);
        auto* inbox = pointer<int32_t>(mesh.inbox) + mesh.phase * MaxRanks * rows * 2 * Keep;
        constexpr int WireUb = SelectedUb + Keep * sizeof(int32_t);
        WordTile<2 * MaxRanks * Prefix> wire;
        TASSIGN(wire, WireUb);
        for (int peer = 0; peer < MaxRanks; ++peer) {
            if (peer != mesh.rank && !wait_peer(mesh, mesh.phase, peer, row + (Keep == Top ? 0 : 8))) return;
            WordTile<2 * Prefix> line;
            TASSIGN(line, WireUb + peer * 2 * Prefix * sizeof(int32_t));
            auto* slot = peer == mesh.rank ? own + row * 2 * Keep : inbox + (peer * rows + row) * 2 * Keep;
            GlobalRow<2 * Prefix> from(slot);
            TLOAD(line, from);
        }
        if constexpr (MaxRanks * Prefix < ScoreWords) TEXPANDS(sort.records, 0xffffffffu);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pack_peer_scores<Prefix>(wire.data(), sort.records.data());
        if constexpr (Keep == Top) sort.sort<Top>(ScoreWords);
        else sort.sort(ScoreWords);
        unpack_ranked<Keep, false>(sort.records.data(), sort.a.data(), result.data());
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        WordTile<Keep> keys;
        WordTile<2 * Keep> a, b;
        TASSIGN(keys, 2 * ScoreBytes);
        TASSIGN(a, 3 * ScoreBytes);
        TASSIGN(b, 5 * ScoreBytes);
        sort_selected<Keep>(result.data(), keys.data(), a.data(), b.data(), Keep);
        if constexpr (Keep == Top) {
            auto* pages = phase2_data<int32_t>(args, 2);
            const int page_rows = args[9], page_count = args[10];
            const int anchor = request[0];
            if (page_count <= PageCapacity && page_count > 0) {
                PageTile table(page_count);
                TASSIGN(table, 0);
                using Shape = TileShape2D<int32_t, 1, DYNAMIC>;
                using Stride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
                GlobalTensor<int32_t, Shape, Stride> page_view(pages, Shape(1, page_count),
                                                               Stride(1, 1, 1, page_count, 1));
                TLOAD(table, page_view);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                map_selected<Keep>(result.data(), table.data(), Keep, page_rows, page_count,
                                   args[11], args[12], anchor, row);
            } else {
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                for (int i = 0; i < Keep && result.GetValue(i) >= 0; ++i)
                    result.SetValue(i, physical_key(result.GetValue(i), anchor, args[12], row,
                                                    page_rows, pages, page_count, args[11]));
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            }
        }
    } else {
        TEXPANDS(result, -1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    GlobalRow<Keep> dst(output);
    TSTORE(dst, result);
}

__aicore__ inline void finish_long_scan(const __gm__ SourceArgs& args, int row)
{
    if (row >= ScanRows) return;
    const LongScan shape(pointer<int64_t>(args.scan), row);
    if (role() == 1) select_long_fine(args, row, shape.tiles);
    else if (args.coarse_enabled != 0) select_long_pool(args, row, shape);
}
#endif

} // namespace dsv41::aux::source_scan
