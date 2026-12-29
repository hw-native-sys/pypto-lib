#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
#ifdef __DAV_VEC__
// The archive and staged cases share the exact original key planner. Keep
// per-page gathers out of the two-slot loop, including its initial fill.
namespace stripes {
using namespace ::dsv41::aux::source_scan;
using namespace ::dsv41::aux;
using namespace ::dsv41;
static_assert(WideDotsUb == SourceContract::UB::dots.begin);
static_assert(WideDotsUb + 2 * WideDotBytes <= SourceContract::ub_bytes &&
              StagingLanes == SourceContract::Geometry::scan_slots &&
              ScanProducers == SourceContract::Geometry::scan_producers);
static_assert(WidePayloadL1 + 4 * ArchivePanelBytes == 165888);

__aicore__ __attribute__((noinline)) inline bool stage(const LongKeyPlan &keys, int tile, int end, int slot,
                                                       __gm__ uint8_t *archive, int tokens, bool pending) {
    stage_wide_keys(keys, tile, end, slot, {}, archive, tokens, pending);
    return pending;
}

__aicore__ __attribute__((noinline)) inline void store_run(__gm__ uint32_t *runs, __gm__ uint32_t *coarse,
                                                           int begin, int count, int keep, int producer, int tiles) {
    ScoreSort sort(WideSortUb);
    ScoreRecords ranked, sorted;
    TASSIGN(ranked, WideRunsUb);
    TASSIGN(sorted, WideSortUb);
    const int live = count * LongKeys;
    const int width = sort_width(live);
    if (width > live) {
        Tile<TileType::Vec, uint32_t, 1, ScoreWords, BLayout::RowMajor, 1, DYNAMIC> tail(width - live);
        TASSIGN(tail, WideRunsUb + live * 4);
        TEXPANDS(tail, 0xffffffffu);
    }
    rank_scores<0>(ranked.data(), sort.ids.data(), sort.keys.data(), sort.a.data(), sort.b.data(), width);
    copy_ranked<false, true>(ranked.data(), sort.a.data(), sorted.data(), keep < width ? keep : width);
    using Run = Tile<TileType::Vec, uint32_t, 1, Top, BLayout::RowMajor, 1, DYNAMIC>;
    if (keep > width) {
        Run pad(keep - width);
        TASSIGN(pad, WideSortUb + width * 4);
        TEXPANDS(pad, InvalidPriority);
    }
    // Adjacent 320-word stripes can be acquired with one local DMA.
    const int padding = coarse && begin + count == tiles ? LongPoolPrefix - tiles * CoarseTileWords : 0;
    if (padding > 0) {
        Tile<TileType::Vec, uint32_t, 1, LongPoolPrefix, BLayout::RowMajor, 1, DYNAMIC> pad(padding);
        TASSIGN(pad, WideCoarseUb + count * CoarseTileWords * 4);
        TEXPANDS(pad, 0xffffffffu);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    Run output(keep);
    TASSIGN(output, WideSortUb);
    ::dsv41::GM<uint32_t, 1, DYNAMIC> dst(runs + producer * keep, {1, keep}, {1, keep});
    TSTORE(dst, output);
    if (coarse) {
        const int size = count * CoarseTileWords + padding;
        Tile<TileType::Vec, uint32_t, 1, LongPoolPrefix, BLayout::RowMajor, 1, DYNAMIC> values(size);
        TASSIGN(values, WideCoarseUb);
        ::dsv41::GM<uint32_t, 1, DYNAMIC> out(coarse + begin * CoarseTileWords, {1, size}, {1, size});
        TSTORE(out, values);
    }
}

__aicore__ __attribute__((noinline)) inline void run(const __gm__ SourceArgs &a, int b) {
    const int row = a.fine.rank, stripe = b % 8, split = b / 8;
    auto *p = pointer<int64_t>(a.scan);
    const LongScan shape(p, row, stripe);
    const auto plan = wide_split_plan(shape.tiles, split, a.reindex != 0);
    const bool second = get_subblockid() != 0;
    const int begin = second ? plan.mid : plan.begin, end = second ? plan.end : plan.mid;
    const int first = shape.tiles < 4 ? shape.tiles : 4;
    const int keep = plan.max_producer_tiles * LongKeys;
    bool live = !a.reindex;
    if (begin >= end) {
        if (shape.tiles >= ScanProducers) {
            using Run = Tile<TileType::Vec, uint32_t, 1, Top, BLayout::RowMajor, 1, DYNAMIC>;
            Run invalid(keep);
            TASSIGN(invalid, WideSortUb);
            TEXPANDS(invalid, InvalidPriority);
            PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
            const int producer = second ? first + split : split;
            ::dsv41::GM<uint32_t, 1, DYNAMIC> dst(scan_runs(a, stripe) + producer * keep, {1, keep}, {1, keep});
            TSTORE(dst, invalid);
        }
        if (live)
            wait_flag_dev(PIPE_S, SourceLiveIndexReady);
        return;
    }
    auto *archive = pointer<uint8_t>(p[20]);
    const int tokens = archive ? p[21] : 0;
    const LongKeyPlan keys{phase2_data<uint8_t>(p, 3),
                           phase2_data<int32_t>(p, 4),
                           phase2_data<int32_t>(p, 6) + row * (Pool + 16),
                           int(p[11]),
                           int(p[12]),
                           int(p[13]),
                           int(p[14]),
                           shape};
    auto *coarse = a.coarse_enabled ? pointer<uint32_t>(a.local_top) + stripe * LongPoolPrefix : nullptr;
    constexpr int H = scan::Heads;
    constexpr int Scores = WideFactorUb + H * 6;
    WeightTile factors;
    Tile<TileType::Vec, bfloat16_t, 1, H> rounded;
    WideScore score;
    TASSIGN(factors, WideFactorUb);
    TASSIGN(rounded, WideFactorUb + H * 4);
    TASSIGN(score, Scores);
    ::dsv41::GM<float, 1, H> source(phase2_data<float>(p, 2) + row * H);
    TLOAD(factors, source);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    TCVT(rounded, factors, RoundMode::CAST_RINT);
    TCVT(factors, rounded, RoundMode::CAST_NONE);
    TMULS(factors, factors, 0.015625f);
    TCVT(rounded, factors, RoundMode::CAST_RINT);
    TCVT(factors, rounded, RoundMode::CAST_NONE);
    // Pipeline initial two staging slots: issue MTE2 loads for both before
    // draining MTE2->V and pushing scales/payloads into L1.
    bool init_staged[2] = {false, false};
    for (int i = 0; i < 2 && begin + i * 2 < end; ++i)
        init_staged[i] = issue_wide_keys_load(keys, begin + i * 2, end, i, archive, tokens, live);
    for (int i = 0; i < 2 && begin + i * 2 < end; ++i)
        if (init_staged[i])
            finish_wide_keys_stage(i);
    for (int tile = begin; tile < end; tile += 2) {
        const int slot = ((tile - begin) / 2) % 2;
        WideDots dots;
        TASSIGN(dots, WideDotsUb + slot * WideDotBytes);
        wait_intra_block(PIPE_V, SourceContract::LocalEvent::scores_ready + slot);
        weight_wide_panel(dots.data(), factors.data(), score.data());
        // Release the Cube FIX dot buffer immediately after weight_wide_panel
        // consumes it, overlapping Cube's next archive fetch with pack+coarse.
        if (tile + 4 < end && archive)
            set_intra_block(PIPE_V, SourceContract::LocalEvent::archive_receipt_free + slot);
        for (int h = 0; h < 2 && tile + h < end; ++h) {
            const int i = tile + h;
            LongBlocks blocks;
            ScoreRecords run;
            LongScores part;
            TASSIGN(blocks, WideRawUb + (slot * 2 + h) * RawSlotBytes + LongKeys * (RawStride + 4));
            TASSIGN(run, WideRunsUb + (i - begin) * LongKeys * 4);
            TASSIGN(part, Scores + h * LongKeys * 2);
            pack_long_scores(run.data(), part.data(), blocks.data());
            if (coarse) {
                WordTile<CoarseTileWords> maxima;
                TASSIGN(maxima, WideCoarseUb + (i - begin) * CoarseTileWords * 4);
                const int first = i * CoarseTileWords, left = shape.blocks - first;
                reduce_coarse_tile(run.data(), maxima.data(), shape.rank_first + first * MaxRanks,
                                   left < CoarseTileWords ? left : CoarseTileWords,
                                   ((shape.anchor + row + 1) / keys.ratio - 1) / Coarse);
            }
        }
        if (tile + 4 < end) {
            PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
            live = stage(keys, tile + 4, end, slot, archive, tokens, live);
        }
    }
    store_run(scan_runs(a, stripe), coarse, begin, end - begin, keep,
              second ? first + split : split, shape.tiles);
    if (live)
        wait_flag_dev(PIPE_S, SourceLiveIndexReady);
}
} // namespace stripes
#endif
