// Included in source_mla after the long-scan primitives.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
namespace archive {
using Rotation = source_v2::Rotation;
using namespace ::dsv41;
using namespace ::dsv41::aux;
using namespace ::dsv41::aux::source_scan;
namespace layout = ::dsv41_k7::source_archive;

static_assert(layout::Seed == RollingSeed && layout::Width == WideKeys && layout::Tail == LongKeys);
static_assert(Coarse == 8 && LongKeys == 64 && MaxRanks == 8 && WideKeys == 128);
static_assert(layout::PanelBytes == ArchivePanelBytes);
static_assert(WidePayloadL1 == SourceContract::L1::wide_payload_base);
static_assert(WidePayloadL1 + 6 * ArchivePanelBytes <= SourceContract::l1_bytes);
static_assert(WideDotsUb == SourceContract::UB::dots.begin);
static_assert(WideDotsUb + 3 * WideDotBytes <= SourceContract::ub_bytes);
static_assert(SourceContract::LocalEvent::scores_ready + 2 == SourceContract::LocalEvent::archive_receipt_free &&
              SourceContract::LocalEvent::archive_receipt_free < 12);

struct Sweep {
    __gm__ int64_t *scan;
    int row, ratio, anchor, length, stripe;
    bool planned, direct;

    __aicore__ inline Sweep(const __gm__ SourceArgs &a, int b)
        : scan(pointer<int64_t>(a.scan)), row(a.fine.rank), ratio(a.ratio),
          anchor(::dsv41::load_device_i32(pointer<int32_t>(a.request))), length((anchor + row + 1) / ratio),
          stripe(layout::stripe(row, b)), planned(a.reindex != 0) {
        // The Q4 vote covers the plan length and the request is immutable
        // during this dispatch. All cores on a rank choose the same route.
        direct = scan[20] && scan[21] == layout::Seed && anchor >= layout::Seed &&
                 length <= layout::Seed / ratio + layout::MaxExtra;
        if (direct && planned)
            direct = ratio == 1 && ::dsv41::load_device_i32(plan() + Pool + 1) == Pool;
    }
    __aicore__ inline __gm__ int32_t *plan() const { return phase2_data<int32_t>(scan, 6) + row * (Pool + 16); }
    __aicore__ inline int live() const { return layout::extra(length, ratio, stripe); }
};

#ifdef __DAV_CUBE__
// Two adjacent AIV leaves share one query and one bounded L1 lease.
// L0B/L0C alternate in issue order, UB never wraps within the sweep.
__aicore__ __attribute__((noinline)) inline unsigned score(const Sweep &x, int b) {
    const bool late = b < 8;
    if (late && !x.live())
        return 0;
    const int producer = 2 * (b / 8 - 1);
    const int n = late ? 1 : layout::count(x.ratio, producer);
    const int panels = late ? 1 : 2 * n;
    using Q =
        Tile<TileType::Mat, F4, scan::Heads, scan::Dim, BLayout::ColMajor, scan::Heads, scan::Dim, SLayout::RowMajor>;
    using QS = Tile<TileType::Mat, S, scan::Heads, 4, BLayout::RowMajor, scan::Heads, 4, SLayout::RowMajor, 32>;
    using K = Tile<TileType::Mat, F4, scan::Dim, WideKeys, BLayout::RowMajor, scan::Dim, WideKeys, SLayout::ColMajor>;
    using KS = Tile<TileType::Mat, S, 4, WideKeys, BLayout::ColMajor, 4, WideKeys, SLayout::ColMajor, 32>;
    using Dot = TileAcc<float, scan::Heads, WideKeys>;
    using Out = Tile<TileType::Vec, bfloat16_t, scan::Heads, WideKeys>;
    Q q;
    QS qs;
    TASSIGN(q, 0);
    TASSIGN(qs, 8192);
    // Spell out index_scan.cpp's fixed-stride GM. Qualified lookup of
    // scan::GM also finds the dynamic-stride projection alias here.
    GlobalTensor<F4, TileShape2D<F4, scan::Heads, scan::Dim, Layout::ND>,
                 BaseShape2D<F4, scan::Heads, scan::Dim, Layout::ND>, Layout::ND>
        src(phase2_data<F4>(x.scan, 0) + x.row * scan::Heads * scan::Dim / 2);
    GlobalTensor<S, TileShape2D<S, scan::Heads, 4, Layout::MX_A_ND>, BaseShape2D<S, scan::Heads, 4, Layout::MX_A_ND>,
                 Layout::MX_A_ND>
        codes(phase2_data<S>(x.scan, 1) + x.row * scan::Heads * 4);
    TLOAD(q, src);
    TLOAD(qs, codes);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    // MTE2 completed the immutable range before these query transfers.
    const int base = x.planned ? split::archived::PlannedBase : WidePayloadL1;
    TileLeft<F4, scan::Heads, scan::Dim> left;
    TileLeftScale<S, scan::Heads, 4> ls;
    TASSIGN(left, 0);
    TASSIGN(ls, GetScaleAddr(left.data()));
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TEXTRACT(left, q, 0, 0);
    TEXTRACT(ls, qs, 0, 0);
    if (late) {
        // At most one eight-key group per stripe. Use one N16 tile,
        // retaining the same physical K order and BF16 FIX conversion.
        constexpr int base = WidePayloadL1 + StagingLanes * ArchivePanelBytes;
        constexpr int cols = 16;
        Tile<TileType::Mat, F4, scan::Dim, cols, BLayout::RowMajor, scan::Dim, cols, SLayout::ColMajor> keys;
        Tile<TileType::Mat, S, 4, cols, BLayout::ColMajor, 4, cols, SLayout::ColMajor, 32> scales;
        TileRight<F4, scan::Dim, cols> right;
        TileRightScale<S, 4, cols> rs;
        TileAcc<float, scan::Heads, cols> acc;
        Tile<TileType::Vec, bfloat16_t, scan::Heads, cols> result;
        TASSIGN(keys, base);
        TASSIGN(scales, base + cols * 64);
        TASSIGN(right, 0);
        TASSIGN(rs, GetScaleAddr(right.data()));
        TASSIGN(acc, 0);
        TASSIGN(result, WideDotsUb);
        wait_intra_block(PIPE_MTE1, DataReady + 16);
        TMOV(right, keys);
        TMOV(rs, scales);
        PtoSetWaitFlag<PIPE_MTE1, PIPE_M>();
        TMATMUL_MX<AccPhase::Final>(acc, left, ls, right, rs);
        PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
        TMOV<STPhase::Final, decltype(result), decltype(acc), AccToVecMode::SingleModeVec1, ReluPreMode::NormalRelu>(
            result, acc);
        set_intra_block(PIPE_FIX, SourceContract::LocalEvent::scores_ready + 16);
        return 16;
    }

#pragma clang loop unroll(disable)
    for (int i = 0; i < panels; ++i) {
        const int bank = i & 1;
        const bool second = bank;
        const int pos = i / 2;
        const int slot = pos + bank * n;
        const auto rhs = static_cast<event_t>(2 + bank);
        const auto free = static_cast<event_t>(4 + bank);
        const auto done = static_cast<event_t>(bank);
        K k;
        KS ks;
        TileRight<F4, scan::Dim, WideKeys> right;
        TileRightScale<S, 4, WideKeys> rs;
        Dot acc;
        Out dst;
        TASSIGN(k, base + slot * ArchivePanelBytes);
        TASSIGN(ks, base + slot * ArchivePanelBytes + WideKeys * 64);
        TASSIGN(right, bank * 16384);
        TASSIGN(rs, GetScaleAddr(right.data()));
        TASSIGN(acc, bank * scan::Heads * WideKeys * sizeof(float));
        TASSIGN(dst, WideDotsUb + pos * WideDotBytes);
        if (i >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, rhs);
        TMOV(right, k);
        TMOV(rs, ks);
        PtoSetWaitFlag<PIPE_MTE1, PIPE_M>();
        if (i >= 2)
            wait_flag(PIPE_FIX, PIPE_M, free);
        TMATMUL_MX<AccPhase::Final>(acc, left, ls, right, rs);
        if (i + 2 < panels)
            set_flag(PIPE_M, PIPE_MTE1, rhs);
        set_flag(PIPE_M, PIPE_FIX, done);
        wait_flag(PIPE_M, PIPE_FIX, done);
        if (second)
            TMOV<STPhase::Final, Out, Dot, AccToVecMode::SingleModeVec1, ReluPreMode::NormalRelu>(dst, acc);
        else
            TMOV<STPhase::Final, Out, Dot, AccToVecMode::SingleModeVec0, ReluPreMode::NormalRelu>(dst, acc);
        set_intra_block(PIPE_FIX, SourceContract::LocalEvent::scores_ready + pos + (second ? 16 : 0));
        if (i + 2 < panels)
            set_flag(PIPE_FIX, PIPE_M, free);
    }
    return panels;
}
#endif

#ifdef __DAV_VEC__
// Only the bounded domain of the rank-local L20 plan needed by this
// producer. For a selected g the sorted position is g minus 0..8 holes.
constexpr int PlanBase = 48 * 1024;
constexpr int MaskBase = PlanBase + 512 * 4;
constexpr int TailBase = WideSortUb + 3 * ScoreBytes;
constexpr int ScoreBase = WideFactorUb + 6 * scan::Heads;
static_assert(ScoreBase + WideKeys * 2 <= PlanBase && MaskBase + 256 < WideSortUb);
static_assert(TailBase == SelectedUb && TailBase + 2 * Top * 4 <= WideRunsUb);
using Plan = Tile<TileType::Vec, int32_t, 1, 512, BLayout::RowMajor, 1, DYNAMIC>;
using Visibility = WordTile<64>;

__tf__ __aicore__ inline void mask_plan(Plan::TileDType __in__ records, Visibility::TileDType __out__ valid, int first,
                                        int stripe, int base, int count, uint32_t groups) {
    auto *ids = reinterpret_cast<__ubuf__ int32_t *>(__cce_get_tile_ptr(records));
    auto *mask = reinterpret_cast<__ubuf__ int32_t *>(__cce_get_tile_ptr(valid));
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg active = plt_b32(groups, POST_UPDATE);
        vector_s32 lane, logical, begin, live;
        vci(lane, 0, INC_ORDER);
        vmuls(logical, lane, 8, all, MODE_ZEROING);
        vector_u32 mask7, phase;
        vbr(mask7, 7u);
        vadds(phase, (vector_u32 &)lane, uint32_t(stripe), all, MODE_ZEROING);
        vand(phase, phase, mask7, all, MODE_ZEROING);
        vadd(logical, logical, (vector_s32 &)phase, all, MODE_ZEROING);
        vadds(logical, logical, first, all, MODE_ZEROING);
        vadds(begin, logical, -base, all, MODE_ZEROING);
        vbr(live, 0);
        for (uint16_t d = 0; d <= layout::Gap; ++d) {
            vector_s32 ord, seen;
            vadds(ord, begin, -static_cast<int32_t>(d), all, MODE_ZEROING);
            vmaxs(ord, ord, 0, all, MODE_ZEROING);
            vmins(ord, ord, count - 1, all, MODE_ZEROING);
            vgather2(seen, ids, (vector_u32 &)ord, active);
            MaskReg hit;
            vcmp_eq(hit, seen, logical, active);
            vdup(live, 1, hit, MODE_MERGING);
        }
        vsts(live, mask, 0, NORM_B32, all);
    }
}

// Form the same packed score records as pack_long_scores. The continuation
// uses its own page/causal mask. History IDs never depend on the plan.
__tf__ __aicore__ inline void encode_panel(WideScore::TileDType __in__ scores, Visibility::TileDType __in__ valid,
                                           LongBlocks::TileDType __in__ tail, ScoreRecords::TileDType __out__ dest,
                                           int first, int offset, bool planned, bool late) {
    auto *src = reinterpret_cast<__ubuf__ uint16_t *>(__cce_get_tile_ptr(scores));
    auto *mask = reinterpret_cast<__ubuf__ int32_t *>(__cce_get_tile_ptr(valid));
    auto *blocks = reinterpret_cast<__ubuf__ uint32_t *>(__cce_get_tile_ptr(tail));
    auto *out = reinterpret_cast<__ubuf__ uint32_t *>(__cce_get_tile_ptr(dest));
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg all = pset_b32(PAT_ALL);
        vector_u32 lanes, group, within, low, mag_mask, group_mask, invalid;
        vci((vector_s32 &)lanes, 0, INC_ORDER);
        vshrs(group, lanes, 3, all, MODE_ZEROING);
        vbr(group_mask, 7u);
        vand(within, lanes, group_mask, all, MODE_ZEROING);
        vbr(low, 0xffffu);
        vbr(mag_mask, 0x7fffu);
        vbr(invalid, 0xffffffffu);
        for (uint16_t h = 0; h < (late ? 1 : 2); ++h) {
            vector_u32 logical, bits, mag;
            vshls(logical, group, 6u, all, MODE_ZEROING);
            vector_u32 lane_id;
            vadds(lane_id, group, uint32_t(first >> 3), all, MODE_ZEROING);
            vand(lane_id, lane_id, group_mask, all, MODE_ZEROING);
            vshls(lane_id, lane_id, 3, all, MODE_ZEROING);
            vadd(logical, logical, lane_id, all, MODE_ZEROING);
            vadds(logical, logical, uint32_t((first & ~63) + h * 512), all, MODE_ZEROING);
            vadd(logical, logical, within, all, MODE_ZEROING);
            MaskReg live = all;
            if (planned) {
                vector_s32 chosen;
                vgather2(chosen, mask + offset + h * 8, group, all);
                vcmps_ne(live, chosen, 0, all);
            }
            if (late) {
                vector_u32 word, shift, one;
                vgather2(word, blocks + CoarseTileWords, group, all);
                vbr(one, 1u);
                vshl(shift, one, (vector_s32 &)within, all, MODE_ZEROING);
                vand(word, word, shift, all, MODE_ZEROING);
                MaskReg causal;
                vcmps_ne(causal, word, 0u, live);
                live = causal;
            }
            vector_u16 score;
            vlds(score, src, h * LongKeys, UNPK_B16);
            vand(bits, (vector_u32 &)score, low, all, MODE_ZEROING);
            vand(mag, bits, mag_mask, all, MODE_ZEROING);
            MaskReg finite, accepted;
            vcmps_le(finite, mag, 0x7f80u, live);
            vcmps_ne(accepted, bits, 0xff80u, finite);
            vshls(logical, logical, 16u, all, MODE_ZEROING);
            vor(bits, bits, logical, all, MODE_ZEROING);
            vsel(bits, bits, invalid, accepted);
            vsts(bits, out, h * LongKeys, NORM_B32, all);
        }
    }
}

// The 8-key group retained its original order. Only its three stripe
// bits in the exported logical block number change. Historical groups
// are strictly before the newest block, whose separate test is untouched.
__tf__ __aicore__ inline void rotated_coarse(WordTile<64>::TileDType __in__ records) {
    auto *dst = (__ubuf__ uint32_t *)__cce_get_tile_ptr(records);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const auto all = pset_b32(PAT_ALL);
        vector_u32 x, id, step, delta, mask;
        vlds(x, dst, 0, NORM);
        vbr(mask, 0x70000u);
        vshrs(id, x, 3, all, MODE_ZEROING);
        vand(step, id, mask, all, MODE_ZEROING);
        vadd(id, x, step, all, MODE_ZEROING);
        vxor(delta, x, id, all, MODE_ZEROING);
        vand(delta, delta, mask, all, MODE_ZEROING);
        vxor(id, x, delta, all, MODE_ZEROING);
        MaskReg valid;
        vcmps_ne(valid, x, 0xffffffffu, all);
        vsts(id, dst, 0, NORM_B32, valid);
    }
}

// No stripe can see two groups beyond the prepacked 16K prefix.
// An aligned group lies in a single page. Its committed prefix is
// contiguous and the provisional suffix has physical stride ratio.
__aicore__ inline void prepare_tail(const Sweep &x) {
    const int count = x.live();
    const int first = layout::Seed / x.ratio + Coarse * x.stripe;
    const int done = x.anchor / x.ratio - first;
    const int old = done < 0 ? 0 : (done < count ? done : count);
    const int history = int(x.scan[13]);
    const int width = int(x.scan[11]);
    auto *keys = phase2_data<uint8_t>(x.scan, 3);
    auto *pages = phase2_data<int32_t>(x.scan, 4);
    constexpr int N = 16;
    constexpr int info = WideRawUb + LongKeys * (RawStride + 4);
    static_assert(RawStride == 96 && Coarse == 8 && N * 68 <= ArchivePanelBytes);
    LongRaw lanes;
    LongBlocks mask;
    TASSIGN(lanes, WideRawUb);
    TASSIGN(mask, info);
    TEXPANDS(lanes, uint8_t{0});
    TEXPANDS(mask, int32_t{0});
    PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
    auto *dst = reinterpret_cast<__ubuf__ uint8_t *>(WideRawUb);
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    uint32_t visible = 0;
    if (old) {
        const int phys = ::dsv41::physical_key(first, x.anchor, x.ratio, x.row, width, pages, int(x.scan[12]), history);
        if (phys >= 0) {
            visible = (1u << old) - 1;
            pto_copy_gm_to_ubuf_align_v2(dst, keys + phys * 68, 0, old, 68, 0, 0, false, hint, 68, RawStride);
        }
    }
    if (old < count) {
        const int start = history + (first + old + 1) * x.ratio - 1 - x.anchor;
        visible |= ((1u << (count - old)) - 1) << old;
        pto_copy_gm_to_ubuf_align_v2(dst + old * RawStride, keys + start * 68, 0, count - old, 68, 0, 0, false, hint,
                                     x.ratio * 68, RawStride);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    mask.SetValue(CoarseTileWords, visible);
    PtoSetWaitFlag<PIPE_S, PIPE_V>();
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    LongRaw raw;
    LongCodes codes;
    TASSIGN(raw, WideRawUb);
    TASSIGN(codes, WideRawUb + LongKeys * RawStride);
    gather_long_codes(codes.data(), raw.data());
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    auto *payload = reinterpret_cast<__cbuf__ uint8_t *>(WidePayloadL1 + StagingLanes * ArchivePanelBytes);
    copy_ubuf_to_cbuf(payload, dst, 0, N, 1, RawStride / 32 - 1, 0);
    copy_ubuf_to_cbuf(payload + N * 32, dst + 32, 0, N, 1, RawStride / 32 - 1, 0);
    copy_ubuf_to_cbuf(payload + N * 64, dst + LongKeys * RawStride, 0, 1, N * 4 / 32, 0, 0);
    set_intra_block(PIPE_MTE3, DataReady);
}

using ShortDots = Tile<TileType::Vec, bfloat16_t, scan::Heads, 16>;
__tf__ __aicore__ inline void weight_tail(ShortDots::TileDType __in__ dots, WeightTile::TileDType __in__ scales,
                                          WideScore::TileDType __out__ out) {
    auto *dot = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(dots);
    auto *gain = (__ubuf__ float *)__cce_get_tile_ptr(scales);
    auto *result = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(out);
    __VEC_SCOPE__ {
        const auto active = pset_b32(PAT_VL8);
        vector_f32 acc;
        vector_bf16 rounded;
        vbr(acc, 0.0f);
        for (uint16_t h = 0; h < scan::Heads; ++h) {
            vector_bf16 bf;
            vector_f32 x, g;
            vlds(bf, dot, h * 16, UNPK_B16);
            vlds(g, gain, h, BRC_B32);
            vcvt(x, bf, active, PART_EVEN);
            vmul(x, x, g, active, MODE_ZEROING);
            vadd(acc, acc, x, active, MODE_ZEROING);
            vcvt(rounded, acc, active, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(acc, rounded, active, PART_EVEN);
        }
        vsts(rounded, result, 0, PK_B32, pset_b32(PAT_ALL));
    }
}

__aicore__ __attribute__((noinline)) inline void weigh(const Sweep &x, const __gm__ SourceArgs &a, int b) {
    const bool second = get_subblockid() != 0;
    const bool late = b < 8;
    const bool empty = late && !x.live();
    if (late && !second) {
        if (!x.planned)
            wait_flag_dev(PIPE_S, SourceLiveIndexReady);
        return;
    }
    const int producer = 2 * (b / 8 - 1) + int(second);
    const int n = late ? 1 : layout::count(x.ratio, producer);
    const int width = late ? LongKeys : n * WideKeys;
    const int first = late ? layout::Seed / (x.ratio * Coarse) : layout::first(x.ratio, producer) * WideKeys;
    const int start = first ? first - layout::Gap : 0;
    const int count = late ? layout::Gap : first + width - start;
    Visibility mask;
    TASSIGN(mask, MaskBase);
    if (!empty) {
        Plan plan(count);
        TASSIGN(plan, PlanBase);
        if (x.planned) {
            ::dsv41::GM<int32_t, 1, DYNAMIC> from(x.plan() + start, {1, count}, {1, count});
            TLOAD(plan, from);
        }
        WeightTile factors;
        Tile<TileType::Vec, bfloat16_t, 1, scan::Heads> rounded;
        TASSIGN(factors, WideFactorUb);
        TASSIGN(rounded, WideFactorUb + scan::Heads * 4);
        ::dsv41::GM<float, 1, scan::Heads> source(phase2_data<float>(x.scan, 2) + x.row * scan::Heads);
        TLOAD(factors, source);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        if (x.planned)
            mask_plan(plan.data(), mask.data(), first, x.stripe, start, count, late ? 1 : n * 16);
        TCVT(rounded, factors, RoundMode::CAST_RINT);
        TCVT(factors, rounded, RoundMode::CAST_NONE);
        TMULS(factors, factors, 0.015625f);
        TCVT(rounded, factors, RoundMode::CAST_RINT);
        TCVT(factors, rounded, RoundMode::CAST_NONE);
        if (late) {
            if (!x.planned) {
                wait_flag_dev(PIPE_S, SourceLiveIndexReady);
                dsb(DSB_DDR);
            }
            prepare_tail(x);
        }
        WideScore score;
        LongBlocks info;
        TASSIGN(score, ScoreBase);
        TASSIGN(info, WideRawUb + LongKeys * (RawStride + 4));
        for (int i = 0; i < n; ++i) {
            WideDots dots;
            ScoreRecords records;
            TASSIGN(dots, WideDotsUb + i * WideDotBytes);
            TASSIGN(records, WideRunsUb + i * WideKeys * 4);
            wait_intra_block(PIPE_V, SourceContract::LocalEvent::scores_ready + i);
            if (late) {
                ShortDots small;
                TASSIGN(small, WideDotsUb);
                weight_tail(small.data(), factors.data(), score.data());
            } else
                weight_wide_panel(dots.data(), factors.data(), score.data());
            encode_panel(score.data(), mask.data(), info.data(), records.data(),
                         (first + x.stripe + i * WideKeys) * Coarse, i * 16, x.planned, late);
        }
    } else {
        WordTile<LongKeys> empty_keys;
        TASSIGN(empty_keys, WideRunsUb);
        TEXPANDS(empty_keys, 0xffffffffu);
    }
    const int coarse_at = first / MaxRanks;
    if (a.coarse_enabled) {
        for (int tile = 0; tile < width / LongKeys; ++tile) {
            ScoreRecords run;
            WordTile<CoarseTileWords> maxima;
            TASSIGN(run, WideRunsUb + tile * LongKeys * 4);
            TASSIGN(maxima, WideCoarseUb + tile * CoarseTileWords * 4);
            reduce_coarse_tile(run.data(), maxima.data(), first + x.stripe + tile * LongKeys,
                               late ? int(!empty) : CoarseTileWords, (x.length - 1) / Coarse);
        }
        if (late) {
            WordTile<56> pad;
            TASSIGN(pad, WideCoarseUb + CoarseTileWords * 4);
            TEXPANDS(pad, 0xffffffffu);
        }
    }
    ScoreSort sort(WideSortUb);
    ScoreRecords ranked;
    TASSIGN(ranked, WideRunsUb);
    if (width == 384) {
        WordTile<128> pad;
        TASSIGN(pad, WideRunsUb + 384 * 4);
        TEXPANDS(pad, 0xffffffffu);
    }
    if (a.coarse_enabled && !late) {
        WordTile<64> groups;
        TASSIGN(groups, WideCoarseUb);
        rotated_coarse(groups.data());
    }
    if (!late) {
        rank_scores<0>(ranked.data(), sort.ids.data(), sort.keys.data(), sort.a.data(), sort.b.data(),
                       width == 384 ? 512 : width);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    auto *out = pointer<uint32_t>(a.local_top);
    if (!late) {
        // The rank root sees the first 48 pairs plus the first omitted
        // priority. Retain every complete sorted run for exact extension.
        WordTile<Rotation::Stride> prefix;
        TASSIGN(prefix, TailBase);
        const int id = producer * 8 + b % 8;
        ::dsv41::GM<uint32_t, 1, Rotation::Stride> send(out + Rotation::Summary + id * Rotation::Stride);
        TSTORE(send, prefix);
        Tile<TileType::Vec, uint32_t, 1, 2 * Top, BLayout::RowMajor, 1, DYNAMIC> slice(2 * width);
        TASSIGN(slice, TailBase);
        ::dsv41::GM<uint32_t, 1, DYNAMIC> dst(scan_runs(a, b % 8) + 2 * first, {1, 2 * width}, {1, 2 * width});
        TSTORE(dst, slice);
    } else {
        // At most one causal group of eight can occur in each stripe.
        WordTile<8> records;
        TASSIGN(records, WideRunsUb);
        ::dsv41::GM<uint32_t, 1, 8> dst(out + Rotation::Live + b * 8);
        TSTORE(dst, records);
    }
    if (a.coarse_enabled) {
        const int size = late ? 64 : width / Coarse;
        Tile<TileType::Vec, uint32_t, 1, LongPoolPrefix, BLayout::RowMajor, 1, DYNAMIC> compact(size);
        TASSIGN(compact, WideCoarseUb);
        ::dsv41::GM<uint32_t, 1, DYNAMIC> dst(pointer<uint32_t>(a.local_top) + (b % 8) * LongPoolPrefix + coarse_at,
                                              {1, size}, {1, size});
        TSTORE(dst, compact);
    }
    // Historic lanes retire V8 after the root has the prefix, not
    // before the producer has issued its independent history vote.
    if (!x.planned && empty)
        wait_flag_dev(PIPE_S, SourceLiveIndexReady);
}
#endif
} // namespace archive
