// The wire keeps mathematical order encoded in the FP32 priority. A
// sorted run's first excluded record is an upper bound for its entire
// suffix. Extending all runs is exact even if a single leaf wins 512 keys.
#pragma once
using Caps = source_v2::Rotation;
constexpr int PairBase = 3 * ScoreBytes;
constexpr int Words = 2 * Caps::Prefix;
constexpr int Saved = SelectedUb;
constexpr int LastBase = SelectedUb;
constexpr int TailPairs = LastBase + PairBase;
static_assert(2 * (4 * 384 + Top) == ScoreWords);
static_assert(Caps::Leaves * Words <= 2 * ScoreWords);
static_assert(Saved + 9 * Top * 8 <= TailPairs && LastBase + 7 * ScoreBytes <= SourceContract::ub_bytes);

__tf__ __aicore__ inline void merge_prefixes(DensePairs::TileDType __in__ src, DensePairs::TileDType __out__ tmp) {
    auto *in = (__ubuf__ float *)__cce_get_tile_ptr(src);
    auto *out = (__ubuf__ float *)__cce_get_tile_ptr(tmp);
    constexpr uint64_t lengths = 0x0001000100010001ULL;
    constexpr int stride = Words;
    __ubuf__ float *a[4] = {in, in + stride, in + 2 * stride, in + 3 * stride};
    vmrgsort4(out, a, Caps::Prefix * lengths, (15u << 8) | 12);
    __ubuf__ float *b[4] = {out, out + 4 * stride, out + 8 * stride, out + 12 * stride};
    vmrgsort4(in, b, 4 * Caps::Prefix * lengths, (15u << 8) | 3);
}

__tf__ __aicore__ inline void certify(DensePairs::TileDType __in__ groups, DensePairs::TileDType __in__ live,
                                      ScoreRecords::TileDType __in__ fences, DensePairs::TileDType __out__ merged,
                                      WordTile<8>::TileDType __out__ decision) {
    auto *a = (__ubuf__ float *)__cce_get_tile_ptr(groups);
    auto *b = (__ubuf__ float *)__cce_get_tile_ptr(live);
    auto *guard = (__ubuf__ float *)__cce_get_tile_ptr(fences);
    auto *out = (__ubuf__ float *)__cce_get_tile_ptr(merged);
    auto *flag = (__ubuf__ uint32_t *)__cce_get_tile_ptr(decision);
    constexpr int stride = Words * 16;
    __ubuf__ float *rows[4] = {a, a + stride, a + 2 * stride, b};
    vmrgsort4(out, rows, 0x0040020002000200ULL, (15u << 8) | 1);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        uint32_t n = Caps::Leaves;
        const MaskReg active = plt_b32(n, POST_UPDATE);
        vector_u32 offset;
        vector_f32 values, maximum, cutoff;
        vci((vector_s32 &)offset, 0, INC_ORDER);
        vshls(offset, offset, 3, active, MODE_ZEROING);
        vgather2(values, guard, offset, active);
        vcmax(maximum, values, active, MODE_ZEROING);
        vlds(cutoff, out, 2 * (Top - 1), BRC_B32);
        vsts((vector_u32 &)maximum, flag, 0, ONEPT_B32, pset_b32(PAT_VL1));
        vsts((vector_u32 &)cutoff, flag, 1, ONEPT_B32, pset_b32(PAT_VL1));
    }
}

// On an inconclusive bound the root consumes all six mathematical
// runs per stripe and merges only their exact best 512. The causal row
// is inserted once, after the complete history has been ranked.
__tf__ __aicore__ inline void full_stripe(DensePairs::TileDType __in__ src, DensePairs::TileDType __out__ tmp,
                                          DensePairs::TileDType __out__ result, uint16_t run) {
    auto *a = (__ubuf__ float *)__cce_get_tile_ptr(src);
    auto *b = (__ubuf__ float *)__cce_get_tile_ptr(tmp);
    auto *out = (__ubuf__ float *)__cce_get_tile_ptr(result);
    const uint64_t n = run;
    __ubuf__ float *first[4] = {a, a + 2 * n, a + 4 * n, a + 6 * n};
    vmrgsort4(b, first, n * 0x0001000100010001ULL, (15u << 8) | 1);
    __ubuf__ float *last[4] = {a + 8 * n, a + 8 * n + 512, a, a};
    vmrgsort4(b + 8 * n, last, 0x01000100ULL, (3u << 8) | 1);
    __ubuf__ float *pair[4] = {b, b + 8 * n, b, b};
    vmrgsort4(out, pair, 0x02000200ULL, (1u << 12) | (3u << 8) | 1);
}

__tf__ __aicore__ inline void finish_extended(DensePairs::TileDType __in__ src, DensePairs::TileDType __in__ live,
                                              DensePairs::TileDType __out__ tmp, DensePairs::TileDType __out__ merged) {
    auto *a = (__ubuf__ float *)__cce_get_tile_ptr(src);
    auto *b = (__ubuf__ float *)__cce_get_tile_ptr(tmp);
    auto *t = (__ubuf__ float *)__cce_get_tile_ptr(live);
    auto *out = (__ubuf__ float *)__cce_get_tile_ptr(merged);
    constexpr int s = 2 * Top;
    constexpr uint64_t four = Top * 0x0001000100010001ULL;
    constexpr uint64_t stop = (1u << 12) | (15u << 8) | 1;
    __ubuf__ float *low[4] = {a, a + s, a + 2 * s, a + 3 * s};
    __ubuf__ float *high[4] = {a + 4 * s, a + 5 * s, a + 6 * s, a + 7 * s};
    vmrgsort4(b, low, four, stop);
    vmrgsort4(b + 4 * s, high, four, stop);
    __ubuf__ float *three[4] = {b, b + 4 * s, t, t};
    vmrgsort4(out, three, 0x004002000200ULL, (7u << 8) | 1);
}

__aicore__ __attribute__((noinline)) inline void extend(const __gm__ SourceArgs &a, ScoreSort &sort, ScoreSort &tail) {
    const int n = archive::layout::leading(a.ratio) * WideKeys;
    const int count = 2 * (4 * n + Top);
    Tile<TileType::Vec, uint32_t, 1, ScoreWords, BLayout::RowMajor, 1, DYNAMIC> payload(count);
    TASSIGN(payload, PairBase);
#pragma clang loop unroll(disable)
    for (int j = 0; j < 8; ++j) {
        ::dsv41::GM<uint32_t, 1, DYNAMIC> from(scan_runs(a, j), {1, count}, {1, count});
        PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
        TLOAD(payload, from);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        DensePairs selected;
        TASSIGN(selected, Saved + j * Top * 8);
        full_stripe(sort.a.data(), sort.b.data(), selected.data(), n);
    }
    DensePairs full;
    TASSIGN(full, Saved);
    finish_extended(full.data(), tail.a.data(), sort.b.data(), sort.a.data());
}

__aicore__ inline bool select_exact(const __gm__ SourceArgs &a, ScoreSort &sort, SourceTrace &phase) {
    auto *src = pointer<uint32_t>(a.local_top) + Caps::Summary;
    Tile<TileType::Vec, uint32_t, Caps::Leaves, Words> prefix;
    Tile<TileType::Vec, uint32_t, Caps::Leaves, 8> fences;
    TASSIGN(prefix, 5 * ScoreBytes);
    TASSIGN(fences, 0);
    ::dsv41::GM<uint32_t, Caps::Leaves, Words> list(src, {Caps::Leaves, Words}, {Caps::Leaves, Caps::Stride});
    ::dsv41::GM<uint32_t, Caps::Leaves, 8> excluded(src + Words, {Caps::Leaves, 8}, {Caps::Leaves, Caps::Stride});
    TLOAD(prefix, list);
    TLOAD(fences, excluded);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    merge_prefixes(sort.b.data(), sort.a.data());
    // The causal run can be produced after history. The two inputs
    // join only at the last merge; no extra seven local Top512 writes.
    wait_flag_dev(PIPE_MTE2, RunHigh);
    ScoreSort tail(LastBase);
    WordTile<64> raw;
    TASSIGN(raw, LastBase);
    ::dsv41::GM<uint32_t, 1, 64> row(pointer<uint32_t>(a.local_top) + Caps::Live);
    TLOAD(raw, row);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    rank_scores<0>(tail.records.data(), tail.ids.data(), tail.keys.data(), tail.a.data(), tail.b.data(), 64);
    WordTile<8> decision;
    TASSIGN(decision, ScoreBytes);
    certify(sort.b.data(), tail.a.data(), sort.records.data(), sort.a.data(), decision.data());
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    const uint32_t head = decision.GetValue(0);
    const uint32_t cut = decision.GetValue(1);
    const bool short_run = head == InvalidPriority || __builtin_bit_cast(float, head) < __builtin_bit_cast(float, cut);
#if defined(SOURCE_TEST_FORCE_EXTEND)
    const bool all = true;
#else
    const bool all = !short_run;
#endif
    if (all)
        extend(a, sort, tail);
    return all;
}
