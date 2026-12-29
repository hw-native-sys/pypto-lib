// Included in source_scan on AIV. Only the fixed S8 pipeline uses the
// encoded run ABI. The union of the two local top-512 lists contains
// the true top-512, including all BF16 ties resolved by logical ID.
#pragma once

// Fused 8-stripe interleave + 2-level vmrgsort4 (with Suspend when run==Top for 4x
// less merge work on L24..L36) + de-interleave straight into SelectedUb (eliminating
// separate copy_ranked VF launch).
__tf__ __aicore__ inline void merge_encoded_stripes_to_ub(
    ScoreRecords::TileDType __in__ input, DensePairs::TileDType __out__ rows,
    DensePairs::TileDType __out__ halves, ScoreRecords::TileDType __out__ out_arg, uint16_t run)
{
    auto* src = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(input));
    auto* a = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(rows));
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(halves));
    auto* out = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(out_arg));
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        RegTensor<uint32_t> zero;
        vbr(zero, 0u);
        for (uint16_t i = 0; i < ScanProducers * run; i += 64) {
            RegTensor<uint32_t> word, lo, hi;
            vlds(word, src, i, NORM);
            vintlv(lo, hi, word, zero);
            vsts((RegTensor<float>&)lo, a, 2 * i, NORM_B32, all);
            vsts((RegTensor<float>&)hi, a, 2 * i + 64, NORM_B32, all);
        }
    }
    const uint64_t n = run;
    constexpr uint64_t Suspend = 1ULL << 12;
    if (run == Top) {
        constexpr uint64_t Four = Top * 0x0001000100010001ULL;
        constexpr int stride = 2 * Top;
        __ubuf__ float* low[4] = {a, a + stride, a + 2 * stride, a + 3 * stride};
        __ubuf__ float* high[4] = {a + 4 * stride, a + 5 * stride, a + 6 * stride, a + 7 * stride};
        vmrgsort4(b, low, Four, Suspend | (0xfu << 8) | 1);
        vmrgsort4(b + 4 * stride, high, Four, Suspend | (0xfu << 8) | 1);
        __ubuf__ float* groups[4] = {b, b + 4 * stride, b, b};
        vmrgsort4(a, groups, Top | (Top << 16), Suspend | (3u << 8) | 1);
    } else {
        __ubuf__ float* stripes[4] = {a, a + 2 * n, a + 4 * n, a + 6 * n};
        vmrgsort4(b, stripes, n * 0x0001000100010001ULL, (0xfu << 8) | 2);
        const uint64_t take = 4 * n < Top ? 4 * n : Top;
        __ubuf__ float* groups[4] = {b, b + 8 * n, b, b};
        vmrgsort4(a, groups, take | (take << 16), Suspend | (3u << 8) | 1);
    }
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < static_cast<uint16_t>(Top); i += 64) {
            RegTensor<uint32_t> p0, p1, pri, unused;
            vlds(p0, reinterpret_cast<__ubuf__ uint32_t*>(a), static_cast<uint16_t>(2 * i), NORM);
            vlds(p1, reinterpret_cast<__ubuf__ uint32_t*>(a), static_cast<uint16_t>(2 * i + 64), NORM);
            vdintlv(pri, unused, p0, p1);
            vsts(pri, out, i, NORM_B32, all);
        }
    }
}

__aicore__ __attribute__((noinline)) inline void finish_encoded_scan_impl(const __gm__ SourceArgs& args, int row)
{
    LongScan shape(pointer<int64_t>(args.scan), row);
    const int run = wide_split_plan(shape.tiles, 0, args.reindex != 0).max_producer_tiles * LongKeys;
    // At 16K the rows always include >=8 tiles, even on C2A.
    if (shape.tiles < ScanProducers || run > Top) trap();
    ScoreSort sort;
    const int count = run * ScanProducers;
    using Input = Tile<TileType::Vec, uint32_t, 1, ProducerWords, BLayout::RowMajor, 1, DYNAMIC>;
    Input active(count);
    TASSIGN(active, 0);
    GM<uint32_t, 1, DYNAMIC> source(scan_runs(args, row), {1, count}, {1, count});
    TLOAD(active, source);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    ScoreRecords priorities;
    TASSIGN(priorities, SelectedUb);
    merge_encoded_stripes_to_ub(sort.records.data(), sort.a.data(), sort.b.data(), priorities.data(),
                                static_cast<uint16_t>(run));
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    Tile<TileType::Vec, uint32_t, 1, Top> offer;
    TASSIGN(offer, SelectedUb);
    GM<uint32_t, 1, Top> dst(direct_offer(args.fine, row));
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(dst, offer);
}

__aicore__ __attribute__((noinline)) inline void finish_encoded_scan(const __gm__ SourceArgs& args, int row)
{
    if (row >= ScanRows) return;
    LongScan shape(pointer<int64_t>(args.scan), row);
    if (role() != 1) {
        if (args.coarse_enabled) pad_long_pool(args, row, shape);
        return;
    }
    finish_encoded_scan_impl(args, row);
}

// V1-owned local Top-512 offer producer for the late-window Source exchange:
// keeps own Top-512 resident in V1's SelectedUb so merge_source_offers_arrival<false>
// needs zero GM self-reload and frees V0 0..7 to handle coarse/window immediately.
__aicore__ __attribute__((noinline)) inline void finish_encoded_scan_v1(const __gm__ SourceArgs& args, int row)
{
    if (row >= ScanRows) return;
    if (role() == 2) {
        finish_encoded_scan_impl(args, row);
    } else if (args.coarse_enabled) {
        LongScan shape(pointer<int64_t>(args.scan), row);
        pad_long_pool(args, row, shape);
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        publish_source_coarse(args, row);
    }
}

// The shortest possible output when any one input is exhausted has
// exactly Top records. Thus both subtrees and the final merge may stop
// there. No cutoff heuristic, sampling, remote reread or ID loss.
__tf__ __aicore__ inline void exact_peer_top(
    ScoreRecords::TileDType __in__ records, DensePairs::TileDType __out__ rows,
    DensePairs::TileDType __out__ halves)
{
    static_assert(Top == 512 && ScoreWords == 8 * Top);
    auto* src = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(records));
    auto* a = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(rows));
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(halves));
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        RegTensor<uint32_t> zero;
        vbr(zero, 0u);
        for (uint16_t i = 0; i < static_cast<uint16_t>(ScoreWords); i += 64) {
            RegTensor<uint32_t> word, lo, hi;
            vlds(word, src, i, NORM);
            vintlv(lo, hi, word, zero);
            vsts((RegTensor<float>&)lo, a, 2 * i, NORM_B32, all);
            vsts((RegTensor<float>&)hi, a, 2 * i + 64, NORM_B32, all);
        }
    }
    constexpr uint64_t Suspend = 1ULL << 12;
    constexpr uint64_t Four = Top * 0x0001000100010001ULL;
    constexpr int stride = 2 * Top;
    // Pair adjacent offers in independent destination windows. Never
    // compute a start address using the data-dependent exhausted length.
    __ubuf__ float* low[4] = {a, a + stride, a + 2 * stride, a + 3 * stride};
    __ubuf__ float* high[4] = {a + 4 * stride, a + 5 * stride, a + 6 * stride, a + 7 * stride};
    vmrgsort4(b, low, Four, Suspend | (15u << 8) | 1);
    vmrgsort4(b + 4 * stride, high, Four, Suspend | (15u << 8) | 1);
    __ubuf__ float* pair[4] = {b, b + 4 * stride, b, b};
    vmrgsort4(a, pair, Top * 0x00010001ULL, Suspend | (3u << 8) | 1);
}

// Depth-2 Suspend merge when own Top-512 has ALREADY been interleaved into
// rows[0..2*Top) during the SourcePeersFlag wait: only interleaves the 7 remote
// offers into rows[2*Top..16*Top) and merges all 8 via 3 vmrgsort4 calls.
__tf__ __aicore__ inline void exact_peer_top_ub_rem7(
    ScoreRecords::TileDType __in__ remote7_arg,
    DensePairs::TileDType __out__ rows, DensePairs::TileDType __out__ halves)
{
    static_assert(Top == 512 && ScoreWords == 8 * Top);
    auto* rem = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(remote7_arg));
    auto* a = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(rows));
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(halves));
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg all = pset_b32(PAT_ALL);
        RegTensor<uint32_t> zero;
        vbr(zero, 0u);
        for (uint16_t i = 0; i < static_cast<uint16_t>(7 * Top); i += 64) {
            RegTensor<uint32_t> word, lo, hi;
            vlds(word, rem, i, NORM);
            vintlv(lo, hi, word, zero);
            vsts((RegTensor<float>&)lo, a, 2 * Top + 2 * i, NORM_B32, all);
            vsts((RegTensor<float>&)hi, a, 2 * Top + 2 * i + 64, NORM_B32, all);
        }
    }
    constexpr uint64_t Suspend = 1ULL << 12;
    constexpr uint64_t Four = Top * 0x0001000100010001ULL;
    constexpr int stride = 2 * Top;
    __ubuf__ float* low[4] = {a, a + stride, a + 2 * stride, a + 3 * stride};
    __ubuf__ float* high[4] = {a + 4 * stride, a + 5 * stride, a + 6 * stride, a + 7 * stride};
    vmrgsort4(b, low, Four, Suspend | (15u << 8) | 1);
    vmrgsort4(b + 4 * stride, high, Four, Suspend | (15u << 8) | 1);
    __ubuf__ float* pair[4] = {b, b + 4 * stride, b, b};
    vmrgsort4(a, pair, Top * 0x00010001ULL, Suspend | (3u << 8) | 1);
}

// Fast-path fused interleave + depth-2 Suspend merge when all 7 remote offers
// are already ready: consumes own Top-512 directly from UB (SelectedUb) plus
// 7 remote offers from [0..7*Top), avoiding self GM reload and 4 separate VFs.
__tf__ __aicore__ inline void exact_peer_top_ub(
    ScoreRecords::TileDType __in__ own_arg, ScoreRecords::TileDType __in__ remote7_arg,
    DensePairs::TileDType __out__ rows, DensePairs::TileDType __out__ halves)
{
    static_assert(Top == 512 && ScoreWords == 8 * Top);
    auto* own = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(own_arg));
    auto* rem = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(remote7_arg));
    auto* a = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(rows));
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(halves));
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg all = pset_b32(PAT_ALL);
        RegTensor<uint32_t> zero;
        vbr(zero, 0u);
        for (uint16_t i = 0; i < static_cast<uint16_t>(Top); i += 64) {
            RegTensor<uint32_t> word, lo, hi;
            vlds(word, own, i, NORM);
            vintlv(lo, hi, word, zero);
            vsts((RegTensor<float>&)lo, a, 2 * i, NORM_B32, all);
            vsts((RegTensor<float>&)hi, a, 2 * i + 64, NORM_B32, all);
        }
        for (uint16_t i = 0; i < static_cast<uint16_t>(7 * Top); i += 64) {
            RegTensor<uint32_t> word, lo, hi;
            vlds(word, rem, i, NORM);
            vintlv(lo, hi, word, zero);
            vsts((RegTensor<float>&)lo, a, 2 * Top + 2 * i, NORM_B32, all);
            vsts((RegTensor<float>&)hi, a, 2 * Top + 2 * i + 64, NORM_B32, all);
        }
    }
    constexpr uint64_t Suspend = 1ULL << 12;
    constexpr uint64_t Four = Top * 0x0001000100010001ULL;
    constexpr int stride = 2 * Top;
    __ubuf__ float* low[4] = {a, a + stride, a + 2 * stride, a + 3 * stride};
    __ubuf__ float* high[4] = {a + 4 * stride, a + 5 * stride, a + 6 * stride, a + 7 * stride};
    vmrgsort4(b, low, Four, Suspend | (15u << 8) | 1);
    vmrgsort4(b + 4 * stride, high, Four, Suspend | (15u << 8) | 1);
    __ubuf__ float* pair[4] = {b, b + 4 * stride, b, b};
    vmrgsort4(a, pair, Top * 0x00010001ULL, Suspend | (3u << 8) | 1);
}

// Interleave `cur_cnt` (1..3) sorted Top-512 priority lists from `batch_in`
// into `batch_pairs` and merge with running Top-512 `acc_in` into `acc_out`.
__tf__ __aicore__ inline void merge_arrival_batch(
    DensePairs::TileDType __in__ acc_in,
    ScoreRecords::TileDType __in__ batch_in,
    DensePairs::TileDType __out__ batch_pairs,
    DensePairs::TileDType __out__ acc_out,
    uint16_t cur_cnt)
{
    auto* acc = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(acc_in));
    auto* src = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(batch_in));
    auto* bp = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(batch_pairs));
    auto* dst = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(acc_out));
    const uint16_t words = static_cast<uint16_t>(cur_cnt * Top);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        RegTensor<uint32_t> zero;
        vbr(zero, 0u);
        for (uint16_t i = 0; i < words; i += 64) {
            RegTensor<uint32_t> word, lo, hi;
            vlds(word, src, i, NORM);
            vintlv(lo, hi, word, zero);
            vsts((RegTensor<float>&)lo, bp, 2 * i, NORM_B32, all);
            vsts((RegTensor<float>&)hi, bp, 2 * i + 64, NORM_B32, all);
        }
    }
    constexpr uint64_t Suspend = 1ULL << 12;
    constexpr int PairStride = 2 * Top;
    __ubuf__ float* sources[4] = {
        acc,
        bp,
        cur_cnt >= 2 ? bp + PairStride : bp,
        cur_cnt >= 3 ? bp + 2 * PairStride : bp,
    };
    const uint64_t lengths =
        static_cast<uint64_t>(Top) |
        (static_cast<uint64_t>(Top) << 16) |
        (cur_cnt >= 2 ? (static_cast<uint64_t>(Top) << 32) : 0ULL) |
        (cur_cnt >= 3 ? (static_cast<uint64_t>(Top) << 48) : 0ULL);
    const uint64_t mask = (1ULL << (cur_cnt + 1)) - 1ULL;
    vmrgsort4(dst, sources, lengths, Suspend | (mask << 8) | 1ULL);
}

// 512-element ascending logical-ID sort: 1 VBS32 + 2 VMS4V2 with zero V->S.
__tf__ __aicore__ inline void sort_512_keyed(
    WordTile<Top>::TileDType __in__ ids_arg,
    WordTile<Top>::TileDType __in__ keys_arg,
    WordTile<2 * Top>::TileDType __out__ pairs_a_arg,
    WordTile<2 * Top>::TileDType __out__ pairs_b_arg)
{
    auto* ids = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(ids_arg));
    auto* keys = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(keys_arg));
    auto* p0 = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(pairs_a_arg));
    auto* p1 = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(pairs_b_arg));
    vbitsort(p0, keys, ids, Top / 32);
    __ubuf__ float* s0[4] = {p0, p0 + 64, p0 + 128, p0 + 192};
    vmrgsort4(p1, s0, 32ULL * 0x0001000100010001ULL, (0xfu << 8) | (Top / 128));
    __ubuf__ float* s1[4] = {p1, p1 + 256, p1 + 512, p1 + 768};
    vmrgsort4(p0, s1, 128ULL * 0x0001000100010001ULL, (0xfu << 8) | 1);
}

__tf__ __aicore__ inline void extract_sorted_ids_only(
    WordTile<2 * Top>::TileDType __in__ pairs_arg,
    WordTile<Top>::TileDType __out__ ids_arg)
{
    auto* pairs = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(pairs_arg));
    auto* out = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(ids_arg));
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg half = pset_b32(PAT_VL32);
        for (uint16_t offset = 0; offset < Top; offset += 32) {
            RegTensor<int32_t> interleaved, scores, ordered;
            vlds(interleaved, pairs, 2 * offset, NORM);
            vdintlv(scores, ordered, interleaved, interleaved);
            vsts(ordered, out, offset, NORM_B32, half);
        }
    }
}

// Interleave `count` sorted Top-512 priority lists from `src` into `dst` pairs.
__tf__ __aicore__ inline void interleave_offers(
    ScoreRecords::TileDType __in__ src_arg, DensePairs::TileDType __out__ dst_arg, uint16_t words)
{
    auto* src = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(src_arg));
    auto* dst = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(dst_arg));
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg all = pset_b32(PAT_ALL);
        RegTensor<uint32_t> zero;
        vbr(zero, 0u);
        for (uint16_t i = 0; i < words; i += 64) {
            RegTensor<uint32_t> word, lo, hi;
            vlds(word, src, i, NORM);
            vintlv(lo, hi, word, zero);
            vsts((RegTensor<float>&)lo, dst, 2 * i, NORM_B32, all);
            vsts((RegTensor<float>&)hi, dst, 2 * i + 64, NORM_B32, all);
        }
    }
}

// Fused unpack_priorities + sort_selected key-prep: 1 UB pass instead of 2, zero V->S.
__tf__ __aicore__ inline void unpack_and_key_priorities(
    DensePairs::TileDType __in__ sorted,
    WordTile<Top>::TileDType __out__ ids_out,
    WordTile<Top>::TileDType __out__ keys_out)
{
    auto* order = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(sorted));
    auto* ids = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(ids_out));
    auto* keys = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(keys_out));
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg lanes = pset_b32(PAT_VL32);
        RegTensor<uint32_t> mask, invalid;
        vbr(mask, 32767u);
        vbr(invalid, 0xffffffffu);
        for (uint16_t offset = 0; offset < Top; offset += 32) {
            RegTensor<uint32_t> pair, priority, ignored, tie, uid;
            vlds(pair, order, 2 * offset, NORM);
            vdintlv(priority, ignored, pair, pair);
            vand(tie, priority, mask, lanes, MODE_ZEROING);
            vsub(uid, mask, tie, lanes, MODE_ZEROING);
            MaskReg negative, valid;
            vcmps_ge(negative, priority, 0x80000000u, lanes);
            vsel(uid, tie, uid, negative);
            vcmps_ne(valid, priority, InvalidPriority, lanes);
            vsel(uid, uid, invalid, valid);
            vsts((RegTensor<int32_t>&)uid, ids, offset, NORM_B32, lanes);
            RegTensor<float> key;
            vcvt(key, (RegTensor<int32_t>&)uid, lanes, ROUND_R);
            vneg(key, key, lanes, MODE_ZEROING);
            MaskReg bad;
            pnot(bad, valid, lanes);
            vdup(key, -16777216.0f, bad, MODE_MERGING);
            vsts(key, keys, offset, NORM_B32, lanes);
        }
    }
}

// Fused sort_selected extract + map_selected<Top> using preloaded page_table.
__tf__ __aicore__ inline void extract_and_map_selected(
    WordTile<2 * Top>::TileDType __in__ pairs_arg,
    PageTile::TileDType __in__ pages_arg,
    WordTile<Top>::TileDType __out__ ids_arg,
    int page_rows, int page_count, int history, int ratio, int anchor, int row)
{
    auto* pairs = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(pairs_arg));
    auto* pages = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(pages_arg));
    auto* out = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(ids_arg));
    const int shift = page_rows == 64 ? 6 : 7;
    const int blocks = history / page_rows;
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const MaskReg half = pset_b32(PAT_VL32);
        RegTensor<int32_t> page_mask, invalid;
        vbr(page_mask, page_rows - 1);
        vbr(invalid, -1);
        for (uint16_t offset = 0; offset < Top; offset += 32) {
            RegTensor<int32_t> interleaved, scores, logical, last, result, page, block, pos;
            MaskReg valid, historical, inside, visible, nonnegative, provisional;
            vlds(interleaved, pairs, 2 * offset, NORM);
            vdintlv(scores, logical, interleaved, interleaved);
            vcmps_ge(valid, logical, 0, half);
            vmuls(last, logical, ratio, half, MODE_ZEROING);
            vadds(last, last, ratio - 1, half, MODE_ZEROING);
            vcmps_ge(provisional, last, anchor, valid);
            vcmps_le(visible, last, anchor + row, provisional);
            vadds(pos, last, history - anchor, half, MODE_ZEROING);
            vsel(result, pos, invalid, visible);
            vcmps_lt(historical, last, anchor, valid);

            vshrs(page, logical, shift, half, MODE_ZEROING);
            vcmps_lt(inside, page, page_count, historical);
            vgather2(block, pages, (RegTensor<uint32_t>&)page, inside);
            vcmps_ge(nonnegative, block, 0, inside);
            vcmps_lt(inside, block, blocks, nonnegative);
            vshls(block, block, shift, half, MODE_ZEROING);
            vand(logical, logical, page_mask, half);
            vadd(pos, block, logical, half, MODE_ZEROING);
            vsel(result, pos, result, inside);
            vsts(result, out, offset, NORM_B32, half);
        }
    }
}
