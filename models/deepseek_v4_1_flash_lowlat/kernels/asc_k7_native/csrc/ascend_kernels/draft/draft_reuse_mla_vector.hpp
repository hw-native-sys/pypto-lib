// Copyright (c) PyPTO Contributors.
// M5 split: Draft reuse-MLA Vector path.
#pragma once
#if defined(__DAV_VEC__)
template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void load_vec(TileT& tile, int address, __gm__ T* ptr)
{
    TASSIGN(tile, address);
    ND<T, R, C, Pitch> gm(ptr);
    TLOAD(tile, gm);
}

template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void store_vec(__gm__ T* ptr, TileT& tile)
{
    ND<T, R, C, Pitch> gm(ptr);
    TSTORE(gm, tile);
}

__aicore__ inline void loaded() { set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0)); wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0)); }
__aicore__ inline void computed() { set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0)); wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0)); }

// The same four-stripe queryInverse and BF16 -> E4M3 rounding as
// Target. The 20 column owners previously loaded and reduced all 8 rows.
__aicore__ inline void preload_query_gain(Args args)
{
    Vec<BF, 1, 1280> gain;
    Vec<uint8_t, 1, 64> codes;
    load_vec<BF, 1, 1280>(gain, 10752, data<BF>(args, Q_NORM));
    TASSIGN(codes, 14592);
    TEXPANDS(codes, uint8_t{127});
}

__aicore__ inline void query_norm_quant(Args args, int row)
{
    Vec<BF, 1, 1280> x, gain;
    Vec<int8_t, 1, 1280> packed;
    Vec<uint8_t, 1, 64> codes;
    load_vec<BF, 1, 1280>(x, 8192, data<BF>(args, Q_PROJ) + row * 1280);
    TASSIGN(gain, 10752);
    TASSIGN(packed, 13312);
    TASSIGN(codes, 14592);
    loaded();
    queryRow<decltype(x), decltype(packed), decltype(codes)>(x.data(), gain.data(), packed.data(), codes.data());
    computed();
    store_vec<int8_t, 1, 1280>(data<int8_t>(args, QB_X) + row * 1280, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, QB_SX) + row * 64, codes);
}

__aicore__ inline void preload_window_pub(Args args, int row)
{
    Vec<int32_t, 1, 8> slots;
    Vec<BF, 1, 512> gamma;
    Vec<float, 1, 32> cos, sin;
    load_vec<int32_t, 1, 8>(slots, 3584, data<int32_t>(args, WINDOW_SLOTS));
    load_vec<BF, 1, 512>(gamma, 1024, data<BF>(args, KV_NORM));
    load_vec<float, 1, 32>(cos, 2048, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sin, 2304, data<float>(args, SINE) + row * 32);
    set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
}

__aicore__ inline void publish_window_row(Args args, int row)
{
    Vec<int32_t, 1, 8> slots;
    TASSIGN(slots, 3584);
    wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
    const int64_t slot = slots.GetValue(row);
    if (slot < 0) return;
    for (int r = row + 1; r < kSpecDraftTokens; ++r)
        if (slots.GetValue(r) == slot) return;
    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<BF, 1, 512>(kv, 0, data<BF>(args, KV_PROJ) + row * 512);
    TASSIGN(gamma, 1024);
    TASSIGN(cos, 2048);
    TASSIGN(sin, 2304);
    TASSIGN(packed, 2560);
    loaded();
    windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(
        packed.data(), kv.data(), gamma.data(), cos.data(), sin.data(), 1);
    computed();
    store_vec<uint8_t, 1, 544>(data<uint8_t>(args, WINDOW) + slot * 544, packed);
}

// --- Stage 3: RoPE tail C2V consumer ---
__aicore__ inline void preload_rope_angles(Args args)
{
    Vec<float, 8, 32> cos, sin;
    load_vec<float, 8, 32>(cos, 20480, data<float>(args, COSINE));
    load_vec<float, 8, 32>(sin, 22528, data<float>(args, SINE));
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k3));
}

__aicore__ inline void query_rope(Args args, int block)
{
    const int col = qb_column(block);
    Vec<BF, 8, 128> rounded;
    Vec<float, 8, 32> cos, sin;
    TASSIGN(rounded, 16384);
    TASSIGN(cos, 20480);
    TASSIGN(sin, 22528);
    QBPipe pipe(nullptr, QueryPipeUb, 0);
    Vec<float, 8, 128> raw;
    TPOP<QBPipe, decltype(raw), ONE>(pipe, raw);
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k3));
    queryRopeVF<decltype(raw), decltype(cos), decltype(rounded)>(rounded.data(), raw.data(), cos.data(), sin.data());
    TFREE<QBPipe, ONE>(pipe);
    computed();
    store_vec<BF, 8, 128, 4096>(data<BF>(args, QUERY) + col, rounded);
}

// --- Stage 3-4: Exact 5-Part Zero-GM-PARTS Single-Cluster Window on c0..6 ---
constexpr int PROB_UB = LocalContract::Ub::kProb;          // 16 * 64 * 2 = 2048 B
constexpr int P_STAGING_UB = LocalContract::Ub::kPStaging;     // 17 * 64 * 2 = 2176 B
constexpr int P_STAGING2_UB = LocalContract::Ub::kPStaging2;    // 17 * 64 * 2 = 2176 B (ends 80256)
constexpr int STATS_ALL_UB = LocalContract::Ub::kStatsAll;     // 5 * 16 * 4 = 320 B
constexpr int SINK_UB = LocalContract::Ub::kSink;          // 1 * 8 * 4 = 32 B
constexpr int COS_UB = LocalContract::Ub::kCos;           // 1 * 32 * 4 = 128 B
constexpr int SIN_UB = LocalContract::Ub::kSin;           // 1 * 32 * 4 = 128 B
constexpr int MERGED_UB = LocalContract::Ub::kMerged;        // 8 * 64 * 4 = 2048 B
constexpr int ROUND_UB = LocalContract::Ub::kRound;         // 8 * 64 * 4 = 2048 B
constexpr int ABS_UB = LocalContract::Ub::kAbs;           // 64 * 4 = 256 B
constexpr int INV_UB = LocalContract::Ub::kInv;           // 64 * 4 = 256 B
constexpr int PACK_UB = LocalContract::Ub::kPack;          // 2 * 512 = 1024 B (double-buffered!)
constexpr int EXP_UB = LocalContract::Ub::kExp;           // 2 * 64 = 128 B (double-buffered!)
constexpr int RAW_UB = LocalContract::Ub::kRaw;          // 64 * 544 = 34816 B (ends 149504)
constexpr int NZ_UB = LocalContract::Ub::kNz;           // 2 * 17408 = 34816 B (ends 186368)
constexpr int GATHER_ID_UB = LocalContract::Ub::kGatherId;    // 128 physical IDs for each head owner
static_assert(SCORE_UB + CUBE_HEADS * KEY_HALF * sizeof(float) <= PROB_UB);
static_assert(P_STAGING2_UB + 17 * KEY_HALF * sizeof(BF) <= STATS_ALL_UB);
static_assert(EXP_UB + 128 <= QueryPipeUb);
static_assert(QueryPipeUb + 2 * QuerySlot <= RAW_UB);
static_assert(2 * 1024 * sizeof(float) + 64 <= QueryPipeUb);
#if defined(__DAV_VEC__)
static_assert(hc640::kDraftHcTmp + 64 <= QueryPipeUb);
#endif
static_assert(RAW_UB + 64 * 544 <= NZ_UB);
static_assert(NZ_UB + 2 * 17408 <= GATHER_ID_UB && GATHER_ID_UB + 256 <= 240 * 1024);

using NzChunk = Tile<TileType::Vec, BF, 16, DIM, BLayout::ColMajor, 16, DIM, SLayout::RowMajor, 512,
                     PadValue::Null, CompactMode::RowPlusOne>;
using PStaging = Tile<TileType::Vec, BF, CUBE_HEADS, KEY_HALF, BLayout::ColMajor, CUBE_HEADS, KEY_HALF,
                      SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
using ScoreTile = Vec<float, LOCAL_H / 2, TILE_KEYS>;
using ProbTile = Vec<BF, CUBE_HEADS, KEY_HALF>;
using WindowIds = Vec<int32_t, 1, TILE_KEYS>;
using IndexImage = Vec<int32_t, 1, 192>;
constexpr int IndexImageUb = GATHER_ID_UB + TILE_KEYS * sizeof(int32_t);
static_assert(IndexImageUb + 192 * sizeof(int32_t) <= 240 * 1024);
using AllStats = Vec<float, 5, 16>;
using HeadStrip = Vec<float, 8, 64>;
using PvHalfUb = Vec<float, 8, DIM>;

__aicore__ inline void window_run(__gm__ uint8_t* cache, int slot, int base, int rows)
{
    if (rows <= 0) return;
    Tile<TileType::Vec, uint8_t, KEY_HALF, 544, BLayout::RowMajor, -1, 544> raw(rows);
    TASSIGN(raw, base);
    using ShapeT = Shape<1, 1, 1, -1, 544>;
    using Pitch = pto::Stride<64 * 544, 64 * 544, 64 * 544, 544, 1>;
    GlobalTensor<uint8_t, ShapeT, Pitch> src(cache + int64_t{slot} * 544, ShapeT(1, 1, 1, rows, 544), Pitch());
    TLOAD(raw, src);
}

__aicore__ inline void gather_64_slow(__gm__ uint8_t* cache, const __gm__ int32_t* ids, int count, int raw_base)
{
    for (int i = 0; i < count; ++i) {
        const int slot = static_cast<int32_t>(__builtin_cce_ld_dev(const_cast<__gm__ int32_t*>(ids + i), 0));
        if (slot < 0) continue;
        Vec<uint8_t, 1, 544> row_t;
        TASSIGN(row_t, raw_base + i * 544);
        ND<uint8_t, 1, 544> gm(cache + int64_t{slot} * 544);
        TLOAD(row_t, gm);
    }
}

// The first row+1 entries are the causal query prefix. The other
// remaining history entries preserve the exact physical slot, including -1.
__tf__ __aicore__ inline void causal_ids(WindowIds::TileDType __out__ out_arg,
                                       IndexImage::TileDType __in__ src_arg, uint16_t row)
{
    auto* src = (__ubuf__ int32_t*)__cce_get_tile_ptr(src_arg);
    auto* out = (__ubuf__ int32_t*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        RegTensor<int32_t> lo, hi, tail, index;
        MaskReg pick;
        vci(index, 0, INC_ORDER);
        vcmps_le(pick, index, static_cast<int32_t>(row), full);
        vlds(lo, src, 0, NORM);
        vlds(hi, src, 64, NORM);
        vlds(tail, src, 128, NORM);
        vsel(lo, tail, lo, pick);
        vsts(lo, out, 0, NORM_B32, full);
        vsts(hi, out, 64, NORM_B32, full);
        mem_bar(VST_VLD);
    }
}

template <int Lane>
__aicore__ inline bool preload_draft_kv_history(Args args, int row)
{
    auto* cache = data<uint8_t>(args, WINDOW);
    auto* win_ids = data<int32_t>(args, WINDOW_INDICES);
    // Read the contiguous history and query mapping once. The scalar
    // first-index load below is independent of this UB image.
    IndexImage index;
    load_vec<int32_t, 1, 192>(index, IndexImageUb, win_ids);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k4));
    WindowIds ids;
    TASSIGN(ids, GATHER_ID_UB);
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k4));
    causal_ids(ids.data(), index.data(), static_cast<uint16_t>(row));

    // Preload sink + cos[row] + sin[row] into UB now!
    Vec<float, 1, 8> sink_t;
    Vec<float, 1, 32> cos_t, sin_t;
    load_vec<float, 1, 8>(sink_t, SINK_UB, data<float>(args, SINK));
    load_vec<float, 1, 32>(cos_t, COS_UB, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sin_t, SIN_UB, data<float>(args, SINE) + row * 32);

    if constexpr (Lane == 0) {
        const int hist_start = row + 1;
        const int hist_cnt = KEY_HALF - hist_start;  // 63 - row
        const int first = static_cast<int32_t>(__builtin_cce_ld_dev(win_ids + hist_start, 0));
        if (first < 0) {
            gather_64_slow(cache, win_ids + hist_start, hist_cnt, RAW_UB + hist_start * 544);
            return true;
        }
        const int left = 128 - first;
        const int n0 = left < hist_cnt ? left : hist_cnt;
        window_run(cache, first, RAW_UB + hist_start * 544, n0);
        if (n0 < hist_cnt) window_run(cache, 0, RAW_UB + (hist_start + n0) * 544, hist_cnt - n0);
        return false;
    } else {
        const int first = static_cast<int32_t>(__builtin_cce_ld_dev(win_ids + KEY_HALF, 0));
        if (first < 0) {
            gather_64_slow(cache, win_ids + KEY_HALF, KEY_HALF, RAW_UB);
            return true;
        }
        const int left = 128 - first;
        const int n0 = left < KEY_HALF ? left : KEY_HALF;
        window_run(cache, first, RAW_UB, n0);
        if (n0 < KEY_HALF) window_run(cache, 0, RAW_UB + n0 * 544, KEY_HALF - n0);
        return false;
    }
}

template <int Lane>
__aicore__ inline void finish_and_decode_kv(Args args, int row, bool slow_hist)
{
    if constexpr (Lane == 0) {
        auto* cache = data<uint8_t>(args, WINDOW);
        const int qry_cnt = row + 1;
        if (slow_hist) {
            gather_64_slow(cache, data<int32_t>(args, WINDOW_INDICES) + 128, qry_cnt, RAW_UB);
        } else {
            window_run(cache, 128, RAW_UB, qry_cnt);
        }
    } else {
        (void)args; (void)row; (void)slow_hist;
    }
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k1));

    // Decode 4 x 16 rows into NZ_UB (double-buffered) -> TINSERT into WINDOW_KV_LO / HI!
    set_ctrl(sbitset1(get_ctrl(), 60));
    Tile<TileType::Mat, BF, KEY_HALF, DIM, BLayout::ColMajor, KEY_HALF, DIM, SLayout::RowMajor> kv_l1;
    TASSIGN(kv_l1, Lane == 0 ? WINDOW_KV_LO : WINDOW_KV_HI);
    NzChunk nz[2];
    TASSIGN(nz[0], NZ_UB);
    TASSIGN(nz[1], NZ_UB + 17408);
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k5));
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k6));
    for (int c = 0; c < 4; ++c) {
        const int slot = c & 1;
        const auto ev = static_cast<event_t>(5 + slot);
        Vec<int32_t, 1, 16> cid;
        Vec<uint8_t, 16, 544> raw_rows;
        TASSIGN(cid, GATHER_ID_UB + (Lane * KEY_HALF + c * 16) * static_cast<int>(sizeof(int32_t)));
        TASSIGN(raw_rows, RAW_UB + c * 16 * 544);
        wait_flag(PIPE_MTE3, PIPE_V, ev);
        sparse_dequant::decode_nz<false, NzChunk, decltype(raw_rows), decltype(cid)>(
            nz[slot].data(), raw_rows.data(), cid.data());
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        TINSERT(kv_l1, nz[slot], c * 16, 0);
        set_flag(PIPE_MTE3, PIPE_V, ev);
    }
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k5));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k6));
}

// Each lane owns the same four heads in QK, P, PV and the OA half.
// Per-head maxima and sums never leave this UB. The keeps below are
// computed before the exponent and masked again before the K64 product.
template<int Part>
__simd_callee__ inline void score_group(__ubuf__ BF* dst, __ubuf__ float* stats,
    __ubuf__ float* score, __ubuf__ int32_t* ids, uint16_t row, uint16_t head_base)
{
    constexpr int col = Part == 4 ? 0 : 32 * Part;
    constexpr int at = Part == 4 ? 0 : Part < 2 ? 8 + 4 * Part : 4 * (Part - 2);
    const auto half = pset_b32(PAT_VL32);
    const auto one = pset_b32(PAT_VL1);
    vector_f32 zero, invalid;
    vector_s32 phys;
    MaskReg valid;
    vbr(zero, 0.0f);
    vbr(invalid, -1.0e30f);
    vlds(phys, ids, col, NORM);
    vcmps_ge(valid, phys, 0, half);
    if constexpr (Part == 0 || Part == 4) {
        vector_s32 index;
        MaskReg keep;
        vci(index, 0, INC_ORDER);
        if constexpr (Part == 4) vcmps_le(keep, index, static_cast<int32_t>(row), half);
        else vcmps_gt(keep, index, static_cast<int32_t>(row), half);
        pand(valid, valid, keep, half);
    }
    for (uint16_t h = 0; h < 4; ++h) {
        vector_f32 val, peak, sum;
        vector_bf16 bf;
        vlds(val, score, h * TILE_KEYS + col, NORM);
        vmuls(val, val, 0.0441941738f, half, MODE_ZEROING);
        vsel(val, val, invalid, valid);
        vcmax(peak, val, half, MODE_ZEROING);
        vdup(peak, peak, half, POS_LOWEST, MODE_ZEROING);
        vsub(val, val, peak, half, MODE_ZEROING);
        vexp(val, val, half, MODE_ZEROING);
        vsel(val, val, zero, valid);
        vcadd(sum, val, half, MODE_ZEROING);
        vsts(peak, stats, Part * 16 + head_base + h, ONEPT_B32, one);
        vsts(sum, stats, Part * 16 + head_base + h + 8, ONEPT_B32, one);
        vcvt(bf, val, half, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(bf, dst, (at + h) * KEY_HALF + col % KEY_HALF, PK_B32, half);
    }
}

template<bool High>
__tf__ __aicore__ inline void probabilities(ProbTile::TileDType __out__ prob_arg,
    AllStats::TileDType stats_arg, ScoreTile::TileDType __in__ score_arg,
    WindowIds::TileDType __in__ ids_arg, uint16_t row, uint16_t head_base)
{
    auto* p = (__ubuf__ BF*)__cce_get_tile_ptr(prob_arg);
    auto* st = (__ubuf__ float*)__cce_get_tile_ptr(stats_arg);
    auto* qk = (__ubuf__ float*)__cce_get_tile_ptr(score_arg);
    auto* ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(ids_arg);
    __VEC_SCOPE__ {
        if constexpr (High) {
            score_group<2>(p, st, qk, ids, row, head_base);
            score_group<3>(p, st, qk, ids, row, head_base);
        } else {
            score_group<0>(p, st, qk, ids, row, head_base);
            score_group<1>(p, st, qk, ids, row, head_base);
            score_group<4>(p, st, qk, ids, row, head_base);
            mem_bar(VST_VLD);
        }
    }
}

// Exact mk1 5-way online softmax merge (parts 0..4 + sink) in UB - 0-ULP identical to mk1_stage_merge!
__tf__ __aicore__ inline void merge_5way_head_vf(
    HeadStrip::TileDType __out__ out_arg,
    PvHalfUb::TileDType __in__ pv01_arg,
    PvHalfUb::TileDType __in__ pv23_arg,
    PvHalfUb::TileDType __in__ pv4_arg,
    AllStats::TileDType __in__ stats_arg,
    Vec<float, 1, 8>::TileDType __in__ sink_arg,
    uint16_t head_local, uint16_t head_global)
{
    auto* dst = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    auto* p0 = (__ubuf__ float*)__cce_get_tile_ptr(pv01_arg) + head_local * DIM;
    auto* p1 = (__ubuf__ float*)__cce_get_tile_ptr(pv01_arg) + (head_local + 4) * DIM;
    auto* p2 = (__ubuf__ float*)__cce_get_tile_ptr(pv23_arg) + head_local * DIM;
    auto* p3 = (__ubuf__ float*)__cce_get_tile_ptr(pv23_arg) + (head_local + 4) * DIM;
    auto* p4 = (__ubuf__ float*)__cce_get_tile_ptr(pv4_arg) + head_local * DIM;
    auto* st = (__ubuf__ float*)__cce_get_tile_ptr(stats_arg);
    auto* sk_p = (__ubuf__ float*)__cce_get_tile_ptr(sink_arg);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        RegTensor<float> m[5], l[5], a[5], sk, zero, one, peak, denom, inv_d;
        MaskReg v[5];
        vbr(zero, 0.0f);
        vbr(one, 1.0f);
        vlds(sk, sk_p, head_global, BRC_B32);
        peak = sk;
#pragma unroll
        for (uint16_t p = 0; p < 5; ++p) {
            vlds(m[p], st, p * 16 + head_global, BRC_B32);
            vlds(l[p], st, p * 16 + head_global + 8, BRC_B32);
            vcmps_gt(v[p], l[p], 0.0f, all);
            RegTensor<float> eff;
            vsel(eff, m[p], sk, v[p]);
            vmax(peak, peak, eff, all, MODE_ZEROING);
        }
        vsub(denom, sk, peak, all, MODE_ZEROING);
        vexp(denom, denom, all, MODE_ZEROING);
#pragma unroll
        for (uint16_t p = 0; p < 5; ++p) {
            RegTensor<float> term;
            vsub(a[p], m[p], peak, all, MODE_ZEROING);
            vexp(a[p], a[p], all, MODE_ZEROING);
            vsel(a[p], a[p], zero, v[p]);
            vmul(term, a[p], l[p], all, MODE_ZEROING);
            vadd(denom, denom, term, all, MODE_ZEROING);
        }
        vdiv(inv_d, one, denom, all, MODE_ZEROING);
#pragma unroll
        for (uint16_t k = 0; k < 8; ++k) {
            RegTensor<float> acc, t;
            vlds(acc, p0, k * 64, NORM);
            vmul(acc, acc, a[0], all, MODE_ZEROING);
            vlds(t, p1, k * 64, NORM); vmula(acc, t, a[1], all, MODE_ZEROING);
            vlds(t, p2, k * 64, NORM); vmula(acc, t, a[2], all, MODE_ZEROING);
            vlds(t, p3, k * 64, NORM); vmula(acc, t, a[3], all, MODE_ZEROING);
            vlds(t, p4, k * 64, NORM); vmula(acc, t, a[4], all, MODE_ZEROING);
            vmul(acc, acc, inv_d, all, MODE_ZEROING);
            vsts(acc, dst, k * 64, NORM_B32, all);
        }
    }
}

// One 32-byte NZ block per row and column fractal. The private
// staging tiles have 17 rows per fractal, the shared L1 tile has 48.
template<int Lane, bool High>
__aicore__ inline void publish_probability(PStaging& src)
{
    constexpr int rows = High ? 8 : 16;
    constexpr int first = (High ? 32 : 0) + Lane * rows;
    static_assert(first + rows <= 48);
    auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(WINDOW_P_L1 + 32 * first);
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(src.data());
    copy_ubuf_to_cbuf(dst, input, 0, KEY_HALF / 16, rows, 17 - rows, 48 - rows);
    set_intra_block(PIPE_MTE3, High ? WindowPHigh : WindowPLow);
}

template <int Lane>
__aicore__ __attribute__((noinline)) void attend_and_merge_vec(Args args, int row
#if DSV41_PROFILE_MODE == 1
    , uint64_t* frontiers
#endif
    )
{
    ScoreTile score;
    ProbTile prob;
    PStaging p_stage0, p_stage1;
    WindowIds ids;
    AllStats stats_all;
    TASSIGN(score, SCORE_UB);
    TASSIGN(prob, PROB_UB);
    TASSIGN(p_stage0, P_STAGING_UB);
    TASSIGN(p_stage1, P_STAGING2_UB);
    TASSIGN(ids, GATHER_ID_UB);
    TASSIGN(stats_all, STATS_ALL_UB);
#if DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[4] = get_sys_cnt();
#endif
    TEXPANDS(prob, static_cast<BF>(0));
    wait_intra_block(PIPE_V, WindowScoreReady);
    probabilities<true>(prob.data(), stats_all.data(), score.data(), ids.data(), row, Lane * 4);
    TMOV(p_stage0, prob);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k7));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k7));
    publish_probability<Lane, true>(p_stage0);

    TEXPANDS(prob, static_cast<BF>(0));
    probabilities<false>(prob.data(), stats_all.data(), score.data(), ids.data(), row, Lane * 4);
    TMOV(p_stage1, prob);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k6));
    publish_probability<Lane, false>(p_stage1);
#if DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[5] = get_sys_cnt();
#endif
    // Both private stats and all PV destinations are local at this point.
    wait_intra_block(PIPE_V, PvReady);
    PvHalfUb pv01, pv23, pv4;
    Vec<float, 1, 8> sink_t;
    Vec<float, 1, 32> cos_t, sin_t;
    HeadStrip merged, scratch;
    Vec<float, 1, 64> maximum, inverse;
    TASSIGN(pv01, PV_01_UB);
    TASSIGN(pv23, PV_23_UB);
    TASSIGN(pv4, PV_4_UB);
    TASSIGN(sink_t, SINK_UB);
    TASSIGN(cos_t, COS_UB);
    TASSIGN(sin_t, SIN_UB);
    TASSIGN(merged, MERGED_UB);
    TASSIGN(scratch, ROUND_UB);
    TASSIGN(maximum, ABS_UB);
    TASSIGN(inverse, INV_UB);

    auto* payload_gm = data<int8_t>(args, PAYLOAD);
    auto* scales_gm = data<uint8_t>(args, SCALES);
    // Double-buffered PACK_UB[2] & EXP_UB[2] eliminates MTE3->V stalls across all 4 heads!
    for (int hl = 0; hl < 4; ++hl) {
        const int bank = hl & 1;
        const auto ev = static_cast<event_t>(bank);
        const int head = Lane * 4 + hl;
        Vec<int8_t, 8, 64> packed;
        Tile<TileType::Vec, uint8_t, 1, 64, BLayout::RowMajor, 1, 64, SLayout::NoneBox, 32> exponents;
        TASSIGN(packed, PACK_UB + bank * 512);
        TASSIGN(exponents, EXP_UB + bank * 64);
        merge_5way_head_vf(merged.data(), pv01.data(), pv23.data(), pv4.data(), stats_all.data(), sink_t.data(),
                           static_cast<uint16_t>(hl), static_cast<uint16_t>(head));
        invertRope<HeadStrip, decltype(cos_t)>(merged.data(), cos_t.data(), sin_t.data());
        if (hl >= 2) wait_flag(PIPE_MTE3, PIPE_V, ev);
        TEXPANDS(exponents, uint8_t{0});
        quantizeStrip(merged, scratch, maximum, inverse, packed, exponents);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        Vec<int8_t, 1, 512> lane_out;
        TASSIGN(lane_out, PACK_UB + bank * 512);
        store_vec<int8_t, 1, 512>(payload_gm + (row * 8 + head) * 512, lane_out);
        const int record = head * 16 + row;
        store_vec<uint8_t, 1, 64>(scales_gm + record * 64, exponents);
        if (hl < 2) set_flag(PIPE_MTE3, PIPE_V, ev);
    }
    set_intra_block(PIPE_MTE3, MergeReady);
}

__aicore__ __attribute__((noinline)) void quantize_oa(Args args, int tile)
{
    OAPipe pipe(nullptr, 0, 0);
    Vec<float, 8, 128> acc;
    TPOP<OAPipe, decltype(acc), ONE>(pipe, acc);
    Vec<int8_t, 8, 64> packed;
    Tile<TileType::Vec, uint8_t, 1, 64, BLayout::RowMajor, 1, 64, SLayout::NoneBox, 32> exponents;
    TASSIGN(packed, PACK_UB);
    TASSIGN(exponents, EXP_UB);
    TEXPANDS(exponents, uint8_t{127});
    encode1017<false, decltype(acc), decltype(packed), decltype(exponents)>(acc.data(), packed.data(), exponents.data());
    TFREE<OAPipe, ONE>(pipe);
    computed();
    store_vec<int8_t, 8, 64, 1024>(data<int8_t>(args, QUANT) + tile * 64, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, SCALES_B) + tile * 64, exponents);
}

// Packed L0 embeds the same BF16 word into all four residual streams.
// Compute the five 1024-element panels once and replicate the ordered
// sums in the existing 20-word fresh Sinkhorn packet. Later HC outputs
// are distinct and continue to use their carried square panels.
using FreshWord = Vec<float, 1, kHiddenSize>;
using FreshSquare = Vec<float, 1, 24>;
constexpr int FreshUb = 192 * 1024;
static_assert(FreshUb >= GATHER_ID_UB + 256 && FreshUb + 4 * kHiddenSize + 96 <= 240 * 1024);
static_assert(kHiddenSize == 5 * 1024);

__tf__ __aicore__ inline void repeated_stream_squares(FreshWord::TileDType __in__ x_arg,
                                                       FreshSquare::TileDType __out__ y_arg)
{
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(x_arg);
    auto* y = (__ubuf__ float*)__cce_get_tile_ptr(y_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto one = pset_b32(PAT_VL1);
        for (uint16_t p = 0; p < 5; ++p) {
            RegTensor<float> sum, alternate;
            vbr(sum, 0.0f);
            vbr(alternate, 0.0f);
            for (uint16_t k = 0; k < 1024; k += 128) {
                RegTensor<float> left, right;
                vlds(left, x, p * 1024 + k, NORM);
                vlds(right, x, p * 1024 + k + 64, NORM);
                vmula(sum, left, left, full, MODE_ZEROING);
                vmula(alternate, right, right, full, MODE_ZEROING);
            }
            vadd(sum, sum, alternate, full, MODE_ZEROING);
            vcadd(sum, sum, full, MODE_ZEROING);
#pragma unroll
            for (uint16_t stream = 0; stream < 4; ++stream)
                vsts(sum, y, 5 * stream + p, ONEPT_B32, one);
        }
    }
}

__aicore__ inline void fresh_word(Args args, const __gm__ uint64_t* hc, int row)
{
    FreshWord x;
    FreshSquare squares;
    load_vec<float, 1, kHiddenSize>(x, FreshUb, data<float>(args, RESIDUAL) + row * 4 * kHiddenSize);
    TASSIGN(squares, FreshUb + 4 * kHiddenSize);
    loaded();
    repeated_stream_squares(x.data(), squares.data());
    computed();
    auto* rms = reinterpret_cast<__gm__ int64_t*>(hc[1]);
    auto* out = dsv41::data<float>(rms, 1) + row * 20;
    pto_copy_ubuf_to_gm_align_v2(out, reinterpret_cast<__ubuf__ float*>(squares.data()),
                                0, 1, 20 * sizeof(float), 0, 0, 0);
}

template <int Lane>
__aicore__ __attribute__((noinline)) void run_vec(
    Args args, const __gm__ uint64_t* hc, uint64_t hc_notice, uint32_t epoch, int layer, int block
#if DSV41_PROFILE_MODE == 1
    , uint64_t* frontiers
#endif
    )
{
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, 60));
    set_mask_norm();
    set_vector_mask(-1, -1);

    // 1. On layer == 0, compute L0 fresh HC squares overlapped with QA!
    //    On layer > 0, carried H1 residual & next_squares ALREADY committed before InputRmsReady!
    if (layer == 0) {
        if constexpr (Lane == 0) {
            if (block >= 8 && block < 15) fresh_word(args, hc, block - 8);
        }
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, FreshRmsDone));
    }

    const bool win_pub = (Lane == 1) && window_writer(block);
    const bool is_coeff = (Lane == 1) && coeff_owner(block);
    const bool is_norm = (Lane == 0) ? norm_owner_v0(block) : norm_owner_v1(block);
    if (!win_pub) ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, WindowRows));
    if (!is_coeff) ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, CoeffDone));

    // Preload window publish metadata, RoPE angles, and c0..6 history KV during QA!
    if (is_norm) preload_query_gain(args);
    if (win_pub) preload_window_pub(args, block - 16);
    if constexpr (Lane == 0) {
        if (is_rope_tail(block)) preload_rope_angles(args);
    }
    bool slow_hist = false;
    if (window_owner(block)) slow_hist = preload_draft_kv_history<Lane>(args, block);

    // Wait for QA/WKV completion (AllRaw already retired before RawLocal!)
    if (is_norm || win_pub || window_owner(block)) {
        if (window_owner(block)) wait_intra_block(PIPE_MTE3, RawLocal);
        else wait_intra_block(PIPE_MTE2, RawLocal);
    }

    // ---- STAGE 2: 8-row fused QNorm+1017 & 7-AIV Window Publish (c16..22 V1) ----
    if (is_norm) {
#if DSV41_PROFILE_MODE == 1
        if (frontiers) frontiers[2] = get_sys_cnt();
#endif
        const int w = Lane == 0 ? 7 : block - 24;
        query_norm_quant(args, w);
        set_intra_block(PIPE_MTE3, NormReady);
#if DSV41_PROFILE_MODE == 1
        if (frontiers) frontiers[3] = get_sys_cnt();
#endif
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k0));
        wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k0));
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    } else if (win_pub) {
        publish_window_row(args, block - 16);
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, WindowRows));
    }

    // ---- STAGE 3: Decode KV on c0..6, 8-AIV RoPE tails (V0), early 7-AIV HC Sinkhorn (c8..14 V1) ----
    if (window_owner(block)) {
        if constexpr (Lane == 0) {
            wait_flag_dev(PIPE_MTE2, WindowRows);
            finish_and_decode_kv<0>(args, block, slow_hist);
            set_intra_block(PIPE_MTE3, WindowKvReady);
        } else {
            finish_and_decode_kv<1>(args, block, slow_hist);
            set_intra_block(PIPE_MTE3, WindowKvReady);
        }
    }
    if constexpr (Lane == 0) {
        if (is_rope_tail(block)) {
            set_ctrl(sbitset0(get_ctrl(), 60));
            query_rope(args, block);
            set_intra_block(PIPE_MTE3, QueryReady);
        }
    } else {
        if (is_coeff) {
            wait_intra_block(PIPE_MTE2, HcProjReady);
            if (layer == 0) {
                wait_flag_dev(PIPE_S, FreshRmsDone);
                dsb(DSB_DDR);
                set_ctrl(sbitset0(get_ctrl(), 60));
                coeff_fresh::draft_coeff_fresh_entry(reinterpret_cast<__gm__ int64_t*>(hc[2]));
            } else {
                set_ctrl(sbitset0(get_ctrl(), 60));
                coeff_cached::draft_coeff_cached_entry(reinterpret_cast<__gm__ int64_t*>(hc[2]));
            }
            dsb(DSB_DDR);
            ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, CoeffDone));
        }
    }
#if DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[0] = get_sys_cnt();
#endif

    // ---- STAGE 4: Zero-GM-PARTS Window Softmax + Direct UB Merge + OCP Quant (c0..6) ----
    if (window_owner(block)) {
        set_ctrl(sbitset1(get_ctrl(), 60));
        attend_and_merge_vec<Lane>(args, block
#if DSV41_PROFILE_MODE == 1
            , frontiers
#endif
        );
    }
    if (!window_owner(block) || Lane == 1) wait_flag_dev(PIPE_MTE2, WindowRows);
#if DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[1] = get_sys_cnt();
#endif

    // ---- STAGE 5: C2V OAPipe quantize_oa on c16..31 V0 ----
    if constexpr (Lane == 0) {
        if (oa_owner(block)) {
            set_ctrl(sbitset1(get_ctrl(), 60));
            quantize_oa(args, oa_tile(block));
            set_intra_block(PIPE_MTE3, LatentReady);
        }
    }

    // Retire FreshRmsDone (L0) and CoeffDone + single-writer hc_notice (0 atomic contention!)
    if (layer == 0 && !is_coeff) wait_flag_dev(PIPE_S, FreshRmsDone);
    wait_flag_dev(PIPE_S, CoeffDone);
    dsb(DSB_DDR);
    if constexpr (Lane == 1) {
        if (block == 8 && hc_notice) {
            const uint32_t expected = epoch * resident::hc_overlap::CreditsPerEpoch;
            __builtin_cce_st_dev(expected, reinterpret_cast<__gm__ uint32_t*>(hc_notice), 0);
            dsb(DSB_DDR);
        }
    }
    set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
    set_ctrl(saved);
}
#endif

__aicore__ inline void run(
    const __gm__ DraftAttentionBinding& slot, int layer, int block, int role,
    uint32_t epoch, __gm__ BF* wire, bool primed
#if DSV41_PROFILE_MODE == 1
    , uint64_t* frontiers
#endif
    )
{
    const auto& pkt = *reinterpret_cast<const __gm__ PackedDraftMla*>(slot.mk1);
    const auto* hc = reinterpret_cast<const __gm__ uint64_t*>(slot.hc);
    const View args{pkt.address, reinterpret_cast<const __gm__ uint64_t*>(hc[0])};
#if defined(__DAV_CUBE__)
    (void)role;
    (void)epoch;
    run_cube(args, layer, block, wire, primed
#if DSV41_PROFILE_MODE == 1
             , frontiers
#endif
             );
#elif defined(__DAV_VEC__)
    (void)wire;
    (void)primed;
    if (role == 1) {
        run_vec<0>(args, hc, slot.hc_notice, epoch, layer, block
#if DSV41_PROFILE_MODE == 1
                   , frontiers
#endif
                   );
    } else {
        run_vec<1>(args, hc, slot.hc_notice, epoch, layer, block
#if DSV41_PROFILE_MODE == 1
                   , frontiers
#endif
                   );
    }
#endif
}

}  // namespace dsv41_k7::draft::reuse_mla
