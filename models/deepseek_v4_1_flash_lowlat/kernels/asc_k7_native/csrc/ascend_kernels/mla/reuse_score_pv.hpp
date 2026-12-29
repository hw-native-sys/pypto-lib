#pragma once

// Vector score, softmax, and PV publication. Included inside reuse::gather.
// Each compressed half carries two separate BF16 exponential domains.
// A window slice carries one domain, plus a disjoint causal prefix on slice 0.
template <bool Window, bool Tail, class Prob, class Stats, class Scores, class Ids>
__tf__ __aicore__ inline void softmax32(typename Prob::TileDType __out__ prob,
                                       typename Stats::TileDType __out__ stats,
                                       typename Scores::TileDType __in__ scores,
                                       typename Ids::TileDType __in__ ids, uint16_t first, uint16_t row) {
    auto *dst = (__ubuf__ BF *)__cce_get_tile_ptr(prob);
    auto *st = (__ubuf__ float *)__cce_get_tile_ptr(stats);
    auto *qk = (__ubuf__ float *)__cce_get_tile_ptr(scores);
    auto *src = (__ubuf__ int32_t *)__cce_get_tile_ptr(ids);
    constexpr int Width = Window ? WINDOW_KEYS : KEY_HALF;
    __VEC_SCOPE__ {
        const auto lanes = pset_b32(PAT_VL32);
        const auto one = pset_b32(PAT_VL1);
        RegTensor<float> zero, invalid;
        RegTensor<int32_t> idx;
        vbr(zero, 0.f);
        vbr(invalid, -1.e30f);
        vci(idx, 0, INC_ORDER);
        constexpr uint16_t groups = Window && !Tail ? 1 : 2;
        for (uint16_t i = 0; i < groups; ++i) {
            RegTensor<int32_t> physical;
            vlds(physical, src, Window ? 0 : (first + i) * 32, NORM);
            MaskReg valid;
            vcmps_ge(valid, physical, 0, lanes);
            if constexpr (Tail) {
                MaskReg keep;
                if (i) vcmps_lt(keep, idx, (int32_t)row, lanes);
                else vcmps_ge(keep, idx, (int32_t)row, lanes);
                pand(valid, valid, keep, lanes);
            }
            constexpr int Pitch = Window ? VEC_HEADS : LOCAL_H;
            for (uint16_t h = 0; h < 8; ++h) {
                RegTensor<float> value, maximum, sum;
                RegTensor<bfloat16_t> bf;
                const uint16_t offset = Window ? 0 : i * VEC_KEYS;
                vlds(value, qk, h * Width + offset, NORM);
                vmuls(value, value, 0.0441941738f, lanes, MODE_ZEROING);
                vsel(value, value, invalid, valid);
                vcmax(maximum, value, lanes, MODE_ZEROING);
                vdup(maximum, maximum, lanes, POS_LOWEST, MODE_ZEROING);
                vsub(value, value, maximum, lanes, MODE_ZEROING);
                vexp(value, value, lanes, MODE_ZEROING);
                vsel(value, value, zero, valid);
                vcadd(sum, value, lanes, MODE_ZEROING);
                vsts(maximum, st, i * 16 + h, ONEPT_B32, one);
                vsts(sum, st, i * 16 + h + 8, ONEPT_B32, one);
                vcvt(bf, value, lanes, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(bf, dst, (i * Pitch + h) * Width + offset, PK_B32, lanes);
            }
        }
    }
}

template <bool Window, bool Tail = false, typename Ids>
__aicore__ inline void publish(int lane, int row, __gm__ float *out, Ids &ids) {
    constexpr int Width = Window ? WINDOW_KEYS : KEY_HALF;
    constexpr int Rows = Tail ? 32 : 16;
    constexpr int stats_base = MAX_STATE_UB + (Window ? 128 : 0);
    constexpr int p_base = Window ? MlaContract::UB::window_prob_base : P_STAGING_UB;
    static_assert(49152 + 33 * WINDOW_KEYS * sizeof(BF) <= WINDOW_SCORE_UB);
    static_assert(stats_base + 128 <= RAW_UB);
    Vec<float, VEC_HEADS, Width> score;
    Vec<BF, Rows, Width> prob;
    Vec<float, 2, Record> stats;
    Tile<TileType::Vec, BF, Rows, Width, BLayout::ColMajor, Rows, Width,
         SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne> weights;
    Mat<32, Width> p;
    TASSIGN(score, Window ? WINDOW_SCORE_UB : SCORE_UB);
    TASSIGN(prob, MlaContract::UB::prob_base);
    TASSIGN(stats, stats_base);
    TASSIGN(weights, p_base);
    TASSIGN(p, Window ? WINDOW_P_L1 : GATHER_P_L1);
    TEXPANDS(prob, static_cast<BF>(0));
    wait_intra_block(PIPE_V, Window ? WINDOW_SCORE_READY : FLAG_SCORE_READY);
    softmax32<Window, Tail, decltype(prob), decltype(stats), decltype(score), Ids>(
        prob.data(), stats.data(), score.data(), ids.data(), lane * 2, row);
    TMOV(weights, prob);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    TINSERT(p, weights, Window ? 0 : lane * VEC_HEADS, 0);
    if constexpr (Window) {
        Vec<float, 1, Record> first;
        TASSIGN(first, stats_base);
        GM<float, 1, Record> gm(out);
        TSTORE(gm, first);
        if constexpr (Tail) {
            Vec<float, 1, Record> extra;
            TASSIGN(extra, stats_base + Record * sizeof(float));
            GM<float, 1, Record> tail(out + 4 * Record);
            TSTORE(tail, extra);
        }
    } else {
        GM<float, 2, Record> gm(out + lane * 2 * Record);
        TSTORE(gm, stats);
    }
}
