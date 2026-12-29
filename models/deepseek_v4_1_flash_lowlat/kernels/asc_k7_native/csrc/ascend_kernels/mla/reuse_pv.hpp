// Copyright (c) PyPTO Contributors.
#pragma once

#include <dsv41_k7/mla_local_contract.hpp>
#include "reuse_projection.hpp"

#ifdef __DAV_VEC__
namespace dsv41_k7::runtime::reuse::gather {

// The two halves of a SIMD register have independent maxima and sums.
// Compressed K64 uses both halves directly. In the first window shard the
// high half contains the causal replacement prefix of the same 32 keys.
template<bool Window, bool Prefix, class Weights, class Stats, class Scores, class Ids>
__tf__ __aicore__ inline void paired_prob(typename Weights::TileDType __out__ weights,
                                          typename Stats::TileDType __out__ stats,
                                          typename Scores::TileDType __in__ scores,
                                          typename Ids::TileDType __in__ ids, uint16_t row) {
    auto *dst = (__ubuf__ uint16_t *)__cce_get_tile_ptr(weights);
    auto *st = (__ubuf__ float *)__cce_get_tile_ptr(stats);
    auto *qk = (__ubuf__ float *)__cce_get_tile_ptr(scores);
    auto *src = (__ubuf__ int32_t *)__cce_get_tile_ptr(ids);
    constexpr int Pitch = Weights::Rows + 1;
    constexpr int Width = Window ? WINDOW_KEYS : KEY_HALF;
    constexpr bool Pair = !Window || Prefix;
    static_assert(Pitch == (Prefix ? 33 : 17));
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto low = pset_b32(PAT_VL32);
        auto one = pset_b32(PAT_VL1);
        uint32_t width = Width;
        auto write = CreatePredicate<uint16_t>(width);
        MaskReg high, valid;
        pnot(high, low, all);
        vector_s32 physical;
        vector_u32 repeat, last;
        vector_f32 zero, invalid;
        vbr(zero, 0.0f);
        vbr(invalid, -1.e30f);
        vbr(last, 32u);
        vlds(physical, src, 0, NORM);
        if constexpr (Prefix) {
            vector_s32 lane;
            vector_u32 mask;
            vci(lane, 0, INC_ORDER);
            vbr(mask, 31u);
            vand(repeat, (vector_u32 &)lane, mask, all);
            vselr((vector_u32 &)physical, (vector_u32 &)physical, repeat);
            MaskReg after, before, present;
            vcmps_ge(after, lane, (int32_t)row, all);
            vcmps_lt(before, lane, (int32_t)row + 32, all);
            vcmps_ge(present, physical, 0, all);
            pand(valid, after, before, all);
            pand(valid, valid, present, all);
        } else {
            vcmps_ge(valid, physical, 0, Window ? low : all);
        }
        for (uint16_t h = 0; h < 8; ++h) {
            vector_f32 value, peak0, peak1, peak, mass;
            vlds(value, qk, h * Width, NORM);
            if constexpr (Prefix) vselr((vector_u32 &)value, (vector_u32 &)value, repeat);
            vmuls(value, value, 0.0441941738f, all, MODE_ZEROING);
            vsel(value, value, invalid, valid);
            vcmax(peak0, value, low, MODE_ZEROING);
            vsts(peak0, st, h, ONEPT_B32, one);
            vdup(peak, peak0, all, POS_LOWEST, MODE_ZEROING);
            if constexpr (Pair) {
                vcmax(peak1, value, high, MODE_ZEROING);
                vsts(peak1, st, 16 + h, ONEPT_B32, one);
                vdup(peak1, peak1, all, POS_LOWEST, MODE_ZEROING);
                vsel(peak, peak, peak1, low);
            }
            vsub(value, value, peak, all, MODE_ZEROING);
            vexp(value, value, all, MODE_ZEROING);
            vsel(value, value, zero, valid);
            vcadd(mass, value, low, MODE_ZEROING);
            vsts(mass, st, h + 8, ONEPT_B32, one);
            if constexpr (Pair) {
                vcadd(mass, value, high, MODE_ZEROING);
                vsts(mass, st, h + 24, ONEPT_B32, one);
            }
            vector_bf16 bf, packed, unused;
            auto *first = dst + h * 16;
            if constexpr (Window) {
                // Window PV reads only eight live rows from each 16-row tile.
                vcvt(bf, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vdintlv(packed, unused, bf, bf);
                vsstb((vector_u16 &)packed, first, uint32_t(Pitch << 16), write, POST_UPDATE);
                auto *pad = dst + (8 + h) * 16;
                vsstb((vector_u16 &)zero, pad, uint32_t(Pitch << 16), write, POST_UPDATE);
                if constexpr (Prefix) {
                    vector_u32 upper;
                    vadd(upper, repeat, last, all, MODE_ZEROING);
                    vselr((vector_u32 &)value, (vector_u32 &)value, upper);
                    vcvt(bf, value, low, ROUND_R, RS_DISABLE, PART_EVEN);
                    vdintlv(packed, unused, bf, bf);
                    auto *extra = dst + (16 + h) * 16;
                    auto *padding = dst + (24 + h) * 16;
                    vsstb((vector_u16 &)packed, extra, uint32_t(Pitch << 16), write, POST_UPDATE);
                    vsstb((vector_u16 &)zero, padding, uint32_t(Pitch << 16), write, POST_UPDATE);
                }
            } else {
                // Emit both diagonal blocks and their zero off-diagonals.
                vector_f32 side;
                vsel(side, value, zero, low);
                vcvt(bf, side, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vdintlv(packed, unused, bf, bf);
                vsstb((vector_u16 &)packed, first, uint32_t(Pitch << 16), write, POST_UPDATE);
                vsel(side, zero, value, low);
                vcvt(bf, side, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vdintlv(packed, unused, bf, bf);
                auto *second = dst + (8 + h) * 16;
                vsstb((vector_u16 &)packed, second, uint32_t(Pitch << 16), write, POST_UPDATE);
            }
        }
    }
}

// Publish P immediately after the NZ insert. Only the later V9 quorum
// needs the maxima and masses to be visible in GM.
template<bool Window, bool Prefix, int Lane, class Ids>
__aicore__ inline void send_prob(int row, __gm__ float *out, Ids &ids) {
    constexpr int Width = Window ? WINDOW_KEYS : KEY_HALF;
    constexpr int Rows = Prefix ? 32 : 16;
    constexpr int Base = Window ? MlaContract::UB::window_prob_base : P_STAGING_UB;
    constexpr int State = MAX_STATE_UB + (Window ? 128 : 0);
    static_assert(Base + (Rows + 1) * Width * sizeof(BF) <= (Window ? WINDOW_SCORE_UB : MAX_STATE_UB));
    static_assert(State + 128 <= RAW_UB && (!Window || Lane == 0));
    Vec<float, VEC_HEADS, Width> score;
    Vec<float, 2, Record> stats;
    Tile<TileType::Vec, BF, Rows, Width, BLayout::ColMajor, Rows, Width, SLayout::RowMajor,
         512, PadValue::Null, CompactMode::RowPlusOne> weights;
    Mat<32, Width> p;
    TASSIGN(score, Window ? WINDOW_SCORE_UB : SCORE_UB);
    TASSIGN(stats, State);
    TASSIGN(weights, Base);
    TASSIGN(p, Window ? WINDOW_P_L1 : GATHER_P_L1);
    wait_intra_block(PIPE_V, Window ? WINDOW_SCORE_READY : FLAG_SCORE_READY);
    paired_prob<Window, Prefix, decltype(weights), decltype(stats), decltype(score), Ids>(
        weights.data(), stats.data(), score.data(), ids.data(), row);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    TINSERT(p, weights, Window ? 0 : Lane * VEC_HEADS, 0);
    set_intra_block(PIPE_MTE3, Window ? WINDOW_P_READY : FLAG_P_READY);
    if constexpr (Window) {
        Vec<float, 1, Record> first;
        TASSIGN(first, State);
        GM<float, 1, Record> dst(out);
        TSTORE(dst, first);
        if constexpr (Prefix) {
            Vec<float, 1, Record> extra;
            TASSIGN(extra, State + Record * sizeof(float));
            GM<float, 1, Record> tail(out + 4 * Record);
            TSTORE(tail, extra);
        }
    } else {
        GM<float, 2, Record> dst(out + Lane * 2 * Record);
        TSTORE(dst, stats);
    }
}

template<int Lane, int StatsReady, int CompressedReady>
__aicore__ __attribute__((noinline, section(".text.hot.reuse_softmax"))) void paired_attention(Args args, int block) {
    const int row = token(block);
    auto *base = data<float>(args, STATS);
    auto *selected = data<int32_t>(args, COMPRESSED_INDICES) + row * 512 + (block & 6) * 64 + Lane * KEY_HALF;
    Vec<int32_t, 1, KEY_HALF> ids;
    load_vec<int32_t, 1, KEY_HALF>(ids, SOFTMAX_ID_UB, selected);
    loaded();
    send_prob<false, false, Lane>(row, base + split_base(block) * Record, ids);
    if constexpr (Lane == 0) {
        // Pre-arrive on the compressed vote before waiting on window P.
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, CompressedReady));
        auto *dst = base + (row * Splits + reuse_window_slice(block)) * Record;
        GatherIds window;
        TASSIGN(window, GATHER_ID_UB + 2 * GATHER_ID_STRIDE);
        if (window_tail(block)) send_prob<true, true, Lane>(row, dst, window);
        else send_prob<true, false, Lane>(row, dst, window);
    }
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, StatsReady));
    if constexpr (Lane == 1) {
        // This second L29 is ordered by the local score -> P -> PV chain.
        // V9 consumes both lane statistics independently of the FIX relay.
        wait_intra_block(PIPE_MTE3, FLAG_SCORE_READY);
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, CompressedReady));
    }
}
} // namespace dsv41_k7::runtime::reuse::gather
#endif
