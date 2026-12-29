// Copyright (c) PyPTO Contributors.
#pragma once

namespace sink {
#define get_block_idx(args) token(get_block_idx())
#define get_block_num(args) 8
#define DSPARK_RESIDENT_HC_CACHED_PANELS dsv41_k7::runtime::kOneHopSquareParts
#define DSPARK_RESIDENT_HC_SQUARE_PADDING dsv41_k7::runtime::kOneHopSquarePadding
#define kernel_entry v2_coeff
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
#undef DSPARK_RESIDENT_HC_SQUARE_PADDING
#undef DSPARK_RESIDENT_HC_CACHED_PANELS
#undef get_block_num
#undef get_block_idx
} // namespace sink

constexpr int Index = 24576, Raw = 157696, Nz = Raw + 3 * 17408;
static_assert(Nz + 2 * 17408 <= 240 * 1024);
using Ids = Vec<int32_t, 1, 64>;

// Materialize physical row IDs once. Each pair of rows has a positive
// stride on sorted keys. Handle masked or unordered keys independently.
__aicore__ inline void fetch_keys(InputRef f, int b, int side) {
    Ids ids;
    auto *base = at<int32_t>(f, COMPRESSED_INDICES) + (token(b) * 8 + group(b, side)) * 64;
    load_vec<int32_t, 1, 64>(ids, Index, base);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    auto *cache = at<uint8_t>(f, COMPRESSED);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    auto *dst = reinterpret_cast<__ubuf__ uint8_t *>(Raw);
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    for (int j = 0; j < 64; j += 2) {
        const int a = ids.GetValue(j), c = ids.GetValue(j + 1);
        if (a >= 0 && c > a)
            pto_copy_gm_to_ubuf_align_v2(dst + j * 544, cache + int64_t(a) * 320, 0, 2, 320, 0, 0, false, hint,
                                         (c - a) * 320, 544);
        else {
            if (a >= 0)
                pto_copy_gm_to_ubuf_align_v2(dst + j * 544, cache + int64_t(a) * 320, 0, 1, 320, 0, 0, false, hint, 0,
                                             0);
            if (c >= 0)
                pto_copy_gm_to_ubuf_align_v2(dst + (j + 1) * 544, cache + int64_t(c) * 320, 0, 1, 320, 0, 0, false,
                                             hint, 0, 0);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}

#ifdef REPLAY_KERNEL
// Only the isolated replay has no Source producer. Charge all eight
// cold gathers and their publication to the measured 30-layer stream.
__aicore__ inline void materialize(InputRef f, int b, int side) {
    fetch_keys(f, b, side);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    save_segment(reinterpret_cast<__gm__ uint8_t *>(f.ordered), token(b) * 8 + group(b, side), Raw);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
}
#endif

__aicore__ inline void receive(InputRef f, int b, int side, Stage s) {
    const auto t = s.begin();
#ifndef REPLAY_KERNEL
    auto *meta = reinterpret_cast<__gm__ uint32_t *>(f.request);
    const unsigned pos = __builtin_cce_ld_dev(meta, 0);
    if (pos < 16384 || pos > 18432 || __builtin_cce_ld_dev(meta + 1, 0) != 8) {
        fetch_keys(f, b, side);
        s.end(t, kStageMlaFrontV7, 0xdc);
        return;
    }
#endif
    const int lane = token(b) * 8 + group(b, side);
    Ids ids;
    load_vec<int32_t, 1, 64>(ids, Index, at<int32_t>(f, COMPRESSED_INDICES) + lane * 64);
    read_segment(reinterpret_cast<__gm__ uint8_t *>(f.ordered), lane, Raw);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    s.end(t, kStageMlaFrontV7, 0xdb);
}

__aicore__ inline void history(InputRef f, int b) {
    const int slice = reuse_window_slice(b);
    gather::GatherIds ids;
    load_vec<int32_t, 1, 32>(ids, Index + 256, at<int32_t>(f, WINDOW_INDICES) + 32 * slice);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    auto *cache = at<uint8_t>(f, WINDOW);
    const int skip = slice == 0 ? token(b) : 0;
    const int n = (slice == 3 ? 31 : 32) - skip;
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    const int first = (ids.GetValue(0) + skip) & 127;
    const int left = 128 - first;
    const int base = Raw + 2 * 17408 + skip * 544;
    gather::window_run(cache, first, base, left < n ? left : n);
    if (left < n)
        gather::window_run(cache, 0, base + left * 544, n - left);
}

// Two 16-row NZ banks rotate across the local compressed halves and
// window. V can decode before the AIC releases the destination in L1.
template <int Half, int Side> __aicore__ inline void insert() {
    constexpr bool Window = Half == 2;
    constexpr int base = L1::k;
    if constexpr (Half == 0)
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if constexpr (Window)
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    gather::Mat<160, 512> slab;
    TASSIGN(slab, base);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        gather::ChunkIds ids;
        Vec<uint8_t, 16, 544> input;
        gather::NzChunk nz;
        TASSIGN(nz, Nz + j * 17408);
        TASSIGN(input, Raw + (Half * 2 + j) * 8704);
        TASSIGN(ids, Index + (Half * 2 + j) * 64);
        const auto flag = static_cast<event_t>(5 + j);
        if constexpr (Half > 0)
            wait_flag(PIPE_MTE3, PIPE_V, flag);
        sparse_dequant::decode_nz<!Window, gather::NzChunk, decltype(input), gather::ChunkIds>(nz.data(), input.data(),
                                                                                               ids.data());
        set_flag(PIPE_V, PIPE_MTE3, flag);
        if constexpr (Half == 0)
            if (j == 0)
                wait_intra_block(PIPE_MTE3, Side ? ValueFree : InputFree);
        wait_flag(PIPE_V, PIPE_MTE3, flag);
        TINSERT(slab, nz, (Window ? 64 : (Side ? 0 : 96) + Half * 32) + j * 16, 0);
        set_flag(PIPE_MTE3, PIPE_V, flag);
    }
}

// A zero source stride broadcasts one complete linear packet to
// independent activation slots. Only real output records are written.
template <int Copies, int Stride, int Bytes> __aicore__ inline void post_line(InputRef f, int base, int idx, int ub) {
    static_assert(Bytes % 16 == 0 && Stride % 32 == 0);
    auto *out = reinterpret_cast<__gm__ uint8_t *>(f.activation) + base + idx * Bytes;
    auto *in = reinterpret_cast<__ubuf__ uint8_t *>(ub);
    pto_copy_ubuf_to_gm_align_v2(out, in, 0, SingleDelivery ? 1 : Copies, Bytes,
                                 static_cast<uint8_t>(TStoreL2Hint::NormalFirstVictim), Stride, 0);
}
__aicore__ inline void produce_norm(InputRef f, int row) {
    Vec<BF, 1, 1280> gain, x;
    Vec<int8_t, 1, 1280> packed;
    Vec<uint8_t, 1, 64> code;
    load_vec<BF, 1, 1280>(gain, 10752, at<BF>(f, Q_NORM));
    TASSIGN(packed, 13312);
    TASSIGN(code, 14592);
    TEXPANDS(code, uint8_t{127});
    wait_intra_block(PIPE_MTE2, AllRows);
    load_vec<BF, 1, 1280>(x, 8192, at<BF>(f, Q_PROJ) + row * 1280);
    loaded();
    queryRow<decltype(x), decltype(packed), decltype(code)>(x.data(), gain.data(), packed.data(), code.data());
    computed();
    post_line<Delivery::QCopies, Delivery::QStride, Delivery::QRow>(f, Delivery::Query, row, 13312);
    set_intra_block(PIPE_MTE3, Update);
}

__aicore__ inline void produce_window(InputRef f, int row) {
    Vec<BF, 1, 512> x, g;
    Vec<float, 1, 32> c, s;
    Vec<uint8_t, 1, 544> packed;
    Vec<int32_t, 1, 8> ids;
    load_vec<int32_t, 1, 8>(ids, 3584, at<int32_t>(f, WINDOW_SLOTS));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    load_vec<BF, 1, 512>(g, 1024, at<BF>(f, KV_NORM));
    load_vec<float, 1, 32>(c, 2048, at<float>(f, COSINE) + 32 * row);
    load_vec<float, 1, 32>(s, 2304, at<float>(f, SINE) + 32 * row);
    wait_intra_block(PIPE_MTE2, AllRows);
    load_vec<BF, 1, 512>(x, 0, at<BF>(f, KV_PROJ) + 512 * row);
    loaded();
    TASSIGN(packed, 2560);
    windowVF<decltype(packed), decltype(x), decltype(g), decltype(c)>(packed.data(), x.data(), g.data(), c.data(),
                                                                      s.data(), 1);
    computed();
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int slot = ids.GetValue(row);
    bool write = slot >= 0;
    for (int j = row + 1; j < 8; ++j)
        write &= ids.GetValue(j) != slot;
    if (write)
        store_vec<uint8_t, 1, 544>(at<uint8_t>(f, WINDOW) + slot * 544, packed);
    set_intra_block(PIPE_MTE3, Update);
}

using XY = Vec<float, 8, 32>;
using Proj = Vec<float, 8, 128>;
using Rotation = Vec<BF, 8, 64>;
template <int Side>
__tf__ __aicore__ inline void rotate_head(Proj::TileDType __in__ src, XY::TileDType __in__ cos_,
                                          XY::TileDType __in__ sin_, Rotation::TileDType __out__ dst) {
    auto *q = (__ubuf__ float *)__cce_get_tile_ptr(src);
    auto *c = (__ubuf__ float *)__cce_get_tile_ptr(cos_);
    auto *s = (__ubuf__ float *)__cce_get_tile_ptr(sin_);
    auto *y = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 4; ++i) {
            vector_f32 cosv, sinv, a, b;
            vector_bf16 aa, bb;
            vlds(cosv, c, i * 64, NORM);
            vlds(sinv, s, i * 64, NORM);
            vlds(a, q, i * 256 + Side * 64, NORM);
            vlds(b, q, i * 256 + 128 + Side * 64, NORM);
            vcvt(aa, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bb, b, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(a, aa, all, PART_EVEN);
            vcvt(b, bb, all, PART_EVEN);
            rotateTail(a, b, cosv, sinv, all);
            vcvt(aa, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(bb, b, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(aa, y, i * 128, PK_B32, all);
            vsts(bb, y, i * 128 + 64, PK_B32, all);
        }
    }
}

__aicore__ inline void rotate_pair(InputRef f, int b) {
    XY c, s;
    Rotation y0, y1;
    Proj x;
    TASSIGN(x, RotaryUb);
    TASSIGN(y0, 16384);
    TASSIGN(y1, 17408);
    load_vec<float, 8, 32>(c, 20480, at<float>(f, COSINE));
    load_vec<float, 8, 32>(s, 22528, at<float>(f, SINE));
    loaded();
    wait_intra_block(PIPE_V, PairReady);
    rotate_head<0>(x.data(), c.data(), s.data(), y0.data());
    rotate_head<1>(x.data(), c.data(), s.data(), y1.data());
    computed();
    auto *y = at<BF>(f, QUERY) + 28672 + (b >> 3) * 128;
    store_vec<BF, 8, 64, 512>(y, y0);
    store_vec<BF, 8, 64, 512>(y + 64, y1);
    set_intra_block(PIPE_MTE3, ToQuery);
}

template <int Side, bool Window = false, bool Prefix = false, bool Pair = false>
__aicore__ inline void prob(InputRef f, int b) {
    constexpr int Width = Window ? 32 : 64, Rows = Prefix ? 32 : 16;
    Vec<int32_t, 1, Width> ids;
    Vec<float, 16, Width> score;
    Vec<float, 2, 16> stats;
    Tile<TileType::Vec, BF, Rows, Width, BLayout::ColMajor, Rows, Width, SLayout::RowMajor, 512, PadValue::Null,
         CompactMode::RowPlusOne>
        nz;
    gather::Mat<32, Width> p;
    TASSIGN(ids, Index + (Window ? 256 : Pair ? 512 : 0));
    TASSIGN(score, Window ? gather::WINDOW_SCORE_UB : Pair ? PairedScoreUb : gather::SCORE_UB);
    TASSIGN(stats, 32768 + (Window ? 128 : Pair ? 256 : 0));
    TASSIGN(nz, Window ? 49152 : Pair ? 36864 : 40960);
    TASSIGN(p, Window ? L1::wp : L1::p);
    wait_intra_block(PIPE_V, Window ? int(ToWindow) : Pair ? int(PairedScore) : int(gather::FLAG_SCORE_READY));
    gather::paired_prob<Window, Prefix, decltype(nz), decltype(stats), decltype(score), decltype(ids)>(
        nz.data(), stats.data(), score.data(), ids.data(), token(b));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    TINSERT(p, nz, Side * 16, 0);
    set_intra_block(PIPE_MTE3, Window ? gather::WINDOW_P_READY : Pair ? int(PairedP) : gather::FLAG_P_READY);
    auto *st = at<float>(f, STATS);
    if constexpr (Window) {
        Vec<float, 1, 16> main;
        TASSIGN(main, 32768 + 128);
        auto *first = st + (token(b) * 21 + reuse_window_slice(b)) * 16;
        store_vec<float, 1, 16>(first, main);
        if constexpr (Prefix) {
            Vec<float, 1, 16> extra;
            TASSIGN(extra, 32768 + 192);
            store_vec<float, 1, 16>(first + 64, extra);
        }
    } else {
        store_vec<float, 2, 16>(st + first_part(b, Side) * 16, stats);
    }
}

// Every output owner reads the complete [21,512] slice once.
// All valid terms are multiplied, summed, normalized and quantized
// without a materialized intermediate. The denominator includes one sink.
__aicore__ inline void head(InputRef f, int b, int side) {
    using Stats = Vec<float, 21, 16>;
    using Trig = Vec<float, 1, 32>;
    using Sink = Vec<float, 1, 8>;
    using Factors = Vec<float, 2, 64>;
    using Values = Vec<float, 21, 512>;
    const int row = token(b), h = (b & 6) + side;
    Trig c, s;
    Sink sink;
    Stats stats;
    Factors factors;
    Values values;
    TASSIGN(factors, 16384);
    // Isolate head() MTE2 loads from produce_norm() QNorm gain [10752, 13312)
    // and RotaryUb [53248, 61440) + LatentPage [61440, 61952).
    static constexpr int HeadSinkUb = 62464, HeadCosUb = 62720, HeadSinUb = 62976;
    static_assert(RotaryUb + 16 * 128 * 4 <= 61440 && HeadSinUb + 128 <= gather::WINDOW_SCORE_UB);
    load_vec<float, 1, 8>(sink, HeadSinkUb, at<float>(f, SINK));
    load_vec<float, 1, 32>(c, HeadCosUb, at<float>(f, COSINE) + row * 32);
    load_vec<float, 1, 32>(s, HeadSinUb, at<float>(f, SINE) + row * 32);
    auto *base = at<float>(f, PARTS) + (row * 21 * 8 + h) * 512;
    // V8 publishes every max and mass plus the first thirteen terms.
    // V9 publishes the final eight after their actual FIX completes.
    if (!side || !rotary(b)) {
        wait_intra_block(PIPE_MTE3, WindowDone);
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, StatsReady));
        wait_intra_block(PIPE_MTE3, RearDone);
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, ValuesReady));
    }
    wait_flag_dev(PIPE_MTE2, StatsReady);
    load_vec<float, 21, 16>(stats, 32768, at<float>(f, STATS) + row * 21 * 16);
    loaded();
    Vec<float, 13, 512> front;
    Vec<float, 8, 512> rear;
    constexpr int data = 81920;
    TASSIGN(values, data);
    load_vec<float, 13, 512, 4096>(front, data, base);
    jointFactors<Stats, Sink, Factors>(stats.data(), sink.data(), factors.data(), h);
    wait_flag_dev(PIPE_MTE2, ValuesReady);
    load_vec<float, 8, 512, 4096>(rear, data + 13 * 2048, base + 13 * 4096);
    Vec<int8_t, 1, 512> packed;
    Vec<uint8_t, 1, 64> codes;
    TASSIGN(packed, 40960);
    TASSIGN(codes, 40960 + 512);
    TEXPANDS(codes, uint8_t{0});
    loaded();
    const auto saved = get_ctrl();
    set_ctrl(uint64_t{1} << 50);
    reduce_head<Factors, Values, Trig, decltype(packed), decltype(codes)>(factors.data(), values.data(), c.data(),
                                                                          s.data(), packed.data(), codes.data());
    set_ctrl(saved);
    computed();
    post_line<Delivery::HCopies, Delivery::HStride, Delivery::HRow>(f, Delivery::Head, row * 8 + h, 40960);
    const int own = oa_owner(b) ? Heads : LastHeads;
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, own));
    // V0 signals the first four heads, V1 the last four.
    wait_flag_dev(PIPE_MTE2, side ? LastHeads : Heads);
    set_intra_block(PIPE_MTE2, Encoded);
}
#include "native_output.hpp"

template <int Side> __aicore__ inline void vector_stream(InputRef f, int b, Stage s) {
    const auto start = s.begin();
    receive(f, b, Side, s);
    if constexpr (Side == 0) {
        if (rotary(b)) {
            Ids partner;
            load_vec<int32_t, 1, 64>(partner, Index + 512,
                                     at<int32_t>(f, COMPRESSED_INDICES) + (token(b) * 8 + group(b, 1)) * 64);
        }
        history(f, b);
    } else {
        if (norm(b))
            produce_norm(f, token(b));
        if (update(b))
            produce_window(f, token(b));
    }
    set_ctrl(sbitset1(get_ctrl(), 60));
    insert<0, Side>();
    insert<1, Side>();
    set_intra_block(PIPE_MTE3, Keys);
    if (!Side && hc_owner(b)) {
        set_ctrl(sbitset0(get_ctrl(), 60));
        rotate_pair(f, b);
        set_ctrl(sbitset1(get_ctrl(), 60));
    }
    if constexpr (Side == 0) {
        wait_intra_block(PIPE_MTE2, Cached);
        const int slice = reuse_window_slice(b);
        auto *cache = at<uint8_t>(f, WINDOW);
        if (slice == 0 && token(b))
            gather::window_run(cache, 129, Raw + 34816, token(b));
        else if (slice == 3)
            gather::window_run(cache, 128, Raw + 34816 + 31 * 544, 1);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        insert<2, 0>();
        set_intra_block(PIPE_MTE3, WindowKeys);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    s.end(start, kStageMk1Gather, 0xd5);
    // Each cluster now consumes both K2048 halves. Writers can
    // pre-arrive on the half that does not depend on their output.
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, oa_owner(b) ? LastHeads : Heads));
    if (Side && rotary(b)) {
        // V0 alone owes both score planes in this cluster. Neither
        // vector grant depends on any intermediate from this V1.
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, StatsReady));
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, ValuesReady));
        const auto t = s.begin();
        wait_intra_block(PIPE_MTE2, CoeffInput);
        set_ctrl(sbitset0(get_ctrl(), 60));
        sink::v2_coeff(reinterpret_cast<__gm__ int64_t *>(f.coeff));
        dsb(DSB_DDR);
        set_ctrl(sbitset1(get_ctrl(), 60));
        s.end(t, kStageHcCoeff, 0xd9);
    } else {
        const auto score = s.begin();
        if constexpr (Side == 0) {
            if (rotary(b))
                prob<1, false, false, true>(f, b);
            if (window_tail(b))
                prob<0, true, true>(f, b);
            else
                prob<0, true, false>(f, b);
        }
        prob<Side>(f, b);
        s.end(score, kStageMk1Attend, 0xd6);
    }
    const auto m = s.begin();
    head(f, b, Side);
    s.end(m, kStageMk1Back, 0xd7);
    const auto page = s.begin();
    if constexpr (Side == 0) {
        emit_latent(f, b);
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, PagesReady));
        s.end(page, kStageMk1Back, 0xd8);
        wait_flag_dev(PIPE_MTE2, PagesReady);
    } else {
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, PagesReady));
        collect_pages(f, b);
        s.end(page, kStageMlaFrontV7, 0xde);
    }
    wait_flag_dev(PIPE_MTE2, Side ? Heads : LastHeads);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
}
