#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
#ifdef __DAV_VEC__
namespace online {
using namespace ::dsv41;
namespace merge = ::mk1_stage_merge;
using Row = Tile<TileType::Vec, float, 1, 512>;
constexpr int W = SourceContract::UB::online_base;
constexpr int WStats = SourceContract::UB::online_stats_base;
constexpr int WSum = SourceContract::UB::online_sum_base;
constexpr int WState = SourceContract::UB::online_state_base;
constexpr int SSum = SourceContract::UB::online_small_sum_base;
constexpr int SBank = SourceContract::UB::online_bank_base;
static_assert(WStats + 5 * 64 <= WSum && WSum + 2048 == WState && WState + 256 <= SourceContract::ub_bytes);
static_assert(SSum + 2048 == SBank && SBank + 4 * 4 * 2048 <= W);
using State = Tile<TileType::Vec, float, 1, 64>;

// State[0:2] = peak, exponential mass. State[8:] holds one coefficient
// per original part. Empty parts contribute exactly zero before any exp.
template <int Parts>
__tf__ __aicore__ inline void factors(StatTile::TileDType __in__ input, State::TileDType __out__ output) {
    auto *stats = (__ubuf__ float *)__cce_get_tile_ptr(input);
    auto *state = (__ubuf__ float *)__cce_get_tile_ptr(output);
    __VEC_SCOPE__ {
        uint32_t n = Parts;
        const auto used = plt_b32(n, POST_UPDATE);
        const auto one = pset_b32(PAT_VL1);
        RegTensor<uint32_t> index;
        vci((vector_s32 &)index, 0, INC_ORDER);
        vshls(index, index, 4u, used, MODE_ZEROING);
        RegTensor<float> peak, mass, empty, mx, coeff;
        vgather2(peak, stats, index, used);
        vadds(index, index, 1u, used, MODE_ZEROING);
        vgather2(mass, stats, index, used);
        MaskReg live;
        vcmps_gt(live, mass, 0.0f, used);
        vbr(empty, -3.402823466e38f);
        vsel(peak, peak, empty, live);
        vcmax(mx, peak, used, MODE_ZEROING);
        vsts(mx, state, 0, ONEPT_B32, one);
        vdup(mx, mx, used, POS_LOWEST, MODE_ZEROING);
        vsub(coeff, peak, mx, live, MODE_ZEROING);
        vexp(coeff, coeff, live, MODE_ZEROING);
        vsts(coeff, state, 8, NORM_B32, used);
        vmul(mass, mass, coeff, live, MODE_ZEROING);
        vcadd(mass, mass, used, MODE_ZEROING);
        vsts(mass, state, 1, ONEPT_B32, one);
    }
}

template <int Count, bool Resume>
__tf__ __aicore__ inline void accumulate(Row::TileDType __in__ src, State::TileDType __in__ weights,
                                         Row::TileDType result, uint16_t start) {
    auto *input = (__ubuf__ float *)__cce_get_tile_ptr(src);
    auto *state = (__ubuf__ float *)__cce_get_tile_ptr(weights);
    auto *out = (__ubuf__ float *)__cce_get_tile_ptr(result);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        RegTensor<float> sums[8];
        mem_bar(VST_VLD);
#pragma unroll
        for (uint16_t v = 0; v < 8; ++v) {
            if constexpr (Resume)
                vlds(sums[v], out, v * 64, NORM);
            else
                vbr(sums[v], 0.f);
        }
        for (uint16_t i = 0; i < Count; ++i) {
            RegTensor<float> coeff;
            MaskReg live;
            vlds(coeff, state, 8 + start + i, BRC_B32);
            vcmps_gt(live, coeff, 0.f, all);
#pragma unroll
            for (uint16_t v = 0; v < 8; ++v) {
                RegTensor<float> x;
                vlds(x, input, i * 512 + v * 64, NORM);
                vmul(x, x, coeff, live, MODE_ZEROING);
                vadd(sums[v], sums[v], x, all, MODE_ZEROING);
            }
        }
#pragma unroll
        for (uint16_t v = 0; v < 8; ++v)
            vsts(sums[v], out, v * 64, NORM_B32, all);
    }
}

__tf__ __aicore__ inline void combine(State::TileDType __in__ w, State::TileDType __in__ s,
                                      Row::TileDType __in__ wn, Row::TileDType __in__ sn,
                                      merge::WideRow::TileDType __out__ dst, float sink) {
    auto *a = (__ubuf__ float *)__cce_get_tile_ptr(w);
    auto *b = (__ubuf__ float *)__cce_get_tile_ptr(s);
    auto *p = (__ubuf__ float *)__cce_get_tile_ptr(wn);
    auto *q = (__ubuf__ float *)__cce_get_tile_ptr(sn);
    auto *out = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        RegTensor<float> m, n, x, y, g, z, inv;
        mem_bar(VST_VLD);
        vlds(m, a, 0, BRC_B32);
        vlds(n, b, 0, BRC_B32);
        vlds(x, a, 1, BRC_B32);
        vlds(y, b, 1, BRC_B32);
        vmax(g, m, n, all, MODE_ZEROING);
        vmaxs(g, g, sink, all, MODE_ZEROING);
        vbr(z, sink);
        vsub(z, z, g, all, MODE_ZEROING);
        vexp(z, z, all, MODE_ZEROING);
        MaskReg live_w, live_s;
        vcmps_gt(live_w, x, 0.f, all);
        vcmps_gt(live_s, y, 0.f, all);
        vsub(m, m, g, live_w, MODE_ZEROING);
        vsub(n, n, g, live_s, MODE_ZEROING);
        vexp(m, m, live_w, MODE_ZEROING);
        vexp(n, n, live_s, MODE_ZEROING);
        vmul(x, x, m, live_w, MODE_ZEROING);
        vmul(y, y, n, live_s, MODE_ZEROING);
        vadd(z, z, x, all, MODE_ZEROING);
        vadd(z, z, y, all, MODE_ZEROING);
        vbr(inv, 1.f);
        vdiv(inv, inv, z, all, MODE_ZEROING);
        for (uint16_t i = 0; i < 512; i += 64) {
            RegTensor<float> u, v;
            RegTensor<bfloat16_t> bf;
            vlds(u, p, i, NORM);
            vlds(v, q, i, NORM);
            vmul(u, u, m, live_w, MODE_ZEROING);
            vmul(v, v, n, live_s, MODE_ZEROING);
            vadd(u, u, v, all, MODE_ZEROING);
            vmul(u, u, inv, all, MODE_ZEROING);
            vcvt(bf, u, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(bf, out, i, PK_B32, all);
        }
    }
}

__aicore__ inline void prefetch(mk1::StageArgs a, int row, int h) {
    const int win = row * 40 + h, folded = 320 + row * 16 + h;
    auto *src = mk1::data<float>(a, 7);
    merge::load_stats_at(mk1::data<float>(a, 8) + win * 16, 5, 128, WStats);
    load_numerators<512>(src + folded * 512, 1, 4096, W);
    load_numerators<512>(src + (win + 8) * 512, 3, 4096, W + 2048);
    load_numerators<512>(src + (folded + 8) * 512, 1, 4096, W + 4 * 2048);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
}

__aicore__ __attribute__((noinline)) inline void window() {
    StatTile stats;
    Row x, n;
    State state;
    TASSIGN(stats, WStats);
    TASSIGN(x, W);
    TASSIGN(n, WSum);
    TASSIGN(state, WState);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    factors<5>(stats.data(), state.data());
    accumulate<5, false>(x.data(), state.data(), n.data(), 0);
}

// Launch both gathers before prefetching W. Give the first P and the
// second TINSERT priority over the independent five-part reduction.
template <int Lane>
__aicore__ inline void sparse(mk1::StageArgs a, int b, TargetTrace &trace, uint16_t layer) {
    const int row = b / 4, head = 2 * (b % 4) + Lane;
    const int part = b % 4 + 4 * Lane;
    const int first = (row * 16 + part) * 8;
    const attend::PartitionArguments<true> view{a, false};
    const auto key = trace.begin();
    const bool left = issue_key_load<true, 0>(view, row, part);
    decode_key<true, 0>(left);
    insert_key<Lane, 0>(true);
    const bool right = issue_key_load<true, 1>(view, row, part + 8);
    prefetch(a, row, head);
    decode_key<true, 1>(right);
    emit_softmax_and_stats<Lane, 8, 0>(view, first, left);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    wait_intra_block(PIPE_MTE3, GatherFree + Lane);
    insert_key<Lane, 1>(true);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    trace.end(key, kStageMk1Attend, layer, 0x63);
    const auto start = trace.begin();
    window();
    emit_softmax_and_stats<Lane, 8, 1>(view, first + 64, right);
    wait_intra_block(PIPE_MTE3, GatherFree + Lane);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
    trace.end(start, kStageMk1Attend, layer, 0x64);
}

__aicore__ __attribute__((noinline)) inline void finish(mk1::StageArgs a, int worker,
                                                        __gm__ uint8_t *scales) {
    const int row = worker / 8, head = worker % 8, part = row * 128 + head;
    State w, s;
    StatTile stats;
    Row wn, sn;
    merge::AngleRow cos, sin;
    merge::WideRow bf;
    merge::WidePayload packed;
    merge::ScaleRow codes;
    TASSIGN(stats, 0);
    TASSIGN(s, SourceContract::UB::online_state_scratch);
    TASSIGN(cos, SourceContract::UB::online_cos_scratch);
    TASSIGN(sin, SourceContract::UB::online_sin_scratch);
    TASSIGN(bf, SourceContract::UB::online_bf_scratch);
    TASSIGN(packed, SourceContract::UB::online_payload_scratch);
    TASSIGN(codes, SourceContract::UB::online_codes_scratch);
    TASSIGN(sn, SSum);
    TASSIGN(w, WState);
    TASSIGN(wn, WSum);
    auto *src = mk1::data<float>(a, 2) + part * 512;
    const float sink = mk1::data<float>(a, 4)[head];
    load_attention_stats(mk1::data<float>(a, 3) + part * 16, 16, 128, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    ::dsv41::GlobalRow<float, 32> ct(mk1::data<float>(a, 5) + row * 32),
        st(mk1::data<float>(a, 6) + row * 32);
    TLOAD(cos, ct);
    TLOAD(sin, st);
    // Issue all four 8 KiB numerator banks back-to-back into disjoint UB slots
    // [26624..59392) so MTE2 streams continuously without V->MTE2 stalls.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        load_numerators<512>(src + i * 4 * 4096, 4, 4096,
                             SBank + i * SourceContract::UB::online_bank_stride);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + i));
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    factors<16>(stats.data(), s.data());
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; ++i) {
        Row x;
        TASSIGN(x, SBank + i * SourceContract::UB::online_bank_stride);
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + i));
        if (!i)
            accumulate<4, false>(x.data(), s.data(), sn.data(), 0);
        else
            accumulate<4, true>(x.data(), s.data(), sn.data(), i * 4);
    }
    combine(w.data(), s.data(), wn.data(), sn.data(), bf.data(), sink);
    merge::encode_head(bf.data(), cos.data(), sin.data(), packed.data(), codes.data());
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    ::dsv41::GlobalRow<F, 512> output(merge::head_payload(mk1::data<F>(a, 8), head, row, 4096));
    ::dsv41::GlobalRow<uint8_t, 32> scale(scales + (head * 16 + row) * 32);
    TSTORE(output, packed);
    TSTORE(scale, codes);
}
} // namespace online
#endif
