// Included in source_mla::split, Cube side. X occupies the prefix of
// the main query and the first raw products release the index query.
#pragma once
namespace first {
constexpr int Sx = M * 5120, Sw = linear::A + 327680;
static_assert(Sx + 2560 <= linear::Last && Sw + 10240 == 524288);

template <int Start, int Width, int Offset> __aicore__ inline void admit(reuse::Mat<16, 5120> &x) {
    TileLeft<F, M, Width> a;
    reuse::ScaleA<Width> sc;
    TASSIGN(a, Offset);
    TASSIGN(sc, Sx + Start / 2);
    TEXTRACT(a, x, 0, Start);
    reuse::stage_left_scales<Width, 512, Offset / 16>(sc);
}

__aicore__ inline void project(StageArgs args, const linear::Bank &w, bool fresh,
                               const ::resident::MlaFrontProbe &probe) {
    auto *input = mk1::data<F>(args, 0);
    auto *scale = mk1::data<S>(args, 1);
    reuse::Mat<16, 5120> x;
    reuse::ScaleA<5120> sx;
    reuse::Packed<5120, 64> weight;
    reuse::ScaleB<5120, 64> sw;
    TASSIGN(weight, linear::A);
    TASSIGN(sw, Sw);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    reuse::stage_rhs<5120, 512, 64, linear::A, Sw>();
    wait_flag_dev(PIPE_MTE2, Q);
    if (fresh) {
        TASSIGN(x, 0);
        TASSIGN(sx, Sx);
        reuse::ND<F, 16, 5120> raw(input);
        reuse::Scale<16, 160, Layout::MX_A_ZZ> codes(scale);
        TLOAD(x, raw);
        TLOAD(sx, codes);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    } else {
        reuse::load_activation<5120, 0, Sx, 8>(x, sx, input, scale);
    }
    Acc<64> sum;
    TASSIGN(sum, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    admit<0, 1024, 0>(x);
#pragma clang loop unroll(disable)
    for (int i = 0; i < 10; ++i) {
        const int bank = i & 1;
        const auto ev = static_cast<event_t>(bank);
        if (i >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        if (i == 2) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            admit<1024, 2048, 32768>(x);
        }
        if (i == 6)
            admit<3072, 2048, 0>(x);
        const int offset = (i < 2 ? i : i < 6 ? i + 2 : i - 6) * 8192;
        TileLeft<F, M, 512> a;
        TileLeftScale<S, M, 16> sa;
        TileRight<F, 512, 64> b;
        TileRightScale<S, 16, 64> sb;
        TASSIGN(a, offset);
        TASSIGN(sa, GetScaleAddr(a.data()));
        TASSIGN(b, bank * 32768);
        TASSIGN(sb, GetScaleAddr(b.data()));
        if (i >= 2) {
            TEXTRACT(b, weight, i * 512, 0);
            TEXTRACT(sb, sw, i * 16, 0);
        }
        if (i == 4)
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        if (i == 6)
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (i == 0)
            TMATMUL_MX(sum, a, sa, b, sb);
        else
            TMATMUL_MX(sum, sum, a, sa, b, sb);
        if (i + 2 < 10)
            set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    // Issue on the MTE2 queue at the two independent last readers.
    const auto start = probe.begin();
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    reuse::raw_panel<linear::Plan::qb>(w.index(), linear::Index);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    reuse::raw_panel<linear::Last>(w.main(), linear::Query);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    probe.end(start, 0xa0);
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    using Live = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 1024>;
    Live active;
    TASSIGN(active, 0);
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    if (w.b < 8) {
        reuse::ND<bfloat16_t, 8, 64, 512> dest(mk1::data<bfloat16_t>(args, 7) + w.b * 64);
        TSTORE(dest, active);
    } else {
        reuse::ND<bfloat16_t, 8, 64, 1280> dest(mk1::data<bfloat16_t>(args, 6) + (w.b - 8) * 64);
        TSTORE(dest, active);
    }
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
}
} // namespace first
