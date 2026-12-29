// Included inside source_mla::split on Cube.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
namespace joint {
namespace f = ::dsv41::aux::source_front;
constexpr int Step = 256;
constexpr int Count = tree::Width / Step;
static_assert(Count == 5 && QbTile == 128 && f::HeadWidth == QbTile);
static_assert(M * QbTile * sizeof(float) == 8192 && 2 * 8192 == compression::AccBase);
static_assert(linear::Input == 2 * linear::Plan::qb);
static_assert(2 * Step * QbTile == 65536 && M * tree::Width <= 65536);
using Payload = TileRight<F, Step, QbTile>;
using Codes = TileRightScale<S, Step / Group, QbTile>;

template <int I> __aicore__ inline void rhs() {
    constexpr int k = I % Count;
    constexpr int slot = I < Count ? linear::Index : linear::Query;
    using Right = reuse::Packed<1280, 128>;
    using Scales = reuse::ScaleB<1280, 128>;
    Right packed;
    Scales scale;
    Payload b;
    Codes bs;
    TASSIGN(packed, slot);
    TASSIGN(scale, slot + 163840);
    TASSIGN(b, (I & 1) * L0SlotBytes);
    TASSIGN(bs, GetScaleAddr(b.data()));
    TEXTRACT(b, packed, k * Step, 0);
    TEXTRACT(bs, scale, k * Step / Group, 0);
}

// Both products keep the same K order. Only the right-hand ring rotates
// across the boundary. The second accumulator can start before index FIX.
template <int I> __aicore__ inline void product(Acc<QbTile> &acc) {
    constexpr int k = I % Count;
    TileLeft<F, M, Step> a;
    TileLeftScale<S, M, Step / Group> as;
    Payload b;
    Codes bs;
    TASSIGN(a, k * M * Step);
    TASSIGN(as, GetScaleAddr(a.data()));
    TASSIGN(b, (I & 1) * L0SlotBytes);
    TASSIGN(bs, GetScaleAddr(b.data()));
    if constexpr (I >= 2) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(I & 1));
        rhs<I>();
    }
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(I & 1));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(I & 1));
    if constexpr (k == 0)
        TMATMUL_MX(acc, a, as, b, bs);
    else
        TMATMUL_MX(acc, acc, a, as, b, bs);
    if constexpr (I + 2 < 2 * Count)
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(I & 1));
}

__aicore__ __attribute__((noinline, section(".text.hot.source_dual"))) inline void
project(StageArgs a, int b, const __gm__ aux::SourceArgs &src, const ::resident::MlaFrontProbe &probe,
        const Overlap &o) {
    auto *x = mk1::data<F>(a, 11);
    auto *sx = mk1::data<S>(a, 12);
    const auto start = probe.begin();
    // The two weight DMAs have independent release edges. Begin
    // extracting the index RHS without stalling for the main query.
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    rhs<0>();
    rhs<1>();
    wait_flag_dev(PIPE_MTE2, QbInputGroup);
    reuse::Mat<16, 1280> input;
    reuse::ScaleA<1280> scale;
    reuse::load_activation<1280, linear::Input, linear::Input + 20480, 8>(input, scale, x, sx);
    TileLeft<F, M, tree::Width> left;
    TASSIGN(left, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TEXTRACT(left, input, 0, 0);
    reuse::stage_left_scales<tree::Width, Step>(scale);
    if (!src.reindex) {
        // The normalized query remains in L0A for both products.
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
        compression::activation(compression::latent(src, b));
    } else {
        archived::install(src, b, true, o);
    }
    Acc<QbTile> index, main;
    TASSIGN(index, 8192);
    TASSIGN(main, 0);
    product<0>(index);
    product<1>(index);
    product<2>(index);
    product<3>(index);
    product<4>(index);
    using Receipt = Tile<TileType::Vec, float, M, QbTile>;
    Receipt receipt;
    TASSIGN(receipt, f::QueryUb);
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    TMOV<STPhase::Unspecified, Receipt, Acc<QbTile>, AccToVecMode::SingleModeVec1, ReluPreMode::NoRelu>(receipt, index);
    set_intra_block(PIPE_FIX, f::QueryReceived + 16);
    probe.end(start, 0xa1);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    product<5>(main);
    product<6>(main);
    product<7>(main);
    product<8>(main);
    product<9>(main);
    if (!src.reindex) {
        // All index and main reads now live in L0. The common
        // L1 prefix is free for the contiguous compressor operand.
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
        const auto panel = compression::latent(src, b);
        if (src.ratio == 2)
            compression::right<32>(panel);
        else
            compression::right<16>(panel);
    }
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    if ((b & 3) == 3) {
        RopePanel panel;
        TASSIGN(panel, RopePanelUb);
        PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
        TEXTRACT<RopePanel, Acc<QbTile>, AccToVecMode::SingleModeVec0>(panel, main, 0, 0);
        set_intra_block(PIPE_FIX, LocalRopeReady);
    } else {
        publish<QbTile>(main, mk1::data<bfloat16_t>(a, 15) + b * QbTile, QbWidth);
    }
}
} // namespace joint
