// One rank-local WK matrix applies to all eight rows. The archived
// history needs neither the new projection nor the pooled latent.
#pragma once
namespace live {
using namespace ::dsv41;
constexpr int RowReady = 9, IndexReady = 15, WeightFree = 3, WeightReady = 9;
// This generation of V9 ends before joint statistics and C4 before OB.
constexpr int Latent = 9, Projected = 4;
static_assert(Latent == reuse::JointStats && Projected == SourceContract::LocalEvent::ob_group_flag);
constexpr int WeightBytes = 512 * 128 * 2;
static_assert(WeightBytes <= ::dsv41::aux::source_front::QueryUb);
constexpr int InputL1 = 0, WeightL1 = 16 * 512 * 2;
constexpr int IndexUb = 32768, IndexNorm = 16000;
static_assert(kStepRows == 8 && WeightL1 + 512 * 128 * 2 <= SourceContract::l1_bytes);
#ifdef __DAV_CUBE__
__aicore__ __attribute__((noinline)) inline void project(const __gm__ aux::SourceArgs &a) {
    MatNZ<bfloat16_t, 16, 512> x;
    MatNZ<bfloat16_t, 512, 128> w;
    TASSIGN(x, InputL1);
    TASSIGN(w, WeightL1);
    wait_intra_block(PIPE_MTE1, WeightReady + 16);
    TileLeft<bfloat16_t, 16, 256> lo, hi;
    TileRight<bfloat16_t, 256, 128> r;
    Acc<128> sum;
    TASSIGN(lo, 0);
    TASSIGN(hi, 8192);
    TASSIGN(r, 0);
    TASSIGN(sum, 0);
    TEXTRACT(r, w, 0, 0);
    wait_intra_block(PIPE_MTE2, RowReady);
    Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, 8, 512, SLayout::RowMajor> slab;
    TASSIGN(slab, InputL1);
    reuse::ND<bfloat16_t, 8, 512> from(aux::pointer<bfloat16_t>(a.latent));
    TLOAD(slab, from);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    TEXTRACT(lo, x, 0, 0);
    PtoSetWaitFlag<PIPE_MTE1, PIPE_M>();
    TMATMUL(sum, lo, r);
    TEXTRACT(hi, x, 0, 256);
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    TEXTRACT(r, w, 256, 0);
    PtoSetWaitFlag<PIPE_MTE1, PIPE_M>();
    TMATMUL_ACC(sum, sum, hi, r);
    using Rows = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, 8, 128, SLayout::RowMajor, 1024>;
    Rows rows;
    TASSIGN(rows, 0);
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    reuse::ND<float, 8, 128> dst(aux::pointer<float>(a.projected_index));
    TSTORE(dst, rows);
    // Same L0A/B and L1 become the late Q4 score operands.
    PtoSetWaitFlag<PIPE_FIX, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
}
#else
namespace fp4 = ::dsv41::aux::source_pack::prescan;
constexpr int Cos = 15360, Sin = Cos + 128, Gain = Sin + 128;
constexpr int Packed = 16384, Codes = Packed + 256, Scale = Codes + 4 * 512;
static_assert(Scale + 128 <= IndexUb && IndexUb + 8192 <= scan::WideDotsUb);

__aicore__ inline void publish_kv(__gm__ int64_t *p, int row, fp4::Angle &cc, fp4::Angle &ss, bool tie) {
    using Strip = Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 16>;
    Tile<TileType::Vec, uint8_t, 1, 256> payload;
    TASSIGN(payload, Packed);
#pragma clang loop unroll(disable)
    for (int c = 0; c < 4; ++c) {
        fp4::Carrier x;
        fp4::Payload bytes;
        fp4::ScaleWords codes;
        TASSIGN(x, aux::NormalisedUb + c * 256);
        TASSIGN(bytes, Packed + c * 64);
        TASSIGN(codes, Codes + c * 512);
        fp4::encode_vector<16, false, fp4::Payload, true, true>(x.data(), cc.data(), ss.data(), bytes.data(),
                                                                codes.data(), c == 3, tie);
    }
    auto *record = phase2_data<uint8_t>(p, 5) + (p[9] + row) * 320;
    fp4::GlobalRow<uint8_t, 256> dst(record);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(dst, payload);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        Strip scale;
        TASSIGN(scale, Codes + c * 512);
        fp4::GlobalRow<uint8_t, 16> out(record + 256 + 16 * c);
        TSTORE(out, scale);
    }
}

// V1 of cluster zero has a free 128 KiB below its incoming query tile.
// This raw NZ load has no activation dependency.
__aicore__ inline void reserve_weight(const __gm__ aux::SourceArgs &a) {
    auto *packet = aux::pointer<int64_t>(a.index_projection);
    auto *w = reinterpret_cast<__gm__ uint8_t *>(::dsv41::data<bfloat16_t>(packet, 1));
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t *>(0), w, 0, 8, 16384, 0, 0, false, hint, 16384,
                                 16384);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5);
}
__aicore__ inline void install_weight() {
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5);
    wait_intra_block(PIPE_MTE3, WeightFree);
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t *>(WeightL1), reinterpret_cast<__ubuf__ uint8_t *>(0), 0, 8,
                      512, 0, 0);
    set_intra_block(PIPE_MTE3, WeightReady);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
}
constexpr int NormGain = 14336;
static_assert(aux::NormalisedUb + 1024 <= NormGain && NormGain + 1024 <= Cos);
using VectorLine = Tile<TileType::Vec, float, 1, 512>;
using RoundedLine = Tile<TileType::Vec, bfloat16_t, 1, 512>;
__aicore__ inline void prepare(const __gm__ aux::SourceArgs &a, int b) {
    fp4::Angle c, s;
    Tile<TileType::Vec, bfloat16_t, 1, 128> gain;
    RoundedLine w;
    TASSIGN(c, Cos);
    TASSIGN(s, Sin);
    TASSIGN(gain, Gain);
    TASSIGN(w, NormGain);
    ::dsv41::GM<bfloat16_t, 1, 128> from(aux::pointer<bfloat16_t>(a.index_gamma));
    ::dsv41::GM<bfloat16_t, 1, 512> weights(aux::pointer<bfloat16_t>(a.gamma));
    TLOAD(gain, from);
    TLOAD(w, weights);
    fp4::load_angles(aux::pointer<int64_t>(a.publish), b, c, s);
}
__aicore__ inline void pool(const __gm__ aux::SourceArgs &a, int b, int pos) {
    VectorLine x, g, prev, preg;
    RoundedLine w, out;
    TASSIGN(x, 0);
    TASSIGN(g, 4096);
    TASSIGN(prev, 2048);
    TASSIGN(preg, 6144);
    TASSIGN(w, NormGain);
    TASSIGN(out, aux::NormalisedUb);
    auto *v = aux::pointer<float>(a.projected) + b * 512;
    auto *s = aux::pointer<float>(a.gates) + b * 512;
    ::dsv41::GM<float, 1, 512> value(v);
    TLOAD(x, value);
    // indexed_full admits exactly eight live rows. The predecessor
    // of row zero is the committed ring entry, never a future row.
    const bool pair = a.ratio == 2;
    const bool odd = pair && ((pos + b) & 1);
    if (pair) {
        ::dsv41::GM<float, 1, 512> gate(s);
        TLOAD(g, gate);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        if (odd) {
            auto *state = aux::pointer<float>(a.ring) + ((pos - 1) & 7) * 1024;
            ::dsv41::GM<float, 1, 512> pv(b ? v - 512 : state);
            ::dsv41::GM<float, 1, 512> pg(b ? s - 512 : state + 512);
            TLOAD(prev, pv);
            TLOAD(preg, pg);
        }
        auto *state = aux::pointer<float>(a.provisional) + b * 1024;
        ::dsv41::GM<float, 1, 512> journal(state), scores(state + 512);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(journal, x);
        TSTORE(scores, g);
    }
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    if (odd)
        aux::pool_and_normalise_vf<512>(x.data(), prev.data(), g.data(), preg.data(), w.data(), out.data());
    else
        aux::normalise_vf<512>(x.data(), w.data(), out.data());
    ::dsv41::GM<bfloat16_t, 1, 512> latent(aux::pointer<bfloat16_t>(a.latent) + b * 512);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(latent, out);
}
__aicore__ inline void finish(const __gm__ aux::SourceArgs &a, int b, int pos) {
    wait_intra_block(PIPE_MTE2, IndexReady);
    if (a.ratio == 2 && !((pos + b) & 1))
        return;
    Tile<TileType::Vec, bfloat16_t, 1, 128> gain, norm;
    Tile<TileType::Vec, float, 1, 128> x;
    TASSIGN(gain, Gain);
    TASSIGN(norm, IndexNorm);
    TASSIGN(x, IndexUb);
    ::dsv41::GM<float, 1, 128> src(aux::pointer<float>(a.projected_index) + b * 128);
    TLOAD(x, src);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    aux::normalise_vf<128>(x.data(), gain.data(), norm.data());
    fp4::pack_index_row<true, true>(aux::pointer<int64_t>(a.publish), b, IndexNorm, Cos, Sin);
}

// The direct path retains the normalized carrier and the two angles on
// V0[0..7] across the archive sweep. V1 owns the entire late leaf.
__aicore__ inline void flush_row(const __gm__ aux::SourceArgs &a, int b) {
    if (a.ratio == 2 && !((::dsv41::load_device_i32(aux::pointer<int32_t>(a.request)) + b) & 1))
        return;
    fp4::Angle cc, ss;
    TASSIGN(cc, Cos);
    TASSIGN(ss, Sin);
    publish_kv(aux::pointer<int64_t>(a.publish), b, cc, ss, a.ratio == 1);
}
#endif

__aicore__ inline void emit(const __gm__ aux::SourceArgs &a, int b) {
#ifdef __DAV_CUBE__
    if (!b)
        project(a);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, Projected));
    if (b < kStepRows) {
        wait_flag_dev(PIPE_FIX, Projected);
        set_intra_block(PIPE_FIX, IndexReady);
    }
#else
    const bool writer = !get_subblockid() && b < kStepRows;
    const int pos = writer ? ::dsv41::load_device_i32(aux::pointer<int32_t>(a.request)) : 0;
    if (writer)
        pool(a, b, pos);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, Latent));
    if (writer) {
        if (!b) {
            wait_flag_dev(PIPE_MTE3, Latent);
            set_intra_block(PIPE_MTE3, RowReady);
        }
        finish(a, b, pos);
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
    } else if (!b)
        install_weight();
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, scan::SourceLiveIndexReady));
#endif
}
} // namespace live
