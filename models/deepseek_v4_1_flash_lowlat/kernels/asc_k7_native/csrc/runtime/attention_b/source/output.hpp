// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
#ifdef __DAV_CUBE__
// Indexed Source uses the Reuse tile format, but has one independent
// V8/L14 input and one C10 latent release. Reuse retains its two groups.
namespace dsv41_k7::runtime::reuse {


// V8 and C10 publish complete inputs. A single MTE2 event covers
// payload and scales. Their two weight banks are already in L0B.
template <int K>
__aicore__ inline void load_inputs(Mat<16, K> &x, ScaleA<K> &sx, __gm__ F8 *src, __gm__ E8 *codes) {
    static_assert(K == 4096 || K == 1024);
    TASSIGN(x, ACT_BASE);
    TASSIGN(sx, SACT_BASE);
    Tile<TileType::Mat, F8, 16, K, BLayout::ColMajor, 8, K, SLayout::RowMajor, 512> live;
    TASSIGN(live, ACT_BASE);
    ND<F8, 8, K> gm(src);
    TLOAD(live, gm);
    if constexpr (K == 4096) {
        constexpr uint64_t nz = (8ULL << 48) | (8ULL << 32) | (1ULL << 16) | 8;
        set_mte2_nz_para(nz);
        copy_gm_to_cbuf_multi_dn2nz(reinterpret_cast<__cbuf__ uint16_t *>(SACT_BASE),
                                    reinterpret_cast<__gm__ uint16_t *>(codes), 0, 64,
                                    static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim), 8, 16, 1024, false);
    } else {
        Tile<TileType::Mat, uint8_t, 1, 1024, BLayout::RowMajor, 1, 1024, SLayout::NoneBox> lines;
        TASSIGN(lines, SACT_BASE);
        ND<uint8_t, 1, 1024> bytes(reinterpret_cast<__gm__ uint8_t *>(codes));
        TLOAD(lines, bytes);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
}

__aicore__ inline void emit_source_ob(Mat<16, 1024> &x, ScaleA<1024> &sx, __gm__ BF *dst, bool oa) {
    constexpr int N = kReuseObWidth;
    Packed<1024, N> w;
    ScaleB<1024, N> sw;
    TASSIGN(w, oa ? WOB_BASE_LO : WOB_BASE_HI);
    TASSIGN(sw, oa ? SWB_BASE_LO : SWB_BASE_HI);
    Acc<N> acc;
    project<1024, 128, N, true>(x, sx, w, sw, acc);
    using Live = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    Live live;
    TASSIGN(live, 0);
    ND<BF, 8, N, 5120> out(dst);
    TSTORE(out, live);
}

__aicore__ __attribute__((noinline, section(".text.hot.source_back"))) inline void source_back(Args args, int block, __gm__ BF *wire,
                                                                                Probe probe) {
    const bool low = oa_owner(block);
    if (!low) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, LatentLow));
    // The PV epilogue released all L0B slots. MTE2 has already
    // queued these weights before the attention computation.
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    if (oa_owner(block))
        stage_rhs<4096, 512, 64, WOA_BASE, SWA_BASE>();
    else
        OutputTile<WOB_BASE_HI>::stage();
    // The last K/V extract, not the merge, releases the common high
    // bank. Overlap WOB with the local reduction and any remaining PV FIX.
    if (oa_owner(block)) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        OutputTile<WOB_BASE_LO>::preload(args, reuse_ob_column(block));
    }
    if (low) {
        const auto oa = probe.start();
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        // V8 already covers all 64 heads. Only the OA readers
        // receive L14, and only the activation queue waits on it.
        wait_intra_block(PIPE_MTE2, MergeReady);
        load_inputs<4096>(x, sx, data<F8>(args, PAYLOAD), data<E8>(args, SCALES));
        Packed<4096, 64> w;
        ScaleB<4096, 64> sw;
        TASSIGN(w, WOA_BASE);
        TASSIGN(sw, SWA_BASE);
        Acc<64> acc;
        project<4096, 512, 64, true>(x, sx, w, sw, acc);
        using Live = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, 8, 128, SLayout::RowMajor, 1024>;
        Live live;
        TASSIGN(live, 0);
        {
            OAPipe pipe(nullptr, 0, 0);
            TPUSH<OAPipe, Live, ONE>(pipe, live);
        }
        probe.end(oa, kStageMk1Back, 0x71);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        OutputTile<WOB_BASE_LO>::stage();
        wait_intra_block(PIPE_FIX, LatentReady);
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, LatentLow));
    }
    const auto ob = probe.start();
    Mat<16, 1024> x;
    ScaleA<1024> sx;
    wait_flag_dev(PIPE_MTE2, LatentLow);
    load_inputs<1024>(x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B));
    auto* dst=wire+reuse_ob_column(block);
    emit_source_ob(x, sx, dst, low);
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
    probe.end(ob, kStageMk1Back, 0x64);
}
} // namespace dsv41_k7::runtime::reuse
#endif
