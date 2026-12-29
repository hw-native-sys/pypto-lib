#pragma once

// Cube-side QKV and output projection helpers. Included inside reuse namespace.
#if defined(__DAV_CUBE__)
template <int R, int C, Layout L> using Scale = GlobalTensor<E8, TileShape2D<E8, R, C, L>, BaseShape2D<E8, R, C, L>, L>;
template <int R, int C> using Mat = Tile<TileType::Mat, F8, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template <int K>
using ScaleA = Tile<TileType::Mat, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32>;
template <int K, int N>
using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
template <int N> using Acc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 16, N, SLayout::RowMajor, 1024>;

// v21 supplies native K32/N16 L0B cartridges. A raw contiguous load
// preserves the fractals and avoids transposing B on every extraction.
template <int K, int N> using Packed = Tile<TileType::Mat, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512>;
template <int K, int Base = ACT_BASE, int ScaleBase = SACT_BASE, int LiveRows = 16>
__aicore__ inline void load_activation(Mat<16, K> &a, ScaleA<K> &sa, __gm__ F8 *x, __gm__ E8 *scales) {
    TASSIGN(a, Base);
    TASSIGN(sa, ScaleBase);
    // The fused paths use at most eight rows. Retain the 16-row NZ pitch
    // expected by TEXTRACT and the original group-32 scale layout.
    Tile<TileType::Mat, F8, 16, K, BLayout::ColMajor, LiveRows, K, SLayout::RowMajor, 512> live;
    TASSIGN(live, Base);
    ND<F8, LiveRows, K> gx(x);
    // Each pair of clusters consumes the same two records. Reverse
    // their DMA issue order on the odd cluster, with one shared credit.
    const bool scales_first = (get_block_idx() & 1) != 0;
    if constexpr (K == 5120) {
        // Only the first two products need the leading K1024. Preserve
        // the 16-row NZ pitch across the two independently issued DMAs.
        Tile<TileType::Mat, F8, 16, 1024, BLayout::ColMajor, LiveRows, 1024, SLayout::RowMajor, 512> lead;
        Tile<TileType::Mat, F8, 16, 4096, BLayout::ColMajor, LiveRows, 4096, SLayout::RowMajor, 512> rest;
        TASSIGN(lead, Base);
        TASSIGN(rest, Base + 16 * 1024);
        ND<F8, LiveRows, 1024, K> x0(x);
        ND<F8, LiveRows, 4096, K> x1(x + 1024);
        if (!scales_first) TLOAD(lead, x0);
        hc_scale::full(scales, ScaleBase);
        if (scales_first) TLOAD(lead, x0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        TLOAD(rest, x1);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    } else {
        if (!scales_first) TLOAD(live, gx);
        static_assert(K == 1280);
        // Eight 64 B rows in GM, each with twenty live b16 pairs.
        // MTE2 converts directly to the 16-row MX_A_ZZ scale pitch.
        constexpr uint64_t pairs = K / 64;
        set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
        A5LoadOp<>::template TLoadCubeInstr<Layout::DN>(
            reinterpret_cast<__cbuf__ uint16_t *>(ScaleBase),
            reinterpret_cast<__gm__ uint16_t *>(scales), 64, pairs, 8, 512);
        if (scales_first) TLOAD(live, gx);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    }
}

template<int Bytes>
__aicore__ inline void raw_panel(__gm__ F8* src,int base) {
    Tile<TileType::Mat,uint8_t,1,Bytes,BLayout::RowMajor,1,Bytes,SLayout::NoneBox> tile;
    TASSIGN(tile,base);
    ND<uint8_t,1,Bytes> input(reinterpret_cast<__gm__ uint8_t*>(src));
    TLOAD<TLoadL2Hint::NotAllocKeep>(tile,input);
}

// Last W2 extract releases L1 before H1. Prime every constant operand
// fitting above the activation bank. Stream the whole QB panel on retirement.
constexpr int QaBytes = ReuseMlaContract::qa_panel_bytes;
__aicore__ inline __gm__ F8* qa_panel(Args args,int id) {
    return data<F8>(args,id<20?WQA:WKV)+(id<20?id:id-20)*QaBytes;
}
__aicore__ inline void prime_qa(Args args,int id) {
    raw_panel<QaBytes>(qa_panel(args,id),0);
    ScaleB<5120,64> sw;
    TASSIGN(sw,QaBytes);
    Scale<160,64,Layout::MX_B_NN> src(data<E8>(args,id<20?SQA:SKV)+(id<20?id:id-20)*10240);
    TLOAD<TLoadL2Hint::NotAllocKeep>(sw,src);
}

__aicore__ inline void prime_qb(Args args, int block) {
    const int col = qb_column(block);
    if (hc_helper(block))
        load_hc_weight(data<float>(args, FUNCTION), helper_part(block), HelperWeight);
    ScaleB<1280,128> scales;
    TASSIGN(scales, QbScale);
    Scale<40,128,Layout::MX_B_NN> src(data<E8>(args,SQB) + col * 40);
    TLOAD<TLoadL2Hint::NotAllocKeep>(scales,src);
}

// The output projections have two 32 KiB banks. Their weights are
// ready before the cross-cluster activation. Keep the exact K order and
// the original MX addresses while moving the first two B reads forward.
template <int FullK, int K, int N, int Weight, int Scales> __aicore__ inline void stage_rhs() {
    static_assert(2 * K * N <= 65536 && 2 * (K * N / 16) <= 4096);
    Packed<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, Weight);
    TASSIGN(sw, Scales);
    for (int i = 0; i < 2; ++i) {
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        TASSIGN(b, i * K * N);
        TASSIGN(sb, i * K * N / 16);
        TEXTRACT(b, w, i * K, 0);
        TEXTRACT(sb, sw, i * (K / 32), 0);
    }
}

// Interpret padded K64 records as rows of two 32-byte blocks.
// MTE1 gathers the live column directly into the packed L0A scale bank.
template<int K, class ScaleDst, class ScaleSrc>
__tf__ PTO_INTERNAL void latent_scales(ScaleDst &dst, ScaleSrc &src, uint16_t group) {
    auto *base = (__cbuf__ void *)__cce_get_tile_ptr(src.data());
    const auto output = (uint64_t)__cce_get_tile_ptr(dst.data());
    load_cbuf_to_ca_mx(output, base, group, 0, K / 64, 1, 2, 1);
}

// The resident left operands use a padded scale bank. The exponent
// row for a K-fragment occupies K/2 bytes at the fragment address / 16.
template<int FullK, int K, int Offset = 0, class ScaleSrc>
__tf__ PTO_INTERNAL void stage_left_scales(ScaleSrc &src) {
    static_assert(FullK <= 4096 && FullK % K == 0 && K % 64 == 0);
    auto *base = (__cbuf__ void *)__cce_get_tile_ptr(src.data());
    load_cbuf_to_ca_mx(Offset, base, 0, 0, FullK / K, K / 64, K / 64, K / 32);
}

#include "attention_b/grouped.hpp"

// Three left batches replace ten per-step payload/scale extracts.
// At step 6 the bank-0 M credit covers step 4, after the last reader
// of both slots in the first batch. Each source K64 pair occupies 32 B.
template<int Start, int Width, int Base>
__aicore__ inline void qa_left(Mat<16,5120> &x) {
    static_assert(16 * Width + Base <= 65536 && Start + Width <= 5120);
    Tile<TileType::Left, F8, 16, Width, BLayout::ColMajor, 16, Width, SLayout::RowMajor, 512> a;
    ScaleA<Width> scales;
    TASSIGN(a, Base);
    TASSIGN(scales, 5120 * 64 + 160 * 64 + 16 * 5120 + Start / 2);
    TEXTRACT(a, x, 0, Start);
    stage_left_scales<Width, 512, Base / 16>(scales);
}

// L0 MX scale addresses track the operand addresses divided by 16.
template <int FullK, int K, int N, bool SingleInput = false>
__aicore__ inline void project(Mat<16, FullK> &x, ScaleA<FullK> &sx, Packed<FullK, N> &w, ScaleB<FullK, N> &sw,
                               Acc<N> &acc) {
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    // All four projections prefill both B banks ahead of activation.
    constexpr int Banks = 2;
    static_assert(FullK % K == 0 && K % 64 == 0);
    static_assert(Banks * A_BYTES <= 65536 && Banks * B_BYTES <= 65536);
    static_assert(Banks * (A_BYTES / 16) <= 4096 && Banks * (B_BYTES / 16) <= 4096);
    static_assert(16 * N * sizeof(float) <= 256 * 1024);
    TASSIGN(acc, 0);
    Acc<N> high;
    if constexpr (FullK == 4096) {
        static_assert(K == 512 && N == 64);
        // v21 O-A resets the MX accumulator at K2048. Consecutive
        // N64 slots form a single N128 FIX source for the two sums.
        TASSIGN(high, 16 * N * sizeof(float));
    }
    constexpr bool resident = FullK <= 4096;
    constexpr bool grouped = !SingleInput && (FullK == 4096 || FullK == 1024);
    if constexpr (grouped) {
        extract_group<FullK, 0>();
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        if constexpr (resident) {
            Tile<TileType::Left, F8, 16, FullK, BLayout::ColMajor, 16, FullK, SLayout::RowMajor, 512> all;
            TASSIGN(all, 0);
            TEXTRACT(all, x, 0, 0);
            if constexpr (FullK != 1024) stage_left_scales<FullK, K>(sx);
        }
    }
    for (int step = 0; step < FullK / K; ++step) {
        if constexpr (grouped)
            if (step == FullK / (2*K)) extract_group<FullK, 1>();
        int bank = step % Banks;
        auto flag = static_cast<event_t>(bank);
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        const int left = (resident ? step : step < 2 ? step : step < 6 ? step + 2 : step - 6) * A_BYTES;
        TASSIGN(a, left);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, left / 16);
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= Banks)
            wait_flag(PIPE_M, PIPE_MTE1, flag);
        if constexpr (!resident) {
            static_assert(FullK == 5120 && K == 512);
            if (step == 0) qa_left<0, 1024, 0>(x);
            if (step == 2) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                qa_left<1024, 2048, 32768>(x);
            }
            if (step == 6) qa_left<3072, 2048, 0>(x);
        }
        if constexpr (FullK == 1024)
            latent_scales<K>(sa, sx, step * (K / 64));
        if (step >= Banks) {
            TEXTRACT(b, w, step * K, 0);
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        if constexpr (FullK == 5120) {
            if (step == 4) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            if (step == 6) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        }
        set_flag(PIPE_MTE1, PIPE_M, flag);
        wait_flag(PIPE_MTE1, PIPE_M, flag);
        if constexpr (FullK == 4096) {
            if (step == 0) TMATMUL_MX(acc, a, sa, b, sb);
            else if (step < 4) TMATMUL_MX(acc, acc, a, sa, b, sb);
            else if (step == 4) TMATMUL_MX(high, a, sa, b, sb);
            else TMATMUL_MX(high, high, a, sa, b, sb);
        } else if (step == 0) {
            TMATMUL_MX(acc, a, sa, b, sb);
        } else {
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        }
        if (step + Banks < FullK / K)
            set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
}

#endif
#if defined(__DAV_CUBE__)
constexpr int QKV_X_BASE = 337920;
constexpr int QB_X_BASE = 172032;
static_assert(QbBody <= QB_X_BASE);
static_assert(5120 * 64 + 160 * 64 == QKV_X_BASE && QKV_X_BASE + 16 * (5120 + 160) <= QbScale);
static_assert(1280 * 128 + 40 * 128 <= QB_X_BASE && QB_X_BASE + 16 * (1280 + 40) <= 192 * 1024);

// OA uses the free suffix above QB. Non-OA clusters load their
// entire native OB panel after Q has issued, alongside local attention.
constexpr int OutputPrefix = 192 * 1024;
static_assert(OutputPrefix + 65536 == SWA_BASE && SWA_BASE + 8192 == GATHER_Q_WIDE);
__aicore__ inline void oa_suffix(Args args, int block) {
    const int offset = oa_tile(block) * 4096 * 64;
    raw_panel<65536>(data<F8>(args, WOA) + offset + OutputPrefix, OutputPrefix);
    ScaleB<4096, 64> scales;
    TASSIGN(scales, SWA_BASE);
    Scale<128, 64, Layout::MX_B_NN> src(data<E8>(args, SWA) + offset / 32);
    TLOAD<TLoadL2Hint::NotAllocKeep>(scales, src);
}

template <int FullK, int K, int N, int Base>
__aicore__ inline void project_panel(Args args, Field input, Field scales) {
    Packed<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, FullK == 1280 ? QbScale : FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_activation<FullK, Base, Base + 16 * FullK, 8>(x, sx, data<F8>(args, input), data<E8>(args, scales));
    if constexpr (FullK == 1280)
        if (oa_owner(get_block_idx())) oa_suffix(args, get_block_idx());
    Acc<N> acc;
    project<FullK, K, N>(x, sx, w, sw, acc);
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    if constexpr (FullK == 5120) {
        // Q-A and KV have no vector consumer before their BF16 store.
        const int id = panel(get_block_idx());
        if (id < 20) {
            ND<BF, 8, 64, 1280> out(data<BF>(args, Q_PROJ) + id * 64);
            TSTORE(out, live);
        } else {
            ND<BF, 8, 64, 512> out(data<BF>(args, KV_PROJ) + (id - 20) * 64);
            TSTORE(out, live);
        }
    } else {
        const int col = qb_column(get_block_idx());
        // Exactly one N128 panel in each head contains the RoPE tail.
        // The other 24 panels publish from FIX ahead of AllQueries.
        if constexpr (N == 128) {
            if (col % 512 == 384) {
                QBPipe pipe(nullptr, 0, 0);
                TPUSH<QBPipe, LiveAcc, ONE>(pipe, live);
                return;
            }
        }
        ND<BF, 8, N, 4096> out(data<BF>(args, QUERY) + col);
        TSTORE(out, live);
    }
}

#endif
