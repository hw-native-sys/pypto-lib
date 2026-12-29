// Copyright (c) PyPTO Contributors.
// M5 split: Draft reuse-MLA Cube path.
#pragma once
#if defined(__DAV_CUBE__)
template <int R, int C, Layout L> using Scale = GlobalTensor<E8, TileShape2D<E8, R, C, L>, BaseShape2D<E8, R, C, L>, L>;
template <int R, int C> using Mat = Tile<TileType::Mat, F8, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template <int K> using ScaleA = Tile<TileType::Mat, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32>;
template <int K, int N> using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
template <int K, int N> using Packed = Tile<TileType::Mat, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512>;
template <int N> using Acc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 16, N, SLayout::RowMajor, 1024>;

template <class T, int Rows, int K>
using NZMat = Tile<TileType::Mat, T, Rows, K, BLayout::ColMajor, -1, K, SLayout::RowMajor, 512>;
template <class T, int K, int N>
using Transposed = Tile<TileType::Mat, T, K, N, BLayout::RowMajor, K, -1, SLayout::ColMajor, 512>;
using HcAcc = Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, 24, SLayout::RowMajor, 1024, PadValue::Null,
                   CompactMode::Normal>;

template <class T, int C, int Pitch, class TileT>
__aicore__ inline void load_rows(TileT& tile, __gm__ T* ptr, int rows)
{
    using Dims = Shape<1, 1, 1, -1, C>;
    using Steps = pto::Stride<16 * Pitch, 16 * Pitch, 16 * Pitch, Pitch, 1>;
    GlobalTensor<T, Dims, Steps> gm(ptr, Dims(1, 1, 1, rows, C), Steps());
    TLOAD(tile, gm);
}

template <int Bytes>
__aicore__ inline void raw_panel(__gm__ F8* src, int base)
{
    Tile<TileType::Mat, uint8_t, 1, Bytes, BLayout::RowMajor, 1, Bytes, SLayout::NoneBox> tile;
    TASSIGN(tile, base);
    ND<uint8_t, 1, Bytes> input(reinterpret_cast<__gm__ uint8_t*>(src));
    TLOAD<TLoadL2Hint::NotAllocKeep>(tile, input);
}

template <int FullK, int K, int N, int Weight, int Scales>
__aicore__ inline void stage_rhs()
{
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

template <int K, class ScaleDst, class ScaleSrc>
__tf__ PTO_INTERNAL void latent_scales(ScaleDst& dst, ScaleSrc& src, uint16_t group)
{
    auto* base = (__cbuf__ void*)__cce_get_tile_ptr(src.data());
    const auto output = (uint64_t)__cce_get_tile_ptr(dst.data());
    load_cbuf_to_ca_mx(output, base, group, 0, K / 64, 1, 2, 1);
}

template <int FullK, int K, int Offset = 0, class ScaleSrc>
__tf__ PTO_INTERNAL void stage_left_scales(ScaleSrc& src)
{
    static_assert(FullK <= 4096 && FullK % K == 0 && K % 64 == 0);
    auto* base = (__cbuf__ void*)__cce_get_tile_ptr(src.data());
    load_cbuf_to_ca_mx(Offset, base, 0, 0, FullK / K, K / 64, K / 64, K / 32);
}

template <int FullK, int Half, int Ticket>
__aicore__ inline void load_group(__gm__ F8* x, __gm__ E8* scales)
{
    static_assert(FullK == 4096 || FullK == 1024);
    constexpr int Width = FullK / 2;
    constexpr int Col = Half * Width;
    constexpr int ScaleOffset = SACT_BASE + Half * (FullK == 4096 ? 1024 : 512);
    using Live = Tile<TileType::Mat, F8, 16, Width, BLayout::ColMajor, 8, Width, SLayout::RowMajor, 512>;
    Live live;
    TASSIGN(live, ACT_BASE + 16 * Col);
    ND<F8, 8, Width, FullK> source(x + Col);
    wait_flag_dev(PIPE_MTE2, Ticket);
    TLOAD(live, source);
    if constexpr (FullK == 4096) {
        constexpr uint64_t headStride = (16 * 16) / 32;
        constexpr uint64_t heads = Width / 512;
        constexpr uint64_t nz = (headStride << 48) | (8ULL << 32) | (1ULL << 16) | heads;
        set_mte2_nz_para(nz);
        copy_gm_to_cbuf_multi_dn2nz(reinterpret_cast<__cbuf__ uint16_t*>(ScaleOffset),
                                    reinterpret_cast<__gm__ uint16_t*>(scales + Half * 4096), 0, 64,
                                    static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim), 8, 16, 1024, false);
    } else {
        Tile<TileType::Mat, uint8_t, 1, 512, BLayout::RowMajor, 1, 512, SLayout::NoneBox> lines;
        TASSIGN(lines, ScaleOffset);
        ND<uint8_t, 1, 512> bytes(reinterpret_cast<__gm__ uint8_t*>(scales) + Half * 512);
        TLOAD(lines, bytes);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Half));
}

template <int FullK, int Low, int High>
__aicore__ inline void group_inputs(Mat<16, FullK>& x, ScaleA<FullK>& sx, __gm__ F8* input, __gm__ E8* scales)
{
    TASSIGN(x, ACT_BASE);
    TASSIGN(sx, SACT_BASE);
    load_group<FullK, 0, Low>(input, scales);
    load_group<FullK, 1, High>(input, scales);
}

template <int FullK, int Half>
__aicore__ inline void extract_group()
{
    constexpr int Width = FullK / 2;
    constexpr int Base = Half * 16 * Width;
    Mat<16, Width> source;
    Tile<TileType::Left, F8, 16, Width, BLayout::ColMajor, 16, Width, SLayout::RowMajor, 512> left;
    TASSIGN(source, ACT_BASE + Base);
    TASSIGN(left, Base);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Half));
    TEXTRACT(left, source, 0, 0);
    if constexpr (FullK == 4096) {
        ScaleA<Width> codes;
        TASSIGN(codes, SACT_BASE + Half * 1024);
        stage_left_scales<Width, 512, Base / 16>(codes);
    }
}

template <int FullK, int K, int N, bool EarlyQa = false>
__aicore__ inline void project_mx(Mat<16, FullK>& x, ScaleA<FullK>& sx, Packed<FullK, N>& w, ScaleB<FullK, N>& sw,
                                  Acc<N>& acc)
{
    constexpr int A_BYTES = 16 * K;
    constexpr int B_BYTES = K * N;
    constexpr int Banks = 2;
    TASSIGN(acc, 0);
    Acc<N> high;
    if constexpr (FullK == 4096) TASSIGN(high, 16 * N * sizeof(float));
    constexpr bool resident = FullK <= 4096;
    constexpr bool grouped = FullK == 4096 || FullK == 1024;
    if constexpr (grouped) {
        extract_group<FullK, 0>();
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
        if constexpr (resident) {
            Tile<TileType::Left, F8, 16, FullK, BLayout::ColMajor, 16, FullK, SLayout::RowMajor, 512> all;
            TASSIGN(all, 0);
            TEXTRACT(all, x, 0, 0);
            stage_left_scales<FullK, K>(sx);
        }
    }
    for (int step = 0; step < FullK / K; ++step) {
        if constexpr (grouped)
            if (step == FullK / (2 * K)) extract_group<FullK, 1>();
        const int bank = step % Banks;
        const auto flag = static_cast<event_t>(bank);
        Tile<TileType::Left, F8, 16, K, BLayout::ColMajor, 16, K, SLayout::RowMajor, 512> a;
        Tile<TileType::Right, F8, K, N, BLayout::RowMajor, K, N, SLayout::ColMajor, 512> b;
        Tile<TileType::ScaleLeft, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32> sa;
        Tile<TileType::ScaleRight, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32> sb;
        const int left = (resident ? step : bank) * A_BYTES;
        TASSIGN(a, left);
        TASSIGN(b, bank * B_BYTES);
        TASSIGN(sa, left / 16);
        TASSIGN(sb, bank * (B_BYTES / 16));
        if (step >= Banks) wait_flag(PIPE_M, PIPE_MTE1, flag);
        if constexpr (!resident) TEXTRACT(a, x, 0, step * K);
        if constexpr (FullK == 1024)
            latent_scales<K>(sa, sx, step * (K / 64));
        else if constexpr (!resident)
            TEXTRACT(sa, sx, 0, step * (K / 32));
        if (step >= Banks) {
            if constexpr (FullK == 1280) {
                static_assert(K == 256 && N == 128);
                Packed<768, 128> suffix;
                TASSIGN(suffix, QbSuffix);
                TEXTRACT(b, suffix, (step - 2) * K, 0);
            } else {
                TEXTRACT(b, w, step * K, 0);
            }
            TEXTRACT(sb, sw, step * (K / 32), 0);
        }
        if constexpr (FullK == 5120)
            if (step == (EarlyQa ? 2 : 5)) set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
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
        if (step + Banks < FullK / K) set_flag(PIPE_M, PIPE_MTE1, flag);
    }
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
}

// --- HC linear projection (4 HC Cubes, 8 x K=640 parts each) ---
__aicore__ inline void load_hc_weight(Args args, int k, int slot)
{
    NZMat<float, 32, HC_K> b(24);
    TASSIGN(b, HC_WEIGHT_BASE + slot * HC_WEIGHT_BYTES);
    ND<float, 24, HC_K, 20480> gb(data<float>(args, FUNCTION) + k);
    TLOAD<TLoadL2Hint::NotAllocKeep>(b, gb);
}

template<int Primed = HC_PRIMED>
__aicore__ inline void preload_hc(Args args, int owner)
{
    for (int i = 0; i < Primed; ++i)
        load_hc_weight(args, (owner * HC_PARTS + i) * HC_K, i);
}

template <int K>
__aicore__ inline void hc_dot_step(NZMat<float, 16, HC_K>& x, Transposed<float, HC_K, 32>& w,
                                   HcAcc& acc, int k, bool first, int bank)
{
    Tile<TileType::Left, float, 16, K, BLayout::ColMajor, -1, K, SLayout::RowMajor, 512, PadValue::Null,
         CompactMode::Normal> left(kSpecDraftTokens);
    Tile<TileType::Right, float, K, 32, BLayout::RowMajor, K, 24, SLayout::ColMajor, 512, PadValue::Null,
         CompactMode::Normal> right;
    TASSIGN(left, bank * 16384);
    TASSIGN(right, bank * 32768);
    const auto ev = static_cast<event_t>(bank);
    wait_flag(PIPE_M, PIPE_MTE1, ev);
    TEXTRACT(left, x, 0, k);
    TEXTRACT(right, w, k, 0);
    set_flag(PIPE_MTE1, PIPE_M, ev);
    wait_flag(PIPE_MTE1, PIPE_M, ev);
    if (first) TMATMUL(acc, left, right);
    else TMATMUL_ACC(acc, acc, left, right);
    set_flag(PIPE_M, PIPE_MTE1, ev);
}

template<int Primed = HC_PRIMED>
__aicore__ inline void load_hc_tile(Args args, int owner, int i)
{
    const int k = (owner * HC_PARTS + i) * HC_K;
    const int bank = i & 1;
    const auto ev = static_cast<event_t>(bank);
    NZMat<float, 16, HC_K> a(kSpecDraftTokens);
    TASSIGN(a, bank * HC_INPUT_BYTES);
    wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
    load_rows<float, HC_K, 20480>(a, data<float>(args, RESIDUAL) + k, kSpecDraftTokens);
    if (i >= Primed) load_hc_weight(args, k, i - Primed);
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

template<int Primed = HC_PRIMED>
__aicore__ inline void project_hc(Args args, int owner)
{
    const auto saved = get_ctrl();
    set_ctrl(sbitset1(sbitset1(saved, 46), 47));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k1));
    load_hc_tile<Primed>(args, owner, 0);
    for (int i = 0; i < HC_PARTS; ++i) {
        if (i + 1 < HC_PARTS) load_hc_tile<Primed>(args, owner, i + 1);
        const int bank = i & 1;
        const auto ev = static_cast<event_t>(bank);
        NZMat<float, 16, HC_K> a(kSpecDraftTokens);
        Transposed<float, HC_K, 32> bt(24);
        HcAcc acc(kSpecDraftTokens);
        TASSIGN(a, bank * HC_INPUT_BYTES);
        TASSIGN(bt, HC_WEIGHT_BASE + (i % Primed) * HC_WEIGHT_BYTES);
        TASSIGN(acc, i * 16 * 32 * sizeof(float));
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev);
        hc_dot_step<256>(a, bt, acc, 0, true, bank);
        hc_dot_step<256>(a, bt, acc, 256, false, bank ^ 1);
        hc_dot_step<128>(a, bt, acc, 512, false, bank);
        set_flag(PIPE_MTE1, PIPE_MTE2, ev);
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
        ND<float, 16, 24, 32> gm(data<float>(args, MIXES) + (owner * HC_PARTS + i) * 512);
        TSTORE(gm, acc);
    }
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k1));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    set_ctrl(saved);
}

// --- Weight Prime & Preload Helpers ---
__aicore__ inline void prime_qa(Args args, int block)
{
    const int id = panel(block);
    auto* w = data<F8>(args, id < 20 ? WQA : WKV) + (id < 20 ? id : id - 20) * QaBytes;
    raw_panel<QaBytes>(w, 0);
    ScaleB<5120, 64> sw;
    TASSIGN(sw, QaBytes);
    Scale<160, 64, Layout::MX_B_NN> src(data<E8>(args, id < 20 ? SQA : SKV) + (id < 20 ? id : id - 20) * 10240);
    TLOAD<TLoadL2Hint::NotAllocKeep>(sw, src);
}

__aicore__ inline void load_qb_body(Args args, int col)
{
    raw_panel<QbLead>(data<F8>(args, WQB) + col * 1280, 0);
    ScaleB<1280, 128> scales;
    TASSIGN(scales, QbCodes);
    Scale<40, 128, Layout::MX_B_NN> src(data<E8>(args, SQB) + col * 40);
    TLOAD<TLoadL2Hint::NotAllocKeep>(scales, src);
}

// QB activation and scales end below 192 KiB. The upper OA slab
// can transfer during QB, once QA/HC has released the last L1 reader.
constexpr int OaPrefix = 192 * 1024;
static_assert(QB_X_BASE + 16 * (1280 + 40) <= OaPrefix);
static_assert(OaPrefix + 65536 == SWA_BASE && SWA_BASE + 8192 == WOB_OA_BASE);
__aicore__ inline void preload_oa_tail(Args args, int tile)
{
    raw_panel<65536>(data<F8>(args, WOA) + tile * 4096 * 64 + OaPrefix, OaPrefix);
    ScaleB<4096, 64> sw;
    TASSIGN(sw, SWA_BASE);
    Scale<128, 64, Layout::MX_B_NN> src(data<E8>(args, SWA) + tile * 128 * 64);
    TLOAD<TLoadL2Hint::NotAllocKeep>(sw, src);
}

template <int WeightBase, int ScaleBase>
__aicore__ inline void preload_wob(Args args, int block)
{
    const int col = ob_column(block);
    raw_panel<1024 * 160>(data<F8>(args, WOB) + col * 1024, WeightBase);
    ScaleB<1024, 160> sw;
    TASSIGN(sw, ScaleBase);
    Scale<32, 160, Layout::MX_B_NN> src(data<E8>(args, SWB) + col * 32);
    TLOAD<TLoadL2Hint::NotAllocKeep>(sw, src);
}

template <int K, int Base, int ScaleBase>
__aicore__ inline void load_act_8(Mat<16, K>& a, ScaleA<K>& sa, __gm__ F8* x, __gm__ E8* scales)
{
    TASSIGN(a, Base);
    TASSIGN(sa, ScaleBase);
    Tile<TileType::Mat, F8, 16, K, BLayout::ColMajor, 8, K, SLayout::RowMajor, 512> live;
    TASSIGN(live, Base);
    ND<F8, 8, K> gx(x);
    const bool scales_first = (get_block_idx() & 1) != 0;
    if (!scales_first) TLOAD(live, gx);
    if constexpr (K == 5120) hc_scale::full(scales, ScaleBase);
    else {
        static_assert(K == 1280);
        // 8 rows x 20 live exponent pairs within the existing 640 B view.
        constexpr uint64_t pairs = K / 64;
        set_mte2_nz_para((pairs << 48) | (pairs << 32) | (1ULL << 16) | 1);
        A5LoadOp<>::template TLoadCubeInstr<Layout::DN>(
            reinterpret_cast<__cbuf__ uint16_t*>(ScaleBase),
            reinterpret_cast<__gm__ uint16_t*>(scales), 64, pairs, 8, 512);
    }
    if (scales_first) TLOAD(live, gx);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
}

template <int FullK, int K, int N, int Base>
__aicore__ inline void project_qkv_panel(Args args, Arg input, Arg scales, int block)
{
    Packed<FullK, N> w;
    ScaleB<FullK, N> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, FullK == 1280 ? QbCodes : FullK * N);
    Mat<16, FullK> x;
    ScaleA<FullK> sx;
    load_act_8<FullK, Base, Base + 16 * FullK>(x, sx, data<F8>(args, input), data<E8>(args, scales));
    if constexpr (FullK == 1280) {
        if (oa_owner(block)) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k5));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k5));
            preload_oa_tail(args, oa_tile(block));
        }
    }
    Acc<N> acc;
    project_mx<FullK, K, N, FullK == 5120>(x, sx, w, sw, acc);
    using LiveAcc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 8, N, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    if constexpr (FullK == 5120) {
        const int id = panel(block);
        if (id < 20) {
            ND<BF, 8, 64, 1280> out(data<BF>(args, Q_PROJ) + id * 64);
            TSTORE(out, live);
        } else {
            ND<BF, 8, 64, 512> out(data<BF>(args, KV_PROJ) + (id - 20) * 64);
            TSTORE(out, live);
        }
    } else {
        const int col = qb_column(block);
        if constexpr (N == 128) {
            if (col % 512 == 384) {
                QBPipe pipe(nullptr, QueryPipeUb, 0);
                TPUSH<QBPipe, LiveAcc, ONE>(pipe, live);
                return;
            }
        }
        ND<BF, 8, N, 4096> out(data<BF>(args, QUERY) + col);
        TSTORE(out, live);
    }
}

// --- Zero-GM-PARTS Single-Cluster 128-Key Window Attention on c0..6 ---
template <int R, int C>
using BfMat = Tile<TileType::Mat, BF, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;
template <int R, int C>
using BfMatT = Tile<TileType::Mat, BF, R, C, BLayout::RowMajor, R, C, SLayout::ColMajor>;
template <int R, int C>
using BfLeft = Tile<TileType::Left, BF, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor>;
template <int R, int C>
using BfRight = Tile<TileType::Right, BF, R, C, BLayout::RowMajor, R, C, SLayout::ColMajor>;
template <int R, int C>
using F32Acc = Tile<TileType::Acc, float, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 1024>;
using ScoreUbTile = Vec<float, LOCAL_H / 2, TILE_KEYS>;
using PvUbTile = Tile<TileType::Vec, float, 8, DIM, BLayout::RowMajor, 8, DIM, SLayout::NoneBox, 512>;

template <typename DstTile, typename SrcTile>
__tf__ PTO_INTERNAL void extract_qk_right_half(DstTile& dst, SrcTile& src, int half, int chunk)
{
    auto* out = (__cb__ BF*)__cce_get_tile_ptr(dst.data()) + half * 1024;
    auto* in = (__cbuf__ BF*)__cce_get_tile_ptr(src.data());
    pto_load_cbuf_to_cb<false>(out, in, 0, chunk * 8, 4, 8, 4, 8);
}

__tf__ __aicore__ inline void store_qk_heads(ScoreUbTile::TileDType __out__ dst,
                                              F32Acc<CUBE_HEADS, TILE_KEYS>::TileDType __in__ src)
{
    SetLoop3Para();
    auto* output = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    auto* input = (__cc__ float*)__cce_get_tile_ptr(src);
    constexpr uint8_t dual =
        GetDualDstCtl<ScoreUbTile, F32Acc<CUBE_HEADS, TILE_KEYS>, AccToVecMode::DualModeSplitM, QuantMode_t::NoQuant>();
    constexpr uint32_t stride = GetTmovAccDstStride<ScoreUbTile, F32Acc<CUBE_HEADS, TILE_KEYS>>();
    pto_copy_matrix_cc_to_ub(output, input, 0, TILE_KEYS, LOCAL_H, stride, CUBE_HEADS, dual, false, 0, 3,
                             QuantMode_t::NoQuant, 0, false, true, 0, 0, false, false, 0, false, false, false, false,
                             false, false);
}

// Split the contiguous physical query by K. Each TLOAD observes the
// original 512-element head pitch and uses a disjoint 16-row NZ region.
template<int Width, int Offset>
__aicore__ inline void read_query_group(__gm__ BF* row)
{
    using M = Tile<TileType::Mat, BF, CUBE_HEADS, Width, BLayout::ColMajor, LOCAL_H, Width,
                   SLayout::RowMajor, 512, PadValue::Zero>;
    M tile;
    TASSIGN(tile, WINDOW_Q_L1 + Offset * CUBE_HEADS * sizeof(BF));
    ND<BF, LOCAL_H, Width, DIM> input(row + Offset);
    TLOAD(tile, input);
}

__aicore__ __attribute__((noinline)) void attend_window_cube(Args args, int row)
{
    auto* q_ptr = data<BF>(args, QUERY) + row * 4096;
    read_query_group<384, 0>(q_ptr);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag_dev(PIPE_MTE2, AllQueries);
    read_query_group<128, 384>(q_ptr);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    // Queue WOB preload into 0..168960 (100% disjoint from WINDOW_Q/P/KV!).
    preload_wob<WOB_SOLO_BASE, SWB_SOLO_BASE>(args, row);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));

    // Wait for V0 (WINDOW_KV_LO) & V1 (WINDOW_KV_HI) KV decode to finish in L1.
    wait_intra_block(PIPE_MTE1, WindowKvReady);
    wait_intra_block(PIPE_MTE1, WindowKvReady + 16);

    // Live M8, L0C stride 16. V0 gets heads 0..3 and V1 heads 4..7.
    constexpr int QK_WIDTH = 128;
    constexpr int RightBytes = QK_WIDTH * TILE_KEYS * sizeof(BF);  // 32768 B
    constexpr int QueryL0A = 16384;                                // 16*512*2 = 16384 -> 32768 B
    constexpr int QK_ACC = 196608;
    set_ctrl(sbitset0(get_ctrl(), 51));
    BfMatT<DIM, KEY_HALF> lo_t, hi_t;
    TASSIGN(lo_t, WINDOW_KV_LO);
    TASSIGN(hi_t, WINDOW_KV_HI);
    F32Acc<CUBE_HEADS, TILE_KEYS> qk_acc;
    TASSIGN(qk_acc, QK_ACC);
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        const auto slot = static_cast<event_t>(4 + 2 * (chunk & 1));
        BfLeft<CUBE_HEADS, QK_WIDTH> a;
        BfRight<QK_WIDTH, TILE_KEYS> b;
        TASSIGN(a, QueryL0A + chunk * CUBE_HEADS * QK_WIDTH * sizeof(BF));
        TASSIGN(b, (chunk & 1) * RightBytes);
        if (chunk >= 2) wait_flag(PIPE_M, PIPE_MTE1, slot);
        extract_qk_right_half(b, lo_t, 0, chunk);
        extract_qk_right_half(b, hi_t, 1, chunk);
        if (chunk == 0) {
            BfMat<CUBE_HEADS, 384> q_mat;
            BfLeft<CUBE_HEADS, 384> q_l0a;
            TASSIGN(q_mat, WINDOW_Q_L1);
            TASSIGN(q_l0a, QueryL0A);
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
            TEXTRACT(q_l0a, q_mat, 0, 0);
        } else if (chunk == 3) {
            BfMat<CUBE_HEADS, 128> tail;
            TASSIGN(tail, WINDOW_Q_L1 + 384 * CUBE_HEADS * sizeof(BF));
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
            TEXTRACT(a, tail, 0, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, slot);
        wait_flag(PIPE_MTE1, PIPE_M, slot);
        if (chunk == 0) TMATMUL<AccPhase::Partial>(qk_acc, a, b);
        else if (chunk == 3) TMATMUL_ACC<AccPhase::Final>(qk_acc, a, b);
        else TMATMUL_ACC<AccPhase::Partial>(qk_acc, a, b);
        set_flag(PIPE_M, PIPE_MTE1, slot);
    }
    ScoreUbTile score_ub;
    TASSIGN(score_ub, SCORE_UB);
    store_qk_heads(score_ub.data(), qk_acc.data());
    set_intra_block(PIPE_FIX, WindowScoreReady);
    set_intra_block(PIPE_FIX, WindowScoreReady + 16);

    // Keep K64 intact. Each owner delivers its high eight probability
    // rows first and the low sixteen rows on a second independent credit.
    set_ctrl(sbitset1(get_ctrl(), 51));
    constexpr int PvWidth = DIM / 2;  // 256
    constexpr int PvBank = KEY_HALF * PvWidth * sizeof(BF);  // 32768 B
    constexpr int PvResBytes = CUBE_HEADS * DIM * sizeof(float);  // 32768 B
    {
        // PV_hi: parts 2 & 3 -> L0C 0 -> PV_23_UB
        BfMat<KEY_HALF, DIM> kv;
        TASSIGN(kv, WINDOW_KV_HI);
        BfRight<KEY_HALF, PvWidth> v[2];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            TASSIGN(v[n], n * PvBank);
            wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4 + 2 * n));
            TEXTRACT(v[n], kv, 0, n * PvWidth);
        }
        BfMat<48, KEY_HALF> prob_l1;
        TASSIGN(prob_l1, WINDOW_P_L1);
        BfLeft<CUBE_HEADS, KEY_HALF> p_23;
        TASSIGN(p_23, 0);
        wait_intra_block(PIPE_MTE1, WindowPHigh);
        wait_intra_block(PIPE_MTE1, WindowPHigh + 16);
        TEXTRACT(p_23, prob_l1, 2 * CUBE_HEADS, 0);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            F32Acc<CUBE_HEADS, PvWidth> body;
            TASSIGN(body, n * (PvResBytes / 2));
            TMATMUL(body, p_23, v[n]);
            set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4 + 2 * n));
        }
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k1));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k1));
        F32Acc<CUBE_HEADS, DIM> acc_23;
        PvUbTile dst_23;
        TASSIGN(acc_23, 0);
        TASSIGN(dst_23, PV_23_UB);
        TMOV<PvUbTile, F32Acc<CUBE_HEADS, DIM>, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(dst_23, acc_23);
    }
    {
        // Low M32 result interleaves the two lanes by their private 16-row groups.
        BfMat<KEY_HALF, DIM> kv;
        TASSIGN(kv, WINDOW_KV_LO);
        BfRight<KEY_HALF, PvWidth> v[2];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            TASSIGN(v[n], n * PvBank);
            wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4 + 2 * n));
            TEXTRACT(v[n], kv, 0, n * PvWidth);
        }
        BfMat<48, KEY_HALF> prob_l1;
        TASSIGN(prob_l1, WINDOW_P_L1);
        BfLeft<2 * CUBE_HEADS, KEY_HALF> p_low;
        TASSIGN(p_low, CUBE_HEADS * KEY_HALF * sizeof(BF));
        wait_intra_block(PIPE_MTE1, WindowPLow);
        wait_intra_block(PIPE_MTE1, WindowPLow + 16);
        TEXTRACT(p_low, prob_l1, 0, 0);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            F32Acc<2 * CUBE_HEADS, PvWidth> body;
            TASSIGN(body, PvResBytes + n * PvResBytes);
            TMATMUL(body, p_low, v[n]);
            set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4 + 2 * n));
        }
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k1));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k1));
        using Low = F32Acc<2 * CUBE_HEADS, DIM>;
        using Receive = Vec<float, CUBE_HEADS, DIM>;
        static_assert(PV_4_UB + PvResBytes / 2 == PV_01_UB);
        static_assert(PV_4_UB + PvResBytes == PV_23_UB);
        static_assert(3 * PvResBytes <= QK_ACC);
        Low low;
        Receive output;
        TASSIGN(low, PvResBytes);
        TASSIGN(output, PV_4_UB);
        TMOV<Receive, Low, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(output, low);
    }
    set_intra_block(PIPE_FIX, PvReady);
    set_intra_block(PIPE_FIX, PvReady + 16);
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    // Stage first 2 L0B banks of WOB while V0/V1 merge & quantize!
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    stage_rhs<1024, 128, 160, WOB_SOLO_BASE, SWB_SOLO_BASE>();
}

__aicore__ inline void prime(uint64_t mla_packet, int block)
{
    const auto& pkt = *reinterpret_cast<const __gm__ PackedDraftMla*>(mla_packet);
    const View args{pkt.address, reinterpret_cast<const __gm__ uint64_t*>(pkt.original.hc_linear)};
    if (hc_owner(block)) {
        if (pkt.original.hc_linear) preload_hc<4>(args, block >> 3);
    } else {
        prime_qa(args, block);
    }
    raw_panel<QbRest>(data<F8>(args, WQB) + qb_column(block) * 1280 + QbLead, QbSuffix);
}

__aicore__ __attribute__((noinline)) void run_cube(
    Args args, int layer, int block, __gm__ BF* wire, bool primed
#if DSV41_PROFILE_MODE == 1
    , uint64_t* frontiers
#endif
    )
{
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));

    // ---- STAGE 1: QA / WKV (28 Cubes) || HC_attn_fn_proj (c7,15,23,31) ----
    if (!primed) {
        if (hc_owner(block)) preload_hc<4>(args, block >> 3);
        else prime_qa(args, block);
        raw_panel<QbRest>(data<F8>(args, WQB) + qb_column(block) * 1280 + QbLead, QbSuffix);
    }
    const bool has_norm_v0 = norm_owner_v0(block);
    const bool has_norm_v1 = norm_owner_v1(block);
    if (!has_norm_v0 && !has_norm_v1) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllNorm));
    if (!hc_owner(block)) {
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        stage_rhs<5120, 512, 64, 0, QaBytes>();
    }
    // L0 was handed off by prepare_context. Later HC owners receive
    // the residual quorum, the other 28 wait for the MX quorum.
    if (layer > 0) wait_intra_block(PIPE_MTE2, hc640::OperandReady);

    if (hc_owner(block)) {
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllRaw));
        project_hc<4>(args, block >> 3);
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, HcProjDone));
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k3));
        wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k3));
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
        wait_flag_dev(PIPE_FIX, AllRaw);
        // All 4 HC Cubes immediately join uniform 32xN128 WQ_B!
        load_qb_body(args, qb_column(block));
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        stage_rhs<1280, 256, 128, 0, QbCodes>();
    } else {
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, HcProjDone));
        project_qkv_panel<5120, 512, 64, QKV_X_BASE>(args, X, SX, block);
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllRaw));
        wait_flag_dev(PIPE_FIX, AllRaw);
        if (has_norm_v0 || window_owner(block)) set_intra_block(PIPE_FIX, RawLocal);
        if (has_norm_v1 || window_owner(block) || window_writer(block))
            set_intra_block(PIPE_FIX, RawLocal + 16);

        // ---- STAGE 2: Preload uniform N=128 WQ_B while row QNorm + 7-AIV WindowPub run ----
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
        load_qb_body(args, qb_column(block));
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        stage_rhs<1280, 256, 128, 0, QbCodes>();
    }

    if (has_norm_v0) wait_intra_block(PIPE_FIX, NormReady);
    if (has_norm_v1) wait_intra_block(PIPE_FIX, NormReady + 16);
    if (has_norm_v0 || has_norm_v1) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllNorm));
    wait_flag_dev(PIPE_MTE2, AllNorm);

    // Retire HcProjDone EARLY (before WQ_B!) and wake c8..14 V1 Sinkhorn to overlap with Stage 3-5!
    wait_flag_dev(PIPE_FIX, HcProjDone);
    if (coeff_owner(block)) set_intra_block(PIPE_FIX, HcProjReady + 16);

    // Pre-arrive on the opposite quorum before the QB FIX path can
    // stall on the C2V reader. Both are consumed by every Cube once.
    if (is_rope_tail(block)) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, QueryPrefix));
    else ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllQueries));

    // ---- STAGE 3: Uniform 32-Cube N=128 WQ_B (ZERO slow N=192 tail!) ----
    project_qkv_panel<1280, 256, 128, QB_X_BASE>(args, QB_X, QB_SX, block);
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));

    if (is_rope_tail(block)) {
        wait_intra_block(PIPE_FIX, QueryReady);
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, AllQueries));
    } else {
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, QueryPrefix));
    }
    if (window_owner(block)) {
        wait_flag_dev(PIPE_MTE2, QueryPrefix);
    } else {
        wait_flag_dev(PIPE_FIX, QueryPrefix);
        wait_flag_dev(PIPE_FIX, AllQueries);
    }
#if DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[0] = get_sys_cnt();
#endif
    if (!oa_owner(block) || block >= 24) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, LatentLow));
    if (!oa_owner(block) || block < 24) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, LatentHigh));
    if (!window_owner(block)) {
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, MergeLow));
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, MergeHigh));
        if (oa_owner(block)) {
            raw_panel<OaPrefix>(data<F8>(args, WOA) + oa_tile(block) * 4096 * 64, WOA_BASE);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
            preload_wob<WOB_OA_BASE, SWB_OA_BASE>(args, block);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k3));
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
            stage_rhs<4096, 512, 64, WOA_BASE, SWA_BASE>();
        } else {
            preload_wob<WOB_SOLO_BASE, SWB_SOLO_BASE>(args, block);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
            stage_rhs<1024, 128, 160, WOB_SOLO_BASE, SWB_SOLO_BASE>();
        }
    } else {
        attend_window_cube(args, block);
        set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
        wait_intra_block(PIPE_FIX, MergeReady);
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, MergeLow));
        wait_intra_block(PIPE_FIX, MergeReady + 16);
        ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, MergeHigh));
    }
#if DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[1] = get_sys_cnt();
#endif

    // The M credit frees both L0B banks. The distinct MTE2 credit
    // protects the resident OB weights independently of OA activation.
    if (oa_owner(block)) {
        Mat<16, 4096> x;
        ScaleA<4096> sx;
        group_inputs<4096, MergeLow, MergeHigh>(x, sx, data<F8>(args, PAYLOAD), data<E8>(args, SCALES));
        Packed<4096, 64> w;
        ScaleB<4096, 64> sw;
        TASSIGN(w, WOA_BASE);
        TASSIGN(sw, SWA_BASE);
        Acc<64> acc;
        project_mx<4096, 512, 64>(x, sx, w, sw, acc);
        using Live = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, 8, 128, SLayout::RowMajor, 1024>;
        Live live;
        TASSIGN(live, 0);
        {
            OAPipe pipe(nullptr, 0, 0);
            TPUSH<OAPipe, Live, ONE>(pipe, live);
        }
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k3));
        stage_rhs<1024, 128, 160, WOB_OA_BASE, SWB_OA_BASE>();
        wait_intra_block(PIPE_FIX, LatentReady);
        if (block < 24) ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, LatentLow));
        else ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, LatentHigh));
    } else {
        wait_flag_dev(PIPE_FIX, MergeLow);
        wait_flag_dev(PIPE_FIX, MergeHigh);
    }

    // All 32 Cubes emit uniform N=160 WO_B into wire!
    {
        Mat<16, 1024> x;
        ScaleA<1024> sx;
        group_inputs<1024, LatentLow, LatentHigh>(x, sx, data<F8>(args, QUANT), data<E8>(args, SCALES_B));
        Packed<1024, 160> w;
        ScaleB<1024, 160> sw;
        TASSIGN(w, oa_owner(block) ? WOB_OA_BASE : WOB_SOLO_BASE);
        TASSIGN(sw, oa_owner(block) ? SWB_OA_BASE : SWB_SOLO_BASE);
        Acc<160> acc;
        project_mx<1024, 128, 160>(x, sx, w, sw, acc);
        using Live = Tile<TileType::Acc, float, 16, 160, BLayout::ColMajor, 8, 160, SLayout::RowMajor, 1024>;
        Live live;
        TASSIGN(live, 0);
        ND<BF, 8, 160, 5120> out(wire + ob_column(block));
        TSTORE(out, live);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k6));
    set_flag(PIPE_FIX, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_FIX, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
    dsb(DSB_DDR);
    set_ctrl(saved);
}

// ============================================================================
// Wave 3B/4 Streamlined Draft Phase-0 & Context KV Cube Kernels
//   - 16-Cube 4-K-split BF16 DraftGate (c0..3, c14..25; SplitK=1280, TileK=256 ->
//     0-ULP bit-exact with legacy moe_gate_scores.cpp AND 4x smaller 80 KiB preload!)
//   - 10-Cube N=64 packed DraftShared (c4..13) + 24-Cube N=64 packed DraftContextKV
//   - 4-Cube HC_ffn_proj (c28..31)
// ============================================================================
constexpr int kDraftGateCols = 32;
constexpr int kDraftGateSplitK = 1280;
constexpr int kDraftGateTileK = 256;
constexpr int kDraftGateSlabs = kDraftGateSplitK / kDraftGateTileK;  // 5
constexpr int kDraftGateSlabBytes = kDraftGateTileK * kDraftGateCols * sizeof(BF);  // 16384
constexpr int kDraftGateL1Base = 192 * 1024;
static_assert(kDraftGateL1Base + kDraftGateSlabs * kDraftGateSlabBytes <= 512 * 1024);

using DraftGateSlab = Tile<TileType::Mat, BF, kDraftGateTileK, kDraftGateCols,
                           BLayout::RowMajor, kDraftGateTileK, kDraftGateCols, SLayout::ColMajor>;
using DraftGateRight = Tile<TileType::Right, BF, kDraftGateTileK, kDraftGateCols,
                            BLayout::RowMajor, kDraftGateTileK, kDraftGateCols, SLayout::ColMajor>;

__aicore__ inline void preload_draft_gate_splitk(__gm__ BF* weights, int col, int begin)
{
    const int panel = (begin / kDraftGateSplitK) * 4 + col / kDraftGateCols;
    constexpr int elements = kDraftGateSplitK * kDraftGateCols;
    raw_panel<elements*2>(reinterpret_cast<__gm__ F8*>(weights+panel*elements), kDraftGateL1Base);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    static_assert(4 * kDraftGateSlabBytes == 65536);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        DraftGateSlab w;
        DraftGateRight rhs;
        TASSIGN(w,kDraftGateL1Base+s*kDraftGateSlabBytes);
        TASSIGN(rhs,s*kDraftGateSlabBytes);
        TEXTRACT(rhs,w,0,0);
    }
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
}

__aicore__ __attribute__((noinline)) void run_draft_gate_splitk(
    __gm__ BF* x, __gm__ float* gate_parts, int split, int col, int begin)
{
    using Input = Tile<TileType::Mat,BF,16,kDraftGateSplitK,BLayout::ColMajor,
                       kSpecDraftTokens,kDraftGateSplitK,SLayout::RowMajor,512,PadValue::Zero>;
    using All = Tile<TileType::Left,BF,16,kDraftGateSplitK,BLayout::ColMajor,
                     16,kDraftGateSplitK,SLayout::RowMajor>;
    using Left = Tile<TileType::Left,BF,16,kDraftGateTileK,BLayout::ColMajor,
                      16,kDraftGateTileK,SLayout::RowMajor>;
    static_assert(16 * kDraftGateSplitK * sizeof(BF) <= 65536);
    const auto saved = get_ctrl();
    set_atomic_none();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));

    Input input;
    TASSIGN(input,0);
    dsv41::GM<BF,kSpecDraftTokens,kDraftGateSplitK> gx(
        x+begin,{kSpecDraftTokens,kDraftGateSplitK},{kSpecDraftTokens,kHiddenSize});
    TLOAD(input,gx);
    PtoSetWaitFlag<PIPE_MTE2,PIPE_MTE1>();
    All all;
    TASSIGN(all,0);
    TEXTRACT(all,input,0,0);
    PtoSetWaitFlag<PIPE_MTE1,PIPE_M>();
    TileAcc<float,16,kDraftGateCols> acc;
    TASSIGN(acc,0);
#pragma unroll
    for (int s = 0; s < kDraftGateSlabs; ++s) {
        Left left;
        DraftGateRight right;
        TASSIGN(left,s*16*kDraftGateTileK*sizeof(BF));
        TASSIGN(right,(s%4)*kDraftGateSlabBytes);
        if (s == 4) {
            wait_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(LocalContract::Events::k2));
            DraftGateSlab w;
            TASSIGN(w,kDraftGateL1Base+4*kDraftGateSlabBytes);
            TEXTRACT(right,w,0,0);
            set_flag(PIPE_MTE1,PIPE_M,static_cast<event_t>(LocalContract::Events::k2));
            wait_flag(PIPE_MTE1,PIPE_M,static_cast<event_t>(LocalContract::Events::k2));
        }
        if (s == 0) {
            TMATMUL(acc,left,right);
            set_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(LocalContract::Events::k2));
        } else TMATMUL_ACC(acc,acc,left,right);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
    // Preserve the K-split pitch. Only seven token rows are consumed.
    TileAcc<float, 16, kDraftGateCols, kSpecDraftTokens, kDraftGateCols> live;
    TASSIGN(live, 0);
    ND<float, kSpecDraftTokens, kDraftGateCols, kDraftExperts> dst(
        gate_parts + split * 16 * kDraftExperts + col);
    TSTORE<TStoreL2Hint::NormalFirstVictim>(dst, live);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k6));
    set_ctrl(saved);
}

__aicore__ inline void preload_draft_shared(__gm__ F8* w_panel, __gm__ E8* sw_panel)
{
    raw_panel<5120 * 64>(w_panel, 0);
    ScaleB<5120, 64> sw;
    TASSIGN(sw, 5120 * 64);
    Scale<160, 64, Layout::MX_B_NN> src(sw_panel);
    TLOAD<TLoadL2Hint::NotAllocKeep>(sw, src);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k2));
    stage_rhs<5120, 512, 64, 0, 5120 * 64>();
}

template <int OutPitch>
__aicore__ __attribute__((noinline)) void run_draft_mx5120_n64(__gm__ F8* a_ptr, __gm__ E8* sa_ptr, __gm__ BF* out_ptr)
{
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    Packed<5120, 64> w;
    ScaleB<5120, 64> sw;
    TASSIGN(w, 0);
    TASSIGN(sw, 5120 * 64);
    Mat<16, 5120> x;
    ScaleA<5120> sx;
    load_act_8<5120, QKV_X_BASE, QKV_X_BASE + 16 * 5120>(x, sx, a_ptr, sa_ptr);
    Acc<64> acc;
    project_mx<5120, 512, 64>(x, sx, w, sw, acc);
    using LiveAcc = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 1024>;
    LiveAcc live;
    TASSIGN(live, 0);
    ND<BF, 8, 64, OutPitch> out(out_ptr);
    TSTORE(out, live);
    // Consume step==5 MTE1->MTE2 LocalContract::Events::k3 set by project_mx<5120> and drain pipes!
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k3));
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k6));
    set_ctrl(saved);
}

__aicore__ inline void run_draft_shared(__gm__ F8* a_ptr, __gm__ E8* sa_ptr, __gm__ BF* out_ptr)
{
    run_draft_mx5120_n64<320>(a_ptr, sa_ptr, out_ptr);
}

__aicore__ inline void run_draft_context_kv(__gm__ F8* a_ptr, __gm__ E8* sa_ptr, __gm__ BF* out_ptr)
{
    run_draft_mx5120_n64<512>(a_ptr, sa_ptr, out_ptr);
}

__aicore__ inline void preload_hc_ffn(const __gm__ uint64_t* hc_linear, int owner)
{
    const View args{nullptr, hc_linear};
    preload_hc(args, owner);
}

__aicore__ __attribute__((noinline)) void run_hc_ffn(const __gm__ uint64_t* hc_linear, int owner)
{
    const View args{nullptr, hc_linear};
    project_hc(args, owner);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
}

// ============================================================================
// VECTOR SIDE
// ============================================================================
#endif // __DAV_CUBE__
