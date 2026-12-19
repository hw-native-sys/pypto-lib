// Copyright (c) PyPTO Contributors.
// Capacity path: reproduce K256 FP8 down-projection accumulation directly from native MXFP4 weights.
// The E2M1 codes, NN scale bytes, canonical gate/up payload, and ZZ scale bytes stay unchanged.
constexpr int ExactW2MinRoutes = 25;
constexpr int ExactWeightReady = 13;
constexpr int ExactWeightFree = 14;
constexpr uint64_t ExactWeightL1 = W2_L1_WEIGHT_BASE;
constexpr int ExactGroupK = 64;
constexpr int ExactGroupBytes = W2_N * ExactGroupK / 2;
constexpr int ExactPacketBytes = W2_N * W2_PACKET / 2;

#if defined(__DAV_CUBE__)
__aicore__ inline void shared_to_vector();

#ifdef MX4_STRIDED_FALLBACK
__aicore__ inline void exact_w2_cube(__gm__ int64_t* args, int panel, int used,
                                     bool first_panel, bool has_more) {
#else
__aicore__ inline void exact_w2_cube(__gm__ int64_t* args, int panel, int used) {
#endif
    constexpr int Groups = W2_K / MX_GROUP;
    constexpr int PacketGroups = W2_PACKET / MX_GROUP;
    using MatA = Tile<TileType::Mat, F8, T_PAD, W2_K, BLayout::ColMajor, T_PAD, W2_K, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, T_PAD, Groups, BLayout::RowMajor, T_PAD, Groups, SLayout::RowMajor, 32>;
    using MatSB = Tile<TileType::Mat, E8, Groups, W2_N, BLayout::ColMajor, Groups, W2_N, SLayout::ColMajor, 32>;
    using MatW = Tile<TileType::Mat, F8, W2_PACKET, W2_N, BLayout::RowMajor, W2_PACKET, W2_N, SLayout::ColMajor, 512>;
    using Acc = TileAcc<float, T_PAD, W2_N>;
    using WirePart = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;
    auto* ids = ptr_of<int32_t>(args, ARG_IDS);
    auto* payload = ptr_of<F8>(args, ARG_PAYLOAD);
    auto* zz = ptr_of<E8>(args, ARG_BACKING);
    auto* nn = ptr_of<E8>(args, ARG_S2);
#ifdef MX4_STRIDED_FALLBACK
    if (!first_panel) {
        aic_compute_shared_w2_preloaded(args, panel * W2_N);
        pipe_barrier(PIPE_ALL);
    }
#endif
    shared_to_vector();
    set_intra_block(PIPE_FIX, W2_RES_SHARED);
    set_intra_block(PIPE_FIX, W2_RES_SHARED + LANE_OFF);
    MatA ma; TASSIGN(ma, W2_L1_A_BASE);
    MatSA msa; TASSIGN(msa, W2_L1_SA_BASE);
    MatSB msb; TASSIGN(msb, W2_L1_SB_BASE);
    MatW weights; TASSIGN(weights, ExactWeightL1);
    for (int slot = 0; slot < used; ++slot) {
        aic_load_w2_act(payload, zz, slot, 0);
        aic_load_w2_sb(nn, ids[slot], panel * W2_N, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        Acc acc; TASSIGN(acc, W2_L0C_BASE);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        for (int packet = 0; packet < W2_PACKETS; ++packet) {
            TileLeft<F8, T_PAD, W2_PACKET> a; TASSIGN(a, 0);
            TileRight<F8, W2_PACKET, W2_N> w; TASSIGN(w, 0);
            TileLeftScale<E8, T_PAD, PacketGroups> sa; TASSIGN(sa, GetScaleAddr(a.data()));
            TileRightScale<E8, PacketGroups, W2_N> sb; TASSIGN(sb, GetScaleAddr(w.data()));
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            TEXTRACT(a, ma, 0, packet * W2_PACKET);
            TEXTRACT(sa, msa, 0, packet * PacketGroups);
            TEXTRACT(sb, msb, packet * PacketGroups, 0);
            wait_intra_block(PIPE_MTE1, ExactWeightReady);
            TEXTRACT(w, weights, 0, 0);
            set_intra_block(PIPE_MTE1, ExactWeightFree);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            if (packet == 0) {
                TMATMUL_MX(acc, a, sa, w, sb);
            } else {
                TMATMUL_MX(acc, acc, a, sa, w, sb);
            }
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        WirePart part; TASSIGN(part, W2_PARTIALS_UB);
        TMOV<WirePart, Acc, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(part, acc);
        set_intra_block(PIPE_FIX, Wake);
        set_intra_block(PIPE_FIX, Wake + LANE_OFF);
        wait_intra_block(PIPE_FIX, Release);
        wait_intra_block(PIPE_FIX, Release + LANE_OFF);
    }
    pipe_barrier(PIPE_ALL);
#ifdef MX4_STRIDED_FALLBACK
    if (has_more) {
        wait_intra_block(PIPE_FIX, PanelDone);
        wait_intra_block(PIPE_FIX, PanelDone + LANE_OFF);
    }
#endif
}
#endif

#if defined(__DAV_VEC__)
using ExactRaw = Tile<TileType::Vec, uint8_t, 1, ExactPacketBytes>;
using ExactDecoded = Tile<TileType::Vec, F8, W2_N, W2_PACKET, BLayout::ColMajor,
                          W2_N, W2_PACKET, SLayout::RowMajor, 512>;
constexpr int ExactRawUB = 0;
constexpr int ExactDecodedUB = ExactPacketBytes;
static_assert(ExactDecodedUB + W2_N * W2_PACKET <= W2_PARTIALS_UB);

__tf__ __aicore__ inline void expand_native_right(
    ExactDecoded::TileDType __out__ target, ExactRaw::TileDType __in__ packed,
    LutTile::TileDType __in__ low, LutTile::TileDType __in__ high) {
    auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(target));
    auto* src = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(packed));
    auto* lo = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(low));
    auto* hi = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(high));
    __VEC_SCOPE__ {
        const MaskReg full = pset_b8(PAT_ALL);
        RegTensor<uint8_t> lane, group_mask, inner_mask, group, inner, k0, k1, one, parity;
        RegTensor<uint8_t> lo_lut, hi_lut;
        vci((RegTensor<int8_t>&)lane, static_cast<int8_t>(0), INC_ORDER);
        vdup(group_mask, static_cast<uint8_t>(224), full, MODE_ZEROING);
        vdup(inner_mask, static_cast<uint8_t>(31), full, MODE_ZEROING);
        vdup(one, static_cast<uint8_t>(1), full, MODE_ZEROING);
        vand(group, lane, group_mask, full);
        vand(inner, lane, inner_mask, full);
        vand(parity, lane, one, full);
        MaskReg even;
        vcmps_eq(even, (RegTensor<int8_t>&)parity, static_cast<int8_t>(0), full);
        vshrs(inner, inner, static_cast<uint16_t>(1), full, MODE_ZEROING);
        vadd(k0, group, inner, full);
        vadds(k1, k0, static_cast<uint8_t>(16), full, MODE_ZEROING);
        vlds(lo_lut, lo, 0, NORM);
        vlds(hi_lut, hi, 0, NORM);
        for (uint16_t chunk = 0; chunk < W2_PACKET / ExactGroupK; ++chunk) {
            const uint32_t src_base = chunk * ExactGroupBytes;
            const uint32_t dst_base = chunk * ExactGroupK * W2_N;
            for (uint16_t group_id = 0; group_id < ExactGroupBytes / 256; ++group_id) {
                const uint32_t offset = group_id * 256;
                RegTensor<uint8_t> bytes, codes0, codes1, a, b, q0, q1;
                vlds(bytes, src, src_base + offset, NORM);
                vselr(codes0, bytes, k0);
                vselr(codes1, bytes, k1);
                vselr(a, lo_lut, codes0);
                vselr(b, hi_lut, codes0);
                vsel(q0, a, b, even);
                vselr(a, lo_lut, codes1);
                vselr(b, hi_lut, codes1);
                vsel(q1, a, b, even);
                vsts(q0, dst, dst_base + offset, NORM_B8, full);
                vsts(q1, dst, dst_base + ExactGroupBytes + offset, NORM_B8, full);
            }
        }
    }
}

#ifdef MX4_STRIDED_FALLBACK
__aicore__ inline void exact_w2_vector(__gm__ int64_t* args, int block, int workers, int lane, int used) {
#else
__aicore__ inline void exact_w2_vector(__gm__ int64_t* args, int block, int lane, int used) {
#endif
    using RightMat = Tile<TileType::Mat, F8, W2_N, W2_PACKET, BLayout::ColMajor,
                          W2_N, W2_PACKET, SLayout::RowMajor, 512>;
    using BytesGM = GlobalTensor<uint8_t, Shape<1,1,1,1,ExactPacketBytes>,
                                 pto::Stride<ExactPacketBytes,ExactPacketBytes,ExactPacketBytes,ExactPacketBytes,1>, Layout::ND>;
    using Coeff = Tile<TileType::Vec, float, 1, HALF_M, BLayout::RowMajor, 1, HALF_M, SLayout::NoneBox, 512>;
    using CoeffGM = GlobalTensor<float, Shape<1,1,1,1,HALF_M>, pto::Stride<16,16,16,16,1>, Layout::ND>;
    auto* ids = ptr_of<int32_t>(args, ARG_IDS);
    auto* weights = ptr_of<uint8_t>(args, ARG_W2);
    auto* coefficients = ptr_of<float>(args, ARG_COEFF);
    ExactRaw raw; TASSIGN(raw, ExactRawUB);
    ExactDecoded decoded; TASSIGN(decoded, ExactDecodedUB);
    RightMat right; TASSIGN(right, ExactWeightL1);
    LutTile low; TASSIGN(low, LUT_LOW_UB);
    LutTile high; TASSIGN(high, LUT_HIGH_UB);
    if (lane == 0) {
        build_dual_fp4_luts(low.data(), high.data());
    }
#ifdef MX4_STRIDED_FALLBACK
    #pragma clang loop unroll(disable)
    for (int panel = block; panel < W2_PANELS; panel += workers) {
#else
    const int panel = block;
    {
#endif
        wait_intra_block(PIPE_V, W2_RES_SHARED);
        for (int slot = 0; slot < used; ++slot) {
            if (lane == 0) {
                auto* expert = weights + static_cast<int64_t>(ids[slot]) * W2_EXPERT_BYTES
                                     + panel * W2_K * W2_N / 2;
                for (int packet = 0; packet < W2_PACKETS; ++packet) {
                    BytesGM input(expert + packet * ExactPacketBytes);
                    TLOAD(raw, input);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    expand_native_right(decoded.data(), raw.data(), low.data(), high.data());
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    TINSERT(right, decoded, 0, 0);
                    set_intra_block(PIPE_MTE3, ExactWeightReady);
                    wait_intra_block(PIPE_V, ExactWeightFree);
                    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
                }
            }
            Coeff coeff; TASSIGN(coeff, W2_COEFF_UB + slot * 32);
            CoeffGM input(coefficients + slot * T_PAD + lane * HALF_M);
            TLOAD(coeff, input);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_intra_block(PIPE_V, Wake);
            aiv_w2_combine_slot(slot, W2_PARTIALS_UB);
            set_intra_block(PIPE_V, Release);
        }
        aiv_w2_store_wire(ptr_of<BF16>(args, ARG_PARTIAL), args[WireRow], lane * HALF_M, panel, W2_TOTAL_UB);
#ifdef MX4_STRIDED_FALLBACK
        if (panel + workers < W2_PANELS) {
            set_intra_block(PIPE_V, PanelDone);
        }
#endif
    }
}
#endif
