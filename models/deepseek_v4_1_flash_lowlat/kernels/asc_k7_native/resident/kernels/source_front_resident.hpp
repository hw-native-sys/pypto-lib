// Source WqB uses the same three QNorm L1 segments as Target Q-B.
#pragma once

namespace dsv41::aux::source_front {
constexpr int QueryReceived = 2;
constexpr int QueryUb = 160 * 1024;
constexpr int QueryK = 1280;
constexpr int QueryN = 4096;
constexpr int HeadWidth = 128;
constexpr int Rows = ::resident::TargetRows;
static_assert(Rows == 8 && M == 16);

#ifdef __DAV_CUBE__
constexpr int WeightBase = 200 * 1024;
constexpr int WeightPitch = 512 * HeadWidth + 512 / Group * HeadWidth;
static_assert(mk1::PackedSlot + 3 * mk1::QbActivationPitch <= WeightBase);
static_assert(WeightBase + 2 * WeightPitch + WeightPitch / 2 <= mk1::early_o::DoubleActivationBase);

template <int K>
__aicore__ inline void bind(ProjectionStage<HeadWidth, K, 0, ProjectionSlot>& stage, int slot)
{
    const int activation = mk1::PackedSlot + slot * mk1::QbActivationPitch;
    const int weight = WeightBase + slot * WeightPitch;
    TASSIGN(stage.activation, activation);
    TASSIGN(stage.activation_scale, activation + M * K);
    stage.bind_weight(weight);
    TASSIGN(stage.weight_scale, weight + K * HeadWidth);
}

template <int K>
__aicore__ inline void load(__gm__ F* weight, __gm__ S* scales, int col, int slot)
{
    ProjectionStage<HeadWidth, K, 0, ProjectionSlot> stage;
    bind(stage, slot);
    constexpr int FullGroups = QueryK / Group;
    const int offset = slot * 512;
    GM<S, K / Group, HeadWidth, Layout::MX_B_NN> scale(
        scales + col * FullGroups + offset / Group * 16, {K / Group, HeadWidth}, {FullGroups, QueryN});
    stage.load_weight(weight + col * QueryK, QueryK, QueryN, offset);
    TLOAD(stage.weight_scale, scale);
}

__aicore__ __attribute__((noinline)) inline void preload(__gm__ int64_t* args, int block)
{
    const int col = block * HeadWidth;
    auto* w = dsv41::data<F>(args, 2);
    auto* s = dsv41::data<S>(args, 3);
    // Q-A slots 1/2 are dead on this Cube. Q-B owns [0, 196 KiB).
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    load<512>(w, s, col, 0);
    load<512>(w, s, col, 1);
    load<256>(w, s, col, 2);
}

template <int K>
__aicore__ inline void compute(MxCubePipeline& pipeline, Acc<HeadWidth>& output, int slot)
{
    ProjectionStage<HeadWidth, K, 0, ProjectionSlot> stage;
    bind(stage, slot);
    for (int inner = 0; inner < K; inner += 256)
        pipeline.multiply<HeadWidth, K, 256>(output, stage.activation, stage.activation_scale,
                                             stage.weight, stage.weight_scale, inner, inner);
}

__aicore__ __attribute__((noinline)) inline void project()
{
    Acc<HeadWidth> output;
    TASSIGN(output, 0);
    MxCubePipeline pipeline;
    pipeline.start();
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    compute<512>(pipeline, output, 0);
    compute<512>(pipeline, output, 1);
    compute<256>(pipeline, output, 2);
    pipeline.drain();
    using Receipt = Tile<TileType::Vec, float, M, HeadWidth>;
    Receipt receipt;
    TASSIGN(receipt, QueryUb);
    // MxCubePipeline uses ordinary MMADs. The explicit M/FIX flags
    // also guard L0C reuse; the move-out has no accumulator unit flag.
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    // Source WqB feeds RoPE and MXFP4. Its signed FP32 values are
    // identical to the unfused query projection's accumulator store.
    TMOV<STPhase::Unspecified, Receipt, Acc<HeadWidth>, AccToVecMode::SingleModeVec1,
         ReluPreMode::NoRelu>(receipt, output);
    set_intra_block(PIPE_FIX, QueryReceived + 16);
    // The subsequent compressor may reuse L0C immediately.
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
}

template <bool PackedNz>
__aicore__ inline void prepare(const __gm__ SourceArgs& args, uint64_t score, int block)
{
    // 15 owners per projection. Two N48 owners and thirteen N32
    // owners cover the 32 contiguous NZ panels without a double-width tail.
    static_assert(2 * 48 + 13 * 32 == 512);
    if (block >= 30) {
        auto* p = pointer<int64_t>(score);
        source_pair::latent_panel<16, false, true>(data<bfloat16_t>(p, 0), data<bfloat16_t>(p, 1),
                                                    data<float>(p, 2), 32, (block - 30) * 16);
    } else if (!args.reindex) {
        if (args.ratio == 2) {
            auto* p = pointer<int64_t>(args.pair);
            const int panel = block % 15;
            if (panel < 2) source_pair::latent_cover<48, true, PackedNz>(p, panel * 48, block >= 15, 5120, 512);
            else source_pair::latent_cover<32, true, PackedNz>(p, 32 * (panel + 1), block >= 15, 5120, 512);
        } else source_pair::project_latent<false, true, PackedNz>(pointer<int64_t>(args.latent_projection), block);
    }
}
#endif

#ifdef __DAV_VEC__
__aicore__ __attribute__((noinline)) inline void pack(__gm__ int64_t* args, int head)
{
    using source_query::Angle;
    using source_query::Query;
    using source_query::Payload;
    using source_query::Scale;
    constexpr int RowBytes = HeadWidth / 2;
    constexpr int ScaleBytes = HeadWidth / 32;
    constexpr int OutUb = QueryUb + M * HeadWidth * sizeof(float);
    constexpr int CosUb = OutUb + Rows * RowBytes;
    constexpr int SinUb = CosUb + (Rows + 1) * 32 * sizeof(float);
    constexpr int ScaleUb = SinUb + (Rows + 1) * 32 * sizeof(float);
    static_assert(ScaleUb + Rows * 32 < 248 * 1024);
    using Angles = Tile<TileType::Vec, float, 1, Rows * 32>;
    Angles cosines, sines;
    TASSIGN(cosines, CosUb);
    TASSIGN(sines, SinUb);
    // The staged angles are eight contiguous 32-float rows. The generic
    // projection GM alias defaults a dynamic leading stride to one.
    using ContiguousAngles = GlobalTensor<float, TileShape2D<float, 1, Rows * 32>,
                                         BaseShape2D<float, 1, Rows * 32>>;
    ContiguousAngles cc(phase2_data<float>(args, 1)), ss(phase2_data<float>(args, 2));
    TLOAD(cosines, cc);
    TLOAD(sines, ss);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    wait_intra_block(PIPE_V, QueryReceived);
    Query<Rows> raw;
    Angle cos, sin;
    Payload<Rows> payload;
    Scale<Rows> scale;
    TASSIGN(raw, QueryUb);
    TASSIGN(cos, CosUb);
    TASSIGN(sin, SinUb);
    TASSIGN(payload, OutUb);
    TASSIGN(scale, ScaleUb);
    source_query::encode_query<Rows, true>(payload.data(), scale.data(), raw.data(), cos.data(), sin.data());
    // Both output DMAs must observe every row of this VF.
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    auto* query = phase2_data<uint8_t>(args, 3) + head * RowBytes;
    auto* codes = phase2_data<uint8_t>(args, 4) + head * ScaleBytes;
    using Packet = Tile<TileType::Vec, uint8_t, Rows, RowBytes>;
    using Gm = GM<uint8_t, Rows, RowBytes>;
    Packet packed;
    TASSIGN(packed, OutUb);
    Gm dst(query, {Rows, RowBytes}, {Rows, QueryN / 2});
    TSTORE(dst, packed);
    using ScaleRows = Tile<TileType::Vec, uint8_t, Rows, 32, BLayout::RowMajor, Rows, ScaleBytes>;
    using GmCodes = GM<uint8_t, Rows, ScaleBytes>;
    ScaleRows scales;
    TASSIGN(scales, ScaleUb);
    GmCodes scale_dst(codes, {Rows, ScaleBytes}, {Rows, QueryN / 32});
    TSTORE(scale_dst, scales);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}
#endif
} // namespace dsv41::aux::source_front
