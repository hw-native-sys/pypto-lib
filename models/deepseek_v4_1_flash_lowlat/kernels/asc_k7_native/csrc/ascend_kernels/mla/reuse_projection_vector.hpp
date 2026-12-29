#pragma once

// Vector-side normalization, merge, and output quantization helpers. Included inside reuse namespace.
#if defined(__DAV_VEC__)
// V1 gain and exponent padding have no dependency on RawLocal. The
// payload's MTE2 -> V edge also covers this earlier read on the same pipe.
__aicore__ inline void preload_norm(Args args) {
    Vec<BF, 1, 1280> gain;
    Vec<uint8_t, 1, 64> codes;
    static_assert(14592 + 64 < gather::RAW_UB);
    load_vec<BF, 1, 1280>(gain, 10752, data<BF>(args, Q_NORM));
    TASSIGN(codes, 14592);
    TEXPANDS(codes, uint8_t{127});
}

__aicore__ inline void query_norm_quant(Args args, int row) {
    Vec<BF, 1, 1280> x, gain;
    Vec<int8_t, 1, 1280> packed;
    Vec<uint8_t, 1, 64> codes;
    load_vec<BF, 1, 1280>(x, 8192, data<BF>(args, Q_PROJ) + row * 1280);
    TASSIGN(gain, 10752);
    TASSIGN(packed, 13312);
    TASSIGN(codes, 14592);
    loaded();
    queryRow<decltype(x), decltype(packed), decltype(codes)>(x.data(), gain.data(), packed.data(), codes.data());
    computed();
    store_vec<int8_t, 1, 1280>(data<int8_t>(args, QB_X) + row * 1280, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, QB_SX) + row * 64, codes);
}

// V1 has no C2V payload. Its gather uses only the high UB. Read
// immutable per-row metadata before the raw projection frontier.
__aicore__ inline void preload_window(Args args, int row) {
    Vec<int32_t, 1, 8> slots;
    Vec<BF, 1, 512> gamma;
    Vec<float, 1, 32> cos, sin;
    load_vec<int32_t, 1, 8>(slots, 3584, data<int32_t>(args, WINDOW_SLOTS));
    load_vec<BF, 1, 512>(gamma, 1024, data<BF>(args, KV_NORM));
    load_vec<float, 1, 32>(cos, 2048, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sin, 2304, data<float>(args, SINE) + row * 32);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

__aicore__ inline void publish_window_row(Args args, int row, int active) {
    Vec<int32_t, 1, 8> slots;
    TASSIGN(slots, 3584);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t slot = slots.GetValue(row);
    if (slot < 0)
        return;
    // Only the last token targeting a slot publishes its row.
    for (int r = row + 1; r < active; ++r) {
        if (slots.GetValue(r) == slot)
            return;
    }

    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<BF, 1, 512>(kv, 0, data<BF>(args, KV_PROJ) + row * 512);
    TASSIGN(gamma, 1024);
    TASSIGN(cos, 2048);
    TASSIGN(sin, 2304);
    TASSIGN(packed, 2560);
    loaded();
    windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(packed.data(), kv.data(), gamma.data(),
                                                                             cos.data(), sin.data(), 1);
    computed();
    store_vec<uint8_t, 1, 544>(data<uint8_t>(args, WINDOW) + slot * 544, packed);
}

__aicore__ inline void preload_angles(Args args, int worker) {
    if (qb_column(worker) % 512 != 384) return;
    Vec<float, 8, 32> cos, sin;
    load_vec<float, 8, 32>(cos, 20480, data<float>(args, COSINE));
    load_vec<float, 8, 32>(sin, 22528, data<float>(args, SINE));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void query_rope(Args args, int worker) {
    const int col = qb_column(worker);
    if (col % 512 != 384) return;
    Vec<BF, 8, 128> rounded;
    Vec<float, 8, 32> cos, sin;
    TASSIGN(rounded, 16384);
    TASSIGN(cos, 20480);
    TASSIGN(sin, 22528);
    QBPipe pipe(nullptr, 0, 0);
    Vec<float, 8, 128> raw;
    TPOP<QBPipe, decltype(raw), ONE>(pipe, raw);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    queryRopeVF<decltype(raw), decltype(cos), decltype(rounded)>(rounded.data(), raw.data(), cos.data(), sin.data());
    TFREE<QBPipe, ONE>(pipe);
    computed();
    store_vec<BF, 8, 128, 4096>(data<BF>(args, QUERY) + col, rounded);
}

#endif
#if defined(__DAV_VEC__)
template <int R, int C> using Rows = Tile<TileType::Vec, float, R, C, BLayout::RowMajor, -1, C>;
using Strip = Vec<float, 8, 64>;

// Statistics and numerators have distinct producer frontiers.
constexpr int NUM_BASE = 80 * 1024;
constexpr int MAX_BASE = NUM_BASE + Splits * 512 * sizeof(float);
constexpr int COS_BASE = MAX_BASE + Splits * Record * sizeof(float);
constexpr int SIN_BASE = COS_BASE + 32 * sizeof(float);
constexpr int SINK_BASE = SIN_BASE + 32 * sizeof(float);
static_assert(NUM_BASE >= gather::WINDOW_SCORE_UB + gather::SCORE_BYTES);
static_assert(SINK_BASE + 256 <= gather::SCORE_UB);
constexpr int MERGED_BASE = SINK_BASE + 256;
constexpr int ROUND_BASE = MERGED_BASE + 4096;
constexpr int ABS_BASE = ROUND_BASE + 4096;
constexpr int INV_BASE = ABS_BASE + 256;
constexpr int PACK_BASE = INV_BASE + 256;
constexpr int EXP_BASE = PACK_BASE + 1024;
static_assert(EXP_BASE + 64 <= 240 * 1024);

constexpr int JointFactors = 16384;
static_assert(JointFactors + 512 <= 32768);

// Round each final K64 before OCP exponent extraction. A zero exponent
// stores signed zeros, as in the sign-only mask of the generic encoder.
__simd_callee__ inline void store_head_pair(vector_f32 x, __ubuf__ uint8_t *payload,
                                            __ubuf__ uint16_t *codes, uint16_t pair, MaskReg all,
                                            MaskReg low, MaskReg high, MaskReg one) {
    vector_bf16 bf;
    vector_f32 mag, lo, hi;
    vcvt(bf, x, all, ROUND_R, RS_DISABLE, PART_EVEN);
    vcvt(x, bf, all, PART_EVEN);
    vabs(mag, x, all);
    vcmax(lo, mag, low, MODE_ZEROING);
    vcmax(hi, mag, high, MODE_ZEROING);
    vdup(lo, lo, all, POS_LOWEST, MODE_ZEROING);
    vdup(hi, hi, all, POS_LOWEST, MODE_ZEROING);
    vsel(mag, lo, hi, low);
    vector_s32 e, inv, bias, z;
    vshrs(e, (vector_s32 &)mag, 23, all, MODE_ZEROING);
    vadds(e, e, -8, all, MODE_ZEROING);
    vbr(z, 0);
    vmax(e, e, z, all, MODE_ZEROING);
    vbr(bias, 254);
    vsub(inv, bias, e, all);
    vshls(inv, inv, 23, all);
    MaskReg live;
    vcmps_gt(live, e, 0, all);
    vsel(inv, inv, z, live);
    vmul(x, x, (vector_f32 &)inv, all, MODE_ZEROING);
    vector_f8e4m3 fp8;
    vcvt(fp8, x, all, ROUND_R, RS_ENABLE, PART_P0);
    vsts((vector_u8 &)fp8, payload, pair * 64, PK4_B32, all);
    vector_u32 lower, upper;
    vdup(lower, (vector_u32 &)e, all, POS_LOWEST, MODE_ZEROING);
    vdup(upper, (vector_u32 &)e, all, POS_HIGHEST, MODE_ZEROING);
    vshls(upper, upper, 8u, all);
    vor(lower, lower, upper, all);
    vsts((vector_u16 &)lower, codes, pair, ONEPT_B16, one);
}

// V9 supplies the 21 rescalings and the sink-inclusive reciprocal. Once
// C7 has released PV, keep eight parallel columns live through encoding.
// No 512-element materialization between the sum and the BF16 boundary.
template<class Factors, class Values, class Trig, class Payload, class Codes>
__tf__ __aicore__ inline void reduce_head(typename Factors::TileDType __in__ factors,
                                         typename Values::TileDType __in__ numerators,
                                         typename Trig::TileDType __in__ cosine,
                                         typename Trig::TileDType __in__ sine,
                                         typename Payload::TileDType __out__ payload,
                                         typename Codes::TileDType __out__ codes) {
    auto *f = (__ubuf__ float *)__cce_get_tile_ptr(factors);
    auto *x = (__ubuf__ float *)__cce_get_tile_ptr(numerators);
    auto *c = (__ubuf__ float *)__cce_get_tile_ptr(cosine);
    auto *s = (__ubuf__ float *)__cce_get_tile_ptr(sine);
    auto *dst = (__ubuf__ uint8_t *)__cce_get_tile_ptr(payload);
    auto *exp = (__ubuf__ uint16_t *)__cce_get_tile_ptr(codes);
    static_assert(Values::Rows == 21 && Values::Cols == 512);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto low = pset_b32(PAT_VL32);
        auto one_code = pset_b16(PAT_VL1);
        MaskReg high;
        pnot(high, low, all);
        vector_f32 acc[8], inverse;
        mem_bar(VST_VLD);
        vlds(inverse, f, 64, NORM);
#pragma unroll
        for (uint16_t t = 0; t < 8; ++t) vbr(acc[t], 0.f);
        for (uint16_t p = 0; p < Values::Rows; ++p) {
            vector_f32 scale;
            vlds(scale, f, p, BRC_B32);
#pragma unroll
            for (uint16_t t = 0; t < 8; ++t) {
                vector_f32 value;
                vlds(value, x, p * 512 + t * 64, NORM);
                vmul(value, value, scale, all, MODE_ZEROING);
                vadd(acc[t], acc[t], value, all, MODE_ZEROING);
            }
        }
        // The rotary tail is rounded both before rotation and at the
        // common output conversion. The other seven strips round once.
        vector_u32 lane, partner, pair, one;
        MaskReg even;
        vci((vector_s32 &)lane, 0, INC_ORDER);
        vbr(one, 1u);
        vxor(partner, lane, one, all);
        vshrs(pair, lane, 1, all, MODE_ZEROING);
        vcmp_gt(even, partner, lane, all);
        vector_f32 last, cosv, sinv, swapped, real, imag;
        vector_bf16 rounded;
        vmul(last, acc[7], inverse, all, MODE_ZEROING);
        vcvt(rounded, last, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vcvt(last, rounded, all, PART_EVEN);
        vgather2(cosv, c, pair, all);
        vgather2(sinv, s, pair, all);
        vmuls(sinv, sinv, -1.f, all, MODE_ZEROING);
        vselr((vector_u32 &)swapped, (vector_u32 &)last, partner);
        vmul(last, last, cosv, all, MODE_ZEROING);
        vmul(swapped, swapped, sinv, all, MODE_ZEROING);
        vsub(real, last, swapped, all, MODE_ZEROING);
        vadd(imag, swapped, last, all, MODE_ZEROING);
        vsel(last, real, imag, even);
        store_head_pair(last, dst, exp, 7, all, low, high, one_code);
#pragma unroll
        for (uint16_t t = 0; t < 7; ++t) {
            vmul(acc[t], acc[t], inverse, all, MODE_ZEROING);
            store_head_pair(acc[t], dst, exp, t, all, low, high, one_code);
        }
    }
}

template<int StatsReady, int CompressedReady, int Final>
__aicore__ inline void merge(Args args, int item) {
    using Sink = Vec<float, 1, 8>;
    using Trig = Vec<float, 1, 32>;
    using Factors = Vec<float, 2, 64>;
    using Stats = Vec<float, Splits, Record>;
    using Values = Vec<float, Splits, 512>;
    const int row = item / 8, head = item % 8;
    auto *values = data<float>(args, PARTS) + row * Splits * PART_STRIDE + head * 512;
    auto *stats = data<float>(args, STATS) + row * Splits * Record;
    Factors factors;
    Stats summary;
    Values parts;
    Sink sink;
    Trig cosine, sine;
    TASSIGN(factors, JointFactors);
    load_vec<float, 1, 8>(sink, SINK_BASE, data<float>(args, SINK));
    load_vec<float, 1, 32>(cosine, COS_BASE, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sine, SIN_BASE, data<float>(args, SINE) + row * 32);

    // V9 is independent of the window FIX. V8 covers all compressed
    // numerators. Only the leading five slots depend on C7.
    static_assert(Splits == 5 + 16 && NUM_BASE + Splits * 2048 == MAX_BASE);
    Vec<float, 16, 512> compressed;
    Vec<float, 5, 512> window;
    TASSIGN(parts, NUM_BASE);
    wait_flag_dev(PIPE_MTE2, StatsReady);
    load_vec<float, Splits, Record>(summary, MAX_BASE, stats);
    loaded();
    wait_flag_dev(PIPE_MTE2, CompressedReady);
    load_vec<float, 16, 512, PART_STRIDE>(compressed, NUM_BASE + 5 * 2048, values + 5 * PART_STRIDE);
    wait_intra_block(PIPE_MTE2, Final);
    load_vec<float, 5, 512, PART_STRIDE>(window, NUM_BASE, values);
    jointFactors<Stats, Sink, Factors>(summary.data(), sink.data(), factors.data(), head);
    loaded();
    Vec<int8_t, 1, 512> packed;
    Vec<uint8_t, 1, 64> codes;
    TASSIGN(packed, PACK_BASE);
    TASSIGN(codes, EXP_BASE);
    TEXPANDS(codes, uint8_t{0});
    const auto saved = get_ctrl();
    set_ctrl(static_cast<uint64_t>(1) << 50);
    reduce_head<Factors, Values, Trig, decltype(packed), decltype(codes)>(
        factors.data(), parts.data(), cosine.data(), sine.data(), packed.data(), codes.data());
    set_ctrl(saved);
    computed();
    store_vec<int8_t, 1, 512>(data<int8_t>(args, PAYLOAD) + item * 512, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, SCALES) + (head * 16 + row) * 64, codes);
}

template <int Pitch, int LiveRows = 16, class Input>
__aicore__ inline void quantize(Input &input, __gm__ int8_t *payload, __gm__ uint8_t *scales, int strip) {
    Input scratch;
    Vec<float, 1, 64> maximum, inverse;
    Vec<int8_t, LiveRows, 64> packed;
    Tile<TileType::Vec, uint8_t, 1, 64, BLayout::RowMajor, 1, 64, SLayout::NoneBox, 32> exponents;
    TASSIGN(scratch, ROUND_BASE);
    TASSIGN(maximum, ABS_BASE);
    TASSIGN(inverse, INV_BASE);
    TASSIGN(packed, PACK_BASE);
    TASSIGN(exponents, EXP_BASE);
    if constexpr (LiveRows < 16)
        TEXPANDS(exponents, uint8_t{0});
    if constexpr (Pitch == 1024) {
        TEXPANDS(exponents, uint8_t{127});
        encode1017<false, Input, decltype(packed), decltype(exponents)>(input.data(), packed.data(), exponents.data());
    } else
        quantizeStrip(input, scratch, maximum, inverse, packed, exponents);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if constexpr (Pitch == 4096) {
        Vec<int8_t, 1, 512> lane;
        TASSIGN(lane, PACK_BASE);
        ND<int8_t, 1, 512> out(payload + strip * 512);
        TSTORE(out, lane);
    } else {
        ND<int8_t, LiveRows, 64, Pitch> out(payload + strip * 64);
        TSTORE(out, packed);
    }
    const int record = Pitch == 4096 ? (strip % 8) * 16 + strip / 8 : strip;
    ND<uint8_t, 1, 64> scale(scales + record * 64);
    TSTORE(scale, exponents);
}

#endif
