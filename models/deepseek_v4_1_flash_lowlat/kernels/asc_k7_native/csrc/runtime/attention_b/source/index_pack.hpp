// Source S8 index projection. Keep the v42 K32 exponent and ties-away
// E2M1 decisions. This path runs concurrently with the V0 main query.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
#ifdef __DAV_VEC__
namespace index_pack {
using namespace ::dsv41;
namespace iq = ::dsv41::aux::source_query;
constexpr int Rows = 1;
constexpr int Width = SourceContract::Geometry::dim;
constexpr int Bytes = Width / 2;
constexpr int Query = ::dsv41::aux::source_front::QueryUb;
constexpr int Out = Query + M * Width * sizeof(float);
constexpr int Cos = Out + Rows * Bytes;
constexpr int Sin = Cos + (Rows + 1) * 32 * sizeof(float);
constexpr int Codes = Sin + (Rows + 1) * 32 * sizeof(float);
static_assert(Codes + 32 * Rows <= scan::WideDotsUb);
static_assert((scan::Pool + 16) * sizeof(int32_t) <= mk1::RopePanelUb);

__simd_callee__ inline void pack_half(__ubuf__ uint8_t *dst, vector_f32 x, vector_s32 &pair,
                                      MaskReg all, MaskReg low, MaskReg high) {
    vector_f32 mag, a, b, peak;
    vabs(mag, x, all);
    vcmax(a, mag, low);
    vcmax(b, mag, high);
    vdup(a, a, all, POS_LOWEST, MODE_ZEROING);
    vdup(b, b, all, POS_LOWEST, MODE_ZEROING);
    vsel(peak, a, b, low);
    // ceil(log2(peak/6)) changes at significand > 1.5. Adding one
    // less than half a mantissa preserves the exact equality case.
    vector_s32 raw, e, inv, bias;
    vadds(raw, (vector_s32 &)peak, (1 << 22) - 1, all, MODE_ZEROING);
    vshrs(e, raw, 23, all, MODE_ZEROING);
    vadds(e, e, -2, all, MODE_ZEROING);
    vmaxs(e, e, 1, all, MODE_ZEROING);
    vmins(e, e, 254, all, MODE_ZEROING);
    vbr(bias, 254);
    vsub(inv, bias, e, all);
    vshls(inv, inv, 23, all);
    vmul(x, x, (vector_f32 &)inv, all, MODE_ZEROING);
    vabs(mag, x, all);

    // Round the positive normal part to one mantissa bit, including
    // the carry into the next exponent. Explicitly encode 0 and 0.5.
    vector_s32 code, one, zero, sign, mask;
    vadds(raw, (vector_s32 &)mag, (1 << 21) - (126 << 23), all, MODE_ZEROING);
    vshrs(code, raw, 22, all, MODE_ZEROING);
    vmaxs(code, code, 2, all, MODE_ZEROING);
    vmins(code, code, 7, all, MODE_ZEROING);
    vbr(one, 1);
    vbr(zero, 0);
    MaskReg small;
    vcmps_lt(small, mag, 0.75f, all);
    vsel(code, one, code, small);
    vcmps_lt(small, mag, 0.25f, all);
    vsel(code, zero, code, small);
    vbr(mask, 8);
    vshrs(sign, (vector_s32 &)x, 28, all, MODE_ZEROING);
    vand(sign, sign, mask, all, MODE_ZEROING);
    vor(code, code, sign, all, MODE_ZEROING);
    vector_s32 even, odd;
    vdintlv(even, odd, code, code);
    vshls(odd, odd, 4, low, MODE_ZEROING);
    vor(even, even, odd, low, MODE_ZEROING);
    vsts(even, (__ubuf__ int32_t *)dst, 0, PK4_B32, low);
    vdup(even, e, all, POS_LOWEST, MODE_ZEROING);
    vdup(odd, e, all, POS_HIGHEST, MODE_ZEROING);
    vshls(odd, odd, 8, all, MODE_ZEROING);
    vor(pair, even, odd, all, MODE_ZEROING);
}

__tf__ __aicore__ inline void encode(iq::Payload<Rows>::TileDType __out__ packet,
                                      iq::Scale<Rows>::TileDType __out__ codes,
                                      iq::Query<Rows>::TileDType __in__ raw,
                                      iq::Angle::TileDType __in__ cosines,
                                      iq::Angle::TileDType __in__ sines) {
    auto *x = (__ubuf__ float *)__cce_get_tile_ptr(raw);
    auto *q = (__ubuf__ uint8_t *)__cce_get_tile_ptr(packet);
    auto *s = (__ubuf__ int32_t *)__cce_get_tile_ptr(codes);
    auto *c = (__ubuf__ float *)__cce_get_tile_ptr(cosines);
    auto *t = (__ubuf__ float *)__cce_get_tile_ptr(sines);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), low = pset_b32(PAT_VL32), high;
        pnot(high, low, all);
        {
            constexpr uint16_t r = 0;
            vector_f32 direct, tail, co, si, even, odd, a, b, real, imag, unused;
            vlds(direct, x, r * Width, NORM);
            vlds(tail, x, r * Width + 64, NORM);
            vlds(co, c, r * 32, NORM);
            vlds(si, t, r * 32, NORM);
            vdintlv(even, odd, tail, tail);
            vmul(a, even, co, low, MODE_ZEROING);
            vmul(b, odd, si, low, MODE_ZEROING);
            vsub(real, a, b, low);
            vmul(a, odd, co, low, MODE_ZEROING);
            vmul(b, even, si, low, MODE_ZEROING);
            vadd(imag, a, b, low);
            vintlv(tail, unused, real, imag);
            vector_s32 first, second;
            pack_half(q + r * Bytes, direct, first, all, low, high);
            pack_half(q + r * Bytes + 32, tail, second, all, low, high);
            vshls(second, second, 16, all, MODE_ZEROING);
            vor(first, first, second, all, MODE_ZEROING);
            vsts(first, s, r * 8, ONEPT_B32, all);
        }
    }
}

__aicore__ __attribute__((noinline)) inline void run(__gm__ int64_t *args, int head, int row) {
    iq::Query<Rows> raw;
    iq::Angle cos, sin;
    iq::Payload<Rows> payload;
    iq::Scale<Rows> scale;
    // The full M16 FIX lands as before. Only one of the live rows
    // is consumed on this rank, for every head and every key stripe.
    TASSIGN(raw, Query + row * Width * sizeof(float));
    TASSIGN(cos, Cos);
    TASSIGN(sin, Sin);
    TASSIGN(payload, Out);
    TASSIGN(scale, Codes);
    Tile<TileType::Vec, float, 1, Rows * 32> cc, ss;
    TASSIGN(cc, Cos);
    TASSIGN(ss, Sin);
    ::dsv41::GlobalRow<float, Rows * 32> from_c(phase2_data<float>(args, 1) + row * 32),
                                          from_s(phase2_data<float>(args, 2) + row * 32);
    TLOAD(cc, from_c);
    TLOAD(ss, from_s);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    wait_intra_block(PIPE_V, aux::source_front::QueryReceived);
    encode(payload.data(), scale.data(), raw.data(), cos.data(), sin.data());
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    Tile<TileType::Vec, uint8_t, Rows, Bytes> p;
    Tile<TileType::Vec, uint8_t, Rows, 32, BLayout::RowMajor, Rows, 4> e;
    TASSIGN(p, Out);
    TASSIGN(e, Codes);
    ::dsv41::GM<uint8_t, Rows, Bytes> out(phase2_data<uint8_t>(args, 3) + row * 2048 + head * Bytes,
                                          {Rows,Bytes}, {Rows,2048});
    ::dsv41::GM<uint8_t, Rows, 4> scales(phase2_data<uint8_t>(args, 4) + row * 128 + head * 4,
                                         {Rows,4}, {Rows,128});
    TSTORE(out, p);
    TSTORE(scales, e);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}
} // namespace index_pack
#endif
