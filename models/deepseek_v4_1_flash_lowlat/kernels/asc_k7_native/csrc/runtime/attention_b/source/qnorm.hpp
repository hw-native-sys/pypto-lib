// Whole-row producer for the full Target S8 path. The three local L1
// activation ranges are shared by the main and index B projections.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
namespace tree {
using namespace ::dsv41;
using namespace ::pto;
constexpr int Width = SourceContract::Geometry::query_width;
constexpr int Live = SourceContract::Geometry::scan_slots * 4;
static_assert(Live == mk1::Rows && M == 16 && Width == mk1::QaWidth);
static_assert(Live * 64 <= M * Width / 32);

#ifdef __DAV_CUBE__
template<int K, int Slot>
__aicore__ inline void admit(__gm__ F *q, __gm__ S *codes) {
    constexpr int Offset = 512 * Slot;
    constexpr int Base = mk1::PackedSlot + Slot * mk1::QbActivationPitch;
    constexpr int Scale = Base + M * K;
    constexpr uint64_t Pairs = K / 64;
    static_assert(Offset + K <= Width && Scale + M * K / 32 <= aux::source_front::WeightBase);
    using Payload = Tile<TileType::Mat, F, M, K, BLayout::ColMajor, Live, K, SLayout::RowMajor, 512,
                         PadValue::Zero>;
    Payload tile;
    TASSIGN(tile, Base);
    ::dsv41_k7::runtime::reuse::ND<F, Live, K, Width> payload(q + Offset);
    TLOAD(tile, payload);
    set_mte2_nz_para((Pairs << 48) | (Pairs << 32) | (1ULL << 16) | 1);
    A5LoadOp<>::template TLoadCubeInstr<Layout::DN>(
        reinterpret_cast<__cbuf__ uint16_t *>(Scale),
        reinterpret_cast<__gm__ uint16_t *>(codes + Offset / 32), 64, Pairs, Live, 512);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Slot));
}
#endif

#ifdef __DAV_VEC__
using Row = Tile<TileType::Vec,bfloat16_t,1,Width>;
using Payload = Tile<TileType::Vec,uint8_t,1,Width>;
using Codes = Tile<TileType::Vec,uint8_t,1,64>;
using Inverse = Tile<TileType::Vec,float,1,8>;

__simd_callee__ inline void save_bf(__ubuf__ bfloat16_t *dst, vector_f32 value, uint16_t i, MaskReg all) {
    // queryPairMax returns a BF16-rounded value widened exactly to FP32.
    vector_bf16 bf;
    vcvt(bf, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
    vsts(bf, dst, i * 64, PK_B32, all);
}

__tf__ __aicore__ inline void encode_row(Row::TileDType __in__ raw, Row::TileDType __in__ gamma,
                                         Row::TileDType __out__ norm, Payload::TileDType __out__ payload,
                                         Codes::TileDType __out__ codes, Inverse::TileDType __out__ record) {
    auto *x = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(raw);
    auto *gain = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(gamma);
    auto *y = (__ubuf__ bfloat16_t *)__cce_get_tile_ptr(norm);
    auto *dst = (__ubuf__ uint8_t *)__cce_get_tile_ptr(payload);
    auto *scale = (__ubuf__ uint16_t *)__cce_get_tile_ptr(codes);
    auto *out = (__ubuf__ float *)__cce_get_tile_ptr(record);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        const auto low = pset_b32(PAT_VL32);
        const auto one = pset_b16(PAT_VL1);
        MaskReg high;
        pnot(high, low, all);
        vector_f32 inverse;
        queryInverse(inverse, x, all);
        vsts(inverse, out, 0, NORM_B32, pset_b32(PAT_VL8));
        vector_s32 bias;
        vbr(bias, 254);
        for (uint16_t i = 0; i < 20; i += 4) {
            vector_f32 x0, x1, x2, x3, m0, m1, m2, m3;
            queryPairMax(x0, m0, x, gain, inverse, i, all, low, high);
            queryPairMax(x1, m1, x, gain, inverse, i+1, all, low, high);
            queryPairMax(x2, m2, x, gain, inverse, i+2, all, low, high);
            queryPairMax(x3, m3, x, gain, inverse, i+3, all, low, high);
            save_bf(y, x0, i, all);
            save_bf(y, x1, i+1, all);
            save_bf(y, x2, i+2, all);
            save_bf(y, x3, i+3, all);
            queryPairPack(dst, scale, x0, m0, bias, i, all, one);
            queryPairPack(dst, scale, x1, m1, bias, i+1, all, one);
            queryPairPack(dst, scale, x2, m2, bias, i+2, all, one);
            queryPairPack(dst, scale, x3, m3, bias, i+3, all, one);
        }
    }
}

__aicore__ __attribute__((noinline)) inline void write_row(mk1::StageArgs a, __gm__ float *scratch, int row) {
    Row x, gain, norm;
    Payload packed;
    Codes codes;
    Inverse record;
    TASSIGN(gain, 0);
    TASSIGN(x, 2560);
    TASSIGN(norm, 5120);
    TASSIGN(packed, 7680);
    TASSIGN(codes, 8960);
    TASSIGN(record, 9024);
    ::dsv41::GlobalRow<bfloat16_t, Width> g(mk1::data<bfloat16_t>(a, 13));
    ::dsv41::GlobalRow<bfloat16_t, Width> input(mk1::data<bfloat16_t>(a, 11) + row * Width);
    TLOAD(gain, g);
    TEXPANDS(codes, uint8_t{127});
    wait_intra_block(PIPE_MTE2, mk1::RawLocal);
    TLOAD(x, input);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    encode_row(x.data(), gain.data(), norm.data(), packed.data(), codes.data(), record.data());
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    ::dsv41::GlobalRow<uint8_t, Width> q(mk1::data<uint8_t>(a, 15) + row * Width);
    ::dsv41::GlobalRow<uint8_t, 64> s(mk1::data<uint8_t>(a, 16) + row * 64);
    TSTORE(q, packed);
    TSTORE(s, codes);
    set_intra_block(PIPE_MTE3, mk1::QNormReady);
    // Preserve the diagnostic BF16 and inverse records without blocking QB.
    ::dsv41::GlobalRow<bfloat16_t, Width> bf(mk1::data<bfloat16_t>(a, 14) + row * Width);
    ::dsv41::GlobalRow<float, 8> inv(scratch + row * 8);
    TSTORE(bf, norm);
    TSTORE(inv, record);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
}
#endif
} // namespace tree
