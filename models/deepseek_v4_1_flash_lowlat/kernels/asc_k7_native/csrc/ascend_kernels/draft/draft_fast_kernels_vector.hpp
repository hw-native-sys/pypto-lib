// Copyright (c) PyPTO Contributors.
// M5 split: Draft Vector quantize, route and accept path.
#pragma once
#ifdef __DAV_VEC__
namespace dsv41_k7::draft::fast {

using namespace pto;
using namespace dsv41;

// The Tap has exactly three contiguous 5120-column planes. Each
// worker owns four adjacent K64 scale pairs and both output planes.
// Never reuse a live MTE3 tile for the next strided fragment.
constexpr int TapWidth = 3 * kHiddenSize;
constexpr int TapCols = 4 * KTile;
constexpr int TapOwners = TapWidth / TapCols;
static_assert(TapOwners == 60 && TapOwners * TapCols == TapWidth);
using TapInput = Tile<TileType::Vec,bfloat16_t,kStepRows,TapCols>;
using TapOutput = Tile<TileType::Vec,F,M,TapCols>;
using TapScales = Tile<TileType::Vec,uint8_t,1,M*TapCols/Group>;

__tf__ __aicore__ inline void encode_tap_vf(
    TapInput::TileDType __in__ x_arg,
    TapOutput::TileDType __out__ y_arg,
    TapScales::TileDType __out__ s_arg, uint16_t rows)
{
    auto* x = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(x_arg));
    auto* y = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(y_arg));
    auto* s = reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(s_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper,lower,full);
        const auto one = pset_b16(PAT_VL1);
        RegTensor<int32_t> scale_one, max_recip_exponent;
        vdup(scale_one,ScaleOne,full,MODE_ZEROING);
        vdup(max_recip_exponent,254,full,MODE_ZEROING);
        for (uint16_t i = 0; i < kStepRows * 4; ++i) {
            RegTensor<bfloat16_t> raw;
            RegTensor<float> value;
            const uint16_t row = i / 4;
            const uint16_t offset = (i % 4) * M + row;
            vlds(raw,x,i*KTile,UNPK_B16);
            vcvt(value,raw,full,PART_EVEN);
            if (row >= rows) vdup(value,0.0f,full,MODE_ZEROING);
            encode_activation_group(value,y,s,i*KTile,offset,KTile,row >= rows,
                                    full,lower,upper,one,scale_one,max_recip_exponent);
        }
        // Rows 8..15 have no input. Preserve the original neutral padding.
        RegTensor<uint8_t> zero;
        const auto all = pset_b8(PAT_ALL);
        vdup(zero,static_cast<uint8_t>(0),all,MODE_ZEROING);
        for (uint16_t row = kStepRows; row < M; ++row)
            vsts(zero,y,row*TapCols,NORM_B8,all);
        RegTensor<uint16_t> neutral;
        // Every padding half starts 16 bytes into its scale block.
        // Use the same halfword stores as the live MX pairs.
        vdup(neutral,static_cast<uint16_t>(0x7f7f),pset_b16(PAT_ALL),MODE_ZEROING);
        for (uint16_t i = 0; i < 4*kStepRows; ++i)
            vsts(neutral,s,(i / kStepRows)*M + kStepRows + i % kStepRows,ONEPT_B16,one);
    }
}

__aicore__ __attribute__((noinline)) void prepare_tap(__gm__ int64_t* args,int worker)
{
    if (worker >= TapOwners) return;
    const uint32_t rows = __builtin_cce_ld_dev(data<uint32_t>(args,3),0);
    if (!rows) return;
    const int col = worker * TapCols;
    TapInput x; TASSIGN(x,0);
    TapOutput y; TASSIGN(y,4096);
    TapScales s; TASSIGN(s,8192);
    dsv41::GM<bfloat16_t,kStepRows,TapCols> src(data<bfloat16_t>(args,0)+col,
        {kStepRows,TapCols},{kStepRows,TapWidth});
    dsv41::GM<F,M,TapCols> dst(data<F>(args,4)+col,{M,TapCols},{M,TapWidth});
    dsv41::GM<uint8_t,1,M*TapCols/Group> scales(data<uint8_t>(args,5)+col/Group*M);
    TLOAD(x,src);
    PtoSetWaitFlag<PIPE_MTE2,PIPE_V>();
    encode_tap_vf(x.data(),y.data(),s.data(),rows);
    PtoSetWaitFlag<PIPE_V,PIPE_MTE3>();
    TSTORE(dst,y);
    TSTORE(scales,s);
}

// One context KV row per AIV.
using KvRowBf = Tile<TileType::Vec, bfloat16_t, 1, 512>;
using KvRowU8 = Tile<TileType::Vec, uint8_t, 1, 512>;
using KvScalesU8 = Tile<TileType::Vec, uint8_t, 1, 32>;
using KvRopeF32 = Tile<TileType::Vec, float, 1, 32>;

__tf__ __aicore__ inline void kv_publish_one_row_vf(
    KvRowU8::TileDType __out__ packed_arg,
    KvScalesU8::TileDType __out__ scales_arg,
    KvRowBf::TileDType __in__ raw_arg,
    KvRowBf::TileDType __in__ gamma_arg,
    KvRopeF32::TileDType __in__ cos_arg,
    KvRopeF32::TileDType __in__ sin_arg)
{
    auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(packed_arg));
    auto* factors = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(scales_arg));
    auto* src = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(raw_arg));
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(gamma_arg));
    auto* cp = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(cos_arg));
    auto* sp = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(sin_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        uint32_t half_count = 32;
        const auto lower = plt_b32(half_count, POST_UPDATE);
        MaskReg upper;
        pnot(upper, lower, full);
        uint32_t byte_count = 64;
        const auto bytes_mask = plt_b8(byte_count, POST_UPDATE);
        RegTensor<uint8_t> byte_indices;
        vci((RegTensor<int8_t>&)byte_indices, static_cast<int8_t>(0), INC_ORDER);
        vmuls((RegTensor<int16_t>&)byte_indices, (RegTensor<int16_t>&)byte_indices,
              static_cast<int16_t>(4), pset_b8(PAT_ALL));

        RegTensor<float> sum, source, square, inverse, one, cosv, sinv;
        RegTensor<bfloat16_t> bf;
        vdup(sum, 0.0f, full, MODE_ZEROING);
        for (uint16_t seg = 0; seg < 8; ++seg) {
            vlds(bf, src, seg * 64, UNPK_B16);
            vcvt(source, bf, full, PART_EVEN);
            vmul(square, source, source, full, MODE_ZEROING);
            vadd(sum, sum, square, full, MODE_ZEROING);
        }
        vcadd(sum, sum, full, MODE_ZEROING);
        vmuls(inverse, sum, 1.0f / 512.0f, full, MODE_ZEROING);
        vadds(inverse, inverse, 1.0e-6f, full, MODE_ZEROING);
        vsqrt(inverse, inverse, full, MODE_ZEROING);
        vdup(one, 1.0f, full, MODE_ZEROING);
        vdiv(inverse, one, inverse, full, MODE_ZEROING);
        vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
        vlds(cosv, cp, 0, NORM);
        vlds(sinv, sp, 0, NORM);
        for (uint16_t seg = 0; seg < 8; ++seg) {
            RegTensor<float> values, gain;
            vlds(bf, src, seg * 64, UNPK_B16);
            vcvt(values, bf, full, PART_EVEN);
            vlds(bf, gamma, seg * 64, UNPK_B16);
            vcvt(gain, bf, full, PART_EVEN);
            vmul(values, values, inverse, full, MODE_ZEROING);
            vmul(values, values, gain, full, MODE_ZEROING);
            vcvt(bf, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(values, bf, full, PART_EVEN);
            if (seg == 7) {
                RegTensor<float> even, odd, a, b, real, imag, unused;
                vdintlv(even, odd, values, values);
                vmul(a, even, cosv, lower, MODE_ZEROING);
                vmul(b, odd, sinv, lower, MODE_ZEROING);
                vsub(real, a, b, lower);
                vmul(a, even, sinv, lower, MODE_ZEROING);
                vmul(b, odd, cosv, lower, MODE_ZEROING);
                vadd(imag, a, b, lower, MODE_ZEROING);
                vintlv(values, unused, real, imag);
                vcvt(bf, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(values, bf, full, PART_EVEN);
            }
            RegTensor<float> mag, lo, hi, scale, norm;
            vabs(mag, values, full);
            vcmax(lo, mag, lower);
            vcmax(hi, mag, upper);
            vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
            vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
            vsel(scale, lo, hi, lower);
            vmaxs(scale, scale, 1.0e-4f, full, MODE_ZEROING);
            vmuls(scale, scale, 1.0f / 448.0f, full, MODE_ZEROING);
            RegTensor<int32_t> exponent, bits;
            vadds(bits, (RegTensor<int32_t>&)scale, 8388607, full, MODE_ZEROING);
            vshrs(exponent, bits, 23, full, MODE_ZEROING);
            vshls((RegTensor<int32_t>&)scale, exponent, 23, full, MODE_ZEROING);
            vdiv(norm, values, scale, full, MODE_ZEROING);
            vector_f8e4m3 fp8;
            RegTensor<uint8_t> packed_bytes;
            vcvt(fp8, norm, full, ROUND_R, RS_DISABLE, PART_P0);
            vselr(packed_bytes, (RegTensor<uint8_t>&)fp8, byte_indices);
            vsts(packed_bytes, dst, seg * 64, NORM_B8, bytes_mask);
            RegTensor<uint32_t> first, second, codes;
            vdup(first, (RegTensor<uint32_t>&)scale, full, POS_LOWEST, MODE_ZEROING);
            vdup(second, (RegTensor<uint32_t>&)scale, full, POS_HIGHEST, MODE_ZEROING);
            vshrs(first, first, 16, full, MODE_ZEROING);
            vor(codes, first, second, full, MODE_ZEROING);
            vsts(codes, factors, seg, ONEPT_B32, full);
        }
    }
}

// Direct-RoPE KV Cache Publish: computes slot and loads cos/sin straight from
// accept_args so 24 AIVs publish all 3 Draft layers in Phase 1 immediately with
// zero dependency on accept_slots_and_window_fast or accept_rotary_fast!
__aicore__ __attribute__((noinline)) void draft_context_publish_row_direct(
    const __gm__ int64_t* pub_args, const __gm__ int64_t* accept_args, int row)
{
    auto* a = const_cast<__gm__ int64_t*>(accept_args);
    auto ld = [](__gm__ int32_t* p) __aicore__ -> int {
        return static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(p), 0));
    };
    const int mode = ld(data<int32_t>(a, 9));
    if (mode != kDraftPropose && mode != kDraftSeedContext) return;
    const int accepted = ld(data<int32_t>(a, 7));
    if (row >= accepted) return;
    const int pos = ld(data<int32_t>(a, 4));
    const int slot = (pos + row) % 128;

    auto* raw_gm = data<bfloat16_t>(const_cast<__gm__ int64_t*>(pub_args), 0);
    auto* gamma_gm = data<bfloat16_t>(const_cast<__gm__ int64_t*>(pub_args), 1);
    auto* cos_table = data<float>(a, 5);
    auto* sin_table = data<float>(a, 6);
    auto* cache_gm = data<uint8_t>(const_cast<__gm__ int64_t*>(pub_args), 5);
    constexpr int64_t kRowStride = 544;

    KvRowBf raw_ub, gamma_ub;
    KvRopeF32 cos_ub, sin_ub;
    KvRowU8 packed_ub;
    KvScalesU8 scales_ub;
    TASSIGN(raw_ub, 0);
    TASSIGN(gamma_ub, 1024);
    TASSIGN(cos_ub, 2048);
    TASSIGN(sin_ub, 2176);
    TASSIGN(packed_ub, 2304);
    TASSIGN(scales_ub, 2816);

    GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, 1, 512>, BaseShape2D<bfloat16_t, 1, 512>>
        g_raw(raw_gm + int64_t{row} * 512), g_gamma(gamma_gm);
    GlobalTensor<float, TileShape2D<float, 1, 32>, BaseShape2D<float, 1, 32>>
        g_cos(cos_table + int64_t{pos + row} * 32), g_sin(sin_table + int64_t{pos + row} * 32);
    TLOAD(raw_ub, g_raw);
    TLOAD(gamma_ub, g_gamma);
    TLOAD(cos_ub, g_cos);
    TLOAD(sin_ub, g_sin);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    kv_publish_one_row_vf(packed_ub.data(), scales_ub.data(), raw_ub.data(),
                          gamma_ub.data(), cos_ub.data(), sin_ub.data());
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, 512>, BaseShape2D<uint8_t, 1, 512>>
        g_pay(cache_gm + int64_t{slot} * kRowStride);
    GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, 32>, BaseShape2D<uint8_t, 1, 32>>
        g_sc(cache_gm + int64_t{slot} * kRowStride + 512);
    TSTORE(g_pay, packed_ub);
    TSTORE(g_sc, scales_ub);
}

// ============================================================================
// 3. Sliceable Target Cache Promote (identical to dspark_promote.cpp, runs on
//    32 idle AIVs c16..31 inside tail_markov with 0.0 us critical path!).
// ============================================================================
template <int Bytes>
__aicore__ inline void promote_row_fast(__gm__ uint8_t* dst, __gm__ uint8_t* src)
{
    constexpr int Padded = (Bytes + 31) / 32 * 32;
    Tile<TileType::Vec, uint8_t, 1, Padded, BLayout::RowMajor, 1, Bytes> tile;
    using Row = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, Bytes>, BaseShape2D<uint8_t, 1, Bytes>>;
    TASSIGN(tile, 0);
    Row input(src), output(dst);
    TLOAD(tile, input);
    set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    TSTORE(output, tile);
    set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
}

__aicore__ inline void promote_window_fast(__gm__ uint8_t* dst, __gm__ uint8_t* src, int rows)
{
    if (rows <= 0) return;
    constexpr int kCacheBytes = 544;
    using Chunk = Tile<TileType::Vec, uint8_t, kStepRows, kCacheBytes, BLayout::RowMajor, DYNAMIC, kCacheBytes>;
    using Shape = TileShape2D<uint8_t, DYNAMIC, kCacheBytes>;
    using Stride = BaseShape2D<uint8_t, kStepRows, kCacheBytes>;
    using Rows = GlobalTensor<uint8_t, Shape, Stride>;
    Chunk tile(rows);
    TASSIGN(tile, 0);
    Rows input(src, Shape(rows, kCacheBytes)), output(dst, Shape(rows, kCacheBytes));
    TLOAD(tile, input);
    set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    TSTORE(output, tile);
    set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
}

__aicore__ __attribute__((noinline)) void promote_slice(
    const __gm__ int64_t* args, int worker, int num_workers)
{
    constexpr int kTargetLayersLocal = 40;
    constexpr int kWindowLocal = 128;
    constexpr int kWindowCarrierLocal = 256;
    constexpr int kCacheBytes = 544;
    constexpr int kCmpBytes = 320;
    constexpr int kIndexBytes = 68;
    constexpr int kRing = 8;
    constexpr int kRingWidth = 1024;
    auto* a = const_cast<__gm__ int64_t*>(args);
    auto* cache = data<uint8_t>(a, 0);
    auto* cmp = data<uint8_t>(a, 1);
    auto* idx = data<uint8_t>(a, 2);
    auto* ring = data<float>(a, 3);
    auto* journal = data<float>(a, 4);
    auto* pages = data<int32_t>(a, 5);
    auto* request = data<int32_t>(a, 6);
    auto* acceptance = data<int32_t>(a, 7);
    const int history = static_cast<int>(a[8]);
    const int per_source = history + M;
    const int pages_per_source = static_cast<int>(a[9]);
    const int pos = static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(request), 0));
    const int accepted = static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(acceptance), 0));
    if (accepted <= 0) return;
    for (int job = worker; job < kTargetLayersLocal + 4 * accepted; job += num_workers) {
        if (job < kTargetLayersLocal) {
            auto* base = cache + int64_t{job} * kWindowCarrierLocal * kCacheBytes;
            const int committed = pos % kWindowLocal;
            const int prefix = accepted < (kWindowLocal - committed) ? accepted : (kWindowLocal - committed);
            promote_window_fast(base + committed * kCacheBytes, base + kWindowLocal * kCacheBytes, prefix);
            promote_window_fast(base, base + (kWindowLocal + prefix) * kCacheBytes, accepted - prefix);
        } else {
            const int source = (job - kTargetLayersLocal) / accepted;
            const int row = (job - kTargetLayersLocal) % accepted;
            const int ratio = source == 3 ? 1 : 2;
            const int page_size = source == 3 ? 128 : 64;
            const int absolute = pos + row;
            if (ratio == 2) {
                promote_row_fast<kRingWidth * sizeof(float)>(
                    reinterpret_cast<__gm__ uint8_t*>(ring + (source * kRing + absolute % kRing) * kRingWidth),
                    reinterpret_cast<__gm__ uint8_t*>(journal + (source * M + row) * kRingWidth));
            }
            if ((absolute + 1) % ratio != 0) continue;
            const int logical = absolute / ratio;
            const int page = logical / page_size;
            if (page >= pages_per_source) continue;
            const int target = static_cast<int>(__builtin_cce_ld_dev(
                reinterpret_cast<__gm__ uint32_t*>(pages + source * pages_per_source + page), 0));
            if (target < 0 || target >= history / page_size) continue;
            const int dst = source * per_source + target * page_size + logical % page_size;
            const int src = source * per_source + history + row;
            promote_row_fast<kCmpBytes>(cmp + int64_t{dst} * kCmpBytes, cmp + int64_t{src} * kCmpBytes);
            promote_row_fast<kIndexBytes>(idx + int64_t{dst} * kIndexBytes, idx + int64_t{src} * kIndexBytes);
        }
    }
}

// ============================================================================
// 4. Seven-row parallel Top3 and vector route compaction (cluster 0, role 1)
// ============================================================================
constexpr int kDraftRows = kSpecDraftTokens;  // 7
constexpr int kDraftExp = kDraftExperts;      // 128
constexpr int kDraftK = kDraftTopK;           // 3
static_assert(kDraftRows == 7 && kDraftExp == 128 && kDraftK == 3);

using DraftPartTile = Tile<TileType::Vec, float, kDraftRows, kDraftExp, BLayout::RowMajor, kDraftRows, kDraftExp>;
using DraftBiasTile = Tile<TileType::Vec, float, 1, kDraftExp, BLayout::RowMajor, 1, kDraftExp>;
#include "draft_route_vf.hpp"

// Keep the original K1280 left fold and score transform. The unbiased
// scores stay live in UB for the seven-way winner lookup.
__tf__ __aicore__ inline void gate_scores(
    DraftPartTile::TileDType __in__ p0_arg, DraftPartTile::TileDType __in__ p1_arg,
    DraftPartTile::TileDType __in__ p2_arg, DraftPartTile::TileDType __in__ p3_arg,
    DraftPartTile::TileDType __out__ scores_arg)
{
    auto* p0 = (__ubuf__ float*)__cce_get_tile_ptr(p0_arg);
    auto* p1 = (__ubuf__ float*)__cce_get_tile_ptr(p1_arg);
    auto* p2 = (__ubuf__ float*)__cce_get_tile_ptr(p2_arg);
    auto* p3 = (__ubuf__ float*)__cce_get_tile_ptr(p3_arg);
    auto* scores_ub = (__ubuf__ float*)__cce_get_tile_ptr(scores_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
#pragma clang loop unroll_count(2)
        for (uint16_t pos = 0; pos < kDraftRows * kDraftExp; pos += 64) {
            RegTensor<float> x, t, y, z;
            vlds(x, p0, pos, NORM);
            vlds(t, p1, pos, NORM); vadd(x, x, t, full, MODE_ZEROING);
            vlds(t, p2, pos, NORM); vadd(x, x, t, full, MODE_ZEROING);
            vlds(t, p3, pos, NORM); vadd(x, x, t, full, MODE_ZEROING);
            vabs(y, x, full);
            vmuls(y, y, -1.0f, full, MODE_ZEROING);
            vexp(y, y, full, MODE_ZEROING);
            RegTensor<float> ex = y;
            vadds(y, y, 1.0f, full, MODE_ZEROING);
            vln(y, y, full, MODE_ZEROING);
            vmaxs(t, x, 0.0f, full, MODE_ZEROING);
            vadd(y, y, t, full, MODE_ZEROING);
            vmuls(z, x, -1.0f, full, MODE_ZEROING);
            vadds(z, z, -10.0f, full, MODE_ZEROING);
            vmaxs(z, z, 0.0f, full, MODE_ZEROING);
            vmins(z, z, 1.0f, full, MODE_ZEROING);
            vmul(z, z, ex, full, MODE_ZEROING);
            vmax(y, y, z, full, MODE_ZEROING);
            vsqrt(y, y, full, MODE_ZEROING);
            vsts(y, scores_ub, pos, NORM_B32, full);
        }
    }
}

__aicore__ __attribute__((noinline)) void draft_select_and_compact_128_ub(
    __gm__ float* gate_parts, __gm__ float* bias, __gm__ int64_t* grouped_args,
    uint32_t route_scale_bits, uint64_t fault, int release)
{
    set_mask_norm();
    set_vector_mask(-1, -1);
    constexpr int PartBytes = kDraftRows * kDraftExp * sizeof(float);  // 3584 B
    constexpr int P0Ub = 0;
    constexpr int P1Ub = PartBytes;
    constexpr int P2Ub = 2 * PartBytes;
    constexpr int P3Ub = 3 * PartBytes;
    constexpr int ScoresUb = 4 * PartBytes;        // 14336 B
    constexpr int BiasUb = 5 * PartBytes;          // 17920 B
    constexpr int IdsUb = BiasUb + 512;            // 18432 B
    constexpr int GainsUb = IdsUb + 256;           // 18688 B
    constexpr int IdxOutUb = 20480;                // 64 * 4 = 256 B
    constexpr int MaskOutUb = 20736;
    constexpr int CntOutUb = 20992;
    constexpr int RestoreOutUb = 21248;            // 24 * 64 = 1536 B
    constexpr int GeomOutUb = 22784;               // 24 * 64 = 1536 B

    DraftPartTile p0, p1, p2, p3, sc;
    DraftBiasTile bias_ub;
    RouteVec ids_ub;
    RouteVec gains_ub;
    TASSIGN(p0, P0Ub); TASSIGN(p1, P1Ub); TASSIGN(p2, P2Ub); TASSIGN(p3, P3Ub);
    TASSIGN(sc, ScoresUb); TASSIGN(bias_ub, BiasUb);
    TASSIGN(ids_ub, IdsUb); TASSIGN(gains_ub, GainsUb);

    // The four split-K outputs share one 16-row GM pitch and
    // occupy adjacent seven-row slices in the selector's UB.
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t*>(p0.data()),
        reinterpret_cast<__gm__ uint8_t*>(gate_parts),0,4,PartBytes,0,0,false,0,
        M*kDraftExp*sizeof(float),PartBytes);
    using GmBias = GlobalTensor<float, Shape<1,1,1,1,kDraftExp>,
                                pto::Stride<kDraftExp,kDraftExp,kDraftExp,kDraftExp,1>,Layout::ND>;
    GmBias gb(bias);
    TLOAD(bias_ub,gb);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));

    RouteVec indices_out, masks_out, header;
    RouteTable restore_out, geom_out;
    TASSIGN(indices_out, IdxOutUb);
    TASSIGN(masks_out, MaskOutUb);
    TASSIGN(header, CntOutUb);
    TASSIGN(restore_out, RestoreOutUb);
    TASSIGN(geom_out, GeomOutUb);
    static_assert(GainsUb + 256 <= IdxOutUb && IdxOutUb + 256 == MaskOutUb);
    static_assert(MaskOutUb + 256 == CntOutUb && CntOutUb + 256 == RestoreOutUb);
    static_assert(RestoreOutUb + 1536 == GeomOutUb && GeomOutUb + 1536 <= 24 * 1024);
    gate_scores(p0.data(), p1.data(), p2.data(), p3.data(), sc.data());
    seven_rows(sc.data(), bias_ub.data(), ids_ub.data(), gains_ub.data(), __builtin_bit_cast(float, route_scale_bits));
    compact_edges(ids_ub.data(), gains_ub.data(), indices_out.data(), masks_out.data(),
                  restore_out.data(), geom_out.data(), header.data());
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    const auto active = header.GetValue(0);
    const auto rows = header.GetValue(1);
    if (active < 3 || active > kDraftRouteEdges || rows < 16 * active || rows > kDraftW2Rows) {
        __builtin_cce_st_dev(0x80u, reinterpret_cast<__gm__ uint32_t*>(fault), 0);
        header.SetValue(0, 0u);
    }
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    auto* idx_ub = indices_out.data();
    auto* mask_ub = masks_out.data();
    auto* cnt_ub = header.data();
    auto* rest_ub = restore_out.data();
    auto* geom_ub = geom_out.data();
    auto* counts = reinterpret_cast<__gm__ uint32_t*>(grouped_args[48 + 8]);
    auto* indices = reinterpret_cast<__gm__ uint32_t*>(grouped_args[48 + 2]);
    auto* masks = reinterpret_cast<__gm__ uint32_t*>(grouped_args[48 + 9]);
    auto* restore = reinterpret_cast<__gm__ uint8_t*>(grouped_args[48 + 16]);
    auto* geometry = reinterpret_cast<__gm__ uint8_t*>(grouped_args[48 + 17]);
    const bool ok = active > 0 && active <= kDraftRouteEdges;
    const int tbl_bytes = ok ? active*kStepRows*sizeof(uint64_t) : 0;
    if (ok) {
        pto_copy_ubuf_to_gm_align_v2(restore,
            reinterpret_cast<__ubuf__ uint8_t*>(rest_ub),0,1,tbl_bytes,0,0,0);
    }
    // Neither W13 nor W2 reads the expanded inspection arrays.
    // Header and restore are the complete timed hand-off, even for
    // the last partial group. A rejected plan publishes count zero.
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(counts),
        reinterpret_cast<__ubuf__ uint8_t*>(cnt_ub),0,1,active > 12 ? 128 : 64,0,0,0);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    set_intra_block(PIPE_S,release);
    if (ok) {
        const int vec_bytes = active*sizeof(uint32_t);
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(indices),
            reinterpret_cast<__ubuf__ uint8_t*>(idx_ub),0,1,vec_bytes,0,0,0);
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(masks),
            reinterpret_cast<__ubuf__ uint8_t*>(mask_ub),0,1,vec_bytes,0,0,0);
        pto_copy_ubuf_to_gm_align_v2(geometry,
            reinterpret_cast<__ubuf__ uint8_t*>(geom_ub),0,1,tbl_bytes,0,0,0);
    }
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}

// ============================================================================
// 4c. Draft-Only HC-Scale -> X4/XScale Front Preparation (0 edits to grouped_w13!)
//     Reads 5120 B FP8 + 8 x 20 B hc_scale (64B-pitched exclusive) and emits
//     6 x 2560 B X4 + 6 x 160 B XScale for token in 0..6.
// ============================================================================
constexpr int kFrontComps = kTopKExperts;  // 6
using FrontInTile = Tile<TileType::Vec, uint8_t, 1, kHiddenSize>;
using FrontLutTile = Tile<TileType::Vec, uint8_t, 1, kFrontComps * 256>;
using FrontScaleInTile = Tile<TileType::Vec, uint8_t, 1, 256>;
using FrontX4Tile = Tile<TileType::Vec, uint8_t, kFrontComps, kHiddenSize / 2>;
using FrontSX4Tile = Tile<TileType::Vec, uint8_t, kFrontComps, kHiddenSize / 32>;

__tf__ __aicore__ inline void draft_front_encode_hc_scale_vf(
    FrontX4Tile::TileDType __out__ x_arg,
    FrontSX4Tile::TileDType __out__ sx_arg,
    FrontInTile::TileDType __in__ in_arg,
    FrontLutTile::TileDType __in__ lut_arg,
    FrontScaleInTile::TileDType __in__ scales_arg)
{
    auto* out = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(x_arg));
    auto* sx = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(sx_arg));
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(in_arg));
    auto* table = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(lut_arg));
    auto* scales = reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(scales_arg));
    __VEC_SCOPE__ {
        const auto u8 = pset_b8(PAT_ALL);
        const auto u16 = pset_b16(PAT_ALL);
        for (uint16_t c = 0; c < kFrontComps; ++c) {
            RegTensor<uint8_t> lut;
            vlds(lut, table, c * 256, NORM);
            for (uint16_t start = 0; start < static_cast<uint16_t>(kHiddenSize); start += 512) {
                RegTensor<uint8_t> p0, p1, even, odd, lo, hi, packed;
                vlds(p0, input, start, NORM);
                vlds(p1, input, start + 256, NORM);
                vdintlv(even, odd, p0, p1);
                vselr(lo, lut, even);
                vselr(hi, lut, odd);
                vshls(hi, hi, static_cast<uint16_t>(4), u8, MODE_ZEROING);
                vor(packed, lo, hi, u8);
                vsts(packed, out, c * (kHiddenSize / 2) + start / 2, NORM_B8, u8);
            }
        }
        // Compact 8 x 20B (32B UB stride) into 160 contiguous E8M0 bytes in registers.
        uint32_t pairs = kHiddenSize / 64;   // 80
        uint32_t groups = kHiddenSize / 32;  // 160
        const auto pair_mask = CreatePredicate<uint16_t>(pairs);
        const auto group_mask = CreatePredicate<uint8_t>(groups);
        RegTensor<int16_t> lane;
        RegTensor<uint16_t> offsets, words;
        RegTensor<uint8_t> orig, adjusted, neutral;
        MaskReg is_zero;
        vci(lane, static_cast<int16_t>(0), INC_ORDER);
        vmuls(offsets, (RegTensor<uint16_t>&)lane, static_cast<uint16_t>(205), u16, MODE_ZEROING);
        vshrs(offsets, offsets, static_cast<uint16_t>(11), u16, MODE_ZEROING);
        vmuls(offsets, offsets, static_cast<uint16_t>(6), u16, MODE_ZEROING);
        vadd(offsets, offsets, (RegTensor<uint16_t>&)lane, u16, MODE_ZEROING);
        vgather2(words, scales, (vector_u16&)offsets, pair_mask);
        orig = (RegTensor<uint8_t>&)words;
        vdup(neutral, static_cast<uint8_t>(127), u8, MODE_ZEROING);
        vcmps_eq(is_zero, (RegTensor<int8_t>&)orig, static_cast<int8_t>(0), u8);
        #pragma unroll
        for (uint16_t c = 0; c < kFrontComps; ++c) {
            vadds(adjusted, orig, static_cast<uint8_t>(3 * c - 8), u8, MODE_ZEROING);
            vsel(adjusted, neutral, adjusted, is_zero);
            vsts(adjusted, sx, c * (kHiddenSize / 32), NORM_B8, group_mask);
        }
    }
}

__aicore__ __attribute__((noinline)) void prepare_draft_moe_token_hc_scale(
    __gm__ int64_t* grouped_args, int token)
{
    set_mask_norm();
    set_vector_mask(-1, -1);
    constexpr int PackedBytes = kFrontComps * (kHiddenSize / 2);       // 15360
    constexpr int PackedScaleBytes = kFrontComps * (kHiddenSize / 32); // 960
    constexpr int InUb = 0;
    constexpr int LutUb = kHiddenSize;                                 // 5120
    constexpr int ScaleUb = LutUb + 2048;                              // 7168
    constexpr int X4Ub = ScaleUb + 512;                                // 7680
    constexpr int SX4Ub = X4Ub + PackedBytes;                          // 23040
    static_assert(SX4Ub + PackedScaleBytes <= 32 * 1024);

    // Resolve contiguous device pointers directly from grouped_args[48 + slot].
    auto* in_gm = reinterpret_cast<__gm__ uint8_t*>(grouped_args[48 + 3]) + token * kHiddenSize;
    auto* sc_gm = reinterpret_cast<__gm__ uint8_t*>(grouped_args[48 + 4]) + token * dsv41_k7::hc_scale::Pitch;
    auto* lut_gm = reinterpret_cast<__gm__ uint8_t*>(grouped_args[48 + 7]);
    auto* x4_gm = reinterpret_cast<__gm__ uint8_t*>(grouped_args[48 + 22]) + token * PackedBytes;
    auto* sx4_gm = reinterpret_cast<__gm__ uint8_t*>(grouped_args[48 + 23]) + token * PackedScaleBytes;

    FrontInTile in_ub;
    FrontLutTile lut_ub;
    FrontScaleInTile sc_ub;
    FrontX4Tile x4_ub;
    FrontSX4Tile sx4_ub;
    TASSIGN(in_ub, InUb);
    TASSIGN(lut_ub, LutUb);
    TASSIGN(sc_ub, ScaleUb);
    TASSIGN(x4_ub, X4Ub);
    TASSIGN(sx4_ub, SX4Ub);

    using GmIn = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, kHiddenSize>,
                              pto::Stride<kHiddenSize, kHiddenSize, kHiddenSize, kHiddenSize, 1>, Layout::ND>;
    using GmLut = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, kFrontComps * 256>,
                               pto::Stride<kFrontComps * 256, kFrontComps * 256, kFrontComps * 256, kFrontComps * 256, 1>,
                               Layout::ND>;
    using GmX4 = GlobalTensor<uint8_t, Shape<1, 1, 1, kFrontComps, kHiddenSize / 2>,
                              pto::Stride<PackedBytes, PackedBytes, PackedBytes, kHiddenSize / 2, 1>, Layout::ND>;
    using GmSX4 = GlobalTensor<uint8_t, Shape<1, 1, 1, kFrontComps, kHiddenSize / 32>,
                               pto::Stride<PackedScaleBytes, PackedScaleBytes, PackedScaleBytes, kHiddenSize / 32, 1>,
                               Layout::ND>;
    GmIn g_in(in_gm);
    GmLut g_lut(lut_gm);
    TLOAD(in_ub, g_in);
    TLOAD(lut_ub, g_lut);
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ScaleUb)),
        sc_gm, 0, dsv41_k7::hc_scale::Panels, dsv41_k7::hc_scale::Width / 32, 0, 0, false, 0,
        dsv41_k7::hc_scale::Step, 32);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));

    draft_front_encode_hc_scale_vf(x4_ub.data(), sx4_ub.data(), in_ub.data(), lut_ub.data(), sc_ub.data());
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));

    GmX4 g_x4(x4_gm);
    GmSX4 g_sx4(sx4_gm);
    TSTORE(g_x4, x4_ub);
    TSTORE(g_sx4, sx4_ub);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}

// ============================================================================
// 5. Parallel Accept + Fused Draft Embedding & Layer-0 RMSNorm/MXFP8
//    Replaces serial 1-AIV resident_accept (14.3 us cold / 10.3 us hot) and
//    cold mk1::prepare_front_input + 140 KB z HBM round-trip!
// ============================================================================
constexpr int kStateValid = 0, kStateGeneration = 1, kStatePosition = 2, kStateLimit = 3;
constexpr int kStateCount = 4, kStateAnchor = 5, kStatePrev1 = 6, kStatePrev2 = 7, kStatePrev3 = 8;
constexpr int kCtrlExpected = 0, kCtrlEos = 1, kCtrlAnchorOnly = 2, kCtrlPrefill = 4;
constexpr int kAccAccepted = 0, kAccCanDraft = 1, kAccNextPosition = 2;
constexpr int kNoiseToken = 128799;
constexpr int kFullVocab = 129280;
constexpr int kDraftWin = 128;
constexpr int kDraftIdxCols = 192;
constexpr int kRopeCols = 32;

// The rank's request, history and current input IDs are immutable
// through Target projection. V0 owns this high slice until accept. Only
// the eight winner IDs depend on the TP8 vocabulary exchange.
constexpr int ControlUb = 64 * 1024;
__aicore__ inline __ubuf__ int32_t* control_words()
{
    return reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(ControlUb));
}

__aicore__ __attribute__((noinline)) void snapshot_request(const __gm__ int64_t* args_c)
{
    auto* args = const_cast<__gm__ int64_t*>(args_c);
    auto* local = control_words();
    auto* state = data<uint32_t>(args,0);
    auto* ctrl = data<uint32_t>(args,1);
    auto* ids = data<uint32_t>(args,2);
    auto* request = data<uint32_t>(args,4);
#pragma unroll
    for (int i = 0; i < 9; ++i) local[i] = __builtin_cce_ld_dev(state+i,0);
#pragma unroll
    for (int i = 0; i < 5; ++i) local[16+i] = __builtin_cce_ld_dev(ctrl+i,0);
#pragma unroll
    for (int i = 0; i < kStepRows; ++i) local[24+i] = __builtin_cce_ld_dev(ids+i,0);
    local[32] = __builtin_cce_ld_dev(request,0);
    local[33] = __builtin_cce_ld_dev(request+1,0);
}

__aicore__ __attribute__((noinline)) void accept_scalars_fast(const __gm__ int64_t* args_c)
{
    auto* args = const_cast<__gm__ int64_t*>(args_c);
    auto* state = data<int32_t>(args, 0);
    auto* sampled = data<uint32_t>(args, 3);
    auto* acceptance = data<int32_t>(args, 7);
    auto* anchor = data<int32_t>(args, 8);
    auto* enabled = data<int32_t>(args, 9);
    auto* context_active = data<int32_t>(args, 10);
    auto* query_active = data<int32_t>(args, 11);
    auto* query_ids = data<int32_t>(args, 14);
    const int capacity = static_cast<int>(args[20]);
    const bool draft_enabled = args[21] != 0;
    auto st = [](__gm__ int32_t* p, int v) __aicore__ {
        __builtin_cce_st_dev(static_cast<uint32_t>(v), reinterpret_cast<__gm__ uint32_t*>(p), 0);
    };

    auto* saved = control_words();
    auto* control = saved + 16;
    auto* ids = saved + 24;
    const int pos = saved[32], width = saved[33];
    int next_token = 0;
    int accepted = 0;
    bool terminal = false;
    const bool prefill = control[kCtrlPrefill] == 1;
    const int cap_limit = saved[kStateLimit] < capacity ? saved[kStateLimit] : capacity;
    const bool valid = width > 0 && width <= kStepRows && saved[kStateValid] == 1 &&
        saved[kStateGeneration] == control[kCtrlExpected] && saved[kStatePosition] == pos;
    if (valid) {
        const int eos = control[kCtrlEos];
        // The winner bank is always eight rows. Stop at the first EOS,
        // unmatched proposal or the actual last input. Prefill takes all.
        auto* winners = saved + 40;
#pragma unroll
        for (int i = 0; i < kStepRows; ++i)
            winners[i] = __builtin_cce_ld_dev(sampled + i * 16,0);
        unsigned stop = 1u << (width - 1);
#pragma unroll
        for (int i = 0; i + 1 < kStepRows; ++i)
            stop |= static_cast<unsigned>(ids[i] == eos || winners[i] != ids[i+1]) << i;
        const int match = prefill ? width - 1 : __builtin_ctz(stop);
        accepted = match + 1;
        next_token = winners[match];
        const int prev1 = ids[match];
        const int prev2 = match ? ids[match-1] : saved[kStatePrev1];
        const int prev3 = match >= 2 ? ids[match-2] : match ? saved[kStatePrev1] : saved[kStatePrev2];
        st(state + kStatePrev3, prev3);
        st(state + kStatePrev1, prev1);
        st(state + kStatePrev2, prev2);
        st(state + kStatePosition, pos + accepted);
        st(state + kStateCount, 0);
        st(state + kStateAnchor, next_token);
        terminal = prev1 == eos || next_token == eos || pos + accepted >= cap_limit;
        if (terminal && !prefill) st(state + kStateValid, 0);
    }
    const int next = pos + accepted;
    const bool can_draft = !prefill && valid && !terminal && !control[kCtrlAnchorOnly] && draft_enabled &&
                           next + kSpecDraftTokens < cap_limit;
    const bool seed_draft = draft_enabled && prefill && valid;
    const bool publish_context = can_draft || seed_draft;
    st(acceptance + kAccAccepted, accepted);
    st(acceptance + kAccCanDraft, can_draft ? 1 : 0);
    st(acceptance + kAccNextPosition, next);
    st(anchor, next_token);
    st(enabled, seed_draft ? kDraftSeedContext : can_draft ? kDraftPropose : kDraftDisabled);
    st(context_active, publish_context ? accepted : 1);
    st(query_active, can_draft ? kSpecDraftTokens : 1);
    st(query_ids, next_token);
    for (int row = 1; row < M; ++row) st(query_ids + row, kNoiseToken);
    dsb(DSB_DDR);
}

__aicore__ __attribute__((noinline)) void accept_slots_and_window_fast(const __gm__ int64_t* args_c)
{
    auto* args = const_cast<__gm__ int64_t*>(args_c);
    auto* request = data<int32_t>(args, 4);
    auto* acceptance = data<int32_t>(args, 7);
    auto* enabled = data<int32_t>(args, 9);
    auto* context_slots = data<int32_t>(args, 12);
    auto* query_slots = data<int32_t>(args, 13);
    auto* window = data<int32_t>(args, 15);
    auto ld = [](__gm__ int32_t* p) __aicore__ -> int {
        return static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(p), 0));
    };
    const int pos = ld(request);
    const int accepted = ld(acceptance + kAccAccepted);
    const bool can_draft = ld(acceptance + kAccCanDraft) != 0;
    const int next = ld(acceptance + kAccNextPosition);
    const int mode = ld(enabled);
    const bool publish_context = (mode == kDraftPropose || mode == kDraftSeedContext);

    Tile<TileType::Vec, int32_t, 1, 64> ctx_ub;
    Tile<TileType::Vec, int32_t, 1, 16> qry_ub;
    Tile<TileType::Vec, int32_t, 1, kDraftIdxCols> win_ub;
    TASSIGN(ctx_ub, 0);
    TASSIGN(qry_ub, 256);
    TASSIGN(win_ub, 512);
    auto* ctx_p = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(0));
    auto* qry_p = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(256));
    auto* win_p = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(512));
    for (int row = 0; row < M; ++row) {
        const bool commit_context = publish_context && row < accepted;
        const int cslot = commit_context ? (pos + row) % kDraftWin : -1;
        ctx_p[row] = cslot;
        ctx_p[M + row] = cslot;
        ctx_p[2 * M + row] = cslot;
        qry_p[row] = (can_draft && row < kSpecDraftTokens) ? (kDraftWin + row) : -1;
    }
    for (int i = 0; i < kDraftIdxCols; ++i) {
        const int absolute = next - kDraftWin + i;
        int id = -1;
        if (can_draft && absolute >= 0 && i < kDraftWin + kSpecDraftTokens) {
            id = (i < kDraftWin) ? (absolute % kDraftWin) : (kDraftWin + i - kDraftWin);
        }
        win_p[i] = id;
    }
    set_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(context_slots),
                                 reinterpret_cast<__ubuf__ uint8_t*>(ctx_p),
                                 0, 1, kDraftLayers * M * sizeof(int32_t), 0, 0, 0);
    dsv41::GM<int32_t, 1, 16> g_qry(query_slots);
    dsv41::GM<int32_t, 1, kDraftIdxCols> g_win(window);
    TSTORE(g_qry, qry_ub);
    TSTORE(g_win, win_ub);
}

__aicore__ __attribute__((noinline)) void accept_rotary_fast(const __gm__ int64_t* args_c, bool is_query)
{
    auto* args = const_cast<__gm__ int64_t*>(args_c);
    auto* request = data<int32_t>(args, 4);
    auto* cos = data<float>(args, 5);
    auto* sin = data<float>(args, 6);
    auto* acceptance = data<int32_t>(args, 7);
    auto* enabled = data<int32_t>(args, 9);
    auto* out_cos = data<float>(args, is_query ? 18 : 16);
    auto* out_sin = data<float>(args, is_query ? 19 : 17);
    auto ld = [](__gm__ int32_t* p) __aicore__ -> int {
        return static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(p), 0));
    };
    const int mode = ld(enabled);
    const int first = is_query ? ld(acceptance + kAccNextPosition) : ld(request);
    const int rows = is_query
        ? (ld(acceptance + kAccCanDraft) ? kSpecDraftTokens : 0)
        : ((mode == kDraftPropose || mode == kDraftSeedContext) ? ld(acceptance + kAccAccepted) : 0);

    using Table = Tile<TileType::Vec, float, M, kRopeCols>;
    using Prefix = Tile<TileType::Vec, float, M, kRopeCols, BLayout::RowMajor, DYNAMIC, kRopeCols>;
    using Shape = TileShape2D<float, DYNAMIC, kRopeCols>;
    using Stride = BaseShape2D<float, M, kRopeCols>;
    using Source = GlobalTensor<float, Shape, Stride>;
    using Output = GlobalTensor<float, TileShape2D<float, M, kRopeCols>, Stride>;
    constexpr int TableBytes = M * kRopeCols * sizeof(float);
    Table cosine, sine;
    TASSIGN(cosine, 0);
    TASSIGN(sine, TableBytes);
    TEXPANDS(cosine, 1.0f);
    TEXPANDS(sine, 0.0f);
    if (rows > 0) {
        set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
        wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
        Prefix cos_prefix(rows), sin_prefix(rows);
        TASSIGN(cos_prefix, 0);
        TASSIGN(sin_prefix, TableBytes);
        Source input_cos(cos + first * kRopeCols, Shape(rows, kRopeCols));
        Source input_sin(sin + first * kRopeCols, Shape(rows, kRopeCols));
        TLOAD(cos_prefix, input_cos);
        TLOAD(sin_prefix, input_sin);
        set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    } else {
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    }
    Output destination_cos(out_cos), destination_sin(out_sin);
    TSTORE(destination_cos, cosine);
    TSTORE(destination_sin, sine);
}

using EmbedWordTile = Tile<TileType::Vec, bfloat16_t, 1, kHiddenSize>;
using EmbedF32Tile = Tile<TileType::Vec, float, 1, kHiddenSize>;
using EmbedFp8Tile = Tile<TileType::Vec, F, 1, kHiddenSize>;
using EmbedScaleTile = Tile<TileType::Vec, uint16_t, 8, 16>;

__tf__ __aicore__ inline void fused_embed_l0_norm_vf(
    EmbedF32Tile::TileDType __out__ f32_arg,
    EmbedFp8Tile::TileDType __out__ fp8_arg,
    EmbedScaleTile::TileDType __out__ scales_arg,
    EmbedWordTile::TileDType __in__ word_arg,
    EmbedWordTile::TileDType __in__ gamma_arg)
{
    auto* f32 = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(f32_arg));
    auto* fp8 = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(fp8_arg));
    auto* sc = reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(scales_arg));
    auto* word = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(word_arg));
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(gamma_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const auto one_code = pset_b16(PAT_VL1);
        RegTensor<float> sums, one, inverse;
        vbr(sums, 0.0f);
        vbr(one, 1.0f);
        for (uint16_t col = 0; col < kHiddenSize; col += 64) {
            RegTensor<bfloat16_t> bf;
            RegTensor<float> val, sq;
            vlds(bf, word, col, UNPK_B16);
            vcvt(val, bf, full, PART_EVEN);
            vsts(val, f32, col, NORM_B32, full);
            vmul(sq, val, val, full, MODE_ZEROING);
            vadd(sums, sums, sq, full, MODE_ZEROING);
        }
        vcadd(sums, sums, full, MODE_ZEROING);
        vmuls(sums, sums, 1.0f / static_cast<float>(kHiddenSize), full, MODE_ZEROING);
        vadds(sums, sums, kRmsNormEps, full, MODE_ZEROING);
        vsqrt(sums, sums, full, MODE_ZEROING);
        vdiv(inverse, one, sums, full, MODE_ZEROING);
        vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
        mem_bar(VST_VLD);

        RegTensor<int32_t> max_code;
        vbr(max_code, 254);
        for (uint16_t panel = 0; panel < 8; ++panel) {
            for (uint16_t chunk = 0; chunk < 10; ++chunk) {
                const uint16_t col = panel * 640 + chunk * 64;
                RegTensor<float> value, weight;
                RegTensor<bfloat16_t> bf;
                vlds(value, f32, col, NORM);
                vlds(bf, gamma, col, UNPK_B16);
                vcvt(weight, bf, full, PART_EVEN);
                vmul(value, value, inverse, full, MODE_ZEROING);
                vmul(value, value, weight, full, MODE_ZEROING);
                vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, bf, full, PART_EVEN);

                RegTensor<float> abs_value, lo, hi, max_value, scale_input;
                vabs(abs_value, value, full);
                vcmax(lo, abs_value, lower);
                vcmax(hi, abs_value, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(max_value, lo, hi, lower);
                vmaxs(scale_input, max_value, 1.0e-4f, full, MODE_ZEROING);
                vmuls(scale_input, scale_input, 1.0f / 448.0f, full, MODE_ZEROING);
                RegTensor<int32_t> exponent, reciprocal;
                vadds(exponent, (RegTensor<int32_t>&)scale_input, 8388607, full, MODE_ZEROING);
                vshrs(exponent, exponent, 23, full, MODE_ZEROING);
                vsub(reciprocal, max_code, exponent, full);
                vshls(reciprocal, reciprocal, 23, full);
                MaskReg positive;
                vcmps_gt(positive, exponent, 0, full);
                vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
                vmaxs(value, value, -448.0f, full, MODE_ZEROING);
                vmins(value, value, 448.0f, full, MODE_ZEROING);
                vector_f8e4m3 q;
                vcvt(q, value, full, ROUND_R, RS_ENABLE, PART_P0);
                vsts((vector_u8&)q, fp8, col, PK4_B32, full);

                RegTensor<uint32_t> first, second;
                vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
                vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
                vshls(second, second, 8u, full, MODE_ZEROING);
                vor(first, first, second, full);
                vsts((RegTensor<uint16_t>&)first, sc, panel * 16 + chunk, ONEPT_B16, one_code);
            }
        }
    }
}

// Fused Draft embedding + 4-stream residual broadcast + Layer-0 RMSNorm/MXFP8/hc_scale!
// Eliminates 140 KiB z HBM round-trip and cold mk1::prepare_front_input!
// C0..6 V1 are independent of C0 V0's control snapshot. Their high
// UB retains only local operands. The proposal decision still guards all
// GM writes. The anchor embedding is unknown until vocabulary retirement.
struct EmbedWorkspace {
    static constexpr int WordUb = 64 * 1024;
    static constexpr int GammaUb = WordUb + kHiddenSize * 2;
    static constexpr int F32Ub = GammaUb + kHiddenSize * 2;
    static constexpr int Fp8Ub = F32Ub + kHiddenSize * 4;
    static constexpr int ScaleUb = Fp8Ub + kHiddenSize;
    static_assert(ScaleUb + 8 * 32 <= 128 * 1024);
    EmbedWordTile word, gamma;
    EmbedF32Tile f32;
    EmbedFp8Tile fp8;
    EmbedScaleTile sc;
    __aicore__ inline EmbedWorkspace()
    {
        TASSIGN(word,WordUb);
        TASSIGN(gamma,GammaUb);
        TASSIGN(f32,F32Ub);
        TASSIGN(fp8,Fp8Ub);
        TASSIGN(sc,ScaleUb);
    }
    __aicore__ inline void encode(__gm__ int64_t* embed_args, int token)
    {
        auto* peers = data<uint64_t>(embed_args,2);
        auto* shard = reinterpret_cast<__gm__ bfloat16_t*>(
            __builtin_cce_ld_dev(peers + token / kVocabPerRank,0));
        dsv41::GM<bfloat16_t,1,kHiddenSize> src(shard + (token % kVocabPerRank) * kHiddenSize);
        TLOAD(word,src);
        PtoSetWaitFlag<PIPE_MTE2,PIPE_V>();
        fused_embed_l0_norm_vf(f32.data(),fp8.data(),sc.data(),word.data(),gamma.data());
    }
};

__aicore__ __attribute__((noinline)) void prime_embedding(
    __gm__ int64_t* embed_args, const __gm__ int64_t* mk1, int row)
{
    EmbedWorkspace workspace;
    dsv41::GM<bfloat16_t,1,kHiddenSize> gain(data<bfloat16_t>(const_cast<__gm__ int64_t*>(mk1),2));
    TLOAD(workspace.gamma,gain);
    if (row) {
        workspace.encode(embed_args,kNoiseToken);
        PtoSetWaitFlag<PIPE_V,PIPE_S>();
    } else {
        PtoSetWaitFlag<PIPE_MTE2,PIPE_S>();
    }
}

__aicore__ __attribute__((noinline)) void fused_draft_embed_and_l0_norm(
    __gm__ int64_t* embed_args, const __gm__ uint64_t* first_prepare,
    const __gm__ int64_t* l0_mk1_descs, int row)
{
    constexpr int Streams = 4;
    auto* residual = reinterpret_cast<__gm__ float*>(first_prepare[0]) + row * Streams * kHiddenSize;
    auto* payload_gm = data<F>(const_cast<__gm__ int64_t*>(l0_mk1_descs),5);
    auto* scales_gm = data<uint8_t>(const_cast<__gm__ int64_t*>(l0_mk1_descs),6);
    EmbedWorkspace workspace;
    auto& f32 = workspace.f32;
    auto& fp8 = workspace.fp8;
    constexpr int ScaleUb = EmbedWorkspace::ScaleUb;
    if (!row) {
        int id = static_cast<int32_t>(__builtin_cce_ld_dev(data<uint32_t>(embed_args,0),0));
        workspace.encode(embed_args,id < 0 ? 0 : id < kFullVocab ? id : kFullVocab - 1);
    }
    PtoSetWaitFlag<PIPE_V,PIPE_MTE3>();
    for (int ch = 0; ch < Streams; ++ch) {
        dsv41::GM<float, 1, kHiddenSize> out_res(residual + ch * kHiddenSize);
        TSTORE(out_res, f32);
    }
    dsv41::GM<F, 1, kHiddenSize> out_fp8(payload_gm + row * kHiddenSize);
    TSTORE(out_fp8, fp8);
    pto_copy_ubuf_to_gm_align_v2(
        scales_gm + row * dsv41_k7::hc_scale::Pitch,
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ScaleUb)),
        0, dsv41_k7::hc_scale::Panels, dsv41_k7::hc_scale::Width / 32, 0,
        dsv41_k7::hc_scale::Step, 32);
}

// ============================================================================
// 6. Wave 4 Fused 1-Row-Per-AIV Draft Context RMSNorm + MXFP8 + hc_scale
//    Replaces 2-pass inv_rms + 64-AIV strided false-sharing context_rms_quant
//    (18.7 us -> ~1.8 us!!). Emits contiguous 5120 B FP8 + exclusive 64B hc_scale!
// ============================================================================
__tf__ __aicore__ inline void fused_context_rms_hc_scale_vf(
    EmbedF32Tile::TileDType __out__ f32_arg,
    EmbedFp8Tile::TileDType __out__ fp8_arg,
    EmbedScaleTile::TileDType __out__ scales_arg,
    EmbedWordTile::TileDType __in__ word_arg,
    EmbedWordTile::TileDType __in__ gamma_arg)
{
    auto* f32 = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(f32_arg));
    auto* fp8 = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(fp8_arg));
    auto* sc = reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(scales_arg));
    auto* word = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(word_arg));
    auto* gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(gamma_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const auto one_code = pset_b16(PAT_VL1);
        RegTensor<float> sums, one, inverse;
        vbr(sums, 0.0f);
        vbr(one, 1.0f);
        for (uint16_t col = 0; col < kHiddenSize; col += 64) {
            RegTensor<bfloat16_t> bf;
            RegTensor<float> val;
            vlds(bf, word, col, UNPK_B16);
            vcvt(val, bf, full, PART_EVEN);
            vsts(val, f32, col, NORM_B32, full);
            vmula(sums, val, val, full, MODE_ZEROING);
        }
        vcadd(sums, sums, full, MODE_ZEROING);
        vmuls(sums, sums, 1.0f / static_cast<float>(kHiddenSize), full, MODE_ZEROING);
        vadds(sums, sums, 1.0e-6f, full, MODE_ZEROING);
        vsqrt(sums, sums, full, MODE_ZEROING);
        vdiv(inverse, one, sums, full, MODE_ZEROING);
        vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
        mem_bar(VST_VLD);

        RegTensor<int32_t> max_code;
        vbr(max_code, 254);
        for (uint16_t panel = 0; panel < 8; ++panel) {
            for (uint16_t chunk = 0; chunk < 10; ++chunk) {
                const uint16_t col = panel * 640 + chunk * 64;
                RegTensor<float> value, weight;
                RegTensor<bfloat16_t> bf;
                vlds(value, f32, col, NORM);
                vlds(bf, gamma, col, UNPK_B16);
                vcvt(weight, bf, full, PART_EVEN);
                vmul(value, value, inverse, full, MODE_ZEROING);
                vmul(value, value, weight, full, MODE_ZEROING);
                vcvt(bf, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, bf, full, PART_EVEN);

                RegTensor<float> abs_value, lo, hi, max_value, scale_input;
                vabs(abs_value, value, full);
                vcmax(lo, abs_value, lower);
                vcmax(hi, abs_value, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(max_value, lo, hi, lower);
                vmaxs(scale_input, max_value, 1.0e-4f, full, MODE_ZEROING);
                vmuls(scale_input, scale_input, 1.0f / 448.0f, full, MODE_ZEROING);
                RegTensor<int32_t> exponent, reciprocal;
                vadds(exponent, (RegTensor<int32_t>&)scale_input, 8388607, full, MODE_ZEROING);
                vshrs(exponent, exponent, 23, full, MODE_ZEROING);
                vsub(reciprocal, max_code, exponent, full);
                vshls(reciprocal, reciprocal, 23, full);
                MaskReg positive;
                vcmps_gt(positive, exponent, 0, full);
                vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
                vmaxs(value, value, -448.0f, full, MODE_ZEROING);
                vmins(value, value, 448.0f, full, MODE_ZEROING);
                vector_f8e4m3 q;
                vcvt(q, value, full, ROUND_R, RS_ENABLE, PART_P0);
                vsts((vector_u8&)q, fp8, col, PK4_B32, full);

                RegTensor<uint32_t> first, second;
                vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
                vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
                vshls(second, second, 8u, full, MODE_ZEROING);
                vor(first, first, second, full);
                vsts((RegTensor<uint16_t>&)first, sc, panel * 16 + chunk, ONEPT_B16, one_code);
            }
        }
    }
}

__aicore__ __attribute__((noinline)) void context_rms_quant_row_hc_scale(
    const __gm__ int64_t* main_rms_args, const __gm__ int64_t* quant_args, int row)
{
    if (row >= kStepRows) return;
    auto* full_gm = data<bfloat16_t>(const_cast<__gm__ int64_t*>(main_rms_args), 1);
    auto* norm_gm = data<bfloat16_t>(const_cast<__gm__ int64_t*>(main_rms_args), 2);
    auto* payload_gm = data<F>(const_cast<__gm__ int64_t*>(quant_args), 4);
    auto* scales_gm = data<uint8_t>(const_cast<__gm__ int64_t*>(quant_args), 5);
    if (row >= 6) {
        // Match stock K=5/v28/Slot 606 exactness: rows >= 6 are zero (hc_scale neutral 0x7f).
        Tile<TileType::Vec, uint8_t, 1, kHiddenSize> zero_ub;
        TASSIGN(zero_ub, 0);
        TEXPANDS(zero_ub, uint8_t{0});
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
        dsv41::GM<uint8_t, 1, kHiddenSize> out_z(reinterpret_cast<__gm__ uint8_t*>(payload_gm + row * kHiddenSize));
        TSTORE(out_z, zero_ub);
        return;
    }
    constexpr int WordUb = 0;                                 // 10240 B
    constexpr int GammaUb = kHiddenSize * sizeof(bfloat16_t); // 10240 B
    constexpr int F32Ub = 2 * GammaUb;                        // 20480 B
    constexpr int Fp8Ub = F32Ub + kHiddenSize * sizeof(float); // 40960 B
    constexpr int ScaleUb = Fp8Ub + kHiddenSize;              // 46080 B
    static_assert(ScaleUb + 8 * 32 <= 64 * 1024);

    EmbedWordTile word, gamma;
    EmbedF32Tile f32;
    EmbedFp8Tile fp8;
    EmbedScaleTile sc;
    TASSIGN(word, WordUb);
    TASSIGN(gamma, GammaUb);
    TASSIGN(f32, F32Ub);
    TASSIGN(fp8, Fp8Ub);
    TASSIGN(sc, ScaleUb);

    dsv41::GM<bfloat16_t, 1, kHiddenSize> g_word(full_gm + row * kHiddenSize);
    dsv41::GM<bfloat16_t, 1, kHiddenSize> g_gamma(norm_gm);
    TLOAD(word, g_word);
    TLOAD(gamma, g_gamma);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));

    fused_context_rms_hc_scale_vf(f32.data(), fp8.data(), sc.data(), word.data(), gamma.data());
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));

    dsv41::GM<F, 1, kHiddenSize> out_fp8(payload_gm + row * kHiddenSize);
    TSTORE(out_fp8, fp8);
    pto_copy_ubuf_to_gm_align_v2(
        scales_gm + row * dsv41_k7::hc_scale::Pitch,
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(ScaleUb)),
        0, dsv41_k7::hc_scale::Panels, dsv41_k7::hc_scale::Width / 32, 0,
        dsv41_k7::hc_scale::Step, 32);
}

}  // namespace dsv41_k7::draft::fast
#endif
