// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The paired task instantiates the argument-dependent helpers in two
// namespaces. Both share the same vector functions.
#include "dspark_width.hpp"
#include "mega_sync.hpp"

#if defined(__DAV_VEC__) && !defined(PAIRED_FFN) && !defined(GROUP_DRAFT_MOE)
namespace pto {
template <class Strips, class Streams, class Mix, class Matrix, class Pair, bool Horizontal = false>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void meshHcPairVF(typename Streams::TileDType __out__ hidden, typename Pair::TileDType __out__ collapsed,
                  typename Matrix::TileDType __out__ sums, typename Strips::TileDType __in__ strips,
                  typename Streams::TileDType __in__ residual, typename Mix::TileDType __in__ post,
                  typename Matrix::TileDType __in__ comb, typename Mix::TileDType __in__ pre) {
    auto src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(strips);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto p = (__ubuf__ float*)__cce_get_tile_ptr(post);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(comb);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(pre);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(hidden);
    auto out = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(collapsed);
    auto sq = (__ubuf__ float*)__cce_get_tile_ptr(sums);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
#pragma unroll
        for (uint16_t row = 0; row < Pair::Rows; ++row) {
            vector_f32 colSq, hcSq;
            vbr(colSq, 0.0f);
            vbr(hcSq, 0.0f);
            for (uint16_t segment = 0; segment < 4; ++segment) {
                uint32_t off = row * 256 + segment * 64;
                vector_f32 total, attention;
                vbr(total, 0.0f);
#pragma unroll
                for (uint16_t rank = 0; rank < 8; ++rank) {
                    vector_bf16 part;
                    vector_f32 wide;
                    vlds(part, src, rank * (Pair::Rows * 256) + off, UNPK_B16);
                    vcvt(wide, part, all, PART_EVEN);
                    vadd(total, total, wide, all, MODE_ZEROING);
                }
                vector_bf16 rounded;
                vcvt(rounded, total, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(attention, rounded, all, PART_EVEN);

                constexpr int stream = Horizontal ? Pair::Rows * 256 : 256;
                uint32_t base = Horizontal ? off : row * 1024 + segment * 64;
                uint32_t token = Horizontal ? 0 : row;
                vector_f32 r0, r1, r2, r3, combined;
                vlds(r0, x, base, NORM);
                vlds(r1, x, base + stream, NORM);
                vlds(r2, x, base + 2 * stream, NORM);
                vlds(r3, x, base + 3 * stream, NORM);
                vbr(combined, 0.0f);
#pragma unroll
                for (uint16_t h = 0; h < 4; ++h) {
                    vector_f32 gain, c0, c1, c2, c3, value, weight, product;
                    vlds(gain, p, token * 8 + h, BRC_B32);
                    vlds(c0, c, token * 16 + h, BRC_B32);
                    vlds(c1, c, token * 16 + 4 + h, BRC_B32);
                    vlds(c2, c, token * 16 + 8 + h, BRC_B32);
                    vlds(c3, c, token * 16 + 12 + h, BRC_B32);
                    vmul(value, attention, gain, all, MODE_ZEROING);
                    vmula(value, r0, c0, all, MODE_ZEROING);
                    vmula(value, r1, c1, all, MODE_ZEROING);
                    vmula(value, r2, c2, all, MODE_ZEROING);
                    vmula(value, r3, c3, all, MODE_ZEROING);
                    vsts(value, dst, base + h * stream, NORM_B32, all);

                    // Collapse and square sums use separate multiply and add instructions.
                    vlds(weight, weights, token * 8 + h, BRC_B32);
                    vmul(product, value, weight, all, MODE_ZEROING);
                    vadd(combined, combined, product, all, MODE_ZEROING);
                    vmul(product, value, value, all, MODE_ZEROING);
                    vadd(hcSq, hcSq, product, all, MODE_ZEROING);
                }
                vector_f32 widened;
                vcvt(rounded, combined, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, out, off, PK_B32, all);
                vcvt(widened, rounded, all, PART_EVEN);
                vmul(widened, widened, widened, all, MODE_ZEROING);
                vadd(colSq, colSq, widened, all, MODE_ZEROING);
            }
            vector_f32 colTotal, hcTotal;
            vcadd(colTotal, colSq, all, MODE_ZEROING);
            vcadd(hcTotal, hcSq, all, MODE_ZEROING);
            vsts(colTotal, sq, row * 16, ONEPT_B32, all);
            vsts(hcTotal, sq, row * 16 + 1, ONEPT_B32, all);
        }
    }
}

__simd_callee__ inline void hcInvRms(__ubuf__ float* inv, __ubuf__ float* sq, vector_u32 offsets,
                                    vector_u32 first, vector_f32 one, MaskReg used, MaskReg all,
                                    uint16_t rmsRows, uint16_t rmsEnd) {
    for (uint16_t row = 0; row < rmsRows; ++row) {
        vector_f32 values, total, rms;
        vector_u32 hcOffsets;
        vadds(hcOffsets, offsets, 1u, used, MODE_ZEROING);
        vgather2(values, sq + row * 320, hcOffsets, used);
        vcadd(total, values, used, MODE_ZEROING);
        vselr((vector_u32&)total, (vector_u32&)total, first);
        vmuls(total, total, 1.0f / 20480, all, MODE_ZEROING);
        vadds(total, total, 1.e-6f, all, MODE_ZEROING);
        vdiv(rms, one, total, all, MODE_ZEROING);
        vsqrt(rms, rms, all, MODE_ZEROING);
        vsts(rms, inv, row, ONEPT_B32, all);
    }
    vector_f32 pad;
    vbr(pad, 1000.0f);
    for (uint16_t row = rmsRows; row < rmsEnd; ++row)
        vsts(pad, inv, row, ONEPT_B32, all);
}

template <class Sums, class Inv>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void invRmsVF(typename Inv::TileDType __out__ inverse, typename Sums::TileDType __in__ sums, uint16_t rows) {
    auto sq = (__ubuf__ float*)__cce_get_tile_ptr(sums);
    auto inv = (__ubuf__ float*)__cce_get_tile_ptr(inverse);
    __VEC_SCOPE__ {
        uint32_t strips = 20;
        MaskReg all = pset_b32(PAT_ALL), used = CreatePredicate<float>(strips);
        vector_u32 lane, offsets, first;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshls(offsets, lane, 4, all, MODE_ZEROING);
        vbr(first, 0u);
        vector_f32 one;
        vbr(one, 1.0f);
        hcInvRms(inv, sq, offsets, first, one, used, all, rows, 16);
    }
}

template <class Strip, class Sums, class Gamma, class Inv>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void normVF(typename Strip::TileDType __out__ normalized, typename Inv::TileDType __out__ inverse,
            typename Strip::TileDType __in__ collapsed, typename Sums::TileDType __in__ sums,
            typename Gamma::TileDType __in__ gamma, uint16_t rows, uint16_t rmsRows, uint16_t rmsEnd) {
    auto src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(collapsed);
    auto sq = (__ubuf__ float*)__cce_get_tile_ptr(sums);
    auto gain = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(gamma);
    auto dst = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(normalized);
    auto inv = (__ubuf__ float*)__cce_get_tile_ptr(inverse);
    __VEC_SCOPE__ {
        uint32_t strips = 20;
        MaskReg all = pset_b32(PAT_ALL), used = CreatePredicate<float>(strips);
        vector_u32 lane, offsets, first;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshls(offsets, lane, 4, all, MODE_ZEROING);
        vbr(first, 0u);
        vector_f32 one, count, largest;
        vbr(one, 1.0f);
        vbr(count, 20.0f);
        vbr(largest, 3.4028234663852886e38f);
#pragma unroll 2
        for (uint16_t row = 0; row < rows; ++row) {
            vector_f32 values, origin, delta, total, rms;
            vgather2(values, sq + row * 320, offsets, used);
            vcmin(origin, values, used, MODE_ZEROING);
            vselr((vector_u32&)origin, (vector_u32&)origin, first);
            vmin(origin, origin, largest, all, MODE_ZEROING);
            vsub(delta, values, origin, used, MODE_ZEROING);
            vcadd(total, delta, used, MODE_ZEROING);
            vselr((vector_u32&)total, (vector_u32&)total, first);
            vmula(total, origin, count, all, MODE_ZEROING);
            vmuls(total, total, 1.0f / 5120, all, MODE_ZEROING);
            vadds(total, total, 1.e-6f, all, MODE_ZEROING);
            vdiv(rms, one, total, all, MODE_ZEROING);
            vsqrt(rms, rms, all, MODE_ZEROING);
#pragma unroll
            for (uint16_t chunk = 0; chunk < Strip::Cols / 64; ++chunk) {
                vector_bf16 x, g, rounded;
                vector_f32 value, weight;
                uint32_t off = row * Strip::Cols + chunk * 64;
                vlds(x, src, off, UNPK_B16);
                vlds(g, gain, chunk * 64, UNPK_B16);
                vcvt(value, x, all, PART_EVEN);
                vcvt(weight, g, all, PART_EVEN);
                vmul(value, value, rms, all, MODE_ZEROING);
                vmul(value, value, weight, all, MODE_ZEROING);
                vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, dst, off, PK_B32, all);
            }
        }
        if constexpr (Strip::Rows == 16) {
            vector_bf16 zero;
            vbr(zero, bfloat16_t(0));
            for (uint16_t row = rows; row < 16; ++row)
                vsts(zero, dst, row * 128, NORM_B16, pset_b16(PAT_ALL));
        }

        hcInvRms(inv, sq, offsets, first, one, used, all, rmsRows, rmsEnd);
    }
}

template <int Offset>
__simd_callee__ inline void hcValue(vector_f32& value, __ubuf__ float* mixes, __ubuf__ float* base,
                                   vector_u32 index, vector_u32 column, vector_f32 rms, vector_f32 scale,
                                   MaskReg mask) {
    vector_f32 part;
    if constexpr (Offset != 0) {
        vadds(index, index, uint32_t(Offset), mask, MODE_ZEROING);
        vadds(column, column, uint32_t(Offset), mask, MODE_ZEROING);
    }
    vgather2(value, mixes, index, mask);
#pragma unroll
    for (uint16_t i = 1; i < 4; ++i) {
        vgather2(part, mixes + i * 512, index, mask);
        vadd(value, value, part, mask, MODE_ZEROING);
    }
    vmul(value, value, rms, mask, MODE_ZEROING);
    vmul(value, value, scale, mask, MODE_ZEROING);
    vgather2(part, base, column, mask);
    vadd(value, value, part, mask, MODE_ZEROING);
}

template <bool Initial>
__simd_callee__ inline void hcRow(vector_f32& x, vector_u32 xor1, vector_u32 xor2, MaskReg mask) {
    vector_f32 other, sum;
    if constexpr (Initial) {
        vselr((vector_u32&)other, (vector_u32&)x, xor1);
        vmax(sum, x, other, mask, MODE_ZEROING);
        vselr((vector_u32&)other, (vector_u32&)sum, xor2);
        vmax(sum, sum, other, mask, MODE_ZEROING);
        vsub(x, x, sum, mask, MODE_ZEROING);
        vexp(x, x, mask, MODE_ZEROING);
    }
    vselr((vector_u32&)other, (vector_u32&)x, xor1);
    vadd(sum, x, other, mask, MODE_ZEROING);
    vselr((vector_u32&)other, (vector_u32&)sum, xor2);
    vadd(sum, sum, other, mask, MODE_ZEROING);
    if constexpr (!Initial)
        vadds(sum, sum, 1.e-6f, mask, MODE_ZEROING);
    vdiv(x, x, sum, mask, MODE_ZEROING);
    if constexpr (Initial)
        vadds(x, x, 1.e-6f, mask, MODE_ZEROING);
}

__simd_callee__ inline void hcColumns(vector_f32& a, vector_f32& b, vector_f32& c, vector_f32& d,
                                     MaskReg mask) {
    vector_f32 total;
    vadd(total, a, b, mask, MODE_ZEROING);
    vadd(total, total, c, mask, MODE_ZEROING);
    vadd(total, total, d, mask, MODE_ZEROING);
    vadds(total, total, 1.e-6f, mask, MODE_ZEROING);
    vdiv(a, a, total, mask, MODE_ZEROING);
    vdiv(b, b, total, mask, MODE_ZEROING);
    vdiv(c, c, total, mask, MODE_ZEROING);
    vdiv(d, d, total, mask, MODE_ZEROING);
}

template <class Mix, class Inv, class Base, class Scale, class Pair, class Comb>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void sinkhornVF(typename Pair::TileDType __out__ pre, typename Pair::TileDType __out__ post,
                typename Comb::TileDType __out__ comb, typename Mix::TileDType __in__ mix,
                typename Inv::TileDType __in__ inv, typename Base::TileDType __in__ bias,
                typename Scale::TileDType __in__ scales, uint16_t start, uint32_t lanes) {
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(mix) + start * 32;
    auto r = (__ubuf__ float*)__cce_get_tile_ptr(inv);
    auto b = (__ubuf__ float*)__cce_get_tile_ptr(bias);
    auto s = (__ubuf__ float*)__cce_get_tile_ptr(scales);
    auto p = (__ubuf__ float*)__cce_get_tile_ptr(pre);
    auto q = (__ubuf__ float*)__cce_get_tile_ptr(post);
    auto y = (__ubuf__ float*)__cce_get_tile_ptr(comb);
    __VEC_SCOPE__ {
        MaskReg mask = CreatePredicate<float>(lanes);
        vector_u32 lane, token, col, index, bit, xor1, xor2, offset;
        vector_f32 rms, scale, one, preValue, postValue, m0, m1, m2, m3;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vshrs(token, lane, 2, mask, MODE_ZEROING);
        vbr(bit, 3u);
        vand(col, lane, bit, mask, MODE_ZEROING);
        vshls(index, token, 5, mask, MODE_ZEROING);
        vadd(index, index, col, mask, MODE_ZEROING);
        vbr(bit, 1u);
        vxor(xor1, lane, bit, mask);
        vbr(bit, 2u);
        vxor(xor2, lane, bit, mask);
        vadds(offset, token, uint32_t(start), mask, MODE_ZEROING);
        vgather2(rms, r, offset, mask);
        vbr(one, 1.0f);
        vlds(scale, s, 0, BRC_B32);
        hcValue<0>(preValue, x, b, index, col, rms, scale, mask);
        vmuls(preValue, preValue, -1.0f, mask, MODE_ZEROING);
        vexp(preValue, preValue, mask, MODE_ZEROING);
        vadds(preValue, preValue, 1.0f, mask, MODE_ZEROING);
        vdiv(preValue, one, preValue, mask, MODE_ZEROING);
        vadds(preValue, preValue, 1.e-6f, mask, MODE_ZEROING);
        vsts(preValue, p, 0, NORM_B32, mask);

        vlds(scale, s, 1, BRC_B32);
        hcValue<4>(postValue, x, b, index, col, rms, scale, mask);
        vmuls(postValue, postValue, -1.0f, mask, MODE_ZEROING);
        vexp(postValue, postValue, mask, MODE_ZEROING);
        vadds(postValue, postValue, 1.0f, mask, MODE_ZEROING);
        vdiv(postValue, one, postValue, mask, MODE_ZEROING);
        vmuls(postValue, postValue, 2.0f, mask, MODE_ZEROING);
        vsts(postValue, q, 0, NORM_B32, mask);

        vlds(scale, s, 2, BRC_B32);
        hcValue<8>(m0, x, b, index, col, rms, scale, mask);
        hcValue<12>(m1, x, b, index, col, rms, scale, mask);
        hcValue<16>(m2, x, b, index, col, rms, scale, mask);
        hcValue<20>(m3, x, b, index, col, rms, scale, mask);
        hcRow<true>(m0, xor1, xor2, mask);
        hcRow<true>(m1, xor1, xor2, mask);
        hcRow<true>(m2, xor1, xor2, mask);
        hcRow<true>(m3, xor1, xor2, mask);
        hcColumns(m0, m1, m2, m3, mask);
        for (uint16_t iteration = 1; iteration < 20; ++iteration) {
            hcRow<false>(m0, xor1, xor2, mask);
            hcRow<false>(m1, xor1, xor2, mask);
            hcRow<false>(m2, xor1, xor2, mask);
            hcRow<false>(m3, xor1, xor2, mask);
            hcColumns(m0, m1, m2, m3, mask);
        }
        vshls(offset, token, 4, mask, MODE_ZEROING);
        vadd(offset, offset, col, mask, MODE_ZEROING);
        vscatter(m0, y, offset, mask);
        vadds(offset, offset, 4u, mask, MODE_ZEROING);
        vscatter(m1, y, offset, mask);
        vadds(offset, offset, 4u, mask, MODE_ZEROING);
        vscatter(m2, y, offset, mask);
        vadds(offset, offset, 4u, mask, MODE_ZEROING);
        vscatter(m3, y, offset, mask);
    }
}
} // namespace pto
#endif

namespace {
using BF = bfloat16_t;

// The first 256 rows retain the two pair-exchange banks. Each direct edge owns
// two 16-row FIX destinations and separate cache lines for release and local generation.
constexpr int HC_HOPS = 88;
constexpr int HC_SLOT_ROWS = 16;
constexpr int HC_TAG_ROW = 256 + 2 * HC_HOPS * HC_SLOT_ROWS;
constexpr int HC_RING_ROWS = HC_TAG_ROW + HC_SLOT_ROWS;
static_assert(HC_HOPS * 256 <= HC_SLOT_ROWS * 5120 * sizeof(BF));

__aicore__ inline bool direct_hc(Args args, int epoch) {
    if constexpr (dspark::WIDTH != 7)
        return false;
    if (reinterpret_cast<__gm__ Tensor*>(args[MESH_WINDOW])->shapes[0] != HC_RING_ROWS)
        return false;
    if (epoch > 81)
        return epoch >= 83 && epoch < 88;
    // W2 to reuse/index, excluding the two Engram gates and the final head.
    if (epoch & 1)
        return epoch >= 5 && epoch != 29 && epoch < 81;
#if defined(PAIRED_REUSE) || defined(PAIRED_FFN)
    // Every grouped O-B writes to its own ring slot, including the leading source.
    return true;
#else
    // Standalone SWA and source projections use the pair exchange.
    const int layer = epoch / 2 - 1;
    return layer >= 3 && (layer < 20 ? (layer - 2) % 6 != 0 : layer % 4 != 0);
#endif
}

__aicore__ inline __gm__ uint64_t* hc_tag(Args args, int epoch) {
    auto tags = reinterpret_cast<__gm__ uint64_t*>(data<BF>(args, MESH_WINDOW) + HC_TAG_ROW * 5120);
    return tags + (epoch - 1) * 32;
}

__aicore__ inline __gm__ BF* hc_slot(Args args, int epoch, uint64_t generation) {
    const int slot = (epoch - 1) * 2 + static_cast<int>(generation & 1);
    return data<BF>(args, MESH_WINDOW) + (256 + slot * HC_SLOT_ROWS) * 5120;
}

__aicore__ inline __gm__ BF* hc_output(Args args) {
    const int epoch = static_cast<int>(args[EPOCH]) + 1;
    if (!direct_hc(args, epoch))
        return data<BF>(args, OUT);
    return hc_slot(args, epoch, ld_dev(hc_tag(args, epoch) + 16, 0));
}

#ifdef DSPARK_HC_PRODUCER
// Keep the publication in the task that owns the 160-column panel stores.
// FFTS 12 is private to this tail on both the attention and MoE paths.
__aicore__ inline void publish_draft_hc(Args args, int lane) {
    const int epoch = static_cast<int>(args[EPOCH]) + 1;
    if (!direct_hc(args, epoch))
        return;
    constexpr uint16_t PanelsDone = 12;
#if defined(__DAV_CUBE__)
    mega_sync::aic_signal<PanelsDone>();
    mega_sync::aic_wait<PanelsDone, PIPE_S>();
#else
    mega_sync::aiv_signal<PanelsDone>();
    mega_sync::aiv_wait<PanelsDone, PIPE_S>();
#endif
    if (lane == 0) {
        auto ready = hc_tag(args, epoch);
        dsb(DSB_DDR);
        st_dev(ld_dev(ready + 16, 0) + 1, ready, 0);
        dsb(DSB_DDR);
    }
}
#endif

template <class T> __aicore__ inline __gm__ T* data(Args args, Field field) {
#ifdef PAIRED_REUSE
    // Source Q occupies the partial until all QK readers retire at C_ALL_PARTS.
    if (field == QUERY && args.source)
        return data<T>(args, OUT);
#endif
    // Host graph allocations can start at a 64-byte boundary.
    auto base = reinterpret_cast<uint64_t>(data<uint8_t>(args, WORKSPACE));
    auto alignedBase = (base + 511) & ~uint64_t(511);
    return reinterpret_cast<__gm__ T*>(alignedBase + field);
}

template <class T, int C, int Pitch, class TileT>
__aicore__ inline void load_rows(TileT& tile, __gm__ T* ptr, int rows) {
    using Dims = Shape<1, 1, 1, -1, C>;
    using Steps = pto::Stride<16 * Pitch, 16 * Pitch, 16 * Pitch, Pitch, 1>;
    GlobalTensor<T, Dims, Steps> gm(ptr, Dims(1, 1, 1, rows, C), Steps());
    TLOAD(tile, gm);
}

#if defined(__DAV_CUBE__)
template <class T, int Rows, int K>
using NZMat = Tile<TileType::Mat, T, Rows, K, BLayout::ColMajor, -1, K, SLayout::RowMajor, 512>;
template <class T, int K, int N>
using Transposed = Tile<TileType::Mat, T, K, N, BLayout::RowMajor, K, -1, SLayout::ColMajor, 512>;
using HcAcc = Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, 24, SLayout::RowMajor, 1024,
                   PadValue::Null, CompactMode::Normal>;

template <class T, int FullK, int K, int N, class Result>
__aicore__ inline void dot_step(NZMat<T, 16, FullK>& x, Transposed<T, FullK, N>& w, Result& acc,
                                int active, int k, bool first, int bank) {
    constexpr int ValidN = sizeof(T) == 4 ? 24 : N;
    Tile<TileType::Left, T, 16, K, BLayout::ColMajor, -1, K, SLayout::RowMajor, 512,
         PadValue::Null, CompactMode::Normal> left(active);
    Tile<TileType::Right, T, K, N, BLayout::RowMajor, K, ValidN, SLayout::ColMajor, 512,
         PadValue::Null, sizeof(T) == 4 ? CompactMode::Normal : CompactMode::Null> right;
    TASSIGN(left, bank * 16384);
    TASSIGN(right, bank * 32768);
    auto event = static_cast<event_t>(bank);
    wait_flag(PIPE_M, PIPE_MTE1, event);
    TEXTRACT(left, x, 0, k);
    TEXTRACT(right, w, k, 0);
    set_flag(PIPE_MTE1, PIPE_M, event);
    wait_flag(PIPE_MTE1, PIPE_M, event);
    if (first)
        TMATMUL(acc, left, right);
    else
        TMATMUL_ACC(acc, acc, left, right);
    set_flag(PIPE_M, PIPE_MTE1, event);
}

constexpr int HC_INPUT_BYTES = 16 * 512 * sizeof(float);
constexpr int HC_WEIGHT_BYTES = 32 * 512 * sizeof(float);
constexpr int HC_WEIGHT_BASE = 2 * HC_INPUT_BYTES;
constexpr int HC_BANK_BYTES = HC_INPUT_BYTES + HC_WEIGHT_BYTES;

__aicore__ inline void load_hc_weight(Args args, int k, int addr) {
    NZMat<float, 32, 512> b(24);
    TASSIGN(b, addr);
    ND<float, 24, 512, 20480> gb(data<float>(args, FUNCTION) + k);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(b, gb);
}

// The mesh exchange leaves the four HC clusters free to fetch independent weights.
// Streamed slices reuse the first two weight banks after the initial slice retires.
template <int Begin, int End, int Base = HC_WEIGHT_BASE>
__aicore__ inline void preload_hc(Args args, int split) {
    static_assert(Base >= HC_WEIGHT_BASE && Base + (End - Begin) * HC_WEIGHT_BYTES <= 512 * 1024);
    for (int kb = Begin; kb < End; ++kb)
        load_hc_weight(args, split * 5120 + kb * 512, Base + (kb - Begin) * HC_WEIGHT_BYTES);
}

template <int Base, int Scratch>
__aicore__ inline void load_hc_tile(Args args, int split, int active, int kb, __gm__ float* residual_src) {
    int k = split * 5120 + kb * 512;
    int bank = kb & 1;
    auto event = static_cast<event_t>(bank);
    NZMat<float, 16, 512> a(active);
    TASSIGN(a, Scratch + bank * HC_INPUT_BYTES);
    wait_flag(PIPE_MTE1, PIPE_MTE2, event);
    load_rows<float, 512, 20480>(a, residual_src + k, active);
    if constexpr (Base < 0)
        load_hc_weight(args, k, Scratch + HC_WEIGHT_BASE + bank * HC_WEIGHT_BYTES);
    set_flag(PIPE_MTE2, PIPE_MTE1, event);
}

template <int Base = -1, int Scratch = 0>
__aicore__ inline void hc_slice(Args args, int split, int active, HcAcc& acc, int begin, int end,
                                bool store_after, __gm__ float* residual_src = nullptr) {
    if (!residual_src)
        residual_src = data<float>(args, RESIDUAL);
    auto saved = get_ctrl();
    set_ctrl(sbitset1(sbitset1(saved, 46), 47));
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    load_hc_tile<Base, Scratch>(args, split, active, begin, residual_src);
    for (int kb = begin; kb < end; ++kb) {
        if (kb + 1 < end)
            load_hc_tile<Base, Scratch>(args, split, active, kb + 1, residual_src);
        int bank = kb & 1;
        auto event = static_cast<event_t>(bank);
        NZMat<float, 16, 512> a(active);
        Transposed<float, 512, 32> bt(24);
        TASSIGN(a, Scratch + bank * HC_INPUT_BYTES);
        TASSIGN(bt, Base < 0 ? Scratch + HC_WEIGHT_BASE + bank * HC_WEIGHT_BYTES : Base + (kb - begin) * HC_WEIGHT_BYTES);
        wait_flag(PIPE_MTE2, PIPE_MTE1, event);
        dot_step<float, 512, 256>(a, bt, acc, active, 0, kb == 0, 0);
        dot_step<float, 512, 256>(a, bt, acc, active, 256, false, 1);
        set_flag(PIPE_MTE1, PIPE_MTE2, event);
    }
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_ctrl(saved);
    if (store_after) {
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        ND<float, 16, 24, 32> gm(data<float>(args, MIXES) + split * 512);
        TSTORE(gm, acc);
    }
}

#elif defined(__DAV_VEC__)
template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void load_vec(TileT& tile, int address, __gm__ T* ptr) {
    TASSIGN(tile, address);
    ND<T, R, C, Pitch> gm(ptr);
    TLOAD(tile, gm);
}

template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void store_vec(__gm__ T* ptr, TileT& tile) {
    ND<T, R, C, Pitch> gm(ptr);
    TSTORE(gm, tile);
}

__aicore__ inline void loaded() {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void computed() {
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

// Each TP8 context contains the rank and eight peer bases at words 2..9.
// Refresh only the words read by the scalar address calculation.
__aicore__ inline void refresh_peers(int64_t handle, int rank, int peer) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 2 + rank, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 2 + peer, cache_line_t::SINGLE_CACHE_LINE);
}

template <class T>
__aicore__ inline __gm__ T* peer_address(__gm__ T* local, int64_t handle, int peer) {
    auto ctx = reinterpret_cast<__gm__ int64_t*>(handle);
    int myRank = static_cast<int>(ctx[0]);
    int64_t delta = ctx[2 + peer] - ctx[2 + myRank];
    return local + delta / static_cast<int64_t>(sizeof(T));
}

using Signal = ND<int32_t, 1, 1, 32>;

constexpr int MESH_GROUPS = (dspark::WIDTH + 1) / 2;
// At K=7 each rank occupies 16 rows. The four payloads use rows 0..7.
// Store one 32-byte epoch stamp per pair in rows 8, 10, 12 and 14.
constexpr int STAMP_ROW = 8;
constexpr int STAMP_UB = 88 * 1024;
static_assert(STAMP_UB >= 20480 + 26624 * 2 + 3 * 256 * sizeof(BF));

// One AIV owns adjacent 256-column strips of a single row. Alternate two
// and three strips to cover all 5120 columns with eight contiguous reads.
template <int Strips>
__aicore__ inline void pull_hc(Args args, int v, int epoch, bool retain, __gm__ float* pre_mix,
                               __gm__ float* post_mix, __gm__ float* residual_mix) {
    constexpr int cols = Strips * 256;
    const int rank = static_cast<int>(args[RANK]);
    const int row = v / 8;
    const int col = ((v % 8) * 5 / 2) * 256;
    auto ready = hc_tag(args, epoch);
    const uint64_t generation = ld_dev(ready + 16, 0);
    auto local = hc_slot(args, epoch, generation) + row * 5120 + col;
    auto ctx = reinterpret_cast<__gm__ int64_t*>(args[WIN_CTX]);
    // All hops within this launch use the same immutable peer address table.
#if defined(PAIRED_REUSE) || defined(PAIRED_FFN)
    if (args.iteration == 0) {
#else
    {
#endif
        dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
        dcci(ctx + 7, cache_line_t::SINGLE_CACHE_LINE);
        dcci(ctx + 9, cache_line_t::SINGLE_CACHE_LINE);
    }

#ifdef PAIRED_REUSE
    const int observer = v - (args.iteration ? 24 : 0);
#else
    const int observer = v;
#endif
#if !defined(PAIRED_FFN) && !defined(DSPARK_HC_PRODUCER)
    // The first layer enters after producer retirement. Later layers consume
    // their W2 ticket here on the publisher and on MTE2 for all other lanes.
    if (observer == 7) {
#ifdef PAIRED_REUSE
        if (args.iteration)
            mega_sync::aiv_wait<reuse_pair::LayerDone, PIPE_S>();
#endif
        dsb(DSB_DDR);
        st_dev(generation + 1, ready, 0);
        dsb(DSB_DDR);
    }
#endif
    Vec<float, 4, cols> residual, hidden;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 4> post, pre;
    Vec<float, 1, 16> comb;
    Vec<float, Strips, 16> sums;
    Vec<BF, Strips, 256> collapsed;
    Vec<BF, 8 * Strips, 256> strips;
    load_vec<float, 4, cols, 5120>(residual, 0, data<float>(args, X_HC_IN) + row * 20480 + col);
#ifdef PAIRED_REUSE
    if (args.iteration && observer != 7)
        mega_sync::aiv_wait<reuse_pair::LayerDone, PIPE_MTE2>();
#endif
#ifndef PAIRED_FFN
    load_vec<float, 1, 4>(post, 12288, post_mix + row * 4);
    load_vec<float, 1, 4>(pre, 12352, pre_mix + row * 4);
    load_vec<float, 1, 16>(comb, 12416, residual_mix + row * 16);
#endif
    TASSIGN(sums, 12544);
    TEXPANDS(sums, 0.0f);
    TASSIGN(strips, 16384);
    Vec<BF, 1, cols> own;
    TASSIGN(own, 16384 + rank * cols * sizeof(BF));
    ND<BF, 1, cols> source(local);
#if !defined(PAIRED_FFN) && !defined(DSPARK_HC_PRODUCER)
    TLOAD(own, source);
#endif
    if (retain) {
        Vec<BF, 1, cols> gamma;
        load_vec<BF, 1, cols>(gamma, 49152, data<BF>(args, NORM_WEIGHT) + col);
    }

#ifdef PAIRED_FFN
    // The publisher orders O-B. The AIV ready ticket also covers the
    // attention mix writes from the four coefficient owners.
    if (v == reuse_pair::Publisher) {
        wait_intra_block(PIPE_S, reuse_pair::ObTicket);
        dsb(DSB_DDR);
        st_dev(generation + 1, ready, 0);
    }
#endif
    dsb(DSB_DDR);
    const int64_t self = ctx[2 + rank];
#ifdef DSPARK_HC_PRODUCER
    // Lane seven observes the local producer alongside the seven remote
    // observers. The existing FFTS grant now covers all eight inputs.
    if (observer < 8) {
        const int peer = rank ^ ((observer + 1) & 7);
#else
    if (static_cast<unsigned>(observer) < 7) {
        const int peer = rank ^ (observer + 1);
#endif
        auto tag = reinterpret_cast<__gm__ uint64_t*>(reinterpret_cast<int64_t>(ready) + ctx[2 + peer] - self);
        for (unsigned attempt = 0; ld_dev(tag, 0) != generation + 1; ++attempt) {
            if (attempt == 8000000)
                trap();
        }
        mega_sync::aiv_signal_after_scalar<mega_sync::AIV_MESH_READY, EVENT_ID6>();
    } else {
        mega_sync::aiv_signal<mega_sync::AIV_MESH_READY>();
    }
#if defined(PAIRED_REUSE) || defined(PAIRED_FFN)
    // Only the generation owner modifies a tag after the grant. Every other
    // consumer can issue the eight reads behind a single DMA queue wait.
    if (observer != 7) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_READY, PIPE_MTE2>();
    } else
#endif
    {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_READY, PIPE_S>();
        dsb(DSB_DDR);
    }
#if defined(PAIRED_FFN) || defined(DSPARK_HC_PRODUCER)
    TLOAD(own, source);
#endif
#ifdef PAIRED_FFN
    load_vec<float, 1, 4>(post, 12288, post_mix + row * 4);
    load_vec<float, 1, 4>(pre, 12352, pre_mix + row * 4);
    load_vec<float, 1, 16>(comb, 12416, residual_mix + row * 16);
#endif
    // Each lane has sampled generation. Only the next invocation reads the new value.
    if (observer == 7) {
        st_dev(generation + 1, ready + 16, 0);
        dsb(DSB_DDR);
    }
    // Rotate issue order across the seven links. UB slots stay in logical rank order.
    constexpr uint64_t order = 0x76543217654321ULL;
    const uint64_t schedule = order >> (4 * (v % 7));
#pragma unroll
    for (int step = 0; step < 7; ++step) {
        const int peer = rank ^ static_cast<int>((schedule >> (4 * step)) & 7);
        auto ptr = reinterpret_cast<__gm__ BF*>(reinterpret_cast<int64_t>(local) + ctx[2 + peer] - self);
        Vec<BF, 1, cols> part;
        TASSIGN(part, 16384 + peer * cols * sizeof(BF));
        ND<BF, 1, cols> remote(ptr);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(part, remote);
    }
    // The embedding and non-fused consumers still use cumulative row-pair counters.
#if defined(PAIRED_REUSE) || defined(PAIRED_FFN)
    // No intermediate layer in a group consumes the legacy counter. A
    // multi-layer group starts with source attention outside the W2 pull.
    const bool retire = args.iteration + 1 == args.count;
#ifdef PAIRED_REUSE
    const int hops = args.count - static_cast<int>(args.count > 1);
#else
    const int hops = args.count;
#endif
#else
    constexpr bool retire = true;
    constexpr int hops = 1;
#endif
    if (retire && v >= 8 && v < 12) {
        auto progress = data<int32_t>(args, MESH_SIGNAL) + (((epoch - 1) & 1) * 4 + v - 8) * 32;
        dcci(progress, cache_line_t::SINGLE_CACHE_LINE);
        atomicAdd(progress, 7 * hops);
        dcci(progress, cache_line_t::SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
    if (v >= 12 && v < 16) {
        Vec<float, 16, 32> zero;
        TASSIGN(zero, 45056);
        TEXPANDS(zero, 0.0f);
        computed();
        store_vec<float, 16, 32>(data<float>(args, MIXES) + (v - 12) * 512, zero);
    }
    TASSIGN(hidden, 28672);
    TASSIGN(collapsed, 40960);
    loaded();
    meshHcPairVF<decltype(strips), decltype(hidden), decltype(post), decltype(comb), decltype(collapsed), true>(
        hidden.data(), collapsed.data(), sums.data(), strips.data(), residual.data(), post.data(),
        comb.data(), pre.data());
    computed();
    if (!retain)
        store_vec<BF, Strips, 256>(data<BF>(args, COLLAPSED) + row * 5120 + col, collapsed);
    store_vec<float, Strips, 16>(data<float>(args, SQ) + row * 320 + col / 16, sums);
    store_vec<float, 4, cols, 5120>(data<float>(args, RESIDUAL) + row * 20480 + col, hidden);
}

template <int Rows>
__aicore__ inline void mesh_pair(Args args, int group, int strip,
                                 __gm__ float* pre_mix, __gm__ float* post_mix, __gm__ float* residual_mix) {
    int rank = static_cast<int>(args[RANK]);
    int epoch = static_cast<int>(args[EPOCH]);
    int bank = (epoch - 1) & 1;
    int laneRow = bank * 128;
    int signalOffset = (bank * MESH_GROUPS + group) * 32;
    int start = group * 2;
    int col = strip * 256;
    auto window = data<BF>(args, MESH_WINDOW);
    auto signals = data<int32_t>(args, MESH_SIGNAL);
    auto partial = data<BF>(args, OUT) + start * 5120;
    Vec<int32_t, 1, 8> stamp;
    __gm__ int32_t* completion = nullptr;
    if constexpr (MESH_GROUPS == 4) {
        if (strip < 7) {
            TASSIGN(stamp, STAMP_UB);
            TEXPANDS(stamp, epoch);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            int peer = strip >= rank ? strip + 1 : strip;
            refresh_peers(args[WIN_CTX], rank, peer);
            dsb(DSB_DDR);
            ND<BF, 2, 5120> src(partial);
            Vec<BF, 2, 5120> stage;
            TASSIGN(stage, 0);
            // Both writes use the same remote window. Resolve its
            // address during the payload read and load residuals during the put.
            TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            int myRow = laneRow + rank * 16 + start;
            auto row = peer_address(window, args[WIN_CTX], peer) + myRow * 5120;
            ND<BF, 2, 5120> dst(row);
            completion = reinterpret_cast<__gm__ int32_t*>(row + STAMP_ROW * 5120);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, stage);
        }
    } else if (strip < 7) {
        int peer = strip >= rank ? strip + 1 : strip;
        refresh_peers(args[WIN_CTX], rank, peer);
        refresh_peers(args[SIG_CTX], rank, peer);
        dsb(DSB_DDR);
        int myRow = laneRow + rank * 16 + start;
        ND<BF, 2, 5120> dst(peer_address(window, args[WIN_CTX], peer) + myRow * 5120);
        ND<BF, 2, 5120> src(partial);
        Vec<BF, 2, 5120> stage;
        TASSIGN(stage, 0);
        pipe_barrier(PIPE_ALL);
        pto::comm::TPUT(dst, src, stage);
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        Signal remote(peer_address(signals, args[SIG_CTX], peer) + signalOffset);
        pto::comm::TNOTIFY(remote, 1, pto::comm::NotifyOp::AtomicAdd);
    }

    if constexpr (MESH_GROUPS == 4) {
        // Each group has seven senders, seven receivers and one
        // local copy. The AIV barrier publishes all eight ranks at once.
        if (strip == 14) {
            int myRow = laneRow + rank * 16 + start;
            ND<BF, 2, 5120> dst(window + myRow * 5120);
            ND<BF, 2, 5120> src(partial);
            Vec<BF, 2, 5120> stage;
            TASSIGN(stage, 0);
            TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, stage);
        }
        // Each sender publishes two rows. The AIV barrier makes all four
        // pairs visible, so reduce the eight rows as groups of 3, 3 and 2.
        int v = group * 15 + strip;
        start = v / 20 * 3;
        col = v % 20 * 256;
        partial = data<BF>(args, OUT) + start * 5120;
    }

    // The first 20 KiB stage the outgoing pair. Double the remaining
    // scratch strides for three rows and preserve the two-row UB layout.
    constexpr int stride = Rows == 3 ? 2 : 1;
    Vec<float, Rows * 4, 256> residual, hidden;
    Tile<TileType::Vec, float, Rows, 8, BLayout::RowMajor, Rows, 4> post, pre;
    Vec<float, Rows, 16> comb, sums;
    Vec<BF, Rows, 256> local, collapsed;
    Vec<BF, 8 * Rows, 256> strips;
    load_vec<float, Rows * 4, 256, 5120>(residual, 20480, data<float>(args, X_HC_IN) + start * 20480 + col);
    load_vec<float, Rows, 4>(post, 20480 + 8192 * stride, post_mix + start * 4);
    load_vec<float, Rows, 16>(comb, 20480 + 8320 * stride, residual_mix + start * 16);
    load_vec<float, Rows, 4>(pre, 20480 + 8448 * stride, pre_mix + start * 4);
    if constexpr (MESH_GROUPS != 4)
        load_vec<BF, Rows, 256, 5120>(local, 20480 + 8704 * stride, partial + col);
    TASSIGN(sums, 20480 + 9728 * stride);
    TEXPANDS(sums, 0.0f);
    if constexpr (MESH_GROUPS == 4) {
        if (strip < 7) {
            // Order the remote payload write ahead of its epoch stamp without stalling
            // on the overlapped local residual and coefficient MTE2 loads.
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            ND<int32_t, 1, 8> dst(completion);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            TSTORE(dst, stamp);
            mega_sync::aiv_signal<mega_sync::AIV_MESH_READY>();
        }
        if (strip >= 7 && strip < 14) {
            int index = strip - 7;
            int peer = index >= rank ? index + 1 : index;
            int row = laneRow + peer * 16 + STAMP_ROW + group * 2;
            auto flag = reinterpret_cast<__gm__ int32_t*>(window + row * 5120);
            Signal ready(flag);
            pto::comm::TWAIT(ready, epoch, pto::comm::WaitCmp::EQ);
            // Reset even when the same epoch repeats next invocation.
            // A sender must finish the opposite bank before reusing this one.
            st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t*>(flag), 0);
            mega_sync::aiv_signal_after_scalar<mega_sync::AIV_MESH_READY, EVENT_ID6>();
        } else if (strip == 14) {
            // Drain local window TSTORE ahead of progress notify and AIV_MESH_READY.
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
            // Preserve the cumulative count expected by unfused
            // exchanges. This bank cannot be reused before all seven
            // receivers have reached the barrier below.
            Signal progress(signals + signalOffset);
            pto::comm::TNOTIFY(progress, 7, pto::comm::NotifyOp::AtomicAdd);
            mega_sync::aiv_signal_after_scalar<mega_sync::AIV_MESH_READY, EVENT_ID6>();
        }
    } else {
        Signal ready(signals + signalOffset);
        // At K=5 one receiver per pair still polls the shared counter.
        if (strip == 7) {
            pto::comm::TWAIT(ready, ((epoch + 1) / 2) * 7, pto::comm::WaitCmp::GE);
            mega_sync::aiv_signal_after_scalar<mega_sync::AIV_MESH_READY, EVENT_ID6>();
        } else if (strip < 7) {
            mega_sync::aiv_signal_after_scalar<mega_sync::AIV_MESH_READY, EVENT_ID6>();
        } else {
            mega_sync::aiv_signal<mega_sync::AIV_MESH_READY>();
        }
    }
    // Wait without pipe_barrier(PIPE_ALL) so overlapped residual/coeff MTE2 loads stay in flight.
    mega_sync::aiv_wait<mega_sync::AIV_MESH_READY, PIPE_S>();
    dsb(DSB_DDR);

    GlobalTensor<BF, Shape<1, 1, 8, Rows, 256>, pto::Stride<655360, 655360, 81920, 5120, 1>> ranks(
        window + laneRow * 5120 + start * 5120 + col);
    TASSIGN(strips, 20480 + 10240 * stride);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(strips, ranks);
    TASSIGN(hidden, 20480 + 18432 * stride);
    TASSIGN(collapsed, 20480 + 26624 * stride);
    loaded();
    if constexpr (MESH_GROUPS != 4)
        TINSERT(strips, local, rank * Rows, 0);
    meshHcPairVF<decltype(strips), decltype(hidden), decltype(post), decltype(comb), decltype(local)>(
        hidden.data(), collapsed.data(), sums.data(), strips.data(), residual.data(), post.data(),
        comb.data(), pre.data());
    computed();
    store_vec<BF, Rows, 256, 5120>(data<BF>(args, COLLAPSED) + start * 5120 + col, collapsed);
    store_vec<float, Rows, 16, 320>(
        data<float>(args, SQ) + start * 320 + (MESH_GROUPS == 4 ? col / 16 : strip * 16), sums);
    store_vec<float, Rows * 4, 256, 5120>(data<float>(args, RESIDUAL) + start * 20480 + col, hidden);
}

template <int Pitch, int Address>
__aicore__ inline void quantize_norm(Args args, int col, Field x, Field sx) {
    // Reorder two pairs of group-32 scales per row into two MX_A_ZZ blocks.
    // All fused mesh paths have at most eight tokens. The scale transpose
    // still needs a full 16-row group, including the eight zero rows.
    Vec<BF, 8, 128> normalized;
    Vec<int8_t, 8, 128> packed;
    Vec<int8_t, 8, 128> padding;
    Vec<int8_t, 16, 128> payload;
    TASSIGN(normalized, Address);
    TASSIGN(payload, 29696);
    TASSIGN(padding, 29696 + 1024);
    Vec<BF, 1, 64> maximum, scale;
    Tile<TileType::Vec, uint8_t, 1, 64, BLayout::RowMajor, 1, 64, SLayout::NoneBox, 32> exponents;
    Tile<TileType::Vec, uint8_t, 16, 4, BLayout::RowMajor, 16, 4, SLayout::RowMajor, 32> zz;
    Vec<uint8_t, 1, 96> tmp;
    Vec<uint8_t, 1, 64> flat;
    TASSIGN(packed, 29696);
    TASSIGN(maximum, 31744);
    TASSIGN(scale, 32256);
    TASSIGN(exponents, 32768);
    TASSIGN(tmp, 33280);
    TASSIGN(zz, 33792);
    TASSIGN(flat, 33792);
    TEXPANDS(padding, int8_t{0});
    TEXPANDS(exponents, uint8_t{0});
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, normalized, &exponents, &maximum, &scale);
    TMOV(zz, exponents, tmp);
    computed();
    store_vec<int8_t, 16, 128, Pitch>(data<int8_t>(args, x) + col, payload);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, sx) + col / 2, flat);
}

template <int EarlyBf16Flag = -1, int LocalBf16Flag = -1, int Bf16CubeEnd = 0>
__aicore__ inline void normalize(Args args, int strip, int active, __gm__ BF* bf16) {
    int col = strip * 128;
    Vec<BF, 16, 128> source, normalized;
    Vec<float, 16, 320> sums;
    Vec<BF, 1, 128> gamma;
    Vec<float, 1, 16> inverse;
    TASSIGN(source, 0);
    TASSIGN(sums, 4096);
    if (active > 0) {
        load_rows<BF, 128, 5120>(source, data<BF>(args, COLLAPSED) + col, active);
        load_rows<float, 320, 320>(sums, data<float>(args, SQ), active);
    }
    load_vec<BF, 1, 128>(gamma, 24576, data<BF>(args, NORM_WEIGHT) + col);
    TASSIGN(normalized, 25088);
    TASSIGN(inverse, 29184);
    loaded();
    normVF<decltype(source), decltype(sums), decltype(gamma), decltype(inverse)>(
        normalized.data(), inverse.data(), source.data(), sums.data(), gamma.data(), active, 0, 0);
    computed();
    if (bf16)
        store_vec<BF, 16, 128, 5120>(bf16 + col, normalized);
    if constexpr (EarlyBf16Flag >= 0) {
        mega_sync::aiv_signal<static_cast<uint16_t>(EarlyBf16Flag)>();
        const int worker = strip >> 1;
        const int lane = strip & 1;
        mega_sync::aiv_wait<static_cast<uint16_t>(EarlyBf16Flag), PIPE_MTE3>();
        if (lane == 0 && worker < Bf16CubeEnd)
            set_intra_block(PIPE_MTE3, LocalBf16Flag);
    }
    quantize_norm<5120, 25088>(args, col, X, SX);
}

__aicore__ inline void compute_inv_rms(Args args, int active) {
    Vec<float, 16, 320> sums;
    Vec<float, 1, 16> inverse;
    TASSIGN(sums, 0);
    TASSIGN(inverse, 20480);
    if (active > 0)
        load_rows<float, 320, 320>(sums, data<float>(args, SQ), active);
    loaded();
    invRmsVF<decltype(sums), decltype(inverse)>(inverse.data(), sums.data(), active);
    computed();
    store_vec<float, 1, 16>(data<float>(args, INV_RMS), inverse);
}

// Direct target stripes retain the BF16 collapse and gamma until the row's
// twenty square sums are visible. Scale pairs are contiguous within a token.
template <int Cols, int EarlyFlag, int LocalFlag, int GateEnd>
__aicore__ inline void normalize_retained(Args args, int v, __gm__ BF* bf16) {
    const int row = v / 8;
    const int col = ((v % 8) * 5 / 2) * 256;
    Vec<BF, 1, Cols> source, gamma, normalized;
    Vec<float, 1, 320> sums;
    Vec<float, 1, 16> inverse;
    TASSIGN(source, 40960);
    TASSIGN(gamma, 49152);
    TASSIGN(normalized, 51200);
    TASSIGN(inverse, 53248);
    load_vec<float, 1, 320>(sums, 53760, data<float>(args, SQ) + row * 320);
    loaded();
    normVF<decltype(source), decltype(sums), decltype(gamma), decltype(inverse)>(
        normalized.data(), inverse.data(), source.data(), sums.data(), gamma.data(), 1, 0, 0);
    if constexpr (EarlyFlag >= 0) {
        computed();
        store_vec<BF, 1, Cols>(bf16 + row * 5120 + col, normalized);
        mega_sync::aiv_signal<static_cast<uint16_t>(EarlyFlag)>();
        mega_sync::aiv_wait<static_cast<uint16_t>(EarlyFlag), PIPE_MTE3>();
        if ((v & 1) == 0 && v / 2 < GateEnd)
            set_intra_block(PIPE_MTE3, LocalFlag);
    }
    Vec<int8_t, 1, Cols> packed;
    Vec<BF, 1, 64> maximum, scale;
    Vec<uint8_t, 1, 64> exponents;
    TASSIGN(packed, 55296);
    TASSIGN(maximum, 56320);
    TASSIGN(scale, 56832);
    TASSIGN(exponents, 57344);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, normalized, &exponents, &maximum, &scale);
    computed();
    store_vec<int8_t, 1, Cols>(data<int8_t>(args, X) + row * 5120 + col, packed);
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, Cols / 32> codes;
    TASSIGN(codes, 57344);
    store_vec<uint8_t, 1, Cols / 32>(data<uint8_t>(args, SX) + row * 160 + col / 32, codes);
}

template <int R>
__aicore__ inline void packed_sinkhorn(Args args, int start, __gm__ float* next_mix = nullptr) {
    Vec<float, 64, 32> mix;
    Vec<float, 1, 16> inv;
    Vec<float, 1, 24> bias;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 3> scale;
    Vec<float, 1, R * 4> pre, post;
    Vec<float, R, 16> comb;
    load_vec<float, 64, 32>(mix, 0, data<float>(args, MIXES));
    load_vec<float, 1, 16>(inv, 8192, data<float>(args, INV_RMS));
    load_vec<float, 1, 24>(bias, 8448, data<float>(args, HC_BASE));
    load_vec<float, 1, 3>(scale, 8704, data<float>(args, HC_SCALE));
    TASSIGN(pre, 8960);
    TASSIGN(post, 9216);
    TASSIGN(comb, 9472);
    loaded();
    sinkhornVF<decltype(mix), decltype(inv), decltype(bias), decltype(scale), decltype(pre), decltype(comb)>(
        pre.data(), post.data(), comb.data(), mix.data(), inv.data(), bias.data(), scale.data(), start, R * 4);
    computed();
    auto packed = data<float>(args, HC_MIX);
    if (next_mix)
        store_vec<float, 1, R * 4>(next_mix + start * 4, pre);
    store_vec<float, 1, R * 4>(packed + start * 4, pre);
    store_vec<float, 1, R * 4>(packed + 64 + start * 4, post);
    store_vec<float, R, 16>(packed + 128 + start * 16, comb);
}

// Fine-grained FFTS ticket replacement for mesh_normalize (zero SYNCALL<Mix>, zero SYNCALL<AIVOnly>).
// Releases RESIDUAL one-way to HC Cubes [HcStart, HcEnd) on LocalResidualFlag while AIVs immediately
// start normalize() without waiting for cold Cube weight preloads, then releases X/SX one-way to
// Cubes [NormCubeStart, NormCubeEnd) on LocalNormFlag.
template <int HcStart, int HcEnd, int NormCubeStart, int NormCubeEnd, int LocalResidualFlag, int LocalNormFlag,
          int EarlyBf16Flag = -1, int LocalBf16Flag = -1, int Bf16CubeEnd = 0>
__aicore__ inline void mesh_normalize_tickets(Args args, int v, int active, __gm__ float* pre, __gm__ float* post,
                                              __gm__ float* comb, __gm__ BF* bf16 = nullptr,
                                              bool row_scales = false) {
    const int epoch = static_cast<int>(args[EPOCH]);
#if defined(PAIRED_FFN) || defined(PAIRED_REUSE)
    if (!direct_hc(args, epoch) || !row_scales || active != 8) {
        trap();
        return;
    }
    constexpr bool direct = true;
    constexpr bool retain = true;
#else
    const bool direct = direct_hc(args, epoch);
    const bool retain = row_scales && direct && active == 8;
#endif
    if (direct) {
        if (v & 1)
            pull_hc<3>(args, v, epoch, retain, pre, post, comb);
        else
            pull_hc<2>(args, v, epoch, retain, pre, post, comb);
    } else if (v < 60) {
        constexpr int workers = 60 / MESH_GROUPS;
        const int group = v / workers, strip = v % workers;
        if constexpr (MESH_GROUPS == 4) {
            if (v < 40)
                mesh_pair<3>(args, group, strip, pre, post, comb);
            else
                mesh_pair<2>(args, group, strip, pre, post, comb);
        } else {
            mesh_pair<2>(args, group, strip, pre, post, comb);
        }
    } else {
        Vec<float, 16, 32> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, 0.0f);
        computed();
        store_vec<float, 16, 32>(data<float>(args, MIXES) + (v - 60) * 512, zero);
        mega_sync::aiv_signal<mega_sync::AIV_MESH_READY>();
        mega_sync::aiv_wait<mega_sync::AIV_MESH_READY, PIPE_MTE3>();
    }
    mega_sync::aiv_signal<mega_sync::AIV_MESH_DONE>();
    const int worker = v >> 1;
    const int lane = v & 1;
    const bool fwd_hc = lane == 0 && worker >= HcStart && worker < HcEnd;
    if (fwd_hc) {
        if (retain || v <= 40) {
            mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_S>();
            set_intra_block(PIPE_S, LocalResidualFlag);
        } else {
            mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
            set_intra_block(PIPE_MTE3, LocalResidualFlag);
        }
    } else if (retain || v <= 40) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE2>();
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
    }

    if (retain) {
        if (v & 1)
            normalize_retained<768, EarlyBf16Flag, LocalBf16Flag, Bf16CubeEnd>(args, v, bf16);
        else
            normalize_retained<512, EarlyBf16Flag, LocalBf16Flag, Bf16CubeEnd>(args, v, bf16);
#if !defined(PAIRED_REUSE) && !defined(PAIRED_FFN)
        if (v == 40)
            compute_inv_rms(args, active);
#endif
    } else if (v < 40) {
        normalize<EarlyBf16Flag, LocalBf16Flag, Bf16CubeEnd>(args, v, active, bf16);
    } else {
        if constexpr (EarlyBf16Flag >= 0) {
            mega_sync::aiv_signal<static_cast<uint16_t>(EarlyBf16Flag)>();
            mega_sync::aiv_wait<static_cast<uint16_t>(EarlyBf16Flag), PIPE_MTE3>();
        }
        if (v == 40)
            compute_inv_rms(args, active);
    }
    mega_sync::aiv_signal<mega_sync::AIV_NORM_DONE>();
    const bool fwd_norm = lane == 0 && worker >= NormCubeStart && worker < NormCubeEnd;
    if (fwd_norm) {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, LocalNormFlag);
        // Direct owners above lane 40 also read UB on V. In particular draft
        // RoPE loads cos/sin at 20480/22528 over the still-live peer strips.
        if (direct || v <= 40) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        }
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE2>();
    }
}
#endif
} // namespace
