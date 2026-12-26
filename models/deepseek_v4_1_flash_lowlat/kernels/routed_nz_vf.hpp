// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#if defined(__DAV_VEC__)
namespace pto {
// Both projections use the same bit-exact signed FP4-to-FP8 mapping.
template <class Table>
__tf__ PTO_INTERNAL OP_NAME(TCVT)
    OP_TYPE(element_wise) void buildRoutedTables(typename Table::TileDType __out__ dst) {
    static_assert(Table::Rows == 1 && Table::Cols == 512);
    auto tables = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);
    __VEC_SCOPE__ {
        MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<uint8_t> lut, code, highlut;
        buildFp4E2M1ToE4M3Lut(lut, mask);
        vci((RegTensor<int8_t>&)code, static_cast<int8_t>(0), INC_ORDER);
        vshrs(code, code, static_cast<uint16_t>(4), mask, MODE_ZEROING);
        vselr(highlut, lut, code);
        vsts(lut, tables, 0, NORM_B8, mask);
        vsts(highlut, tables, 256, NORM_B8, mask);
    }
}

// Each 256-byte load expands into one 16 x 32 FP8 block, with a gap after each panel.
template <class D, class S, class Table>
__tf__ PTO_INTERNAL OP_NAME(TCVT)
    OP_TYPE(element_wise) void widenNz(typename D::TileDType __out__ dst, typename S::TileDType __in__ src,
                                        typename Table::TileDType __in__ lookup) {
    constexpr uint16_t ROWS = D::ValidRow, COLS = D::Cols;
    static_assert((ROWS == 128 || ROWS == 160) && COLS == 160);
    static_assert(D::Compact == CompactMode::RowPlusOne);
    static_assert(S::Cols == ROWS * COLS / 2);
    constexpr uint16_t PANELS = COLS / 32, BLOCKS = ROWS / 16;
    __ubuf__ uint8_t* out = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);
    __ubuf__ uint8_t* in = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src);
    auto tables = (__ubuf__ uint8_t*)__cce_get_tile_ptr(lookup);
    __VEC_SCOPE__ {
        MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<uint8_t> lut, highlut;
        vlds(lut, tables, 0, NORM);
        vlds(highlut, tables, 256, NORM);
        for (uint16_t panel = 0; panel < PANELS; ++panel) {
#pragma unroll
            for (uint16_t k = 0; k < BLOCKS; k += 2) {
                RegTensor<uint8_t> a0, lo0, hi0;
                RegTensor<uint8_t> a1, lo1, hi1;
                uint32_t offset = (panel * BLOCKS + k) * 256;
                vlds(a0, in, offset, NORM);
                vlds(a1, in, offset + 256, NORM);
                vselr(lo0, lut, a0);
                vselr(hi0, highlut, a0);
                vselr(lo1, lut, a1);
                vselr(hi1, highlut, a1);
                uint32_t off = panel * (ROWS + 1) * 32 + k * 512;
                // Interleave each low/high pair on the UB store.
                vsts(lo0, hi0, out, off, INTLV_B8, mask);
                vsts(lo1, hi1, out, off + 512, INTLV_B8, mask);
            }
        }
    }
}

// Four W13 stripes, each with four tightly packed 128 x 32 NZ panels.
// Twin loads concatenate two experts. Interleave their gate and up panels per stripe.
template <bool Twin, class D, class S, class Table, int Strips = 16>
__tf__ PTO_INTERNAL OP_NAME(TCVT)
    OP_TYPE(element_wise) void widenW13(typename D::TileDType __out__ dst, typename S::TileDType __in__ src,
                                        typename Table::TileDType __in__ lookup) {
    static_assert(D::Rows == 16 && D::Cols == 4096 && S::Rows == 1 && S::Cols == 32768);
    auto out = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);
    auto in = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src);
    auto tables = (__ubuf__ uint8_t*)__cce_get_tile_ptr(lookup);
    __VEC_SCOPE__ {
        MaskReg mask = pset_b8(PAT_ALL);
        RegTensor<uint8_t> lut, highlut;
        vlds(lut, tables, 0, NORM);
        vlds(highlut, tables, 256, NORM);
        // The full panel is contiguous. Only twins interleave the two
        // experts by alternating 2048-byte strips.
        constexpr uint16_t panels = Twin ? 16 : 1;
        constexpr uint16_t cells = Twin ? 8 : 8 * Strips;
        for (uint16_t panel = 0; panel < panels; ++panel) {
            uint32_t srcPanel = Twin ? (panel & 1) * 8 + panel / 2 : panel;
            uint32_t srcOffset = srcPanel * 2048;
#pragma unroll 4
            for (uint16_t k = 0; k < cells; k += 2) {
                RegTensor<uint8_t> a0, lo0, hi0;
                RegTensor<uint8_t> a1, lo1, hi1;
                uint32_t offset = srcOffset + k * 256;
                vlds(a0, in, offset, NORM);
                vlds(a1, in, offset + 256, NORM);
                vselr(lo0, lut, a0);
                vselr(hi0, highlut, a0);
                vselr(lo1, lut, a1);
                vselr(hi1, highlut, a1);
                uint32_t off = panel * 4096 + k * 512;
                // Interleave each low/high pair on the UB store.
                vsts(lo0, hi0, out, off, INTLV_B8, mask);
                vsts(lo1, hi1, out, off + 512, INTLV_B8, mask);
            }
        }
    }
}

// Compute SwiGLU and two group-32 maxima before invoking the OCP quantizer.
template <class I, class Y, class M, class S, class Q, class E>
__tf__ PTO_INTERNAL OP_NAME(TCVT)
    OP_TYPE(element_wise) void gateMxVF(typename I::TileDType __in__ input, typename Y::TileDType __out__ scratch,
                                        typename M::TileDType __out__ maximum, typename S::TileDType __out__ scale,
                                        typename Q::TileDType __out__ packed,
                                        typename E::TileDType __out__ exponent, uint16_t activeRows = 16) {
    constexpr uint16_t rows = I::Rows;
    static_assert((rows == 8 || rows == 16) && (I::Cols == 128 || I::Cols == 64) && Y::Rows == rows && Y::Cols == 64);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(input);
    auto y = (__ubuf__ float*)__cce_get_tile_ptr(scratch);
    auto m = (__ubuf__ float*)__cce_get_tile_ptr(maximum);
    auto r = (__ubuf__ float*)__cce_get_tile_ptr(scale);
    auto q = (__ubuf__ uint8_t*)__cce_get_tile_ptr(packed);
    auto e = (__ubuf__ uint8_t*)__cce_get_tile_ptr(exponent);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL), low = pset_b32(PAT_VL32), high;
        pxor(high, all, low, all);
        vector_f32 pos, neg, one;
        vbr(pos, 10.0f);
        vbr(neg, -10.0f);
        vbr(one, 1.0f);
        for (uint16_t i = 0; i < activeRows; ++i) {
            vector_f32 a, b, g, u, t, sig, z, absz, lo, hi;
            vector_bf16 roundedA, roundedB;
            vlds(a, x, i * I::Cols, NORM);
            if constexpr (I::Cols == 64) {
                // The low half of the only register is gate, the high half
                // is up. Only the first group is kept by splitTwinMxVF.
                vector_u32 index, flip;
                vci((vector_s32&)index, 0, INC_ORDER);
                vbr(flip, 32u);
                vxor(index, index, flip, all, MODE_ZEROING);
                vselr((vector_u32&)b, (vector_u32&)a, index);
            } else {
                vlds(b, x + 64, i * I::Cols, NORM);
            }
            vcvt(roundedA, a, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(roundedB, b, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(g, roundedA, all, PART_EVEN);
            vcvt(u, roundedB, all, PART_EVEN);
            vmin(g, g, pos, all, MODE_ZEROING);
            vmin(u, u, pos, all, MODE_ZEROING);
            vmax(u, u, neg, all, MODE_ZEROING);
            vmuls(t, g, -1.0f, all, MODE_ZEROING);
            vexp(t, t, all, MODE_ZEROING);
            vadd(t, t, one, all, MODE_ZEROING);
            vdiv(sig, one, t, all, MODE_ZEROING);
            vmul(z, g, sig, all, MODE_ZEROING);
            vmul(z, z, u, all, MODE_ZEROING);
            vsts(z, y, i * 64, NORM_B32, all);
            vabs(absz, z, all);
            vcmax(lo, absz, low);
            vcmax(hi, absz, high);
            vsts(lo, m, 2 * i, ONEPT_B32, all);
            vsts(hi, m + 1, 2 * i, ONEPT_B32, all);
        }
        vector_f32 zero;
        vbr(zero, 0.0f);
        for (uint16_t i = activeRows; i < rows; ++i) {
            vsts(zero, y, i * 64, NORM_B32, all);
            vsts(zero, m, 2 * i, ONEPT_B32, all);
            vsts(zero, m + 1, 2 * i, ONEPT_B32, all);
        }
        mem_bar(VST_VLD);
        TQuant_MXFP8_F32_Quantize<QuantScaleAlg::OCP, rows, 64>(
            y, e, q, m, r, rows, 1, rows * 2, 64, rows * 64, low, high);
    }
}
template <class I, class Y, class M, class S, class Q, class E>
static __aicore__ inline void gateMx(I& x, Y& y, M& m, S& r, Q& q, E& e, uint16_t activeRows = 16) {
    const uint64_t saved = get_ctrl();
    set_ctrl(static_cast<uint64_t>(1) << 50);
    gateMxVF<I, Y, M, S, Q, E>(x.data(), y.data(), m.data(), r.data(), q.data(), e.data(), activeRows);
    set_ctrl(saved);
}

// Restore each 32-column group to a separate zero-padded W2 input panel.
template <class Q, class E>
__tf__ PTO_INTERNAL OP_NAME(TCVT)
    OP_TYPE(element_wise) void splitTwinMxVF(typename Q::TileDType __out__ out0, typename Q::TileDType __out__ out1,
                                             typename E::TileDType __out__ exp0, typename E::TileDType __out__ exp1,
                                             typename Q::TileDType __in__ packed,
                                             typename E::TileDType __in__ exponents) {
    static_assert((Q::Rows == 8 || Q::Rows == 16) && Q::Cols == 64 && E::Rows == 1 && E::Cols == 32);
    auto q = (__ubuf__ uint32_t*)__cce_get_tile_ptr(packed);
    auto q0 = (__ubuf__ uint32_t*)__cce_get_tile_ptr(out0);
    auto q1 = (__ubuf__ uint32_t*)__cce_get_tile_ptr(out1);
    auto e = (__ubuf__ uint16_t*)__cce_get_tile_ptr(exponents);
    auto e0 = (__ubuf__ uint16_t*)__cce_get_tile_ptr(exp0);
    auto e1 = (__ubuf__ uint16_t*)__cce_get_tile_ptr(exp1);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        // Four rows per register. Flipping bit 3 swaps the two eight-word halves of each row.
        MaskReg all = pset_b32(PAT_ALL), low;
        vector_u32 lane, bit, halfBit, swapped, zero;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vbr(bit, 8u);
        vand(halfBit, lane, bit, all, MODE_ZEROING);
        vcmps_eq(low, halfBit, 0u, all);
        vxor(swapped, lane, bit, all);
        vbr(zero, 0u);
        for (uint16_t i = 0; i < Q::Rows / 4; ++i) {
            vector_u32 raw, other, first, second;
            vlds(raw, q, i * 64, NORM);
            vselr(other, raw, swapped);
            vsel(first, raw, zero, low);
            vsel(second, other, zero, low);
            vsts(first, q0, i * 64, NORM_B32, all);
            vsts(second, q1, i * 64, NORM_B32, all);
        }
        // Each little-endian word holds one row's two group exponents.
        MaskReg rows = pset_b16(PAT_VL16);
        vector_u16 raw16, byteMask, firstExp, secondExp;
        vlds(raw16, e, 0, NORM);
        vbr(byteMask, static_cast<uint16_t>(0xff));
        vand(firstExp, raw16, byteMask, rows, MODE_ZEROING);
        vshrs(secondExp, raw16, static_cast<uint16_t>(8), rows, MODE_ZEROING);
        vsts(firstExp, e0, 0, NORM_B16, rows);
        vsts(secondExp, e1, 0, NORM_B16, rows);
    }
}

template <class T, class C>
__tf__ PTO_INTERNAL OP_NAME(TADD)
    OP_TYPE(element_wise) void weightedAccVF(typename T::TileDType __out__ dst, typename T::TileDType __in__ old,
                                             typename T::TileDType __in__ src,
                                             typename C::TileDType __in__ coeff, uint16_t liveRows = T::Rows) {
    static_assert((T::Rows == 4 || T::Rows == 8) && T::Cols == 160 && C::Rows == 1 && C::Cols == 8);
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    auto acc = (__ubuf__ float*)__cce_get_tile_ptr(old);
    auto values = (__ubuf__ float*)__cce_get_tile_ptr(src);
    auto weights = (__ubuf__ float*)__cce_get_tile_ptr(coeff);
    __VEC_SCOPE__ {
        MaskReg mask = pset_b32(PAT_ALL);
        for (uint16_t row = 0; row < liveRows; ++row) {
            RegTensor<float> weight;
            vlds(weight, weights, row, BRC_B32);
            // Mask the first 32 columns so every 64-float load stays inside this output slot.
            {
                MaskReg head = pset_b32(PAT_VL32);
                uint32_t offset = row * 160;
                RegTensor<float> x, y, product, total;
                vlds(x, values, offset, NORM);
                vlds(y, acc, offset, NORM);
                vmul(product, x, weight, head, MODE_ZEROING);
                vadd(total, y, product, head, MODE_ZEROING);
                vsts(total, out, offset, NORM_B32, head);
            }
            for (uint16_t j = 0; j < 2; ++j) {
                uint32_t offset = row * 160 + 32 + j * 64;
                RegTensor<float> x, y, product, total;
                vlds(x, values, offset, NORM);
                vlds(y, acc, offset, NORM);
                vmul(product, x, weight, mask, MODE_ZEROING);
                vadd(total, y, product, mask, MODE_ZEROING);
                vsts(total, out, offset, NORM_B32, mask);
            }
        }
    }
}
template <class T, class C>
static __aicore__ inline void weightedAcc(T& sum, T& values, C& coeff, uint16_t liveRows = T::Rows) {
    weightedAccVF<T, C>(sum.data(), sum.data(), values.data(), coeff.data(), liveRows);
}

// Keep the first rounded FP32 sum in a register and apply the second expert in slot order.
template <class T, class C>
__tf__ PTO_INTERNAL OP_NAME(TADD)
    OP_TYPE(element_wise) void weightedAccPairVF(typename T::TileDType __out__ dst, typename T::TileDType __in__ old,
                                                 typename T::TileDType __in__ src0, typename C::TileDType __in__ coeff0,
                                                 typename T::TileDType __in__ src1, typename C::TileDType __in__ coeff1,
                                                 uint16_t liveRows) {
    static_assert((T::Rows == 4 || T::Rows == 8) && T::Cols == 160 && C::Rows == 1 && C::Cols == 8);
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(dst);
    auto acc = (__ubuf__ float*)__cce_get_tile_ptr(old);
    auto values0 = (__ubuf__ float*)__cce_get_tile_ptr(src0);
    auto values1 = (__ubuf__ float*)__cce_get_tile_ptr(src1);
    auto weights0 = (__ubuf__ float*)__cce_get_tile_ptr(coeff0);
    auto weights1 = (__ubuf__ float*)__cce_get_tile_ptr(coeff1);
    __VEC_SCOPE__ {
        MaskReg mask = pset_b32(PAT_ALL), head = pset_b32(PAT_VL32);
        for (uint16_t row = 0; row < liveRows; ++row) {
            RegTensor<float> w0, w1;
            vlds(w0, weights0, row, BRC_B32);
            vlds(w1, weights1, row, BRC_B32);
            {
                uint32_t offset = row * 160;
                RegTensor<float> x0, x1, y, p0, t0, p1, total;
                vlds(x0, values0, offset, NORM);
                vlds(x1, values1, offset, NORM);
                vlds(y, acc, offset, NORM);
                vmul(p0, x0, w0, head, MODE_ZEROING);
                vadd(t0, y, p0, head, MODE_ZEROING);
                vmul(p1, x1, w1, head, MODE_ZEROING);
                vadd(total, t0, p1, head, MODE_ZEROING);
                vsts(total, out, offset, NORM_B32, head);
            }
            for (uint16_t j = 0; j < 2; ++j) {
                uint32_t offset = row * 160 + 32 + j * 64;
                RegTensor<float> x0, x1, y, p0, t0, p1, total;
                vlds(x0, values0, offset, NORM);
                vlds(x1, values1, offset, NORM);
                vlds(y, acc, offset, NORM);
                vmul(p0, x0, w0, mask, MODE_ZEROING);
                vadd(t0, y, p0, mask, MODE_ZEROING);
                vmul(p1, x1, w1, mask, MODE_ZEROING);
                vadd(total, t0, p1, mask, MODE_ZEROING);
                vsts(total, out, offset, NORM_B32, mask);
            }
        }
    }
}
template <class T, class C>
static __aicore__ inline void weightedAccPair(T& sum, T& val0, C& coeff0, T& val1, C& coeff1, uint16_t liveRows) {
    weightedAccPairVF<T, C>(sum.data(), sum.data(), val0.data(), coeff0.data(), val1.data(), coeff1.data(), liveRows);
}
} // namespace pto
#endif
