// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Radix-8 dictionary, W13 postprocessing and compact W2 activations.
#pragma once

#include "commands.hpp"

#ifdef __DAV_VEC__
namespace draft_ffn::direct {
namespace hybrid_front {
// H0 owns (stripe,token). Keep that partition through all six LUTs. The
// final ND row pitches are unchanged and the two stores have no padding.
constexpr int Columns = 640, Groups = Columns / 32, Parts = 6;
constexpr int Tables = 190464, Values = 64 * 1024, Codes = Values + Parts * Columns / 2;
template <int Bytes>
using Vec = Tile<TileType::Vec, uint8_t, 1, Bytes>;
using Lut = Vec<Parts * 256>;
using X4 = Vec<Parts * Columns / 2>;
using SX4 = Vec<Parts * 32>;

__tf__ __aicore__ inline void encode(X4::TileDType __out__ x_arg, SX4::TileDType __out__ sx_arg,
                                     Vec<768>::TileDType __in__ payload_arg, Vec<256>::TileDType __in__ scales_arg,
                                     Lut::TileDType __in__ tables_arg) {
    auto* x = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(x_arg));
    auto* sx = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(sx_arg));
    auto* fp8 = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(payload_arg));
    auto* scales = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(scales_arg));
    auto* lut = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(tables_arg));
    __VEC_SCOPE__ {
        const auto all = pset_b8(PAT_ALL);
        uint32_t tail = 64, groups = Groups;
        const auto last = CreatePredicate<uint8_t>(tail), valid = CreatePredicate<uint8_t>(groups);
        RegTensor<uint8_t> p, q, r, even, odd, even_tail, odd_tail, orig, neutral;
        MaskReg zero;
        // The last 128 extra bytes are inside the retained RMS scratch.
        // Only the first 64 packed values are stored from this register.
        mem_bar(VST_VLD);
        vlds(p, fp8, 0, NORM);
        vlds(q, fp8, 256, NORM);
        vlds(r, fp8, 512, NORM);
        vdintlv(even, odd, p, q);
        vdintlv(even_tail, odd_tail, r, r);
        vlds(orig, scales, 0, NORM);
        vdup(neutral, static_cast<uint8_t>(127), all, MODE_ZEROING);
        vcmps_eq(zero, (RegTensor<int8_t>&)orig, static_cast<int8_t>(0), all);
#pragma clang loop unroll(disable)
        for (uint16_t c = 0; c < Parts; ++c) {
            RegTensor<uint8_t> table, lo, hi, out, s;
            vlds(table, lut, c * 256, NORM);
            vselr(lo, table, even);
            vselr(hi, table, odd);
            vshls(hi, hi, static_cast<uint16_t>(4), all, MODE_ZEROING);
            vor(out, lo, hi, all, MODE_ZEROING);
            vsts(out, x, c * 320, NORM_B8, all);
            vselr(lo, table, even_tail);
            vselr(hi, table, odd_tail);
            vshls(hi, hi, static_cast<uint16_t>(4), all, MODE_ZEROING);
            vor(out, lo, hi, all, MODE_ZEROING);
            vsts(out, x, c * 320 + 256, NORM_B8, last);
            vadds(s, orig, static_cast<uint8_t>(3 * c - 8), all, MODE_ZEROING);
            vsel(s, neutral, s, zero);
            vsts(s, sx, c * 32, NORM_B8, valid);
        }
    }
}

__aicore__ inline void prepare(Args args, int v) {
    const int token = v / 8, stripe = v % 8;
    // consume_fast leaves the local OCP payload and scales in these UB tiles.
    Vec<768> payload;
    TASSIGN(payload, 55296);
    Vec<256> scales;
    TASSIGN(scales, 57344);
    Lut lut;
    TASSIGN(lut, Tables);
    X4 x;
    TASSIGN(x, Values);
    SX4 s;
    TASSIGN(s, Codes);
    using GM = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, 1536>, pto::Stride<1536, 1536, 1536, 1536, 1>, Layout::ND>;
    GM table(data<uint8_t>(args, DigitTable));
    TLOAD(lut, table);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    encode(x.data(), s.data(), payload.data(), scales.data(), lut.data());
    auto* xp = data<uint8_t>(args, direct::X4) + token * Parts * 2560 + stripe * 320;
    auto* sp = data<uint8_t>(args, XScale) + token * Parts * 160 + stripe * 20;
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    pto_copy_ubuf_to_gm_align_v2(xp, reinterpret_cast<__ubuf__ uint8_t*>(x.data()), 0, Parts, 320, 0, 2560, 320);
    pto_copy_ubuf_to_gm_align_v2(sp, reinterpret_cast<__ubuf__ uint8_t*>(s.data()), 0, Parts, 20, 0, 160, 32);
    // The PlanDone arrival on MTE3 follows both stores. Route and
    // Shared use low UB until the grant. W13 keeps the table at 190464.
    static_assert(Values >= 64 * 1024 && Codes + Parts * 32 <= Tables);
}
} // namespace hybrid_front

namespace grouped_w13 {
constexpr int FlatCols = 256;
template <typename T>
using FlatRows = Tile<TileType::Vec, T, 12, FlatCols, BLayout::RowMajor, DYNAMIC, FlatCols>;
using RawReduction = Tile<TileType::Vec, float, Rows, 192>;

// Each private FIX writes two live planes. Consume all six components
// in the same order, including the BF boundary before each clamp.
// The last vector starts at width-64, so no load hits an adjacent
// private result (which may still be in flight on FIX).
__tf__ __aicore__ inline void activate_panel(FlatRows<float>::TileDType __out__ out_arg,
                                             RawReduction::TileDType __in__ gate_arg,
                                             RawReduction::TileDType __in__ up_arg, uint16_t width,
                                             uint32_t token_order, uint16_t active_rows, uint16_t rounded,
                                             uint16_t first_row) {
    auto* gate = (__ubuf__ float*)__cce_get_tile_ptr(gate_arg);
    auto* up = (__ubuf__ float*)__cce_get_tile_ptr(up_arg);
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        RegTensor<float> upper, lower, one, zero;
        vdup(upper, 10.0f, all, MODE_ZEROING);
        vdup(lower, -10.0f, all, MODE_ZEROING);
        vdup(one, 1.0f, all, MODE_ZEROING);
        vdup(zero, 0.0f, all, MODE_ZEROING);
        const uint16_t first = width % 64 ? 32 : 64;
        for (uint16_t r = 0; r < active_rows; ++r) {
            const uint16_t row = ((token_order >> (3 * r)) & 7) * Components - first_row;
            for (uint16_t p = 0; p < width; p += 64) {
                const uint16_t col = p ? p + first - 64 : 0;
                uint32_t n = p ? 64 : first;
                const auto mask = CreatePredicate<float>(n);
                RegTensor<float> g, u;
                vdup(g, 0.0f, all, MODE_ZEROING);
                vdup(u, 0.0f, all, MODE_ZEROING);
#pragma unroll 6
                for (uint16_t c = 0; c < static_cast<uint16_t>(Components); ++c) {
                    RegTensor<float> a, b;
                    const uint32_t offset = (row + c) * width + col;
                    vlds(a, gate, offset, NORM);
                    vlds(b, up, offset, NORM);
                    vadd(g, g, a, all);
                    vadd(u, u, b, all);
                }
                RegTensor<bfloat16_t> bg, bu;
                vcvt(bg, g, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(bu, u, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(g, bg, all, PART_EVEN);
                vcvt(u, bu, all, PART_EVEN);
                vmin(g, g, upper, all);
                vmin(u, u, upper, all);
                vmax(u, u, lower, all);
                RegTensor<float> v;
                vmuls(v, g, -1.0f, all, MODE_ZEROING);
                vexp(v, v, all, MODE_ZEROING);
                vadd(v, v, one, all);
                vdiv(v, one, v, all);
                vmul(v, g, v, all);
                vmul(v, v, u, all);
                vsts(v, out, r * width + col, NORM_B32, mask);
            }
        }
        for (uint16_t off = active_rows * width; off < rounded; off += 64) {
            uint32_t n = rounded - off;
            vsts(zero, out, off, NORM_B32, CreatePredicate<float>(n));
        }
    }
}

template <typename Sink>
__aicore__ __attribute__((noinline)) inline void w13_vector(Args args, int col, uint16_t width, const Sink& sink) {
    using Exponents = Tile<TileType::Vec, uint8_t, 1, 96>;
    using Maximum = Tile<TileType::Vec, float, 1, 96>;
    using Scaling = Tile<TileType::Vec, float, 1, 192>;
    const unsigned routes = (sink.command >> 7) & 127u;
    uint32_t token_order = 0;
    uint16_t output_rows = 0;
    for (int token = 0; token < Tokens; ++token) {
        if (routes & (1 << token)) {
            token_order |= static_cast<uint32_t>(token) << (3 * output_rows);
            ++output_rows;
        }
    }
    const int flat_rows = (output_rows * width + FlatCols - 1) / FlatCols;
    const int bytes = flat_rows * FlatCols;
    const int bf16_bytes = bytes * sizeof(BF);
    const int payload_ub = Epilogue + 2 * bf16_bytes + bytes * sizeof(float);
    const int scale_ub = payload_ub + bytes;

    RawReduction gate, up;
    TASSIGN(gate, GateRaw);
    TASSIGN(up, UpRaw);
    const uint16_t first_row = front_window(routes) >> 8;
    FlatRows<float> glu(flat_rows);
    TASSIGN(glu, Epilogue + 2 * bf16_bytes);
    wait_intra_block(PIPE_V, Ready);
    activate_panel(glu.data(), gate.data(), up.data(), width, token_order, output_rows, bytes, first_row);
    FlatRows<int8_t> payload(flat_rows);
    Exponents exponent;
    Maximum maximum;
    Scaling scaling;
    TASSIGN(payload, payload_ub);
    TASSIGN(exponent, scale_ub);
    TASSIGN(maximum, scale_ub + 512);
    TASSIGN(scaling, scale_ub + 1024);
    TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>(payload, glu, &exponent, &maximum, &scaling);
    sink(args, col, output_rows, payload, exponent);
}
} // namespace grouped_w13
constexpr int DataStride = 128;
constexpr int ScalesUb = 8192, LutUb = 190464;
using Data = Tile<TileType::Vec, uint8_t, MaxRows, DataStride>;
using Scales = Tile<TileType::Vec, uint8_t, MaxRows, ScaleStride>;
using Lut = Tile<TileType::Vec, uint8_t, 1, 1536>;
using Exponents = Tile<TileType::Vec, uint8_t, 1, 96>;
static_assert(MaxRows * DataStride <= ScalesUb && ScalesUb + MaxRows * ScaleStride < grouped_w13::Epilogue);
static_assert(LutUb + 1536 <= 192 * 1024);

__tf__ __aicore__ inline void encode_nd(typename Data::TileDType __out__ data_arg,
                                        typename Scales::TileDType __out__ scales_arg,
                                        grouped_w13::FlatRows<int8_t>::TileDType __in__ input_arg,
                                        Exponents::TileDType __in__ exp_arg, Lut::TileDType __in__ lut_arg,
                                        uint16_t routes, uint16_t width) {
    auto* data = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(data_arg));
    auto* scales = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(scales_arg));
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(input_arg));
    auto* exp = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(exp_arg));
    auto* lut = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(lut_arg));
    __VEC_SCOPE__ {
        const auto all = pset_b8(PAT_ALL);
        uint32_t scale_bytes = width / 32;
        const auto valid_scale = CreatePredicate<uint8_t>(scale_bytes);
        RegTensor<uint8_t> raw_exp, group_order, zero, neutral;
        vlds(raw_exp, exp, 0, NORM);
        vci((RegTensor<int8_t>&)group_order, static_cast<int8_t>(0), INC_ORDER);
        vdup(zero, static_cast<uint8_t>(0), all, MODE_ZEROING);
        vdup(neutral, static_cast<uint8_t>(127), all, MODE_ZEROING);
        RegTensor<uint8_t> tables[Components];
#pragma unroll 6
        for (uint16_t c = 0; c < static_cast<uint16_t>(Components); ++c)
            vlds(tables[c], lut, c * 256, NORM);
        for (uint16_t row = 0; row < routes; ++row) {
            RegTensor<uint8_t> idx, original, expanded;
            MaskReg zero_exp;
            vadds(idx, group_order, static_cast<uint8_t>(row * (width / 32)), all, MODE_ZEROING);
            vselr(original, raw_exp, idx);
            vcmps_eq(zero_exp, (RegTensor<int8_t>&)original, static_cast<int8_t>(0), all);
#pragma unroll 6
            for (uint16_t c = 0; c < static_cast<uint16_t>(Components); ++c) {
                vadds(expanded, original, static_cast<uint8_t>(3 * c - 8), all, MODE_ZEROING);
                vsel(expanded, neutral, expanded, zero_exp);
                vsts(expanded, scales, (row * Components + c) * ScaleStride, NORM_B8, valid_scale);
            }
            for (uint16_t col = 0; col < width; col += 64) {
                RegTensor<uint8_t> bytes, even, odd;
                vlds(bytes, input, row * width + col, NORM);
                vdintlv(even, odd, bytes, zero);
                uint32_t valid_bytes = (width - col) < 64 ? (width - col) / 2 : 32;
                const auto mask = CreatePredicate<uint8_t>(valid_bytes);
#pragma unroll 6
                for (uint16_t c = 0; c < static_cast<uint16_t>(Components); ++c) {
                    RegTensor<uint8_t> lo, hi, out;
                    vselr(lo, tables[c], even);
                    vselr(hi, tables[c], odd);
                    vshls(hi, hi, static_cast<uint8_t>(4), all, MODE_ZEROING);
                    vor(out, lo, hi, all);
                    vsts(out, data, (row * Components + c) * DataStride + col / 2, NORM_B8, mask);
                }
            }
        }
    }
}

struct Sink {
    uint32_t command;
    int width;

    __aicore__ __attribute__((noinline)) void
    operator()(Args args, int col, uint16_t routes, grouped_w13::FlatRows<int8_t>& payload, Exponents& exp) const {
        const int rows = (command >> 14) & 63u;
        const int first = command >> 20;
        using DynData = Tile<TileType::Vec, uint8_t, MaxRows, DataStride, BLayout::RowMajor, DYNAMIC, DataStride>;
        using DynScales = Tile<TileType::Vec, uint8_t, MaxRows, ScaleStride, BLayout::RowMajor, DYNAMIC, ScaleStride>;
        Data data;
        Scales scales;
        DynData data_live(rows);
        DynScales scales_live(rows);
        Lut lut;
        TASSIGN(data, 0);
        TASSIGN(scales, ScalesUb);
        TASSIGN(data_live, 0);
        TASSIGN(scales_live, ScalesUb);
        TASSIGN(lut, LutUb);
        TEXPANDS(data_live, uint8_t{0});
        TEXPANDS(scales_live, uint8_t{127});
        encode_nd(data.data(), scales.data(), payload.data(), exp.data(), lut.data(), routes, width);
        const int groups = width / 32;
        const int neutral = col + width == 288;
        auto* a = draft_ffn::data<uint8_t>(args, Y) + first * 160 + col / 2;
        auto* s = draft_ffn::data<uint8_t>(args, YScale) + first * ScaleStride + col / 32;
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k5));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k5));
        pto_copy_ubuf_to_gm_align_v2(a, reinterpret_cast<__ubuf__ uint8_t*>(data.data()), 0, rows,
                                     width / 2 + neutral * 16, 0, 160, DataStride);
        pto_copy_ubuf_to_gm_align_v2(s, reinterpret_cast<__ubuf__ uint8_t*>(scales.data()), 0, rows, groups + neutral,
                                     0, ScaleStride, ScaleStride);
    }
};

} // namespace draft_ffn::direct
#endif
