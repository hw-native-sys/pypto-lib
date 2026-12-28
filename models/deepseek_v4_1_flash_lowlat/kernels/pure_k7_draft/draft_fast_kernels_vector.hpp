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
namespace dsv41_k7::draft::fast {
// The paired window lanes retain four heads each. Only the rotary
// tail needs the inverse transform, after the original BF16 PV round.
using LocalHeads = Vec<BF, 4, 512>;
using Angle = Vec<float, 1, 32>;
using Merged = Vec<float, 32, 64>;
constexpr int AngleUb = RESULT_UB + 2 * HalfWidth;
constexpr int MergedUb = AngleUb + 512;
constexpr int ScratchUb = MergedUb + 4 * HalfWidth;
constexpr int PackedUb = ScratchUb + 4096;
constexpr int CodesUb = PackedUb + HalfWidth;
static_assert(CodesUb + 1024 <= 96 * 1024);
__tf__ __aicore__ inline void inverse_heads(Merged::TileDType __out__ merged,
    LocalHeads::TileDType __in__ heads, Angle::TileDType __in__ cosine, Angle::TileDType __in__ sine)
{
    auto* x = (__ubuf__ BF*)__cce_get_tile_ptr(heads);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto* s = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(merged);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_u32 lane, partner, pair, one;
        MaskReg even;
        vci((vector_s32&)lane, 0, INC_ORDER);
        vbr(one, 1u);
        vxor(partner, lane, one, all);
        vshrs(pair, lane, 1, all, MODE_ZEROING);
        vcmp_gt(even, partner, lane, all);
        vector_f32 cosv, sinv;
        vgather2(cosv, c, pair, all);
        vgather2(sinv, s, pair, all);
        vmuls(sinv, sinv, -1.0f, all, MODE_ZEROING);
        mem_bar(VST_VLD);
        for (uint16_t i = 0; i < 32; ++i) {
            vector_bf16 bf;
            vector_f32 value;
            vlds(bf, x, i * 64, UNPK_B16);
            vcvt(value, bf, all, PART_EVEN);
            if ((i & 7) == 7) {
                vector_f32 swapped, real, imag;
                vselr((vector_u32&)swapped, (vector_u32&)value, partner);
                vmul(value, value, cosv, all, MODE_ZEROING);
                vmul(swapped, swapped, sinv, all, MODE_ZEROING);
                vsub(real, value, swapped, all, MODE_ZEROING);
                vadd(imag, swapped, value, all, MODE_ZEROING);
                vsel(value, real, imag, even);
            }
            vsts(value, out, i * 64, NORM_B32, all);
        }
    }
}

__aicore__ inline void pack_heads(Args args, int token, int lane)
{
    Vec<int8_t, 1, HalfWidth> bytes;
    Vec<uint8_t, 1, ScalePairs> codes;
    TASSIGN(bytes, PackedUb);
    TASSIGN(codes, CodesUb);
    if (token == Rows) {
        TEXPANDS(bytes, int8_t{0});
        TEXPANDS(codes, uint8_t{0});
    } else {
        LocalHeads heads;
        Angle cosine, sine;
        Merged merged;
        TASSIGN(heads, RESULT_UB);
        TASSIGN(merged, MergedUb);
        load_vec<float, 1, 32>(cosine, AngleUb, data<float>(args, COSINE) + token * 32);
        load_vec<float, 1, 32>(sine, AngleUb + 256, data<float>(args, SINE) + token * 32);
        loaded();
        inverse_heads(merged.data(), heads.data(), cosine.data(), sine.data());
        // Use the original 16x64 OCP quantizer twice. Each call writes
        // 32 exponent bytes and 1024 codes for two consecutive heads.
#pragma clang loop unroll(disable)
        for (int i = 0; i < 2; ++i) {
            Strip input, scratch;
            Vec<float, 1, 64> maximum, inverse;
            Vec<int8_t, 16, 64> packed;
            Tile<TileType::Vec, uint8_t, 1, 64, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exp;
            TASSIGN(input, MergedUb + i * 4096);
            TASSIGN(scratch, ScratchUb);
            TASSIGN(maximum, CodesUb + 256);
            TASSIGN(inverse, CodesUb + 512);
            TASSIGN(packed, PackedUb + i * 1024);
            TASSIGN(exp, CodesUb + i * 32);
            quantizeStrip(input, scratch, maximum, inverse, packed, exp);
        }
    }
    computed();
    const int index = token * 2 + lane;
    store_vec<int8_t, 1, HalfWidth>(data<int8_t>(args, PAYLOAD) + index * HalfWidth, bytes);
    store_vec<uint8_t, 1, ScalePairs>(data<uint8_t>(args, SCALES) + index * ScalePairs, codes);
}

__aicore__ inline void project_output(Args args, int worker, int lane)
{
    // Only the 16 OA consumers need the payload release. Their paired
    // Cube cannot overwrite UB slot zero until the last QB, RoPE and
    // window stores have voted on MTE3. TPOP waits for the OA FIX.
    mega_sync::aiv_signal<PayloadDone>();
    if (lane == 0 && worker >= 16) {
        mega_sync::aiv_forward_to_aic<PayloadDone, PayloadReady>(true);
        OAPipe pipe(nullptr, 0, 0);
        Strip acc;
        TPOP<OAPipe, Strip, ONE>(pipe, acc);
        quantize_latent_row(acc, data<int8_t>(args, QUANT), data<uint8_t>(args, SCALES_B), worker - 16);
        TFREE<OAPipe, ONE>(pipe);
        mega_sync::aiv_signal<LatentDone>();
    } else {
        mega_sync::aiv_signal<LatentDone>();
        mega_sync::aiv_wait<PayloadDone, PIPE_MTE3>();
    }
    // HC may preload the residual and mix as soon as their stores
    // retire. Only OB needs to wait for all 16 latent stripes.
    mega_sync::drain_mte3<EVENT_ID7>();
    mega_sync::aiv_forward_to_aic<LatentDone, LatentReady>(lane == 0);
}
constexpr int kDraftRows = kSpecDraftTokens;  // 7
constexpr int kDraftExp = kDraftExperts;      // 128
constexpr int kDraftK = kDraftTopK;           // 3
static_assert(kDraftRows == 7 && kDraftExp == 128 && kDraftK == 3);

using DraftPartTile = Tile<TileType::Vec, float, kDraftRows, kDraftExp, BLayout::RowMajor, kDraftRows, kDraftExp>;
using DraftBiasTile = Tile<TileType::Vec, float, 1, kDraftExp, BLayout::RowMajor, 1, kDraftExp>;
#include "draft_route_vf.hpp"

}  // namespace dsv41_k7::draft::fast
#endif
