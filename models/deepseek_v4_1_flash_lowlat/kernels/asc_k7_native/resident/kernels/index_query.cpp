// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace dsv41;
using namespace pto;


#ifdef __DAV_VEC__
namespace {
constexpr int Heads = 32;
constexpr int GroupHeads = 4;
constexpr int Chunks = Heads / GroupHeads;
constexpr int Width = 128;
constexpr int PackedBytes = GroupHeads * Width / 2;
constexpr int ScaleBytes = GroupHeads * Width / 32;

template <typename T, int C>
using GM = GlobalTensor<T, TileShape2D<T, 1, C>, BaseShape2D<T, 1, C>>;
template <int H = GroupHeads>
using Query = Tile<TileType::Vec, float, 1, H * Width>;
using Angle = Tile<TileType::Vec, float, 1, 32>;
template <int H = GroupHeads>
using Payload = Tile<TileType::Vec, uint8_t, 1, H * Width / 2>;
template <int H = GroupHeads>
using Scale = Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, H * Width / 32>;

// RowBatch keeps one FIX receipt in UB. Each row has its own rotary
// angles and padded 32-byte scale slot, unlike the multi-head variant.
template <int H = GroupHeads, bool RowBatch = false>
__tf__ __aicore__ inline void encode_query(
    typename Payload<H>::TileDType __out__ packed, typename Scale<H>::TileDType __out__ scales,
    typename Query<H>::TileDType __in__ raw, Angle::TileDType __in__ cosine, Angle::TileDType __in__ sine)
{
    auto* src = (__ubuf__ float*)__cce_get_tile_ptr(raw);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(packed);
    auto* scale_out = (__ubuf__ int32_t*)__cce_get_tile_ptr(scales);
    auto* cp = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto* sp = (__ubuf__ float*)__cce_get_tile_ptr(sine);
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        MaskReg lower = pset_b32(PAT_VL32), upper;
        pnot(upper, lower, full);
        RegTensor<float> cosv, sinv, six;
        if constexpr (!RowBatch) {
            vlds(cosv, cp, 0, NORM);
            vlds(sinv, sp, 0, NORM);
        }
        vdup(six, 6.0f, full, MODE_ZEROING);
        RegTensor<int32_t> zero_c, recip_254, sign_mask_8;
        RegTensor<int32_t> lvl1, lvl2, lvl3, lvl4, lvl5, lvl6, lvl7;
        vdup(zero_c, 0, full, MODE_ZEROING);
        vdup(recip_254, 254, full, MODE_ZEROING);
        vdup(sign_mask_8, 8, full, MODE_ZEROING);
        vdup(lvl1, 1, full, MODE_ZEROING);
        vdup(lvl2, 2, full, MODE_ZEROING);
        vdup(lvl3, 3, full, MODE_ZEROING);
        vdup(lvl4, 4, full, MODE_ZEROING);
        vdup(lvl5, 5, full, MODE_ZEROING);
        vdup(lvl6, 6, full, MODE_ZEROING);
        vdup(lvl7, 7, full, MODE_ZEROING);
        for (uint16_t head = 0; head < H; ++head) {
            if constexpr (RowBatch) {
                vlds(cosv, cp, head * 32, NORM);
                vlds(sinv, sp, head * 32, NORM);
            }
            RegTensor<int32_t> codes_word = zero_c;
            for (uint16_t segment = 0; segment < 2; ++segment) {
                RegTensor<float> values;
                vlds(values, src, head * Width + segment * 64, NORM);
                if (segment == 1) {
                    RegTensor<float> even, odd, a, b, real, imag, unused;
                    vdintlv(even, odd, values, values);
                    vmul(a, even, cosv, lower, MODE_ZEROING);
                    vmul(b, odd, sinv, lower, MODE_ZEROING);
                    vsub(real, a, b, lower);
                    vmul(a, odd, cosv, lower, MODE_ZEROING);
                    vmul(b, even, sinv, lower, MODE_ZEROING);
                    vadd(imag, a, b, lower, MODE_ZEROING);
                    vintlv(values, unused, real, imag);
                }

                RegTensor<float> magnitude, lo, hi, maximum, inverse, normalized;
                vabs(magnitude, values, full);
                vcmax(lo, magnitude, lower);
                vcmax(hi, magnitude, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(maximum, lo, hi, lower);
                vdiv(maximum, maximum, six, full, MODE_ZEROING);
                RegTensor<int32_t> exponent, bits, reciprocal;
                vadds(bits, (RegTensor<int32_t>&)maximum, 8388607, full, MODE_ZEROING);
                vshrs(exponent, bits, 23, full, MODE_ZEROING);
                vmaxs(exponent, exponent, 1, full, MODE_ZEROING);
                vmins(exponent, exponent, 254, full, MODE_ZEROING);
                vsub(reciprocal, recip_254, exponent, full, MODE_ZEROING);
                vshls((RegTensor<int32_t>&)inverse, reciprocal, 23, full, MODE_ZEROING);
                vmul(normalized, values, inverse, full, MODE_ZEROING);
                vabs(magnitude, normalized, full);
                RegTensor<int32_t> codes = zero_c, sign;
                MaskReg selected;
                vcmps_ge(selected, magnitude, 0.25f, full);
                vsel(codes, lvl1, codes, selected);
                vcmps_ge(selected, magnitude, 0.75f, full);
                vsel(codes, lvl2, codes, selected);
                vcmps_ge(selected, magnitude, 1.25f, full);
                vsel(codes, lvl3, codes, selected);
                vcmps_ge(selected, magnitude, 1.75f, full);
                vsel(codes, lvl4, codes, selected);
                vcmps_ge(selected, magnitude, 2.5f, full);
                vsel(codes, lvl5, codes, selected);
                vcmps_ge(selected, magnitude, 3.5f, full);
                vsel(codes, lvl6, codes, selected);
                vcmps_ge(selected, magnitude, 5.0f, full);
                vsel(codes, lvl7, codes, selected);
                vshrs(sign, (RegTensor<int32_t>&)normalized, 28, full, MODE_ZEROING);
                vand(sign, sign, sign_mask_8, full, MODE_ZEROING);
                vor(codes, codes, sign, full, MODE_ZEROING);
                RegTensor<int32_t> even, odd, bytes;
                vdintlv(even, odd, codes, codes);
                vshls(odd, odd, 4, lower, MODE_ZEROING);
                vor(bytes, even, odd, lower, MODE_ZEROING);
                vsts(bytes, (__ubuf__ int32_t*)(dst + head * 64 + segment * 32), 0, PK4_B32, lower);
                vdup(even, exponent, full, POS_LOWEST, MODE_ZEROING);
                vdup(odd, exponent, full, POS_HIGHEST, MODE_ZEROING);
                vshls(odd, odd, 8, full, MODE_ZEROING);
                vor(even, even, odd, full, MODE_ZEROING);
                if (segment == 1) vshls(even, even, 16, full, MODE_ZEROING);
                vor(codes_word, codes_word, even, full, MODE_ZEROING);
            }
            vsts(codes_word, scale_out, RowBatch ? head * 8 : head, ONEPT_B32, full);
        }
    }
}

constexpr int SlotBytes = sizeof(float) * (GroupHeads * Width + 64) + PackedBytes + 32;
struct PackSlot {
    Query<> input;
    Angle cos, sin;
    Payload<> output;
    Scale<> scale;

    __aicore__ void bind(int slot)
    {
        const int base = slot * SlotBytes;
        TASSIGN(input, base);
        TASSIGN(cos, base + GroupHeads * Width * sizeof(float));
        TASSIGN(sin, base + (GroupHeads * Width + 32) * sizeof(float));
        TASSIGN(output, base + (GroupHeads * Width + 64) * sizeof(float));
        TASSIGN(scale, base + (GroupHeads * Width + 64) * sizeof(float) + PackedBytes);
    }

    __aicore__ void load(__gm__ float* query, __gm__ float* cc, __gm__ float* ss, int block, event_t event)
    {
        GM<float, GroupHeads * Width> q(query + block * GroupHeads * Width);
        GM<float, 32> c(cc + block / Chunks * 32), s(ss + block / Chunks * 32);
        TLOAD(input, q);
        TLOAD(cos, c);
        TLOAD(sin, s);
        set_flag(PIPE_MTE2, PIPE_V, event);
    }
};
}  // namespace
#endif

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* query = phase2_data<float>(args, 0);
    auto* cos = phase2_data<float>(args, 1);
    auto* sin = phase2_data<float>(args, 2);
    auto* packed = phase2_data<uint8_t>(args, 3);
    auto* scales = phase2_data<uint8_t>(args, 4);
    const int items = args[5] * Chunks;
    const int workers = get_block_num(args);
    const int first = get_block_idx(args);
    PackSlot slots[2];
    for (int part = 0; part < 2 && first + part * workers < items; ++part) {
        slots[part].bind(part);
        slots[part].load(query, cos, sin, first + part * workers, static_cast<event_t>(part));
    }
    int step = 0;
    for (int block = first; block < items; block += workers, ++step) {
        auto& slot = slots[step % 2];
        const auto event = static_cast<event_t>(step % 2);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        if (step >= 2) wait_flag(PIPE_MTE3, PIPE_V, event);
        encode_query(slot.output.data(), slot.scale.data(), slot.input.data(), slot.cos.data(), slot.sin.data());
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        GM<uint8_t, PackedBytes> payload(packed + block * PackedBytes);
        GM<uint8_t, ScaleBytes> code(scales + block * ScaleBytes);
        TSTORE(payload, slot.output);
        TSTORE(code, slot.scale);
        set_flag(PIPE_MTE3, PIPE_V, event);
        const int next = block + 2 * workers;
        if (next < items) {
            set_flag(PIPE_V, PIPE_MTE2, event);
            wait_flag(PIPE_V, PIPE_MTE2, event);
            slot.load(query, cos, sin, next, event);
        }
    }
    for (int part = 0; part < 2 && part < step; ++part)
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>((step - 1 - part) % 2));
#endif
}
