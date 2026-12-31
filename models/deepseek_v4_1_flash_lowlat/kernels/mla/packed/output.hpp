// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once


using LocalPair = Vec<float, 8, 64>;
using Page32 = Vec<uint8_t, 1, 512>;
using GatherPages = Vec<uint8_t, 32, 512>;
using GatherScale = Vec<uint16_t, 16, 16>;
static_assert(Delivery::Tile == 512 && Delivery::LStride == 32 * 512 + Delivery::Guard);

// Both K2048 sums arrive as one row with disjoint 32-wide halves.
// Scale words live in the first unused row of the M16 fractal.
__tf__ __aicore__ inline void encode_local(LocalPair::TileDType __in__ pair, Page32::TileDType __out__ page) {
    auto *src = (__ubuf__ float *)__cce_get_tile_ptr(pair);
    auto *dst = (__ubuf__ uint8_t *)__cce_get_tile_ptr(page);
    auto *exp = (__ubuf__ uint32_t *)(dst + 256);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL), live = pset_b32(PAT_VL32), one = pset_b32(PAT_VL1);
        vector_s32 ceiling;
        vector_u32 shift, other;
        vbr(ceiling, 254);
        vci((vector_s32 &)shift, 0, INC_ORDER);
        vbr(other, 32u);
        vxor(other, shift, other, all);
        for (uint16_t r = 0; r < 8; ++r) {
            vector_f32 a, b, mag, peak;
            vector_bf16 bf;
            vlds(a, src, r * 64, NORM);
            vselr((vector_u32 &)b, (vector_u32 &)a, other);
            vadd(a, a, b, live, MODE_ZEROING);
            vcvt(bf, a, live, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(a, bf, live, PART_EVEN);
            vabs(mag, a, live, MODE_ZEROING);
            vcmax(peak, mag, live, MODE_ZEROING);
            vdup(peak, peak, live, POS_LOWEST, MODE_ZEROING);
            // PyPTO uses OCP E4M3, with one exponent per 32 values.
            vector_s32 e, inv, zero;
            MaskReg live_scale;
            vbr(zero, 0);
            vshrs(e, (vector_s32 &)peak, 23, live, MODE_ZEROING);
            vadds(e, e, -8, live, MODE_ZEROING);
            vmax(e, e, zero, live, MODE_ZEROING);
            vsub(inv, ceiling, e, live, MODE_ZEROING);
            vshls(inv, inv, 23, live);
            vcmps_gt(live_scale, e, 0, live);
            vsel(inv, inv, zero, live_scale);
            vmul(a, a, (vector_f32 &)inv, live, MODE_ZEROING);
            vmaxs(a, a, -448.0f, live, MODE_ZEROING);
            vmins(a, a, 448.0f, live, MODE_ZEROING);
            vector_f8e4m3 fp8;
            vcvt(fp8, a, live, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8 &)fp8, dst, r * 32, PK4_B32, live);
            vsts((vector_u32 &)e, exp, r, ONEPT_B32, one);
        }
    }
}

constexpr int LatentPage = 61440;
static_assert(RotaryUb + 16 * 128 * sizeof(float) <= LatentPage);
static_assert(LatentPage + Delivery::Tile <= NUM_BASE);

__aicore__ inline void emit_latent(InputRef f, int b) {
    UpperPipe pipe(nullptr, 0, 0);
    LocalPair both;
    Page32 y;
    TASSIGN(y, LatentPage);
    TEXPANDS(y, uint8_t{0});
    TPOP<UpperPipe, LocalPair, ONE>(pipe, both);
    const auto saved = get_ctrl();
    split_attention::set_ctrl_safe(uint64_t{1} << 50);
    encode_local(both.data(), y.data());
    split_attention::set_ctrl_safe(saved);
    computed();
    const int tile = output_tile(b);
    post_line<Delivery::LCopies, Delivery::LStride, Delivery::Tile>(f, Delivery::Latent, tile, LatentPage);
    TFREE<UpperPipe, ONE>(pipe);
}

// Produce sixteen K64 code vectors, each holding sixteen adjacent
// exponent pairs. Inactive M rows reuse low-row codes and are never
// stored as live result rows.
__tf__ __aicore__ inline void assemble_mx(GatherPages::TileDType __in__ src, GatherScale::TileDType __out__ out) {
    auto *bytes = (__ubuf__ uint32_t *)__cce_get_tile_ptr(src);
    auto *codes = (__ubuf__ uint16_t *)__cce_get_tile_ptr(out);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        vector_u32 lane, offset, token, eight;
        vci((vector_s32 &)lane, 0, INC_ORDER);
        vbr(eight, 7u);
        vand(token, lane, eight, all);
        vshrs(offset, lane, 4u, all, MODE_ZEROING);
        vshls(offset, offset, 8u, all, MODE_ZEROING);
        vadd(offset, offset, token, all, MODE_ZEROING);
        for (uint16_t i = 0; i < 4; ++i) {
            vector_u32 lo, hi, idx;
            vadds(idx, offset, uint32_t(i) * 1024 + 64, all, MODE_ZEROING);
            vgather2(lo, bytes, idx, all);
            vadds(idx, idx, 128u, all, MODE_ZEROING);
            vgather2(hi, bytes, idx, all);
            vshls(hi, hi, 8u, all, MODE_ZEROING);
            vor(lo, lo, hi, all);
            vsts((vector_u16 &)lo, codes, i * 64, PK_B32, all);
        }
    }
}
__aicore__ inline void collect_pages(InputRef f, int b) {
    GatherPages x;
    GatherScale e;
    constexpr int base = 131072, sc = base + 16384;
    TASSIGN(e, sc);
    auto *packet = record(f, Delivery::Latent, Delivery::LStride, b >> 2);
    wait_flag_dev(PIPE_MTE2, PagesReady);
    load_vec<uint8_t, 32, 512>(x, base, packet);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t *>(L1::out), reinterpret_cast<__ubuf__ uint8_t *>(base), 0, 1,
                      512, 0, 0);
    loaded();
    assemble_mx(x.data(), e.data());
    computed();
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t *>(L1::out_s), reinterpret_cast<__ubuf__ uint8_t *>(sc), 0, 1,
                      16, 0, 0);
    set_intra_block(PIPE_MTE3, Latent);
}
