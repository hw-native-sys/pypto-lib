// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// A real q8 index refresh. Normalize Q_A once for both the indexer and
// the later attention projection. Issue the 32 index head panels during
// that reduction. The four live rows on each sibling stay in registers
// from the FP32 result through the rotary transform and FP4 packing.
#ifndef STACK_INDEX_BRIDGE
#define QUERY_CHAIN
#include "mx_query.hpp"
#endif
#ifdef STACK_INDEX_WEIGHT
// Send one half of the 32 per-head weights directly to the first
// vector lane. Keep four separate 1280-channel partial sums. The
// generated BF16 projection uses four K320 operations per partial.
namespace fast::index_weight {
constexpr int Dim = 5120, Cols = 16, Step = 320, Parts = 4, Width = Cols * Parts;
constexpr int X = 192 * 1024, B = X + Dim * 16 * 2, Acc = 64 * 1024;
constexpr int Sum = 32 * 1024, Rounded = Sum + 8 * Width * 4;
static_assert(B + Dim * Cols * 2 <= 512 * 1024);
#ifdef __DAV_CUBE__
__aicore__ inline void project(args_t seed, int tile) {
    static_assert(Dim == Parts * 4 * Step);
    auto inp = arg<uint16_t>(seed - 2 * FrameSlots, 3);
    auto w = arg(seed, 12) + tile * Dim * Cols * 2;
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)X, inp, 0, Dim * 2, 0, 8, Dim, 0, false);
    to_l1(B, w, Dim * Cols * 2, 6);
    order<PIPE_MTE2, PIPE_MTE1>(5);
#pragma unroll 1
    for (int split = 0; split < Parts; ++split) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = k & 1, start = (split * 4 + k) * (Step / 16);
            auto a = (__ca__ uint16_t *)(uint64_t)(p * 16 * Step * 2);
            auto b = (__cb__ uint16_t *)(uint64_t)(p * Cols * Step * 2);
            if (split || k >= 2)
                take<PIPE_M, PIPE_MTE1>(p);
            load_cbuf_to_ca(a, (__cbuf__ uint16_t *)X, 0, start, 1, Step / 16, 1, 1, false);
            load_cbuf_to_cb(b, (__cbuf__ uint16_t *)B, start, 0, Step / 16, 1, Dim / 16, 1, true);
            order<PIPE_MTE1, PIPE_M>(p);
            auto c = (__cc__ float *)(uint64_t)(Acc + split * 16 * Cols * 4);
            mad(c, (__ca__ bfloat16_t *)a, (__cb__ bfloat16_t *)b, 16, Step, Cols, 0, false, false, !k);
            if (split + 1 < Parts || k < 2)
                signal<PIPE_M, PIPE_MTE1>(p);
        }
    }
    order<PIPE_M, PIPE_MTE1>(5);
    order<PIPE_M, PIPE_FIX>();
    give_result<Width, 8, 0>(Sum, Acc);
    set_intra_block(PIPE_FIX, 7);
}
#else
__aicore__ inline void finish(args_t seed, int tile) {
    wait_intra_block(PIPE_V, 7);
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_s32 id, idx, within, mask;
        vci(id, 0, INC_ORDER);
        vbr(mask, 15);
        vand(within, id, mask, p, MODE_ZEROING);
        vshrs(idx, id, (uint16_t)4, p, MODE_ZEROING);
        vshls(idx, idx, (uint16_t)6, p, MODE_ZEROING);
        vadd(idx, idx, within, p, MODE_ZEROING);
#pragma unroll
        for (uint16_t page = 0; page < 2; ++page) {
            auto a = (__ubuf__ uint32_t *)Sum + page * 256;
            vector_f32 total, next;
            vgather2((vector_u32 &)total, a, (vector_u32 &)idx, p);
#pragma unroll
            for (uint16_t part = 1; part < Parts; ++part) {
                vgather2((vector_u32 &)next, a + part * Cols, (vector_u32 &)idx, p);
                vadd(total, total, next, p, MODE_ZEROING);
            }
            vector_bf16 y;
            vcvt(y, total, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(y, (__ubuf__ bfloat16_t *)Rounded, page * 64, PK_B32, p);
        }
    }
    order<PIPE_V, PIPE_MTE3>(5);
    to_gm(arg(seed, 13) + tile * Cols * 2, Rounded, 8, Cols * 2, 32 * 2);
}
#endif
} // namespace fast::index_weight
#endif
namespace fast::index_seed {
constexpr int K = 1280, N = 128, Heads = 32, Step = 256;
constexpr int Result = 0, Cos = 16384, Sin = 17408, Data = 18432, Scale = 18944;
#ifdef __DAV_CUBE__
__aicore__ inline void project(args_t a, int head) {
    constexpr int X = 0, SX = 16 * K, SB = SX + K / 2, W = SB + K * N / 32;
    SetLoop3Para();
    to_l1(SB, arg(a, 4) + head * K * N / 32, K * N / 32);
    to_l1(W, arg(a, 3) + head * K * N, K * N, 6);
#ifdef STACK_INDEX_WEIGHT
    static_assert(W + K * N <= index_weight::X);
    if (head >= 25 && head < 27 && a[12])
        index_weight::project(a, head - 25);
#endif
    recv2<PIPE_MTE2>(4);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)X, arg(a, 8), 0, K, 0, 8, K, 0, false);
    to_l1(SX, arg(a, 9), K / 2);
    order<PIPE_MTE2, PIPE_MTE1>();
    a_packets<Step, K / Step>(0, X, SX);
#pragma unroll
    for (int j = 0; j < K / Step; ++j) {
        const int p = j & 1, b = p * Step * N;
        if (j >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)W, j * (Step / 16), 0, Step / 16,
                        N / 32, K / 16, N / 16, true);
        load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)SB, 0, j * (Step / 64), N / 16, Step / 64, K / 64,
                           Step / 64);
        order<PIPE_MTE1, PIPE_M>(p);
        dot<Step, N>(0, j * Step * 16, b, j == 0);
        if (j + 2 < K / Step)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
    give_result<N, 8>(Result, 0);
    send2<PIPE_FIX>(1);
}
#else
__aicore__ inline void normalize(args_t a, int col, int lane) {
    const int first = 4 * lane;
    mx::rows(mx::X, arg<bfloat16_t>(a, 0) + first * K, col, K, 4);
    to_ub(mx::Stat, (bytes)arg<float>(a, 1), 20 * 64);
    to_ub(mx::W, (bytes)(arg<bfloat16_t>(a, 2) + col * 64), 128);
    order<PIPE_MTE2, PIPE_V>();
    mx::run<false>((__ubuf__ bfloat16_t *)mx::X, (__ubuf__ bfloat16_t *)mx::Other,
                   (__ubuf__ float *)mx::Stat + first, (__ubuf__ bfloat16_t *)mx::W,
                   (__ubuf__ bfloat16_t *)mx::Latent, (row)mx::Y, (__ubuf__ uint16_t *)mx::Codes, 4);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(arg(a, 8) + first * K + 64 * col, mx::Y, 4, 64, K);
    to_gm(arg(a, 9) + col * 32 + first * 2, mx::Codes, 1, 8, 8);
    to_gm((bytes)(arg<bfloat16_t>(a, 7) + first * K + 64 * col), mx::Latent, 4, 128, 2 * K);
}
__aicore__ inline void encode(__ubuf__ float *accum, __ubuf__ float *c, __ubuf__ float *s, row codes,
                              __ubuf__ uint32_t *scales) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        auto lo = pset_b32(PAT_VL32);
        auto first = pset_b32(PAT_VL1);
        MaskReg hi;
        pnot(hi, lo, p);
        vector_s32 one, zero, sign_mask, bias;
        vbr(one, 1);
        vbr(zero, 0);
        vbr(sign_mask, 8);
        vbr(bias, 254);
        for (uint16_t t = 0; t < 4; ++t) {
            vector_s32 bytes2[2], exp2[2];
#pragma unroll
            for (uint16_t half = 0; half < 2; ++half) {
                vector_f32 z;
                vlds(z, accum, t * N + half * 64, NORM);
                if (half) {
                    vector_f32 co, si, a, b, x0, x1, y0, y1, real, imag, unused;
                    vlds(co, c, t * 32, NORM);
                    vlds(si, s, t * 32, NORM);
                    vdintlv(a, b, z, z);
                    vmul(x0, a, co, lo, MODE_ZEROING);
                    vmul(x1, b, si, lo, MODE_ZEROING);
                    vmul(y0, a, si, lo, MODE_ZEROING);
                    vmul(y1, b, co, lo, MODE_ZEROING);
                    vsub(real, x0, x1, lo, MODE_ZEROING);
                    vadd(imag, y0, y1, lo, MODE_ZEROING);
                    vintlv(z, unused, real, imag);
                }
                vector_f32 magnitude, l, h;
                vector_s32 lcode, hcode, el, eh, exponent, inv;
                vabs(magnitude, z, p, MODE_ZEROING);
                vcmax(l, magnitude, lo, MODE_ZEROING);
                vcmax(h, magnitude, hi, MODE_ZEROING);
                // The indexer uses its own E8M0 scale floor.
                vmaxs(l, l, 6.f * 0x1p-126f, p, MODE_ZEROING);
                vmaxs(h, h, 6.f * 0x1p-126f, p, MODE_ZEROING);
                vmuls(l, l, 1.f / 6.f, p, MODE_ZEROING);
                vmuls(h, h, 1.f / 6.f, p, MODE_ZEROING);
                vadds(lcode, (vector_s32 &)l, 8388607, p, MODE_ZEROING);
                vadds(hcode, (vector_s32 &)h, 8388607, p, MODE_ZEROING);
                vshrs(lcode, lcode, (uint16_t)23, p, MODE_ZEROING);
                vshrs(hcode, hcode, (uint16_t)23, p, MODE_ZEROING);
                vdup(el, lcode, p, POS_LOWEST, MODE_ZEROING);
                vdup(eh, hcode, p, POS_LOWEST, MODE_ZEROING);
                vsel(exponent, el, eh, lo);
                vshls(hcode, hcode, (uint16_t)8, p, MODE_ZEROING);
                vor(exp2[half], lcode, hcode, p, MODE_ZEROING);
                vsub(inv, bias, exponent, p, MODE_ZEROING);
                vmaxs(inv, inv, 0, p, MODE_ZEROING);
                vshls(inv, inv, (uint16_t)23, p, MODE_ZEROING);
                vmul(z, z, (vector_f32 &)inv, p, MODE_ZEROING);
                vabs(magnitude, z, p, MODE_ZEROING);
                // E2M1 selects the larger magnitude at a halfway point.
                // The two transitions below the first normal are .25 and .75.
                vector_s32 code, subnormal, sign, even, odd;
                vadds(code, (vector_s32 &)magnitude, 1 << 21, p, MODE_ZEROING);
                vshrs(code, code, (uint16_t)22, p, MODE_ZEROING);
                vadds(code, code, -252, p, MODE_ZEROING);
                vmaxs(code, code, 2, p, MODE_ZEROING);
                vmins(code, code, 7, p, MODE_ZEROING);
                MaskReg nonzero, normal;
                vcmps_ge(nonzero, magnitude, .25f, p);
                vcmps_ge(normal, magnitude, .75f, p);
                vsel(subnormal, one, zero, nonzero);
                vsel(code, code, subnormal, normal);
                vshrs(sign, (vector_s32 &)z, (uint16_t)28, p, MODE_ZEROING);
                vand(sign, sign, sign_mask, p, MODE_ZEROING);
                vor(code, code, sign, p, MODE_ZEROING);
                vdintlv(even, odd, code, code);
                vshls(odd, odd, (uint16_t)4, p, MODE_ZEROING);
                vor(bytes2[half], even, odd, p, MODE_ZEROING);
            }
            vector_s32 packed, word;
            vsel(packed, bytes2[0], bytes2[1], lo);
            vsts((vector_u8 &)packed, codes, t * 64, PK4_B32, p);
            vshls(word, exp2[1], (uint16_t)16, p, MODE_ZEROING);
            vor(word, word, exp2[0], p, MODE_ZEROING);
            vsts((vector_u32 &)word, scales, t * 8, ONEPT_B32, first);
        }
    }
}
__aicore__ inline void serve(args_t a, int head, int lane) {
    to_ub(Cos, (bytes)(arg<float>(a, 5) + lane * 128), 512);
    to_ub(Sin, (bytes)(arg<float>(a, 6) + lane * 128), 512);
    if (head < 20)
        normalize(a, head, lane);
    ffts_cross_core_sync(PIPE_MTE3, (14u << 8) | 1u);
#ifdef STACK_INDEX_BRIDGE
    // Only the twenty Q_A shards produce index activations. Carry out
    // the window publication and the 4x4 HC mix on the spare workers.
    // The FIX store for this block cannot start before release 4.
    const int worker = 2 * head + lane;
    if (worker >= 40 && worker < 48)
        live_kv::run(a + 2 * FrameSlots, worker - 40);
    if (worker == 48)
        live_hc::run(a + 5 * FrameSlots);
#endif
    wait_flag_dev(PIPE_S, 14);
    set_intra_block(PIPE_S, 4);
#ifdef STACK_INDEX_WEIGHT
    static_assert(Scale + 256 <= index_weight::Sum);
    if (!lane && head >= 25 && head < 27 && a[12])
        index_weight::finish(a, head - 25);
#endif
    order<PIPE_MTE2, PIPE_V>();
    wait_intra_block(PIPE_V, 1);
    encode((__ubuf__ float *)Result, (__ubuf__ float *)Cos, (__ubuf__ float *)Sin, (row)Data,
           (__ubuf__ uint32_t *)Scale);
    order<PIPE_V, PIPE_MTE3>();
    const int base = lane * 4 * Heads + head;
    to_gm(arg(a, 10) + 64 * base, Data, 4, 64, Heads * 64);
    copy_ubuf_to_gm_align_v2(arg(a, 11) + 4 * base, (row)Scale, 0, 4, 4, 0, Heads * 4, 32);
}
#endif
} // namespace fast::index_seed
#ifndef STACK_INDEX_BRIDGE
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    const int head = get_block_idx(a);
    const auto old = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(old, 51));
    fast::index_seed::project(a, head);
#else
    set_ctrl(sbitset1(old, 60));
    fast::index_seed::serve(a, head, get_sub_block_id(a));
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(old);
}
#endif
