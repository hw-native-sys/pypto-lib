// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "draft_if.hpp"
namespace dsv41_k7::draft::hc640 {
using LocalContract = DraftTailContract;
inline constexpr int OperandReady = LocalContract::Intra::kOperandReady;

#ifdef __DAV_VEC__
using namespace pto;
struct PeerMemory {
    const __gm__ uint64_t* base;
    int rank;

    template <typename T>
    __aicore__ inline __gm__ T* at(__gm__ T* local, int peer) const
    {
        return reinterpret_cast<__gm__ T*>(reinterpret_cast<uint64_t>(local) + base[peer] - base[rank]);
    }
};

struct Row640Work {
    static constexpr int RemoteOff = 16384;
    static constexpr int Contracted = 28672;
    using RemoteRow = Tile<TileType::Vec, BF, 8, 640, BLayout::RowMajor, DYNAMIC, 640>;
    using ResRow = Vec<float, 4, 640>;
};
using Row640Sum = Vec<float, 1, 640>;
using Partial = Vec<float, 1, 8>;
using Coeff = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 4>;
using Mix = Vec<float, 1, 16>;
using Collapsed = Vec<BF, 1, 640>;
using Records = Vec<float, 1, 64>;
constexpr int HiddenUb = 32768;
constexpr int CollapsedUb = 45056;
constexpr int GammaUb = 47104;
constexpr int StatsUb = 49152;
static_assert(HiddenUb + 4 * 640 * 4 <= CollapsedUb && CollapsedUb + 640 * 2 <= GammaUb);

__aicore__ inline void pull_stripe_640(
    __gm__ bfloat16_t* local, const PeerMemory& peers, int peer, int row, int col, int slot)
{
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep);
    constexpr int bytes = 640 * sizeof(uint16_t);
    auto* source = reinterpret_cast<__gm__ uint16_t*>(peers.at(local + row * kHiddenSize + col, peer));
    auto* target = reinterpret_cast<__ubuf__ uint16_t*>(
        static_cast<uintptr_t>(Row640Work::RemoteOff + slot * bytes));
    pto_copy_gm_to_ubuf_align_v2(target, source, 0, 1, bytes, 0, 0, false, hint, 0, 0);
}

// Arrival-order partial FP32 wire fold (overlapped with peer gate and bulk pulls 4..7).
template <bool First>
__tf__ __aicore__ void accumulate640_draft(
    Row640Work::RemoteRow::TileDType __in__ src,
    Row640Sum::TileDType sum, bool paired)
{
    auto* wire_p = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(src);
    auto* acc = (__ubuf__ float*)__cce_get_tile_ptr(sum);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        if constexpr (!First) mem_bar(VST_VLD);
        for (uint16_t col = 0; col < 640; col += 64) {
            RegTensor<float> value, next;
            RegTensor<bfloat16_t> bf;
            if constexpr (First) {
                vlds(bf, wire_p, col, UNPK_B16);
                vcvt(value, bf, all, PART_EVEN);
            } else {
                vlds(value, acc, col, NORM);
            }
            if (paired == First) {
                vlds(bf, wire_p, 640 + col, UNPK_B16);
                vcvt(next, bf, all, PART_EVEN);
                vadd(value, value, next, all, MODE_ZEROING);
            }
            if constexpr (!First) {
                #pragma unroll
                for (uint16_t slot = 2; slot < 4; ++slot) {
                    vlds(bf, wire_p, slot * 640 + col, UNPK_B16);
                    vcvt(next, bf, all, PART_EVEN);
                    vadd(value, value, next, all, MODE_ZEROING);
                }
            }
            vsts(value, acc, col, NORM_B32, all);
        }
    }
}

template <bool First>
__aicore__ inline void fold_arrivals_draft(bool paired)
{
    Row640Work::RemoteRow wire_r(8);
    Row640Sum sum;
    TASSIGN(wire_r, Row640Work::RemoteOff);
    TASSIGN(sum, Row640Work::Contracted);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    accumulate640_draft<First>(wire_r.data(), sum.data(), paired);
}

// Complete the rank fold before the single BF16 wire rounding. The four
// stream products and rounded collapse retain the model's accumulation order.
__tf__ __aicore__ inline void finish640_draft(
    Row640Work::RemoteRow::TileDType __in__ src, Row640Sum::TileDType __in__ sum,
    Row640Work::ResRow::TileDType __in__ residual, Coeff::TileDType __in__ post,
    Mix::TileDType __in__ comb, Coeff::TileDType __in__ prior,
    Row640Work::ResRow::TileDType __out__ result, Collapsed::TileDType __out__ collapsed,
    Partial::TileDType __out__ partial)
{
    auto* wire_p = (__ubuf__ BF*)__cce_get_tile_ptr(src);
    auto* acc = (__ubuf__ float*)__cce_get_tile_ptr(sum);
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* p = (__ubuf__ float*)__cce_get_tile_ptr(post);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(comb);
    auto* weights = (__ubuf__ float*)__cce_get_tile_ptr(prior);
    auto* dst = (__ubuf__ float*)__cce_get_tile_ptr(result);
    auto* out = (__ubuf__ BF*)__cce_get_tile_ptr(collapsed);
    auto* sq = (__ubuf__ float*)__cce_get_tile_ptr(partial);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        mem_bar(VST_VLD);
        vector_f32 colSq, hcSq;
        vbr(colSq, 0.0f);
        vbr(hcSq, 0.0f);
        for (uint16_t col = 0; col < 640; col += 64) {
            vector_f32 v, next;
            vector_bf16 bf;
            vlds(v, acc, col, NORM);
#pragma unroll
            for (uint16_t slot = 4; slot < 8; ++slot) {
                vlds(bf, wire_p, slot * 640 + col, UNPK_B16);
                vcvt(next, bf, all, PART_EVEN);
                vadd(v, v, next, all, MODE_ZEROING);
            }
            vector_bf16 rounded;
            vector_f32 attention;
            vcvt(rounded, v, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(attention, rounded, all, PART_EVEN);
            constexpr int stream = 640, token = 0;
            const int off = col, base = col;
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
        vsts(colTotal, sq, 0, ONEPT_B32, all);
        vsts(hcTotal, sq, 1, ONEPT_B32, all);
    }
}

#ifdef DSPARK_BOUND_EMBED
// At the first transition all four streams equal the input embedding.
// Its identity pre-mix collapses to the input itself. Compute the two
// square sums in the same stripe order used by the five later folds.
__tf__ __aicore__ inline void expand640(Collapsed::TileDType __in__ input,
    Row640Work::ResRow::TileDType __out__ streams, Partial::TileDType __out__ stats)
{
    auto* src = (__ubuf__ BF*)__cce_get_tile_ptr(input);
    auto* dst = (__ubuf__ float*)__cce_get_tile_ptr(streams);
    auto* sq = (__ubuf__ float*)__cce_get_tile_ptr(stats);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_f32 sum, total;
        vbr(sum, 0.0f);
        for (uint16_t col = 0; col < 640; col += 64) {
            vector_bf16 raw;
            vector_f32 value, square;
            vlds(raw, src, col, UNPK_B16);
            vcvt(value, raw, all, PART_EVEN);
            for (uint16_t h = 0; h < 4; ++h)
                vsts(value, dst, h * 640 + col, NORM_B32, all);
            vmul(square, value, value, all, MODE_ZEROING);
            vadd(sum, sum, square, all, MODE_ZEROING);
        }
        vcadd(total, sum, all, MODE_ZEROING);
        vsts(total, sq, 0, ONEPT_B32, all);
        vmuls(total, total, 4.0f, all, MODE_ZEROING);
        vsts(total, sq, 1, ONEPT_B32, all);
    }
}
#endif

__tf__ __aicore__ inline void normalize640(Collapsed::TileDType __in__ input,
    Collapsed::TileDType __in__ gamma, Records::TileDType __in__ records,
    Collapsed::TileDType __out__ normalized, Partial::TileDType __out__ inverse)
{
    auto* src = (__ubuf__ BF*)__cce_get_tile_ptr(input);
    auto* gain = (__ubuf__ BF*)__cce_get_tile_ptr(gamma);
    auto* sq = (__ubuf__ float*)__cce_get_tile_ptr(records);
    auto* dst = (__ubuf__ BF*)__cce_get_tile_ptr(normalized);
    auto* inv = (__ubuf__ float*)__cce_get_tile_ptr(inverse);
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto used = pset_b32(PAT_VL8);
        vector_u32 offsets;
        vci((vector_s32&)offsets, 0, INC_ORDER);
        vshls(offsets, offsets, 3, all, MODE_ZEROING);
        vector_f32 values, rms, total, one;
        vbr(one, 1.0f);
        vgather2(values, sq + 1, offsets, used);
        vcadd(total, values, used, MODE_ZEROING);
        vmuls(total, total, 1.0f / 20480, all, MODE_ZEROING);
        vadds(total, total, 1.e-6f, all, MODE_ZEROING);  // HC coefficient epsilon.
        vdiv(rms, one, total, all, MODE_ZEROING);
        vsqrt(rms, rms, all, MODE_ZEROING);
        vsts(rms, inv, 0, ONEPT_B32, all);
        vgather2(values, sq, offsets, used);
        vcadd(total, values, used, MODE_ZEROING);
        vdup(total, total, all, POS_LOWEST, MODE_ZEROING);
        vmuls(total, total, 1.0f / 5120, all, MODE_ZEROING);
        vadds(total, total, kRmsNormEps, all, MODE_ZEROING);
        vdiv(rms, one, total, all, MODE_ZEROING);
        vsqrt(rms, rms, all, MODE_ZEROING);
        for (uint16_t off = 0; off < 640; off += 64) {
            vector_bf16 x, g, rounded;
            vector_f32 value, weight;
            vlds(x, src, off, UNPK_B16);
            vlds(g, gain, off, UNPK_B16);
            vcvt(value, x, all, PART_EVEN);
            vcvt(weight, g, all, PART_EVEN);
            vmul(value, value, rms, all, MODE_ZEROING);
            vmul(value, value, weight, all, MODE_ZEROING);
            vcvt(rounded, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, dst, off, PK_B32, all);
        }
    }
}

struct Binding {
    __gm__ uint64_t* tag;
    __gm__ BF* wire;
    __gm__ int32_t* signal;
    __gm__ float* input;
    __gm__ float* residual;
    __gm__ float* mix;
    __gm__ float* stats;
    __gm__ float* inverse;
    __gm__ BF* gamma;
    __gm__ BF* normalized;
    __gm__ int8_t* payload;
    __gm__ uint8_t* scale;
    __gm__ float* mixes;
    int64_t context;
    uint64_t generation;
    int rank;
    int epoch;
};

// Both HC transitions use the same AIV banks. All 64 readers retire
// them before their respective attention or FFN phase.
__aicore__ __attribute__((noinline, minsize)) void consume_fast(const Binding& b, int v, bool moe)
{
    const int row = v / 8, col = (v % 8) * 640;
    const int worker = v / 2;
    static_assert(kHiddenSize == 8 * 640 && kSpecDraftTokens == 7);
    auto* ctx = reinterpret_cast<__gm__ uint64_t*>(b.context);
    const PeerMemory peers{ctx + 2, b.rank};
    Row640Work::ResRow residual, result;
    Coeff pre, post;
    Mix comb;
    Collapsed gamma, collapsed, normalized;
    Row640Work::RemoteRow wire(8);
    Row640Sum sum;
    Partial partial, inverse;
    Records records;
    TASSIGN(wire, Row640Work::RemoteOff);
    TASSIGN(sum, Row640Work::Contracted);
    TASSIGN(result, HiddenUb);
    TASSIGN(collapsed, CollapsedUb);
    TASSIGN(partial, StatsUb);
    TASSIGN(normalized, 51200);
    TASSIGN(inverse, 53248);
    if (row < 7) {
        load_vec<BF, 1, 640>(gamma, GammaUb, b.gamma + col);
        TEXPANDS(partial, 0.0f);
    }
#ifdef DSPARK_BOUND_EMBED
    const bool fresh = b.epoch == 82;
    if (fresh) {
        if (row < 7) {
            load_vec<BF, 1, 640>(collapsed, CollapsedUb, b.wire + (row != 0) * kHiddenSize + col);
            loaded();
            expand640(collapsed.data(), result.data(), partial.data());
        }
    } else
#endif
    {
        if (row < 7) {
            load_vec<float, 4, 640, 5120>(residual, 0, b.input + row * 20480 + col);
            load_vec<float, 1, 4>(pre, 12288, b.mix + row * 4);
            load_vec<float, 1, 4>(post, 12352, b.mix + 64 + row * 4);
            load_vec<float, 1, 16>(comb, 12416, b.mix + 128 + row * 16);
        }
        // A single observer per rank joins the same epoch on all eight links.
        if (v < 8) {
            auto* tag = peers.at(b.tag, b.rank ^ v);
            for (unsigned polls = 0; ld_dev(tag, 0) != b.generation + 1; ++polls)
                if (polls == 8000000) trap();
        }
        mega_sync::aiv_signal_after_scalar<0, EVENT_ID6>();
        // Keep scalar generation and progress stores behind the join.
        // Other lanes can queue remote loads behind their MTE2 wait.
        if (v == 7 || (v >= 56 && v < 60)) {
            mega_sync::aiv_wait<0, PIPE_S>();
            dsb(DSB_DDR);
            if (v == 7) {
                st_dev(b.generation + 1, b.tag + 16, 0);
                dsb(DSB_DDR);
                PtoSetWaitFlag<PIPE_S, PIPE_MTE2>(EVENT_ID6, EVENT_ID6);
            }
        } else {
            mega_sync::aiv_wait<0, PIPE_MTE2>();
        }
        if (row < 7) {
            pull_stripe_640(b.wire, peers, 0, row, col, 0);
            pull_stripe_640(b.wire, peers, 1, row, col, 1);
            fold_arrivals_draft<true>(true);
            pull_stripe_640(b.wire, peers, 2, row, col, 2);
            pull_stripe_640(b.wire, peers, 3, row, col, 3);
            fold_arrivals_draft<false>(true);
            for (int i = 4; i < 8; ++i) pull_stripe_640(b.wire, peers, i, row, col, i);
            loaded();
            finish640_draft(wire.data(), sum.data(), residual.data(), post.data(), comb.data(),
                            pre.data(), result.data(), collapsed.data(), partial.data());
        }
    }
    if (row < 7) {
        computed();
        store_vec<float, 4, 640, 5120>(b.residual + row * 20480 + col, result);
        store_vec<float, 1, 8>(b.stats + v * 8, partial);
    } else {
        // Padded row and padded HC coefficients are defined before publication.
        Vec<float, 16, 32> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, 0.0f);
        TEXPANDS(result, 0.0f);
        TEXPANDS(normalized, BF(0));
        TEXPANDS(inverse, 0.0f);
        computed();
        store_vec<float, 4, 640, 5120>(b.residual + row * 20480 + col, result);
        if (v == 56) store_vec<float, 1, 8>(b.inverse + 8, inverse);
        if (v < 60) {
            if (b.epoch != 82) {
                auto* progress = b.signal + (((b.epoch - 1) & 1) * 4 + v - 56) * 32;
                dcci(progress, SINGLE_CACHE_LINE);
                atomicAdd(progress, 7);
                dcci(progress, SINGLE_CACHE_LINE);
                dsb(DSB_DDR);
            }
            store_vec<float, 16, 32>(b.mixes + (v - 56) * 512, zero);
        }
    }
    constexpr int Dense = 14;
    constexpr int Packed = 15;
    mega_sync::aiv_signal<Dense>();
    mega_sync::aiv_wait<Dense, PIPE_MTE2>();
    const bool hc = moe ? worker >= 14 && worker < 18 : (worker & 7) == 7;
    if (hc && !(v & 1)) set_intra_block(PIPE_MTE2, moe ? draft_ffn::MOE_LOCAL_RESIDUAL_READY : OperandReady);
    if (row < 7) {
        load_vec<float, 1, 64>(records, 53760, b.stats + row * 64);
        loaded();
        normalize640(collapsed.data(), gamma.data(), records.data(), normalized.data(), inverse.data());
    }
    computed();
    if ((v & 7) == 0) {
        Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1> scalar;
        TASSIGN(scalar, 53248);
        store_vec<float, 1, 1>(b.inverse + row, scalar);
    }
    if (moe) {
        store_vec<BF, 1, 640>(b.normalized + row * 5120 + col, normalized);
        mega_sync::aiv_signal<7>();
        mega_sync::aiv_wait<7, PIPE_MTE3>();
        if (worker < 4 && !(v & 1)) set_intra_block(PIPE_MTE3, draft_ffn::MOE_LOCAL_BF16_NORM_READY);
    }
    Vec<int8_t, 1, 640> packed;
    Vec<BF, 1, 64> maximum, scale;
    Vec<uint8_t, 1, 64> exponents;
    TASSIGN(packed, 55296);
    TASSIGN(maximum, 56320);
    TASSIGN(scale, 56832);
    TASSIGN(exponents, 57344);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, normalized, &exponents, &maximum, &scale);
    computed();
    store_vec<int8_t, 1, 640>(b.payload + row * 5120 + col, packed);
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 20> codes;
    TASSIGN(codes, 57344);
    store_vec<uint8_t, 1, 20>(b.scale + row * 160 + col / 32, codes);
    mega_sync::aiv_signal<Packed>();
    mega_sync::aiv_wait<Packed, PIPE_MTE3>();
    const bool packed_reader = moe ? worker >= 4 && worker < 14 : !hc;
    if (!(v & 1) && packed_reader)
        set_intra_block(PIPE_MTE3, moe ? draft_ffn::MOE_LOCAL_NORM_READY : OperandReady);
    // MoE reads these same bytes on V and loads its LUT at 190464.
    // Its dictionary stores follow Packed on MTE3 before UB reuse.
    if (!moe) mega_sync::drain_mte3<EVENT_ID7>();
}
#endif
}  // namespace dsv41_k7::draft::hc640
