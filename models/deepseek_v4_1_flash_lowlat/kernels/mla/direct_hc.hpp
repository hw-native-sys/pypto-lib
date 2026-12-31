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
// H1 and H0 share the same 64-lane strip layout. Keep the live width
// through the entire pull, including UB pitches and the twenty FP32
// square-sum slots. This also lets Source retain its collapse locally.
namespace hc_reduce {
using namespace pto;
using BF = bfloat16_t;
template <class T, int R, int C> using V = Tile<TileType::Vec, T, R, C>;

__tf__ __aicore__ inline void combine(__ubuf__ float* dst, __ubuf__ BF* out, __ubuf__ float* sq,
                                      __ubuf__ BF* src, __ubuf__ float* x, __ubuf__ float* p,
                                      __ubuf__ float* c, __ubuf__ float* weights, uint16_t strips) {
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        const uint32_t stream = strips * 256;
        for (uint16_t row = 0; row < strips; ++row) {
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
                    vlds(part, src, rank * stream + off, UNPK_B16);
                    vcvt(wide, part, all, PART_EVEN);
                    vadd(total, total, wide, all, MODE_ZEROING);
                }
                vector_bf16 rounded;
                vcvt(rounded, total, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(attention, rounded, all, PART_EVEN);

                uint32_t base = off;
                vector_f32 r0, r1, r2, r3, combined;
                vlds(r0, x, base, NORM);
                vlds(r1, x, base + stream, NORM);
                vlds(r2, x, base + 2 * stream, NORM);
                vlds(r3, x, base + 3 * stream, NORM);
                vbr(combined, 0.0f);
#pragma unroll
                for (uint16_t h = 0; h < 4; ++h) {
                    vector_f32 gain, c0, c1, c2, c3, value, weight, product;
                    vlds(gain, p, h, BRC_B32);
                    vlds(c0, c, h, BRC_B32);
                    vlds(c1, c, 4 + h, BRC_B32);
                    vlds(c2, c, 8 + h, BRC_B32);
                    vlds(c3, c, 12 + h, BRC_B32);
                    vmul(value, attention, gain, all, MODE_ZEROING);
                    vmula(value, r0, c0, all, MODE_ZEROING);
                    vmula(value, r1, c1, all, MODE_ZEROING);
                    vmula(value, r2, c2, all, MODE_ZEROING);
                    vmula(value, r3, c3, all, MODE_ZEROING);
                    vsts(value, dst, base + h * stream, NORM_B32, all);

                    // Collapse and square sums use separate multiply and add instructions.
                    vlds(weight, weights, h, BRC_B32);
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

template <class T>
__aicore__ inline void load(int dst, __gm__ T* src, int bytes, int rows = 1, int stride = 0,
                            TLoadL2Hint hint = TLoadL2Hint::NormalFirstVictim) {
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t*>(dst),
        reinterpret_cast<__gm__ uint8_t*>(src), 0, rows, bytes, 0, 0, false,
        static_cast<uint8_t>(hint), stride, bytes);
}

template <class T>
__aicore__ inline void store(__gm__ T* dst, int src, int bytes, int rows = 1, int stride = 0) {
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(dst),
        reinterpret_cast<__ubuf__ uint8_t*>(src), 0, rows, bytes, 0, stride, bytes);
}

// Seven observers each acquire one remote generation. The hardware
// quorum releases all 64 readers without a shared polling address.
__aicore__ __attribute__((noinline, minsize)) void issue_pull(
    unsigned v, int rank, int epoch, int hops, __gm__ int64_t* ctx, __gm__ uint64_t* ready, __gm__ BF* window,
    __gm__ int32_t* signal, __gm__ float* input, __gm__ float* mix,
    __gm__ BF* gamma, __gm__ float* mixes, bool source) {
    const int row = v / 8, col = (v % 8 * 5 / 2) * 256;
    const int strips = 2 + (v & 1), cols = strips * 256;
    const auto generation = ld_dev(ready + 16, 0);
    const int slot = (epoch - 1) * 2 + int(generation & 1);
    auto local = window + (256 + slot * HC_SLOT_ROWS + row) * 5120 + col;
    const int offset = row * 20480 + col;
    const int own = 16384 + rank * cols * 2;
#ifdef MLA_SOURCE_MODE
    constexpr bool ffn = false;
    const int observer = v;
#else
    const bool ffn = (epoch & 1) == 0;
    const int observer = (ffn || source) ? v : v - 24;
#endif
    if (!ffn && observer == 7) {
        dsb(DSB_DDR);
        st_dev(generation + 1, ready, 0);
        dsb(DSB_DDR);
    }
    load(0, input + offset, cols * 4, 4, 5120 * 4);
    if (!ffn) {
        load(12288, mix + 64 + row * 4, 16);
        load(12352, mix + row * 4, 16);
        load(12416, mix + 128 + row * 16, 64);
        load(own, local, cols * 2);
    }
    if (gamma) load(49152, gamma + col, cols * 2);
#ifndef MLA_SOURCE_MODE
    if (ffn && observer == 7) {
        wait_intra_block(PIPE_S, reuse_pair::ObTicket);
        dsb(DSB_DDR);
        st_dev(generation + 1, ready, 0);
    }
#endif
    dsb(DSB_DDR);
    const int64_t self = ctx[2 + rank];
    if (unsigned(observer) < 7) {
        const int peer = rank ^ (observer + 1);
        auto tag = reinterpret_cast<__gm__ uint64_t*>(reinterpret_cast<int64_t>(ready) + ctx[2 + peer] - self);
        for (unsigned attempt = 0; ld_dev(tag, 0) != generation + 1; ++attempt)
            if (attempt == 8000000) trap();
    }
    if (unsigned(observer) < 8)
        mega_sync::aiv_signal_after_scalar<mega_sync::AIV_MESH_READY, EVENT_ID6>();
    else
        mega_sync::aiv_signal<mega_sync::AIV_MESH_READY>();
    if (v == 7 || v == 31) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_READY, PIPE_S>();
        dsb(DSB_DDR);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_READY, PIPE_MTE2>();
    }
    if (ffn) {
        load(own, local, cols * 2);
        load(12288, mix + 64 + row * 4, 16);
        load(12352, mix + row * 4, 16);
        load(12416, mix + 128 + row * 16, 64);
    }
    if (observer == 7) {
        st_dev(generation + 1, ready + 16, 0);
        dsb(DSB_DDR);
    }
    // Rotate link admission across strips. Keep UB in rank order for
    // the single FP32 reduction and final BF16 conversion.
    const uint64_t schedule = 0x76543217654321ULL >> (4 * (v % 7));
#pragma clang loop unroll(disable)
    for (int step = 0; step < 7; ++step) {
        const int peer = rank ^ int((schedule >> (4 * step)) & 7);
        auto ptr = reinterpret_cast<__gm__ BF*>(reinterpret_cast<int64_t>(local) + ctx[2 + peer] - self);
        load(16384 + peer * cols * 2, ptr, cols * 2, 1, 0, TLoadL2Hint::NotAllocKeep);
    }
    if (hops && v >= 8 && v < 12) {
        auto progress = signal + (((epoch - 1) & 1) * 4 + v - 8) * 32;
        dcci(progress, SINGLE_CACHE_LINE);
        atomicAdd(progress, 7 * hops);
        dcci(progress, SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
    if (mixes && v >= 12 && v < 16) {
        V<float, 16, 32> zero;
        TASSIGN(zero, 45056);
        TEXPANDS(zero, 0.0f);
        mega_sync::computed();
        store(mixes + (v - 12) * 512, 45056, 2048);
    }
    // Only the local strips and seven peer reads gate the reduction.
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
}

__aicore__ __attribute__((noinline, minsize)) void finish_pull(
    unsigned v, __gm__ float* output, __gm__ float* sq) {
    const int row = v / 8, col = (v % 8 * 5 / 2) * 256;
    const int strips = 2 + (v & 1), cols = strips * 256;
    const int offset = row * 20480 + col;
    V<float, 3, 16> sums;
    TASSIGN(sums, 12544);
    TEXPANDS(sums, 0.0f);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    combine((__ubuf__ float*)28672, (__ubuf__ BF*)40960, sums.data(), (__ubuf__ BF*)16384,
            (__ubuf__ float*)0, (__ubuf__ float*)12288, (__ubuf__ float*)12416, (__ubuf__ float*)12352, strips);
    mega_sync::computed();
    if (sq) store(sq + row * 320 + col / 16, 12544, strips * 64);
    store(output + offset, 28672, cols * 4, 4, 5120 * 4);
}

struct NoPrefetch {
    __aicore__ inline void operator()() const {}
};

template<class Prefetch = NoPrefetch>
__aicore__ inline void pull(
    unsigned v, int rank, int epoch, int hops, __gm__ int64_t* ctx, __gm__ uint64_t* ready, __gm__ BF* window,
    __gm__ int32_t* signal, __gm__ float* input, __gm__ float* output, __gm__ float* mix,
    __gm__ BF* gamma, __gm__ float* sq, __gm__ float* mixes, bool source, Prefetch prefetch = {}) {
    issue_pull(v, rank, epoch, hops, ctx, ready, window, signal, input, mix, gamma, mixes, source);
    prefetch();
    finish_pull(v, output, sq);
}

// Same centered twenty-term RMS as normVF. Use the live strip
// count to avoid two copies of both the normalization and OCP encoder.
__tf__ __aicore__ inline void normalize_row(__ubuf__ BF* dst, __ubuf__ BF* src, __ubuf__ BF* gain,
                                            __ubuf__ float* sq, uint16_t chunks) {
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
        vector_f32 values, origin, delta, total, rms;
        vgather2(values, sq, offsets, used);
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
        for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
            vector_bf16 x, g, rounded;
            vector_f32 value, weight;
            uint32_t off = chunk * 64;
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
}

__aicore__ inline void quant(int strips) {
    Tile<TileType::Vec, BF, 3, 256, BLayout::RowMajor, DYNAMIC, 256> normalized(strips);
    Tile<TileType::Vec, int8_t, 3, 256, BLayout::RowMajor, DYNAMIC, 256> packed(strips);
    V<BF, 1, 64> maximum, scale;
    V<uint8_t, 1, 64> exponents;
    TASSIGN(normalized, 51200);
    TASSIGN(packed, 55296);
    TASSIGN(maximum, 56320);
    TASSIGN(scale, 56832);
    TASSIGN(exponents, 57344);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, normalized, &exponents, &maximum, &scale);
}

__aicore__ __attribute__((noinline, minsize)) void normalize(
    unsigned v, __gm__ float* sq, __gm__ BF* bf16, __gm__ int8_t* x, __gm__ uint8_t* sx, bool source) {
    const int row = v / 8, col = (v % 8 * 5 / 2) * 256, cols = (2 + (v & 1)) * 256;
    load(53760, sq + row * 320, 1280);
    mega_sync::loaded();
    normalize_row((__ubuf__ BF*)51200, (__ubuf__ BF*)40960, (__ubuf__ BF*)49152,
                  (__ubuf__ float*)53760, cols / 64);
    if (bf16) {
        mega_sync::computed();
        store(bf16 + row * 5120 + col, 51200, cols * 2);
        // Source keeps a BF16 compressor input too. Only FFN has
        // Gate consumers for the early BF16 ticket.
        if (!source) {
            mega_sync::aiv_signal<7>();
            mega_sync::aiv_wait<7, PIPE_MTE3>();
#ifdef DSPARK_RESIDENT_GROUP
            if (!(v & 1) && reuse_pair::gate_owner(v >> 1)) set_intra_block(PIPE_MTE3, 8);
#else
            if (!(v & 1) && v < 24) set_intra_block(PIPE_MTE3, 8);
#endif
        }
    }
    quant(cols / 256);
    mega_sync::computed();
    store(x + row * 5120 + col, 55296, cols);
    store(sx + row * 160 + col / 32, 57344, cols / 32);
}
} // namespace hc_reduce
#endif
