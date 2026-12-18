// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#ifdef __DAV_CUBE__
// Twenty-five independent 128-column tiles consume the same 16
// activation rows. Keep X in L1 and stream full ND weight panels.
#include "core.hpp"
namespace fast::engram_proj {
constexpr int K = 6144, Width = 3200, N = 128, Step = 256, Span = 1024;
constexpr int Count = K / Span, Stages = 3072 / Span, Iterations = Span / Step;
constexpr int X = 0, Sx = K * 16, Sw = Sx + K / 2, B = Sw + K * N / 32;
static_assert(B + Stages * Span * N <= 512 * 1024 && Stages <= 6 && Stages >= 2);
static_assert(Iterations % 2 == 0 && K % Span == 0 && Width == 25 * N);
__aicore__ inline void run(args_t args, int tile) {
    auto weight = arg(args, 3) + tile * N;
    SetLoop3Para();
    nd_to_l1<K>(X, arg(args, 2));
    // Two E8M0 bytes per K64 group. The source uses row-major scales.
    set_mte2_nz_para((uint64_t(K / 64) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)Sx, (__gm__ uint16_t *)arg(args, 0),
                                0, K / 32, 0, K / 64, 16, 0, false);
    to_l1(Sw, arg(args, 1) + tile * N * K / 32, N * K / 32);
    set_mte2_nz_para((uint64_t(Span) << 32) | (1ULL << 16) | 1);
    for (int t = 0; t < Count + Stages - 1; ++t) {
        if (t < Count) {
            int dst = t % Stages;
            if (t >= Stages)
                take<PIPE_MTE1, PIPE_MTE2>(dst);
            // Read N bytes in each row, advancing over all Width columns.
            copy_gm_to_cbuf_multi_nd2nz((block)(uint64_t)(B + dst * Span * N),
                                        weight + t * Span * Width, 0, Width, 4, Span, N, 0, false);
            signal<PIPE_MTE2, PIPE_MTE1>(dst);
        }
        if (t < Stages - 1)
            continue;
        const int index = t + 1 - Stages, slot = index % Stages;
        take<PIPE_MTE2, PIPE_MTE1>(slot);
#pragma unroll
        for (int sub = 0; sub < Iterations; ++sub) {
            int i = index * Iterations + sub, phase = sub & 1;
            int a = (i % 16) * Step * 16, b = phase * Step * N;
            if (i >= 2)
                take<PIPE_M, PIPE_MTE1>(phase);
            if (!sub)
                a_packets<Step, Iterations>(a, X + i * Step * 16, Sx + i * Step / 2);
            load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b,
                            (__cbuf__ int8_t *)(uint64_t)(B + slot * Span * N),
                            sub * (Step / 16), 0, Step / 16, N / 32, Span / 16, N / 16, true);
            load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)Sw, 0, i * (Step / 64), N / 16, Step / 64,
                               K / 64, Step / 64);
            if (sub + 1 == Iterations && index + Stages < Count)
                signal<PIPE_MTE1, PIPE_MTE2>(slot);
            order<PIPE_MTE1, PIPE_M>(phase);
            dot<Step, N>(0, a, b, i == 0);
            if (i + 2 < K / Step)
                signal<PIPE_M, PIPE_MTE1>(phase);
        }
    }
    order<PIPE_M, PIPE_FIX>();
    constexpr uint64_t shape = (uint64_t(Width) << 32) | (16ULL << 16) | (uint64_t(N) << 4);
    constexpr uint64_t mode = (uint64_t)QuantMode_t::F322BF16;
    constexpr uint64_t ctrl = (1ULL << 43) | ((mode & 31) << 34) | (((mode >> 5) & 1) << 29) | 16;
    copy_matrix_cc_to_gm(arg<bfloat16_t>(args, 4) + tile * N, (__cc__ float *)0, shape, ctrl);
}
} // namespace fast::engram_proj
#else
#define MX_UPWARD
#include "ocp.hpp"

namespace fast::engram {
constexpr int H = 256, V = 129280;
constexpr int Raw = 0, Codes = 1024, Decoded = 1152;
__aicore__ inline void decode(row x, __ubuf__ uint32_t *scale, __ubuf__ bfloat16_t *y) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto all8 = pset_b8(PAT_ALL);
        auto lo = pset_b32(PAT_VL32);
        vector_u32 mask, subnormal;
        vbr(mask, 255u);
        vbr(subnormal, 0x00400000u);
        for (uint16_t i = 0; i < 3; ++i) {
            for (uint16_t j = 0; j < 4; ++j) {
                vector_f8e4m3 low;
                vector_f32 f;
                vector_u32 a, b;
                vector_bf16 r;
                vlds((vector_u8 &)low, x, i * H + j * 64, UNPK4_B8);
                vlds(a, scale, i * 8 + j / 2, BRC_B32);
                if ((j & 1) != 0)
                    vshrs(a, a, (uint16_t)16, all, MODE_ZEROING);
                vshrs(b, a, (uint16_t)8, all, MODE_ZEROING);
                vsel(a, a, b, lo);
                vand(a, a, mask, all, MODE_ZEROING);
                MaskReg zero;
                vcmps_eq(zero, a, 0u, all);
                vshls(a, a, (uint16_t)23, all, MODE_ZEROING);
                vsel(a, subnormal, a, zero);
                vcvt(f, low, all8, PART_P0);
                vmul(f, f, (vector_f32 &)a, all, MODE_ZEROING);
                vcvt(r, f, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(r, y, i * H + j * 64, PK_B32, all);
            }
        }
    }
}
__aicore__ inline void zeros(__ubuf__ bfloat16_t *y) {
    __VEC_SCOPE__ {
        auto p = pset_b16(PAT_ALL);
        vector_u16 z;
        vbr(z, (uint16_t)0);
        for (uint16_t i = 0; i < 6; ++i)
            vsts(z, (__ubuf__ uint16_t *)y, i * 128, NORM_B16, p);
    }
}

// The two banks use disjoint rows. Each 768-column shard has
// 24 scale bytes. Pad to 896 bytes before attaching a tag per pair.
constexpr int World = 8, Rows = 8, Width = H * 3, ScaleBytes = Width / 32;
constexpr int Shard = 896, Wire = 2 * Shard, Vectors = Wire / 256;
constexpr int Packed = 3072, Packet = 4096, Inbox = 6144;
constexpr int Merged = Inbox + World * Wire, Valid = Merged + World * Shard, Empty = Valid + 256;
constexpr int EmptyCodes = Empty + Width * World;
static_assert(Decoded + Width * 2 <= Packed && Packed + 1024 <= Packet && Packet + Wire <= Inbox);
static_assert(2 * Rows * World * Wire <= World * 32 * Width * 2 && Empty + Width * World <= 64 * 1024);

__aicore__ inline void encode(uint32_t tag) {
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        vector_s32 row_ids, packed_rows;
        vci(row_ids, 0, INC_ORDER);
        vbr(packed_rows, 0);
        vector_u32 z;
        vbr(z, 0u);
        vsts(z, (__ubuf__ uint32_t *)(Packed + Width), 0, NORM_B32, all);
        for (uint16_t j = 0; j < Width / 64; ++j) {
            vector_bf16 bf;
            vector_f32 value;
            vlds(bf, (__ubuf__ bfloat16_t *)Decoded, j * 64, UNPK_B16);
            vcvt(value, bf, all, PART_EVEN);
            QUANT_GROUPS(value, (row)Packed, j, j, false)
        }
        mem_bar(VST_VST);
        vsts((vector_u16 &)packed_rows, (__ubuf__ uint16_t *)(Packed + Width), 0, PK_B32, pset_b32(PAT_VL16));
        mem_bar(VST_VLD);
        vector_u32 label, mask;
        vbr(label, tag);
        vbr(mask, 65535u);
        for (uint16_t j = 0; j < Vectors; ++j) {
            vector_u16 pair;
            vector_u32 word;
            vlds(pair, (__ubuf__ uint16_t *)Packed, j * 64, UNPK_B16);
            vand(word, (vector_u32 &)pair, mask, all, MODE_ZEROING);
            vor(word, word, label, all, MODE_ZEROING);
            vsts(word, (__ubuf__ uint32_t *)Packet, j * 64, NORM_B32, all);
        }
        for (uint16_t j = 0; j < World * Width / 256; ++j)
            vsts(z, (__ubuf__ uint32_t *)Empty, j * 64, NORM_B32, all);
        // The original projection quantizes all sixteen physical rows.
        // Its 1e-4 / 448 floor rounds up to E8M0 exponent 105 even on zero.
        vbr(z, 0x69696969u);
        vsts(z, (__ubuf__ uint32_t *)EmptyCodes, 0, NORM_B32, all);
    }
}
__aicore__ inline void decode_shards(uint32_t tag) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        vector_u32 label, bits;
        vbr(label, tag);
        bits = label;
        for (uint16_t j = 0; j < World * Vectors; ++j) {
            vector_u32 word;
            vlds(word, (__ubuf__ uint32_t *)Inbox, j * 64, NORM);
            vand(bits, bits, word, all, MODE_ZEROING);
            vsts((vector_u16 &)word, (__ubuf__ uint16_t *)Merged, j * 64, PK_B32, all);
        }
        vxor(bits, bits, label, all, MODE_ZEROING);
        vshrs(bits, bits, (uint16_t)16, all, MODE_ZEROING);
        vector_s32 wrong;
        vcmax(wrong, (vector_s32 &)bits, all, MODE_ZEROING);
        vsts((vector_u32 &)wrong, (__ubuf__ uint32_t *)Valid, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}
__aicore__ inline void work(args_t args) {
    const int job = get_block_idx(args);
    const int which = job / Rows, q = job % Rows, rank = int(args[11]);
    auto header = arg<int32_t>(args, 1);
    auto ids = arg<int64_t>(args, 0);
    auto map = arg<int32_t>(args, 2);
    dcci((__gm__ void *)header, cache_line_t::SINGLE_CACHE_LINE);
    dcci((__gm__ void *)ids, cache_line_t::SINGLE_CACHE_LINE);
    auto dst = (__ubuf__ bfloat16_t *)Decoded;
    if (q < 8 && q <= header[4]) {
        auto emb = arg(args, 3 + 2 * which);
        auto sf = arg(args, 4 + 2 * which);
        auto mult = (__gm__ int64_t *)(map + V) + 4 * which;
        auto primes = map + V + 16 + 24 * which;
        auto offs = map + V + 64 + 24 * which;
        int id0 = (int)ids[q];
        int id1 = q >= 1 ? (int)ids[q - 1] : header[6];
        int id2 = q >= 2 ? (int)ids[q - 2] : header[7 - q];
        int id3 = q >= 3 ? (int)ids[q - 3] : header[8 - q];
        // A short prefix can have fewer than three history entries.
        // The checkpoint pads the first missing token and all older ones.
        constexpr int pad = 2;
        int seen = header[2] + q;
        if (seen < 1 || id1 < 0)
            id1 = id2 = id3 = pad;
        else if (seen < 2 || id2 < 0)
            id2 = id3 = pad;
        else if (seen < 3 || id3 < 0)
            id3 = pad;
        // Multiply modulo 2^64, then interpret the hash as signed for
        // the same nonnegative remainder as the device hash operator.
        uint64_t h2 = uint64_t(mult[0]) * map[id0] ^ uint64_t(mult[1]) * map[id1];
        uint64_t h3 = h2 ^ uint64_t(mult[2]) * map[id2];
        uint64_t h4 = h3 ^ uint64_t(mult[3]) * map[id3];
        for (int j = 0; j < 3; ++j) {
            int c = 3 * rank + j;
            int64_t hash = int64_t(c < 8 ? h2 : (c < 16 ? h3 : h4));
            int64_t bucket = hash % primes[c];
            if (bucket < 0)
                bucket += primes[c];
            int64_t key = bucket + offs[c] - rank * 48000000;
            // Test and CPU-staging mode store the exact current rows only.
            if (map[V + 112])
                key = q * 3 + j;
            to_ub(Raw + j * 256, emb + key * 256, 256);
            to_ub(Codes + j * 32, sf + key * 8, 8);
        }
        order<PIPE_MTE2, PIPE_V>();
        decode((row)Raw, (__ubuf__ uint32_t *)Codes, dst);
    } else {
        zeros(dst);
    }
    const uint32_t phase = uint32_t(args[12]);
    const uint32_t tag = (phase << 16) | ((phase ^ 255u) << 24);
    pipe_barrier(PIPE_ALL);
    encode(tag);
    auto ctx = (__gm__ uint64_t *)args[13];
    auto local = arg(args, 7) + job * World * Wire;
    const uint64_t offset = (uint64_t)local - ctx[2 + rank] + rank * Wire;
    order<PIPE_V, PIPE_MTE3>();
    for (int i = 0; i < World; ++i) {
        int peer = (rank + job + i) & 7;
        to_gm((bytes)(ctx[2 + peer] + offset), Packet, 1, Wire, Wire);
    }
    int index = which * 16 + q;
    auto payload = arg(args, 9) + index * World * Width;
    auto codes = arg(args, 10) + index * World * ScaleBytes;
    to_gm(payload + Rows * World * Width, Empty, 1, World * Width, World * Width);
    to_gm(codes + Rows * World * ScaleBytes, EmptyCodes, 1, World * ScaleBytes, World * ScaleBytes);
    // The first lookup is also the first cross-rank operation after
    // eight independent host submissions. Later lookups follow a
    // device-side vote in the same replay. A5 counts at 1 GHz.
    const uint64_t timeout = phase == 1 ? 250000000ULL : 10000000ULL;
    const auto start = get_sys_cnt();
    for (;;) {
        to_ub(Inbox, local, World * Wire);
        order<PIPE_MTE2, PIPE_V>(4);
        decode_shards(tag);
        order<PIPE_V, PIPE_S>(4);
        if (!*((volatile __ubuf__ uint32_t *)Valid))
            break;
        if (get_sys_cnt() - start > timeout) {
            st_dev(0x80000000u, arg<uint32_t>(args, 8), 0);
            dsb(DSB_DDR);
            pipe_barrier(PIPE_ALL);
            return;
        }
        order<PIPE_S, PIPE_MTE2>(4);
    }
    order<PIPE_S, PIPE_MTE3>(4);
    copy_ubuf_to_gm_align_v2(payload, (row)Merged, 0, World, Width, 0, Width, Shard);
    copy_ubuf_to_gm_align_v2(codes, (row)(Merged + Width), 0, World, ScaleBytes, 0, ScaleBytes, Shard);
    pipe_barrier(PIPE_ALL);
}
} // namespace fast::engram
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_CUBE__
    auto ctrl = get_ctrl();
    set_ctrl(sbitset0(ctrl, 51));
    fast::engram_proj::run(args, get_block_idx(args));
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
#else
    fast::engram::work(args);
#endif
}
