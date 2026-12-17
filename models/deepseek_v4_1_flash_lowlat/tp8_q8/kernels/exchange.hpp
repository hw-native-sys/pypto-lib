// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Terminate the payload on the store pipeline, then use a separate scalar
// notification. On receipt order the strided flag read ahead of the data.

#include "core.hpp"
namespace fast::mesh {
#ifdef __DAV_VEC__
constexpr int D = 5120;
constexpr int P = 768;
constexpr int size_row = 2 * D;
constexpr int rank_stride = 16 * size_row;
constexpr int tx = 0, residual = 12288, coeff = residual + 4 * P * 4, received = coeff + 512;
constexpr int folded = received + 8 * P * 2, collapsed = folded + 4 * P * 4, stats = collapsed + P * 2;
constexpr int post = coeff, mix = post + 64, pre = mix + 64;
using remote = __gm__ uint32_t *;

#ifdef STACK_MESH_TRACE
// In the DFX invocation only, keep the eight counters in one private
// UB line until the existing retirement fence. Avoid an extra GM write
// or a DDR drain at each observation. Occupied W2 storage ends below it.
constexpr int Stamps = 232 * 1024;
static_assert(FrameSlots == 24 && down::Table + 256 < Stamps);
__aicore__ inline void observe(remote out, int slot) {
    if (out)
        ((volatile __ubuf__ uint32_t *)Stamps)[slot] = uint32_t(get_sys_cnt());
}
__aicore__ inline void save_observations(remote out, int worker) {
    if (out) {
        order<PIPE_S, PIPE_MTE3>(7);
        to_gm((bytes)(out + worker * 8), Stamps, 1, 32, 32);
    }
}
#endif

// One block distributes one complete row to one destination. The row is
// committed by an aligned, single-writer epoch in the unused padded half.
// Consumers can begin as soon as this token has been received from all ranks.
__aicore__ inline bytes send_payload(bytes partial, bytes bank, int token, int epoch, int me, int peer,
                                     __gm__ uint64_t *context
#ifdef BOUND_LAYER_VIEWS
                                     ,
                                     args_t views
#endif
) {
#ifdef BOUND_LAYER_VIEWS
    auto dst = (bytes)views[15 + peer] + token * size_row;
#else
    uint64_t offset = (uint64_t)bank - context[2 + me];
    auto dst = (bytes)(context[2 + peer] + offset) + me * rank_stride + token * size_row;
#endif
    to_ub(tx, partial + token * size_row, size_row);
    order<PIPE_MTE2, PIPE_MTE3>();
    to_gm(dst, tx, 1, size_row, size_row);
    return dst;
}
__aicore__ inline void publish(bytes dst, int epoch, int me, int token) {
#ifdef BOUND_LAYER_VIEWS
    auto notice = dst + 8 * size_row;
#endif
    order<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
#ifdef BOUND_LAYER_VIEWS
    st_dev((uint32_t)epoch, (remote)notice, 0);
#else
    st_dev((uint32_t)epoch, (remote)(dst + 8 * size_row), 0);
#endif
    dsb(DSB_DDR);
}

__aicore__ inline bool arrived(bytes bank, int token, int nranks, uint32_t epoch, int mine = -1) {
    auto start = get_sys_cnt();
    constexpr int Flag = stats + 256;
    for (;;) {
        copy_gm_to_ubuf_align_v2((row)Flag, bank + (token + 8) * size_row, 0, nranks, 4, 0, 0, false, 0,
                                 rank_stride, 32);
        order<PIPE_MTE2, PIPE_S>();
        auto flags = (volatile __ubuf__ uint32_t *)Flag;
        uint32_t wrong = 0;
        for (int i = 0; i < nranks; i++) {
            wrong |= flags[i * 8] ^ epoch;
        }
        if (!wrong)
            break;
        if (get_sys_cnt() - start > 10000000u)
            return false;
        order<PIPE_S, PIPE_MTE2>();
    }
    dsb(DSB_DDR);
    order<PIPE_S, PIPE_MTE2>(3);
    return true;
}
// Begin each independent MTE2 read as soon as its rank publishes. The
// local contribution can be loaded directly from the projection result.
__aicore__ inline bool fetch_ready(bytes partial, bytes bank, int token, int nranks, int rank, uint32_t epoch,
                                   int first, int width) {
    auto start = get_sys_cnt();
    for (int peer = 0; peer < nranks; ++peer) {
        auto src = bank + peer * rank_stride + token * size_row;
        if (peer == rank)
            src = partial + token * size_row;
        else {
            auto word = (remote)(src + 8 * size_row);
            while (ld_dev(word, 0) != epoch) {
                if (get_sys_cnt() - start > 10000000u)
                    return false;
            }
        }
        to_ub(received + peer * P * 2, src + first * 2, width * 2);
    }
    return true;
}
template <int World = 0>
__aicore__ inline void update(__ubuf__ bfloat16_t *values, __ubuf__ float *prev, __ubuf__ float *co,
                              __ubuf__ float *out, __ubuf__ bfloat16_t *reduced, __ubuf__ float *sums,
                              uint16_t nranks, uint16_t tiles) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        vector_f32 m0[4], m1[4], m2[4], m3[4];
#pragma unroll
        for (uint16_t i = 0; i < 4; i++) {
            vlds(m0[i], co, 16 + i, BRC_B32);
            vlds(m1[i], co, 20 + i, BRC_B32);
            vlds(m2[i], co, 24 + i, BRC_B32);
            vlds(m3[i], co, 28 + i, BRC_B32);
        }
        for (uint16_t t = 0; t < tiles; ++t) {
            vector_f32 norm2, hc2;
            vbr(norm2, 0.f);
            vbr(hc2, 0.f);
            for (uint16_t u = 0; u < 4; ++u) {
                int base = t * 256 + u * 64;
                vector_f32 total, combine, a, b, c, d;
                vbr(total, 0.f);
                vbr(combine, 0.f);
                for (uint16_t rank = 0; rank < (World ? World : nranks); ++rank) {
                    vector_bf16 part;
                    vector_f32 fp;
                    vlds(part, values, rank * P + base, UNPK_B16);
                    vcvt(fp, part, all, PART_EVEN);
                    vadd(total, total, fp, all, MODE_ZEROING);
                }
                vector_bf16 r;
                vcvt(r, total, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(total, r, all, PART_EVEN);
                vlds(a, prev, base, NORM);
                vlds(b, prev, base + P, NORM);
                vlds(c, prev, base + P * 2, NORM);
                vlds(d, prev, base + P * 3, NORM);
#pragma unroll
                for (uint16_t lane = 0; lane < 4; ++lane) {
                    vector_f32 x, m, s;
                    vector_f32 vpost, vpre;
                    vlds(vpost, co, lane, BRC_B32);
                    vlds(vpre, co, 32 + lane, BRC_B32);
                    vmul(x, total, vpost, all, MODE_ZEROING);
                    vmula(x, a, m0[lane], all);
                    vmula(x, b, m1[lane], all);
                    vmula(x, c, m2[lane], all);
                    vmula(x, d, m3[lane], all);
                    vsts(x, out, lane * P + base, NORM_B32, all);
                    vmul(m, x, vpre, all, MODE_ZEROING);
                    vadd(combine, combine, m, all, MODE_ZEROING);
                    vmul(s, x, x, all, MODE_ZEROING);
                    vadd(hc2, hc2, s, all, MODE_ZEROING);
                }
                vector_bf16 lower;
                vcvt(lower, combine, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(lower, reduced, base, PK_B32, all);
                vcvt(combine, lower, all, PART_EVEN);
                vmul(combine, combine, combine, all, MODE_ZEROING);
                vadd(norm2, norm2, combine, all, MODE_ZEROING);
            }
            vector_f32 n, h;
            vcadd(n, norm2, all, MODE_ZEROING);
            vcadd(h, hc2, all, MODE_ZEROING);
            vsts(n, sums, t * 16, ONEPT_B32, first);
            vsts(h, sums, t * 16 + 1, ONEPT_B32, first);
        }
    }
}
#if defined(MESH_RMS) || defined(STACK_ROW_MX)
// Included into fast::mesh after the row transport and HC fold.
// One AIV owns a 512- or 768-element part of one row. Retain its BF16
// collapse in UB. Exchange only the two FP32 partials per 256 columns.
constexpr int rms_g = 61440, rms_part = rms_g + P * 2, rms_bf = rms_part + 20 * 64;
constexpr int rms_code = rms_bf + P * 2, rms_y = rms_code + 3 * 128, rms_inv = rms_y + P;
static_assert(stats + 2048 < rms_g && rms_inv + 256 < 192 * 1024);

constexpr int rms_count = 23, rms_window = 11;

__aicore__ inline void finish_gate(int worker) {
    ffts_cross_core_sync(PIPE_MTE3, (12u << 8) | 1u);
    wait_flag_dev(PIPE_S, 12);
    if (worker >= 56)
        set_intra_block(PIPE_S, 5);
    order<PIPE_S, PIPE_MTE2>(4);
}

__aicore__ inline void map_row(__ubuf__ bfloat16_t *x, __ubuf__ bfloat16_t *gamma, __ubuf__ float *partial,
                               __ubuf__ bfloat16_t *out, row payload, __ubuf__ uint16_t *codes,
                               __ubuf__ float *inv, uint16_t tiles) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        auto first = pset_b32(PAT_VL1);
        vector_s32 row_ids, offset;
        vci(row_ids, 0, INC_ORDER);
        vshls(offset, row_ids, (uint16_t)4, all, MODE_ZEROING);
        MaskReg live;
        vcmps_lt(live, row_ids, 20, all);
        vector_f32 one, parts, v, lo, delta, tmp, origin, total, inverse, variance, blank;
        vbr(one, 1.f);
        vbr(parts, 20.f);
        vbr(blank, 1e10f);
        vsts(blank, inv, 16, NORM_B32, pset_b32(PAT_VL16));
        vgather2((vector_u32 &)v, (__ubuf__ uint32_t *)partial, (vector_u32 &)offset, live);
        vgather2((vector_u32 &)variance, (__ubuf__ uint32_t *)(partial + 1), (vector_u32 &)offset, live);
        vcmin(lo, v, live, MODE_ZEROING);
        vcadd(tmp, variance, live, MODE_ZEROING);
        vdup(origin, lo, all, POS_LOWEST, MODE_ZEROING);
        vsub(delta, v, origin, live, MODE_ZEROING);
        vmuls(variance, tmp, 1.f / (D * 4), first, MODE_ZEROING);
        vcadd(tmp, delta, live, MODE_ZEROING);
        vdup(total, tmp, all, POS_LOWEST, MODE_ZEROING);
        vmula(total, origin, parts, all);
        vadds(variance, variance, 1e-20f, first, MODE_ZEROING);
        vmuls(tmp, total, 1.f / D, all, MODE_ZEROING);
        vadds(tmp, tmp, 1e-20f, all, MODE_ZEROING);
        vdiv(variance, one, variance, first, MODE_ZEROING);
        vdiv(tmp, one, tmp, all, MODE_ZEROING);
        vsqrt(variance, variance, first, MODE_ZEROING);
        vsqrt(inverse, tmp, all, MODE_ZEROING);
        vsts(variance, inv, 0, ONEPT_B32, first);
        vector_s32 packed_rows;
        vbr(packed_rows, 0);
        for (uint16_t b = 0; b < tiles; b++) {
            for (uint16_t u = 0; u < 4; u++) {
                int i = b * 4 + u;
                vector_bf16 before, weight;
                vector_f32 value, w;
                vlds(before, x, i * 64, UNPK_B16);
                vlds(weight, gamma, i * 64, UNPK_B16);
                vcvt(value, before, all, PART_EVEN);
                vcvt(w, weight, all, PART_EVEN);
                vmul(value, value, inverse, all, MODE_ZEROING);
                vmul(value, value, w, all, MODE_ZEROING);
                vcvt(before, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(before, out, i * 64, PK_B32, all);
                vcvt(value, before, all, PART_EVEN);
                QUANT_AND_MAP(value, payload, i, i)
            }
        }
        vsts((vector_u16 &)packed_rows, codes, 0, PK_B32, pset_b32(PAT_VL16));
    }
}

// The preceding exchange leaves its own collapsed row and gamma in
// this lane's UB. The global reduction still uses the original 20 tiles.
// Only the private scale layout differs from the external PyPTO ABI.
template <bool Store> __aicore__ inline void normalize_row(args_t a, int worker, int rows) {
    const int token = worker / 8, lane = worker % 8;
    if (token >= rows)
        return;
    const int strip = lane < 4 ? 3 * lane : 2 * lane + 4;
    const int blocks = lane < 4 ? 3 : 2;
    const int width = blocks * 256, start = token * D + strip * 256;
    auto ctrl = get_ctrl();
    set_ctrl(sbitset1(ctrl, 60));
    to_ub(rms_part, (bytes)(arg<float>(a, 1) + token * 20 * 16), 20 * 64);
    order<PIPE_MTE2, PIPE_V>();
    map_row((__ubuf__ bfloat16_t *)collapsed, (__ubuf__ bfloat16_t *)rms_g, (__ubuf__ float *)rms_part,
            (__ubuf__ bfloat16_t *)rms_bf, (row)rms_y, (__ubuf__ uint16_t *)rms_code,
            (__ubuf__ float *)rms_inv, blocks);
    order<PIPE_V, PIPE_MTE3>();
    if constexpr (Store)
        to_gm((bytes)(arg<bfloat16_t>(a, 3) + start), rms_bf, 1, width * 2, width * 2);
    to_gm(arg(a, 4) + start, rms_y, 1, width, width);
    to_gm(arg(a, 5) + start / 32, rms_code, 1, width / 32, width / 32);
    if (!lane)
        to_gm((bytes)(arg<float>(a, 6) + token), rms_inv, 1, 4, 4);
    if (worker == 1)
        to_gm((bytes)(arg<float>(a, 6) + rows), rms_inv + 64, 1, (16 - rows) * 4, (16 - rows) * 4);
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
#endif
#ifdef STACK_LOCAL_FOLD
__aicore__ inline void begin_fold(args_t args, int worker) {
    const int token = worker / 8, lane = worker % 8;
    if (token >= (int)args[11])
        return;
    static_assert(pre + 16 < 32768 && residual > size_row);
    const int start = (lane < 4 ? lane * 3 : lane * 2 + 4) * 256;
    const int width = (lane < 4 ? 3 : 2) * 256;
    const int pos = token * 4 * D + start;
    copy_gm_to_ubuf_align_v2((row)residual, (bytes)(arg<float>(args, 1) + pos), 0, 4, width * 4, 0, 0, false,
                             0, D * 4, P * 4);
    to_ub(post, (bytes)(arg<float>(args, 2) + token * 4), 16);
    to_ub(mix, (bytes)(arg<float>(args, 3) + token * 16), 64);
    to_ub(pre, (bytes)(arg<float>(args, 4) + token * 4), 16);
}
#endif
#ifdef STACK_ROW_MX
__aicore__ inline void kernel(args_t args, bool primed, args_t following, bool from_cube = false) {
#else
__aicore__ inline void kernel(args_t args, bool primed = false) {
#endif
#ifdef MESH_FRONT
    int worker = get_block_idx(args) * 2 + get_sub_block_id(args);
    int token = worker / 8, lane = worker % 8;
#else
    int worker = get_block_idx(args), token = worker / 8, lane = worker % 8;
#endif
    int rank = (int)args[9], epoch = (int)args[10], nrows = (int)args[11];
#ifdef BOUND_LAYER_VIEWS
    constexpr int size = 8;
#else
    int size = (int)args[12];
#endif
    if (token >= nrows)
        return;
    auto ctx = (__gm__ uint64_t *)args[14];
    int page = (epoch - 1) & 1;
    constexpr int window_index = 5;
    auto bank = (bytes)arg<bfloat16_t>(args, window_index) + page * size * rank_stride;
    int peer = lane - 8 + size;
    auto partial = (bytes)arg<bfloat16_t>(args, 0);
#ifdef STACK_MESH_TRACE
    auto probe = (remote)args[23];
    observe(probe, 0);
#endif
    auto dest = (bytes)0;
    bool remote_service = peer >= 0;
#ifdef PULL_LOCAL
    const bool pull = primed;
    if (pull) {
        // WO_B or W2 wrote its TP contribution into the local receive
        // window before the producer barrier. Issue only a notification.
        if (!from_cube) {
            auto dst = (bytes)args[15 + peer] + (token + 8) * size_row;
            *(__ubuf__ uint32_t *)(stats + 1024) = epoch;
            order<PIPE_S, PIPE_MTE3>(5);
            to_gm(dst, stats + 1024, 1, 4, 4);
            order<PIPE_MTE3, PIPE_S>(6);
            dsb(DSB_DDR);
        }
        remote_service = false;
    }
#endif
    if (remote_service) {
        dest = send_payload(partial, bank, token, epoch, rank, peer, ctx
#ifdef BOUND_LAYER_VIEWS
                            ,
                            args
#endif
        );
        publish(dest, epoch, rank, token);
    }
#if defined(STACK_MESH_TRACE) && !defined(MESH_OVERLAP)
    // The TP8 read path has a publisher on every active lane. Avoid a
    // liveness branch on the profiling pointer and peer in every layer.
    observe(probe, 1);
#endif
    const int blocks = lane < 4 ? 3 : 2;
    const int strip = lane < 4 ? lane * 3 : lane * 2 + 4;
    const int start = strip * 256, width = blocks * 256;
    const int pos = token * 4 * D + start;
#ifdef STACK_LOCAL_FOLD
    if (!primed)
        begin_fold(args, worker);
#else
    copy_gm_to_ubuf_align_v2((row)residual, (bytes)(arg<float>(args, 1) + pos), 0, 4, width * 4, 0, 0, false,
                             0, D * 4, P * 4);
    to_ub(post, (bytes)(arg<float>(args, 2) + token * 4), 16);
    to_ub(mix, (bytes)(arg<float>(args, 3) + token * 16), 64);
    to_ub(pre, (bytes)(arg<float>(args, 4) + token * 4), 16);
#endif
#ifdef STACK_ROW_MX
    if (following)
        to_ub(rms_g, (bytes)(arg<bfloat16_t>(following, 2) + start), width * 2);
#endif
    bool ok = arrived(bank, token, size, epoch, rank);
    if (!ok) {
        st_dev(0x7fc00000u, (remote)(arg<float>(args, window_index + 1) + pos), 0);
        pipe_barrier(PIPE_ALL);
        return;
    }
#ifdef STACK_MESH_TRACE
    {
        observe(probe, 2);
        observe(probe, 3);
    }
    observe(probe, 4);
#endif
#ifdef PULL_LOCAL
    if (pull) {
        // Distribute the requests across the links. Land each segment
        // in rank order for the original FP32 fold and BF16 rounding.
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int from = (j + rank + lane) & 7;
            auto source = (bytes)args[15 + from] + (from - rank) * rank_stride;
            to_ub(received + from * P * 2, source + token * size_row + start * 2, width * 2);
        }
    } else
#endif
        copy_gm_to_ubuf_align_v2((row)received, bank + token * size_row + 2 * start, 0, size, width * 2, 0, 0,
                                 false, 0, rank_stride, P * 2);
#ifdef STACK_MESH_TRACE
    if (probe)
        order<PIPE_MTE2, PIPE_S>(7);
    observe(probe, 5);
#endif
    order<PIPE_MTE2, PIPE_V>();
    update((__ubuf__ bfloat16_t *)received, (__ubuf__ float *)residual, (__ubuf__ float *)coeff,
           (__ubuf__ float *)folded, (__ubuf__ bfloat16_t *)collapsed, (__ubuf__ float *)stats, size, blocks);
#ifdef STACK_MESH_TRACE
    if (probe)
        order<PIPE_V, PIPE_S>(7);
    observe(probe, 6);
#endif
    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_gm_align_v2((bytes)(arg<float>(args, 6) + pos), (row)folded, 0, 4, width * 4, 0, D * 4,
                             P * 4);
    if (args[13]) {
#ifdef STACK_ROW_MX
        if (!following)
#endif
            to_gm((bytes)(arg<bfloat16_t>(args, 7) + token * D + start), collapsed, 1, width * 2, width * 2);
        copy_ubuf_to_gm_align_v2((bytes)(arg<float>(args, 8) + (token * 20 + strip) * 16), (row)stats, 0,
                                 blocks, 8, 0, 64, 64);
    }
    pipe_barrier(PIPE_ALL);
#ifdef STACK_MESH_TRACE
    if (probe) {
        order<PIPE_MTE3, PIPE_S>(7);
        observe(probe, 7);
        save_observations(probe, worker);
    }
#endif
}
#endif
} // namespace fast::mesh
#ifndef MESH_LIBRARY
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    fast::mesh::kernel(args);
#endif
}
#endif
