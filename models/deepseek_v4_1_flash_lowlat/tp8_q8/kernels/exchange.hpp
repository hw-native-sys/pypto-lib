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
    order<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    st_dev((uint32_t)epoch, (remote)(dst + 8 * size_row), 0);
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
#include "mesh_rms.hpp"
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
__aicore__ inline void kernel(args_t args, bool primed = false
#ifdef STACK_ROW_MX
                              ,
                              args_t following = nullptr
#endif
) {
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
    if (primed) {
        // WO_B or W2 wrote its TP contribution into the local receive
        // window before the producer barrier. Issue only a notification.
        auto dst = (bytes)args[15 + peer] + (token + 8) * size_row;
        *(__ubuf__ uint32_t *)(stats + 1024) = epoch;
        order<PIPE_S, PIPE_MTE3>(5);
        to_gm(dst, stats + 1024, 1, 4, 4);
        order<PIPE_MTE3, PIPE_S>(6);
        dsb(DSB_DDR);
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
#ifdef STACK_MESH_TRACE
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
    observe(probe, 2);
    observe(probe, 3);
    observe(probe, 4);
#endif
#ifdef PULL_LOCAL
    if (primed) {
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
