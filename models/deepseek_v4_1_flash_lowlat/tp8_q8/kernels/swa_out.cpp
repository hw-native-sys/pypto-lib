// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Window-only layers 0 and 1. A cube and two vectors own each
// token. Sixteen independent cubes prefetch the first O projection.
#define SWA_STAGE
#define AO_OVERLAP_B
#define AO_PV128
#define AO_QK_PAIR
#define WINDOW_PAGES
#include "spark_out.hpp"

namespace fast::swa {
using namespace fast::online;
#ifdef __DAV_CUBE__
__aicore__ inline void window(args_t a, int token) {
    static_assert(W + 4096 <= dense::StageB);
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)Q, arg<uint16_t>(a, 0) + token * 4096, 0, 1024, 0, 8,
                                512, 0, false);
    order<PIPE_MTE2, PIPE_MTE1>();
    load_cbuf_to_ca((__ca__ uint16_t *)0, (__cbuf__ uint16_t *)Q, 0, 0, 1, 32, 1, 1, false);
    qk<0, true>();
    pv<0>();
    take<PIPE_MTE1, PIPE_MTE2>(0);
    take<PIPE_M, PIPE_MTE1>(0);
    take<PIPE_M, PIPE_MTE1>(1);
}
#else
__aicore__ inline void window(args_t a, int token, int lane) {
    constexpr int Cos = 196608, Sin = Cos + 128, Codes = Sin + 128;
    auto idx = arg<int32_t>(a, 2) + token * 128;
    to_ub(Ids, (bytes)idx, 512);
    prefix::read_window<Raw>(arg(a, 1), idx + 64 * lane);
    order<PIPE_MTE2, PIPE_V>();
    attn::decode<false, 64>((row)Raw, (__ubuf__ uint16_t *)Temp, (__ubuf__ int32_t *)Ids + 64 * lane);
    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_cbuf((block)(uint64_t)(lane * 2048), (row)Temp, 0, 32, 64, 1, 64);
    set_intra_block(PIPE_MTE3, 0);
    to_ub(Sink, (bytes)(arg<float>(a, 3) + lane * 4), 16);
    to_ub(Cos, (bytes)(arg<float>(a, 4) + token * 32), 128);
    to_ub(Sin, (bytes)(arg<float>(a, 5) + token * 32), 128);
    order<PIPE_MTE2, PIPE_V>();
    prepare<0>(lane);
    wait_intra_block(PIPE_V, 11);
    spark::complete((__ubuf__ float *)Value, (__ubuf__ float *)Stats, (__ubuf__ uint32_t *)Cos,
                    (__ubuf__ uint32_t *)Sin, (row)Out, (__ubuf__ uint16_t *)Codes, (__ubuf__ float *)Sink);
    order<PIPE_V, PIPE_MTE3>();
    to_gm(arg(a, 10) + (2 * token + lane) * 2048, Out, 1, 2048, 2048);
    to_gm(arg(a, 11) + (2 * token + lane) * 64, Codes, 1, 64, 64);
}
#endif
} // namespace fast::swa
#if defined(SWA_ENTRY) && defined(__DAV_VEC__)
// The first target window uses spare Vector lanes for the Engram
// exchange. Its HC record ends with the flags, local projection,
// peer window, gathered rows and communication context.
namespace fast::ngram {
constexpr int Width = 3200 * sizeof(bfloat16_t), Bytes = 16 * Width;
constexpr int Stripes = 4, Stripe = Bytes / Stripes, Buffer = 65536;
static_assert(Buffer + Stripe <= 192 * 1024);

__aicore__ inline bool first(args_t exchange) {
    // The first two WO_B exchanges use epochs 2 and 4.
    return exchange[10] == 2;
}

__aicore__ inline bytes address(bytes base, args_t h, int rank, int peer) {
    auto context = (__gm__ uint64_t *)h[11];
    return (bytes)((uint64_t)base - context[2 + rank] + context[2 + peer]);
}

__aicore__ inline void stage(args_t h, int worker) {
    // While the latent projection is in flight, its FIX output uses
    // the bottom of UB. Hold this independent read above it.
    const int offset = (worker - 28) / 7 * Stripe;
    to_ub(Buffer, arg(h, 8) + offset, Stripe);
}

__aicore__ inline void send(args_t h, int worker) {
    if (worker >= 28 + 7 * Stripes)
        return;
    const int rank = int(h[FrameSlots + 9]), id = worker - 28;
    const int peer = (rank + 1 + id % 7) & 7;
    const int offset = id / 7 * Stripe;
    auto dst = address(arg(h, 9) + rank * Bytes + offset, h, rank, peer);
    order<PIPE_MTE2, PIPE_MTE3>(7);
    to_gm(dst, Buffer, 1, Stripe, Stripe);
    order<PIPE_MTE3, PIPE_S>(7);
    dsb(DSB_DDR);
}

__aicore__ inline void notify(args_t h, int which) {
    const int rank = int(h[FrameSlots + 9]), peer = (rank + which + 1) & 7;
    auto flag = (__gm__ uint32_t *)address(arg(h, 7), h, rank, peer);
    order<PIPE_MTE2, PIPE_S>(7);
    st_dev(1u, flag + rank, 0);
    dsb(DSB_DDR);
}

__aicore__ inline void collect(args_t h, int lane) {
    const int rank = int(h[FrameSlots + 9]), peer = lane & 7;
    auto flags = arg<uint32_t>(h, 7);
    auto src = peer == rank ? arg(h, 8) : arg(h, 9) + peer * Bytes;
    if (peer != rank) {
        auto start = get_sys_cnt();
        while (!ld_dev(flags + peer, 0)) {
            if (get_sys_cnt() - start > 10000000u) {
                // No peer writes our own flag. The final replica
                // vote checks it before clearing the signal array.
                st_dev(0x80000000u, flags + rank, 0);
                dsb(DSB_DDR);
                return;
            }
        }
        order<PIPE_S, PIPE_MTE2>(7);
    }
    const int half = lane >> 3;
    to_ub(0, src + half * (Bytes / 2), Bytes / 2);
    order<PIPE_MTE2, PIPE_MTE3>(7);
    to_gm(arg(h, 10) + (half * 64 + peer) * Width, 0, 8, Width, 8 * Width);
}
} // namespace fast::ngram
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    using namespace fast;
    const int tile = get_block_idx(a);
    auto ctrl = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(ctrl, 51));
    if (tile < 16) {
        to_l1(ao::Sw, arg(a, 7) + tile * 8192, 8192);
        to_l1(ao::Weight, arg(a, 6) + tile * 262144, 262144, 6);
    }
    dense::cache_b(arg(a, 8), arg(a, 9), tile);
    if (tile >= 16 && tile < 24)
        swa::window(a, tile - 16);
    recv2<PIPE_S>(4);
    if (tile < 16)
        ao::first(a);
    ffts_cross_core_sync(PIPE_FIX, (12u << 8) | 1u);
    wait_flag_dev(PIPE_S, 12);
    dense::project_b(arg(a, 12), arg(a, 13));
#ifdef SWA_ENTRY
    give_result<160, 8>(down::Total, 0);
    send2<PIPE_FIX>(5);
#else
    dense::store<5120, 160>(arg<bfloat16_t>(a, 14), tile);
#endif
#else
    int lane = get_sub_block_id(a);
    set_ctrl(sbitset1(ctrl, 60));
    if (tile >= 16 && tile < 24)
        swa::window(a, tile - 16, lane);
#ifdef SWA_ENTRY
    else if (tile >= 24 && ngram::first(a + 3 * FrameSlots))
        ngram::collect(a + 2 * FrameSlots, (tile - 24) * 2 + lane);
#endif
    ffts_cross_core_sync(PIPE_MTE3, (10u << 8) | 1u);
    wait_flag_dev(PIPE_S, 10);
    set_intra_block(PIPE_S, 4);
    if (tile < 16) {
        wait_intra_block(PIPE_V, 1);
        dense::requant((__ubuf__ float *)dense::Result, (row)dense::Out, (__ubuf__ uint16_t *)dense::Stat);
        order<PIPE_V, PIPE_MTE3>();
        to_gm(arg(a, 12) + lane * 4096 + tile * 64, dense::Out, 4, 64, 1024);
        to_gm(arg(a, 13) + tile * 32 + lane * 8, dense::Stat, 1, 8, 8);
        set_intra_block(PIPE_MTE3, 2);
    }
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
