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
    dense::store<5120, 160>(arg<bfloat16_t>(a, 14), tile);
#else
    int lane = get_sub_block_id(a);
    set_ctrl(sbitset1(ctrl, 60));
    if (tile >= 16 && tile < 24)
        swa::window(a, tile - 16, lane);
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
