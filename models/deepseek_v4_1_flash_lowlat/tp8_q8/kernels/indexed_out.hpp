// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Eight layers update the 512 selected keys before attention. Produce
// their Q_B tile on Cube while the two siblings read and convert the
// selected FP4 rows, then use the resident keys for both QK and PV.
// A second copy into the persistent selection packet feeds later layers.
#ifndef STACK_SELECTED
#define INDEX_FRONT
#define WINDOW_PAGES
#define STACK_WINDOW_AHEAD
#define STACK_CACHED_KEYS
#define AO_PV128
#define AO_HEAD_FOLD
#define kernel_entry inline selected_attention
#include "attn_out.hpp"
#undef kernel_entry
#endif

namespace fast::indexed {
__aicore__ inline bytes input(args_t a, int i) {
#ifdef STACK_SELECTED
    // Descriptor 3 holds the five inputs specific to refresh layers.
    // Descriptor 5 uses the same attention view as all subsequent layers.
    return arg(a - 2 * FrameSlots, i);
#else
    return arg(a, 19 + i);
#endif
}
#ifdef __DAV_CUBE__
__aicore__ inline void query(args_t a, int tile) {
    constexpr int K = 1280, N = 128, Step = 256;
    constexpr int X = 0, Sx = K * 16, Sw = Sx + K / 2, Weight = Sw + K * N / 32;
    static_assert(Weight + K * N < online::BankStride);
#ifdef STACK_INDEXED_ENTRY
    static_assert(Weight + K * N <= online::WindowBank);
#endif
    SetLoop3Para();
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)X, input(a, 1), 0, K, 0, 8, K, 0, false);
    to_l1(Sx, input(a, 2), K / 2);
    to_l1(Sw, input(a, 4) + tile * (K * N / 32), K * N / 32);
    to_l1(Weight, input(a, 3) + tile * K * N, K * N, 6);
    order<PIPE_MTE2, PIPE_MTE1>();
    a_packets<Step, K / Step>(0, X, Sx);
#pragma unroll
    for (int k = 0; k < K / Step; ++k) {
        const int p = k & 1, b = p * Step * N;
        if (k >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)Weight, k * (Step / 16), 0,
                        Step / 16, N / 32, K / 16, N / 16, true);
        load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)Sw, 0, k * (Step / 64), N / 16, Step / 64, K / 64,
                           Step / 64);
        order<PIPE_MTE1, PIPE_M>(p);
        dot<Step, N>(0, k * Step * 16, b, k == 0);
        if (k + 2 < K / Step)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
    give_result<N, 8>(dense::Result, 0);
    send2<PIPE_FIX>(1);
    recv2<PIPE_S>(3);
}
#else
__aicore__ inline void stage(args_t a, int tile, int lane) {
    using namespace online;
    // The two temporaries stay separate until the block-wide rotation
    // barrier. Afterwards the low one is live only for the packet DMA.
    constexpr int Local = 112 * 1024, RawC = 180 * 1024, RawW = 201 * 1024;
    static_assert(Temp + 65 * 1024 <= Local && Local + 65 * 1024 <= RawC && RawC + 64 * 320 <= RawW &&
                  RawW + 64 * 544 <= 240 * 1024);
    const int token = tile / 4;
    const bool window = (tile & 3) == 3;
    auto ci = arg<int32_t>(a, 4) + tile * 128;
    to_ub(Ids + 512, (bytes)ci, 512);
    attn::collect<64, 320>(input(a, 0), ci + 64 * lane, RawC);
    order<PIPE_MTE2, PIPE_V>();
    if (window) {
        auto wi = arg<int32_t>(a, 3) + token * 128;
        to_ub(Ids, (bytes)wi, 512);
        prefix::read_window<RawW>(arg(a, 1), wi + lane * 64);
        to_ub(dense::Cos, (bytes)(arg<float>(a, 6) + lane * 128), 512);
        to_ub(dense::Sin, (bytes)(arg<float>(a, 7) + lane * 128), 512);
    }
    attn::decode<true, 64>((row)RawC, (__ubuf__ uint16_t *)Temp, (__ubuf__ int32_t *)(Ids + 512) + lane * 64);
    order<PIPE_V, PIPE_MTE3>();
    copy_ubuf_to_cbuf((block)(uint64_t)(BankStride + lane * 2048), (row)Temp, 0, 32, 64, 1, 64);
    if (window) {
        order<PIPE_MTE2, PIPE_V>();
        attn::decode<false, 64>((row)RawW, (__ubuf__ uint16_t *)Local, (__ubuf__ int32_t *)Ids + lane * 64);
#ifdef STACK_INDEXED_ENTRY
        order<PIPE_V, PIPE_MTE3>(1);
        copy_ubuf_to_cbuf((block)(uint64_t)(WindowBank + lane * 2048), (row)Local, 0, 32, 64, 1, 64);
#endif
    }
    wait_intra_block(PIPE_V, 1);
    if (window) {
#ifndef STACK_INDEXED_ENTRY
        // Other entries reuse the projection storage after its last read.
        order<PIPE_V, PIPE_MTE3>(1);
        copy_ubuf_to_cbuf((block)(uint64_t)(lane * 2048), (row)Local, 0, 32, 64, 1, 64);
#endif
        dense::query<true>((__ubuf__ float *)dense::Result, (__ubuf__ uint16_t *)dense::Out,
                           (__ubuf__ float *)dense::Cos, (__ubuf__ float *)dense::Sin);
    } else {
        dense::query<false>((__ubuf__ float *)dense::Result, (__ubuf__ uint16_t *)dense::Out,
                            (__ubuf__ float *)dense::Cos, (__ubuf__ float *)dense::Sin);
    }
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<bfloat16_t>(a, 0) + lane * 4 * 4096 + tile * 128), dense::Out, 4, 256, 8192);
    ffts_cross_core_sync(PIPE_MTE3, (4u << 8) | 1u);
    wait_flag_dev(PIPE_S, 4);
    set_intra_block(PIPE_S, 3);
    auto dest = (bytes)(arg<uint16_t>(a, 2) + tile * 65536 + lane * 1024);
    copy_ubuf_to_gm_align_v2(dest, (row)Temp, 0, 32, 2048, 0, 4096, 2080);
}
#endif
} // namespace fast::indexed
#ifndef STACK_SELECTED
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    const int tile = get_block_idx(a);
    const auto saved = get_ctrl();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(saved, 51));
    fast::indexed::query(a, tile);
#else
    set_ctrl(sbitset1(saved, 60));
    fast::indexed::stage(a, tile, get_sub_block_id(a));
#endif
    selected_attention(a);
    set_ctrl(saved);
}
#endif
