// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// L1 weight panels arrive while the vector side is producing RMSNorm,
// rotary position features, or a residual. The AIC reads each activation
// only after receiving acknowledgements from both of its sibling lanes.
namespace fast::stacked {
#ifdef __DAV_CUBE__
// E8M0 pairs are consecutive per token in GM. DN2NZ transposes the
// eight rows in flight, producing the unchanged MX tiles in L1.
__aicore__ inline void read_row_scales(int dst, bytes src) {
    constexpr int Pairs = 5120 / 64;
    set_mte2_nz_para((uint64_t(Pairs) << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_dn2nz((__cbuf__ uint16_t *)(uint64_t)dst, (__gm__ uint16_t *)src, 0, Pairs * 2, 0,
                                Pairs, 8, 0, false);
}
template <int K, int N, int Step, int Token, bool TileFromGate = false>
__aicore__ inline void panel(bytes x, bytes sx, bytes w, bytes sw, int tile, bool ready = false,
                             args_t attention = nullptr) {
    constexpr int X = 0, Sx = K * 16, Sw = Sx + K / 2, Weight = Sw + K * N / 32;
    static_assert(Weight + K * N <= 512 * 1024 && N * Step <= 32768 && K % Step == 0);
    SetLoop3Para();
    if (!ready) {
        to_l1(Sw, sw + tile * (K * N / 32), K * N / 32);
        to_l1(Weight, w + tile * K * N, K * N, 6);
    }
    recv2<PIPE_MTE2>(Token);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)X, x, 0, K, 0, 8, K, 0, false);
    // The single-layer entries 37..39 start at up_hc with a column
    // layout. All same-launch continuations use the row layout.
    if constexpr (K == 5120) {
        if (ready || TileFromGate)
            read_row_scales(Sx, sx);
        else
            to_l1(Sx, sx, K / 2);
    } else
        to_l1(Sx, sx, K / 2);
    order<PIPE_MTE2, PIPE_MTE1>();
    // A later launch of this DMA avoids putting the entire compressed
    // packet on the critical path of the Q_B activation read. It must
    // still retire before Q_B publishes the rotated queries.
    if constexpr (K == 1280) {
        static_assert(N == 128 && Weight + K * N <= online::BankStride);
        to_l1(online::BankStride, (bytes)(arg<uint16_t>(attention, 2) + tile * 65536), online::Bank);
    }
    for (int i = 0; i < K / Step; ++i) {
        int p = i & 1;
        int a = p * Step * 16, b = p * Step * N;
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        a_panel<Step>(a, X + i * Step * 16, Sx + i * (Step / 2));
        load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)Weight, i * (Step / 16), 0,
                        Step / 16, N / 32, K / 16, N / 16, true);
        load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)Sw, 0, i * (Step / 64), N / 16, Step / 64, K / 64,
                           Step / 64);
        order<PIPE_MTE1, PIPE_M>(p);
        dot<Step, N>(0, a, b, !i);
        if (i + 2 < K / Step)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
}

// The previous FFN's cube work has drained. L1 belongs to the next
// layer while the old vector cohort still rounds W2 and performs TP.
__aicore__ inline void next_panel(args_t qkv, args_t hc, int group) {
    SetLoop3Para();
    if (group < 28) {
        constexpr int K = 5120, N = 64, Sw = K * 16 + K / 2, Weight = Sw + N * K / 32;
        bool q = group < 20;
        int tile = q ? group : group - 20;
        to_l1(Sw, arg(qkv, q ? 3 : 5) + tile * (K * N / 32), K * N / 32);
        to_l1(Weight, arg(qkv, q ? 2 : 4) + tile * K * N, K * N, 6);
    } else {
        auto w = arg<uint32_t>(hc, 1) + (group - 28) * early_hc::K;
#pragma unroll
        for (int i = 0; i < early_hc::NW; ++i)
            early_hc::load_w(w, i);
    }
}

template <int Experts = 384> __aicore__ inline void gate(args_t a, int tile) {
    static_assert(Experts == 384 || Experts == 128);
    constexpr int N = 32, K = 5120, Step = 512, B = K * 16 * 2;
    SetLoop3Para();
    set_mte2_nz_para((32ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)B, arg<uint16_t>(a, 1) + tile * K * N, 0, K * 2, 0, N, K,
                                0, false);
    recv2<PIPE_MTE2>(6);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)0, arg<uint16_t>(a, 0), 0, K * 2, 0, 8, K, 0, false);
    order<PIPE_MTE2, PIPE_MTE1>();
    for (int i = 0; i < K / Step; ++i) {
        int p = i & 1;
        auto x = (__ca__ uint16_t *)(uint64_t)(p * 16 * Step * 2);
        auto w = (__cb__ uint16_t *)(uint64_t)(p * N * Step * 2);
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        load_cbuf_to_ca(x, (__cbuf__ uint16_t *)0, 0, i * 32, 1, 32, 1, 1, false);
        load_cbuf_to_cb(w, (__cbuf__ uint16_t *)B, 0, i * 32, 2, 32, 2, 2, false);
        order<PIPE_MTE1, PIPE_M>(p);
        mad((__cc__ float *)0, (__ca__ bfloat16_t *)x, (__cb__ bfloat16_t *)w, 16, Step, N, 0, false, false,
            i == 0);
        if (i + 2 < K / Step)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
    constexpr uint64_t shape = (uint64_t(Experts) << 32) | (8ULL << 16) | (32ULL << 4);
    copy_matrix_cc_to_gm(arg<float>(a, 2) + tile * N, (__cc__ float *)0, shape, (1ULL << 43) | 16);
}

__aicore__ inline void common(args_t a, int id) {
    const int side = id & 1;
    auto weight = arg(a, 2 + side * 2), scale = arg(a, 3 + side * 2);
    auto output = arg<bfloat16_t>(a, 6 + side);
    if (id < 2) {
        panel<5120, 64, 512, 6, true>(arg(a, 0), arg(a, 1), weight, scale, 0);
        dense::store<320, 64>(output, 0);
    } else {
        int tile = id / 2 + 1;
        panel<5120, 32, 640, 6, true>(arg(a, 0), arg(a, 1), weight, scale, tile);
        dense::store<320, 32>(output, tile);
    }
}
#endif
} // namespace fast::stacked
