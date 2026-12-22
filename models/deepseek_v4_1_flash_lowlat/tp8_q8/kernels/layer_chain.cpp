// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// A 32-cluster launch runs one or more layers without returning to
// the scheduler. The first two sliding windows and the draft chain
// start with quantization. The indexed entries start with selected KV.
#define STATIC_LAYER_FRAME
#define BOUND_LAYER_VIEWS
#define STACK_MESH_TRACE
#define STACK_DETAIL_CLOCKS

// Both WO_B and W2 use tagged tiles for the rank-ordered sum.
#define STACK_LOCAL_FOLD
#define STACK_SHORT_RMS

// The first two layers have a single sliding window. All other
// entries share the same query and attention code with two banks.
#ifndef SWA_ENTRY
#define AO_HEAD_FOLD
#define STACK_CACHED_KEYS
#define AO_DENOM_AHEAD
#define AO_PV_LEAD
#define AO_EAGER_A
#define AO_DEFER_B
#define AO_TRIG_AHEAD
#define AO_STAGE_A
#define STACK_DRAFT_CHAIN
#endif
#define AO_PV128
#define WINDOW_PAGES
#define STACK_WINDOW_AHEAD
#if !defined(SWA_ENTRY) && !defined(DRAFT_ENTRY)
#define STACK_INDEXED_ENTRY
#endif

// During compaction, start the guaranteed W13 prefix. The two Vector
// siblings retire pairs of results from the six-stage W2 ring in order.
#define W13_HEAD_START
#ifdef __DAV_CUBE__
#define W13_SEGMENTS
#endif
#define W2_ROW_INPUT
#define PAIR_RETIRE
#define PREFETCH_W2_AT_TAIL
#define STACK_UP_READY

#define W2_WAVE_RELEASE
#define W13_PACK_K
#define OWNER_OUTPUT
#define OWNER_RAW_DATA
#define OWNER_EPILOGUE
#define STACK_INDEX_WEIGHT
#define W13_CURSOR
#define W2_CURSOR
#define W2_SEED_PAIR
#define AO_QK_PAIR
#define W2_STAGE_SHARED
#define STACK_OPEN_SHARED
#define W13_EARLY_SCALES
#define W13_KEEP_A
#define OVERLAP_SCALES
#define STACK_SELECTED
#define STACK_INDEX_BRIDGE
#define STACK_CAPTURE
#define kernel_entry inline stack_expert
#include "routed_expert.hpp"
#undef kernel_entry
#ifdef SWA_ENTRY
#define kernel_entry inline stack_window
#include "swa_out.cpp"
#undef kernel_entry
#else
#define kernel_entry inline stack_attention
#include "attn_out.hpp"
#undef kernel_entry
#include "spark_out.hpp"
#include "indexed_out.hpp"
#endif
#define kernel_entry inline stack_hc
#include "mix_whole.hpp"
#undef kernel_entry
#include "kv_live.hpp"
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

#if !defined(SWA_ENTRY) && !defined(DRAFT_ENTRY)
// Keep the leading K strip in unused L1. Its last L0B read releases
// the overlapping packet of selected keys. The remaining K strip and
// scales reuse areas of the previous projection above the new X.
constexpr int QueryK = 1280, QueryWidth = 128, HeadK = 512, TailK = QueryK - HeadK;
constexpr int FirstQB = 512 * 1024 - HeadK * QueryWidth;
constexpr int TailQB = 5120 * 16 + 5120 / 2 + 5120 * 64 / 32;
constexpr int ScaleQB = QueryK * 16 + QueryK / 2;
static_assert(TailQB + 5120 * 64 <= FirstQB);
static_assert(TailQB + TailK * QueryWidth <= online::WindowBank);
static_assert(ScaleQB + QueryK * 4 <= TailQB && HeadK == 2 * 256);
static_assert(online::BankStride + online::Bank == 512 * 1024);

template <bool First> __aicore__ inline void read_query(args_t q, int group) {
    constexpr int rows = First ? HeadK : TailK;
    auto src = arg(q, 2) + QueryK * QueryWidth * group + (First ? 0 : HeadK * 32);
    copy_gm_to_cbuf_align_v2((block)(uint64_t)(First ? FirstQB : TailQB), src, 0, 4, rows * 32, 0, 0,
                             false, 6, QueryK * 32, rows * 32);
}
__aicore__ inline void read_query_scale(args_t q, int group) {
    to_l1(ScaleQB, arg(q, 3) + group * (QueryK * 4), QueryK * 4);
}
template <bool First> __aicore__ inline void weight_b(int i, int b) {
    constexpr int rows = First ? HeadK : TailK;
    const int n = First ? i : i - HeadK / 256;
    load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)(uint64_t)(First ? FirstQB : TailQB),
                    n * 16, 0, 16, 4, rows / 16, 8, true);
    load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)ScaleQB, 0, i * 4, 8, 4, QueryK / 64, 4);
}
__aicore__ inline void staged_query(args_t q, int group, args_t attn) {
    SetLoop3Para();
    read_query_scale(q, group);
    read_query<false>(q, group);
    order<PIPE_MTE2, PIPE_MTE1>(5);
    weight_b<true>(0, 0);
    weight_b<true>(1, 32768);
    recv2<PIPE_MTE2>(4);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)0, arg(q, 0), 0, QueryK, 0, 8, QueryK, 0, false);
    to_l1(QueryK * 16, arg(q, 1), QueryK / 2);
    order<PIPE_MTE2, PIPE_MTE1>();

    // Both leading K256 panels now reside in L0B. Their L1 bytes
    // can receive the selected keys while the five MADs run.
    order<PIPE_MTE1, PIPE_MTE2>(6);
    to_l1(online::BankStride, (bytes)(arg<uint16_t>(attn, 2) + group * (online::Bank / 2)), online::Bank);
    for (int i = 0; i < QueryK / 256; ++i) {
        int p = i & 1, a = p * 4096, b = p * 32768;
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        a_panel<256>(a, i * 4096, QueryK * 16 + i * 128);
        if (i >= 2)
            weight_b<false>(i, b);
        order<PIPE_MTE1, PIPE_M>(p);
        dot<256, 128>(0, a, b, !i);
        if (i + 2 < QueryK / 256)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
}
#endif

template <int K, int N, int Step> __aicore__ inline void load_weight(int i, int b) {
    constexpr int Sw = K * 16 + K / 2, Weight = Sw + K * N / 32;
    load_cbuf_to_cb((__cb__ int8_t *)(uint64_t)b, (__cbuf__ int8_t *)Weight, i * (Step / 16), 0, Step / 16,
                    N / 32, K / 16, N / 16, true);
    load_cbuf_to_cb_mx(b / 16, (__cbuf__ void *)Sw, 0, i * (Step / 64), N / 16, Step / 64, K / 64, Step / 64);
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
    // Q_A, KV and both shared expert projections can fill L0B from
    // their own weights while waiting for the normalized rows.
    constexpr bool Ahead = K == 5120;
    if constexpr (Ahead) {
        static_assert(K / Step >= 2 && 2 * N * Step <= 65536);
        order<PIPE_MTE2, PIPE_MTE1>(5);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            load_weight<K, N, Step>(i, i * Step * N);
    }
    recv2<PIPE_MTE2>(Token);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)X, x, 0, K, 0, 8, K, 0, false);
    // A chain's up_input entry uses M16-packed scales. An internal
    // continuation has the row scales from the previous W2 fold.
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
#ifdef STACK_CACHED_KEYS
    if constexpr (K == 1280) {
        static_assert(N == 128 && Weight + K * N <= online::BankStride);
#ifdef STACK_INDEXED_ENTRY
        static_assert(Weight + K * N <= online::WindowBank);
#endif
        if (attention)
            to_l1(online::BankStride, (bytes)(arg<uint16_t>(attention, 2) + tile * 65536), online::Bank);
    }
#endif
    for (int i = 0; i < K / Step; ++i) {
        int p = i & 1;
        int a = p * Step * 16, b = p * Step * N;
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        a_panel<Step>(a, X + i * Step * 16, Sx + i * (Step / 2));
        if (!Ahead || i >= 2)
            load_weight<K, N, Step>(i, b);
        order<PIPE_MTE1, PIPE_M>(p);
        dot<Step, N>(0, a, b, !i);
        if (i + 2 < K / Step)
            signal<PIPE_M, PIPE_MTE1>(p);
    }
    order<PIPE_M, PIPE_FIX>();
}

// The previous FFN's cube work has drained. L1 belongs to the next
// layer while the old vector cohort still rounds W2 and performs TP.
__aicore__ inline void next_panel(args_t qkv, args_t hc, int group, bool ahead) {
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
#if !defined(SWA_ENTRY) && !defined(DRAFT_ENTRY)
    // A continuation that crosses a refresh boundary has its own
    // query producer. The HC cores already use the entire L1.
    if (ahead && group < 28)
        read_query<true>(qkv + 2 * FrameSlots, group);
#else
    (void)ahead;
#endif
}

template <int Experts = 384> __aicore__ inline void gate(args_t a, int tile) {
    static_assert(Experts == 384 || Experts == 128);
    constexpr int N = 32, K = 5120, Step = 512, B = K * 16 * 2;
    SetLoop3Para();
    set_mte2_nz_para((32ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint16_t *)B, arg<uint16_t>(a, 1) + tile * K * N, 0, K * 2, 0, N, K,
                                0, false);
    // The router can also stage both BF16 blocks before tag 6.
    static_assert(2 * N * Step * sizeof(uint16_t) <= 65536);
    order<PIPE_MTE2, PIPE_MTE1>(5);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto w = (__cb__ uint16_t *)(uint64_t)(i * N * Step * 2);
        load_cbuf_to_cb(w, (__cbuf__ uint16_t *)B, 0, i * 32, 2, 32, 2, 2, false);
    }
    recv2<PIPE_MTE2>(6);
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    // Two K512 panels can start feeding L0A while MTE2 fills the rest.
    // Keep the NZ pitch and all ten MAD reductions in their original order.
    constexpr int Piece = 2 * Step;
    static_assert(K % Piece == 0 && K / Piece <= 5);
    auto rows = arg<uint16_t>(a, 0);
#pragma unroll
    for (int tile_id = 0; tile_id < K / Piece; ++tile_id) {
        auto dst = (__cbuf__ uint16_t *)(uint64_t)(tile_id * 16 * Piece * 2);
        copy_gm_to_cbuf_multi_nd2nz(dst, rows + tile_id * Piece, 0, K * 2, 0, 8, Piece, 0, false);
        signal<PIPE_MTE2, PIPE_MTE1>(tile_id);
    }
    for (int i = 0; i < K / Step; ++i) {
        int p = i & 1;
        auto x = (__ca__ uint16_t *)(uint64_t)(p * 16 * Step * 2);
        auto w = (__cb__ uint16_t *)(uint64_t)(p * N * Step * 2);
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(p);
        if (i % 2 == 0)
            take<PIPE_MTE2, PIPE_MTE1>(i / 2);
        load_cbuf_to_ca(x, (__cbuf__ uint16_t *)0, 0, i * 32, 1, 32, 1, 1, false);
        if (i >= 2)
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
namespace fast::stacked {
#ifdef __DAV_VEC__
__aicore__ inline void finish_latent(args_t a, int group, int lane) {
    const bool query = group < 20;
    const int col = query ? group : group - 20;
    int stride = query ? dense::Q : dense::KV;
    wait_intra_block(PIPE_V, 1);
    dense::round64((__ubuf__ float *)dense::Result, (__ubuf__ uint16_t *)dense::Out,
                   (__ubuf__ float *)dense::Stat);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<bfloat16_t>(a, query ? 6 : 8) + lane * 4 * stride + col * 64), dense::Out, 4, 128,
          stride * 2);
    if (query)
        to_gm((bytes)(arg<float>(a, 7) + col * 16 + lane * 4), dense::Stat, 1, 16, 16);
    set_intra_block(PIPE_MTE3, 2);
}

#ifdef STACK_INDEXED_ENTRY
__aicore__ inline void finish_q(args_t a, int group, int lane, args_t attention,
                                prefix::EarlyWindow early, uint64_t saved) {
#else
__aicore__ inline void finish_q(args_t a, int group, int lane, args_t attention) {
#endif
    using namespace dense;
    bool rope = (group & 3) == 3;
    set_intra_block(PIPE_MTE2, 4);
#ifdef STACK_INDEXED_ENTRY
    if (early.page.count) {
        prefix::window_rows<56, 64>(arg(attention, 1), early);
        order<PIPE_MTE2, PIPE_V>(3);
        prefix::stage_rows<56, 8>(lane);
        order<PIPE_V, PIPE_S>(3);
        set_ctrl(saved);
    } else if (rope) {
        prefix::window_ahead(attention, group / 4, lane);
        // The window decoder has drained V. No Q_B operand aliases it.
        auto target = (block)(uint64_t)(online::WindowBank + lane * 2048);
        copy_ubuf_to_cbuf(target, (row)online::Temp, 0, 32, 64, 1, 64);
        to_ub(Cos, (bytes)(arg<float>(a, 4) + lane * 128), 512);
        to_ub(Sin, (bytes)(arg<float>(a, 5) + lane * 128), 512);
        order<PIPE_MTE2, PIPE_V>();
    }
    wait_intra_block(PIPE_V, 1);
#else
    if (attention && rope)
        prefix::window_ahead(attention, group / 4, lane);
    if (rope) {
        to_ub(Cos, (bytes)(arg<float>(a, 4) + lane * 128), 512);
        to_ub(Sin, (bytes)(arg<float>(a, 5) + lane * 128), 512);
        order<PIPE_MTE2, PIPE_V>();
    }
    wait_intra_block(PIPE_V, 1);
    if (attention && rope) {
        // The Q_B FIX result releases the old matrix in low L1. Write
        // both window halves before the existing Q_B store barrier.
        order<PIPE_V, PIPE_MTE3>(1);
        copy_ubuf_to_cbuf((block)(uint64_t)(lane * 2048), (row)online::Temp, 0, 32, 64, 1, 64);
    }
#endif
    if (rope)
        query<true>((__ubuf__ float *)Result, (__ubuf__ uint16_t *)Out, (__ubuf__ float *)Cos,
                    (__ubuf__ float *)Sin);
    else
        query<false>((__ubuf__ float *)Result, (__ubuf__ uint16_t *)Out, (__ubuf__ float *)Cos,
                     (__ubuf__ float *)Sin);
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)(arg<bfloat16_t>(a, 6) + lane * 4 * H + group * 128), Out, 4, 256, H * 2);
    set_intra_block(PIPE_MTE3, 2);
}
#endif
} // namespace fast::stacked

#if defined(SWA_ENTRY) || defined(DRAFT_ENTRY)
#define mx stack_input
#define kernel_entry inline stack_up_input
#include "mx_rows.hpp"
#undef kernel_entry
#undef mx
#endif
#define mx stack_query
#define kernel_entry inline stack_up_query
#include "mx_query.hpp"
#undef kernel_entry
#undef MX_QNORM
#include "index_seed.hpp"
#undef mx
#define mx stack_shared
#define kernel_entry inline stack_up_shared
#include "mx_hidden.hpp"
#undef kernel_entry
#undef MX_SHARED
#undef mx

#define kernel_entry inline stack_select
#include "select_experts.hpp"
#undef kernel_entry
#define kernel_entry inline stack_compact
#include "scan_slots.hpp"
#undef kernel_entry

#define MESH_LIBRARY
#undef MX_CODE
#define MX_CODE(dst, peak, mask) MX_ROUNDED_CODE(dst, peak, mask)
#include "exchange.hpp"

namespace fast::stacked {
using stamps = __gm__ uint32_t *;
__aicore__ inline void mark(stamps base, int pos) {
    if (base)
        st_dev((uint32_t)get_sys_cnt(), base + pos, 0);
}

template <int Tag> __aicore__ inline void barrier() {
#ifdef __DAV_VEC__
    // The folds retire on MTE3. All vectors request their FFTS
    // generation on that pipe, including the lanes without a live row.
    if constexpr (Tag != 1 && Tag != 2 && Tag != 5 && Tag != 6)
        pipe_barrier(PIPE_ALL);
#else
    pipe_barrier(PIPE_ALL);
#endif
#ifdef __DAV_CUBE__
    ffts_cross_core_sync(PIPE_FIX, (Tag << 8) | 1u);
#else
    ffts_cross_core_sync(PIPE_MTE3, (Tag << 8) | 1u);
#endif
    wait_flag_dev(PIPE_S, Tag);
}
#ifdef __DAV_VEC__
// The first consumer of a TP fold is the DMA for the twenty pairs of
// partial sums. Wait before issuing that DMA. The same pipe also releases
// the Cube lanes that read the four FP32 residual planes. Drain the last
// Vector operation before changing CTRL, independently of the global wait.
template <int Tag, int Token> __aicore__ inline void fold_release(bool reader, bool cube) {
    ffts_cross_core_sync(PIPE_MTE3, (Tag << 8) | 1u);
    if (reader) {
        wait_flag_dev(PIPE_MTE2, Tag);
        if (cube)
            set_intra_block(PIPE_MTE2, Token);
        order<PIPE_V, PIPE_S>(4);
    } else {
        // The padded draft token has no following MTE2 or Vector work.
        wait_flag_dev(PIPE_S, Tag);
        if (cube)
            set_intra_block(PIPE_S, Token);
    }
}
#endif
constexpr int Slots = FrameSlots, Pitch = 48 * 19;
__aicore__ inline args_t op(args_t frame, int i) {
    return frame + i * Slots;
}
// Preload just the immutable addresses, never a token, expert ID or
// other input whose producer may still be running.
template <int Row, int Count = 8> __aicore__ inline void warm_record(args_t frame) {
    static_assert(Slots == 24 && Count <= Slots);
    auto p = (__gm__ uint64_t *)op(frame, Row);
    dc_preload(p, 0);
    if constexpr (Count > 8)
        dc_preload(p, 64);
    if constexpr (Count > 16)
        dc_preload(p, 128);
}
__aicore__ inline void warm_start(args_t frame, bool tail) {
    dc_preload((__gm__ uint64_t *)frame, 128);
    if (tail) {
#ifdef __DAV_CUBE__
        warm_record<10>(frame);
        warm_record<12>(frame);
        warm_record<15>(frame);
#else
        warm_record<8, 23>(frame);
        warm_record<9, 9>(frame);
#endif
    } else {
#ifdef __DAV_CUBE__
        warm_record<1>(frame);
        warm_record<6>(frame);
#else
        warm_record<0, 9>(frame);
        warm_record<1, 9>(frame);
#endif
    }
}

// Outlining keeps the Vector call descriptors local to each layer.
// The next layer either stays in this launch (1) or consumes a BF16
// copy of its normalized rows in the next index projection (2).
#if defined(SWA_ENTRY)
constexpr bool draft = false, window_only = true;
#elif defined(DRAFT_ENTRY)
constexpr bool draft = true, window_only = false;
#else
constexpr bool draft = false, window_only = false;
#endif
__attribute__((noinline)) __aicore__ inline void layer(args_t frame, int group, int lane, bool first_layer,
                                                       int next, bool save);
// A layer with new sparse indices consumes exactly the same initial
// Q/KV and HC projections. Keep its producer-resident W2 collapse in
// UB and its preloaded weights in L1. The indexer still publishes all
// tensors used by score, compression, selection and attention.
__attribute__((noinline)) __aicore__ inline void index_front(args_t frame, int group, int lane) {
    auto ctrl = get_ctrl();
    auto time = (stamps)frame[23];
#ifdef __DAV_CUBE__
    if (time)
        time += group * 16;
    auto mxctrl = sbitset0(ctrl, 51);
    if (group < 28) {
        auto qkv = op(frame, 1);
        bool q = group < 20;
        set_ctrl(mxctrl);
        panel<5120, 64, 512, 6>(arg(qkv, 0), arg(qkv, 1), arg(qkv, q ? 2 : 4), arg(qkv, q ? 3 : 5),
                                q ? group : group - 20, true);
        dense::post<64>();
    } else {
        auto hc = op(frame, 6);
        set_ctrl(sbitset1(sbitset1(mxctrl, 46), 47));
        early_hc::project(arg<uint32_t>(hc, 0), arg<uint32_t>(hc, 1), arg<float>(hc, 2), group - 28, true);
        pipe_barrier(PIPE_ALL);
        send2<PIPE_S>(5);
    }
    pipe_barrier(PIPE_ALL);
    set_ctrl(mxctrl);
    index_seed::project(op(frame, 2), group);
#else
    const int worker = group * 2 + lane;
    if (time)
        time += (32 + worker) * 16;
    // Normalization now precedes this call. Retain both trace slots.
    mark(time, 1);
    mark(time, 2);
    if (group < 28)
        finish_latent(op(frame, 1), group, lane);
    else
        wait_intra_block(PIPE_S, 5);
    barrier<2>();
    mark(time, 3);
    set_ctrl(sbitset1(ctrl, 60));
    index_seed::serve(op(frame, 2), group, lane);
#endif
    pipe_barrier(PIPE_ALL);
#ifdef __DAV_VEC__
    mark(time, 4);
#endif
    set_ctrl(ctrl);
}
} // namespace fast::stacked

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace fast;
    auto frame = (args_t)args[8];
#if defined(SWA_ENTRY)
    constexpr int n = 1;
    const int first = (int)args[10];
#elif defined(DRAFT_ENTRY)
    constexpr int n = 3, first = 40;
#else
    int n = (int)args[9], first = (int)args[10];
#endif
    stacked::warm_start(frame, true);
    int group = get_block_idx(args);
    int lane = 0;
#ifdef __DAV_VEC__
    lane = get_sub_block_id(args);
#endif
    const int end = first + n;
    const bool adjacent = end == 2 || end == 8 || (end >= 20 && end <= 36);
#pragma unroll 1
    for (int i = 0; i < n; ++i)
        stacked::layer(frame + i * stacked::Pitch, group, lane, !i, i + 1 < n ? 1 : (adjacent ? 2 : 0),
                       first == 36 && i < 3);
    if (adjacent)
        stacked::index_front(frame + n * stacked::Pitch, group, lane);
    pipe_barrier(PIPE_ALL);
}

namespace fast::stacked {
#if defined(STACK_CAPTURE) && defined(__DAV_VEC__)
__aicore__ inline void save_hidden(args_t views, int worker) {
    // The preceding TP fold left four FP32 streams in this AIV's UB.
    // Keep the A5 TCOLSUM order x0 + (x1 + x2) + x3 and CAST_RINT.
    using namespace mesh;
    const int lane = worker % 8, token = worker / 8;
    const int width = row_blocks(lane) * 256;
    const int start = row_strip(lane) * 256;
    auto dst = arg<bfloat16_t>(views, 3) + views[4] + token * 15360 + start;
    auto x = (__ubuf__ float *)folded;
    auto y = (__ubuf__ bfloat16_t *)rms_bf;
    const uint16_t n = width / 64;
    pipe_barrier(PIPE_ALL);
    __VEC_SCOPE__ {
        auto mask = pset_b32(PAT_ALL);
        for (uint16_t s = 0; s < n; ++s) {
            vector_f32 a, b, c, d;
            vlds(a, x, s * 64, NORM);
            vlds(b, x, s * 64 + P, NORM);
            vlds(c, x, s * 64 + 2 * P, NORM);
            vlds(d, x, s * 64 + 3 * P, NORM);
            vadd(b, b, c, mask, MODE_ZEROING);
            vadd(a, a, b, mask, MODE_ZEROING);
            vadd(a, a, d, mask, MODE_ZEROING);
            vmuls(a, a, .25f, mask, MODE_ZEROING);
            vector_bf16 value;
            vcvt(value, a, mask, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(value, y, s * 64, PK_B32, mask);
        }
    }
    order<PIPE_V, PIPE_MTE3>();
    to_gm((bytes)dst, rms_bf, 1, width * 2, width * 2);
}
#endif
__aicore__ inline void layer(args_t frame, int group, int lane, bool first_layer, int next,
                              bool save) {
#if defined(SWA_ENTRY) || defined(DRAFT_ENTRY)
    constexpr bool capture = false;
#else
    const bool capture = save;
#endif
    auto ctrl = get_ctrl();
    auto time = (stamps)frame[23];
#ifdef __DAV_CUBE__
    if (time)
        time += group * 16;
    mark(time, 0);
    auto mxctrl = sbitset0(ctrl, 51);
    auto hfctrl = sbitset1(sbitset1(mxctrl, 46), 47);
#else
    int worker = 2 * group + lane;
    if (time)
        time += (32 + worker) * 16;
    mark(time, 0);
#endif
    // The full sliding window uses tile 18. Tile 25 has no
    // attention or WO_A task here and can finish HC instead.
    constexpr int hc_lane = window_only ? 50 : 36;
    const bool external = (window_only || draft) && first_layer;
    const bool indexed_first = !window_only && !draft && first_layer;
    {
#if !defined(SWA_ENTRY) && !defined(DRAFT_ENTRY)
        if (indexed_first) {
            // Once both the original indices and the pre-normalized Q_A
            // are ready, gather into the same L1 layout used by the steady
            // layers. Keep the original persistent packet for their reads.
#ifdef __DAV_CUBE__
            set_ctrl(mxctrl);
            indexed::query(op(frame, 5), group);
#else
            set_ctrl(sbitset1(ctrl, 60));
            indexed::stage(op(frame, 5), group, lane);
#endif
            set_ctrl(ctrl);
        } else
#endif
        {
            warm_record<3>(frame);
            warm_record<5, 19>(frame);
#ifdef __DAV_VEC__
            warm_record<2>(frame);
            warm_record<4>(frame);
            warm_record<7>(frame);
#endif
#ifdef __DAV_CUBE__
            if (group < 28) {
                auto qkv = op(frame, 1);
                bool q = group < 20;
                set_ctrl(mxctrl);
                panel<5120, 64, 512, 6>(arg(qkv, 0), arg(qkv, 1), arg(qkv, q ? 2 : 4), arg(qkv, q ? 3 : 5),
                                        q ? group : group - 20, !external);
                dense::post<64>();
            } else {
                set_ctrl(hfctrl);
                auto stage = op(frame, 6);
                early_hc::project(arg<uint32_t>(stage, 0), arg<uint32_t>(stage, 1), arg<float>(stage, 2),
                                  group - 28, !external);
                pipe_barrier(PIPE_ALL);
                send2<PIPE_S>(5);
            }
            pipe_barrier(PIPE_ALL);
            mark(time, 2);
            auto query = op(frame, 3);
            set_ctrl(mxctrl);
#if !defined(SWA_ENTRY) && !defined(DRAFT_ENTRY)
            if (group < 28) {
                staged_query(query, group, op(frame, 5));
            } else
#endif
            {
                panel<1280, 128, 256, 4>(arg(query, 0), arg(query, 1), arg(query, 2), arg(query, 3), group,
                                         false, window_only || draft ? nullptr : op(frame, 5));
            }
            dense::post<128>();
            pipe_barrier(PIPE_ALL);
            recv2<PIPE_S>(3);
            set_ctrl(ctrl);
#else
#if defined(SWA_ENTRY) || defined(DRAFT_ENTRY)
            if (external) {
                // HC can read the residual before input quantization.
                if (group >= 28)
                    set_intra_block(PIPE_S, 5);
                auto source = op(frame, 0);
                set_ctrl(sbitset1(ctrl, 60));
                stack_input::compute<false>(source, worker);
                if (worker < 16) {
                    order<PIPE_MTE3, PIPE_MTE2>();
                    stack_input::compute<false>(source, worker + 64);
                }
                pipe_barrier(PIPE_ALL);
                set_ctrl(ctrl);
                ffts_cross_core_sync(PIPE_MTE3, (1u << 8) | 1u);
                wait_flag_dev(PIPE_MTE3, 1);
                if (group < 28)
                    set_intra_block(PIPE_MTE3, 6);
            }
#endif
#ifdef SWA_ENTRY
            if (worker >= 28 && worker < 56 && ngram::first(op(frame, 8)))
                ngram::stage(op(frame, 7), worker);
#endif
            mark(time, 1);
            // HC planes are consumed by the later residual. Only Q and KV
            // producers need to close the first normalization barrier.
            if (group < 28) {
                finish_latent(op(frame, 1), group, lane);
                ffts_cross_core_sync(PIPE_MTE3, (2u << 8) | 1u);
            } else {
                ffts_cross_core_sync(PIPE_MTE3, (2u << 8) | 1u);
                wait_intra_block(PIPE_S, 5);
            }
            // Only MTE2 consumes the latent rows. Drain the prior VF before
            // any lane changes CTRL for normalization, without waiting for GM.
            wait_flag_dev(PIPE_MTE2, 2);
#ifdef STACK_INDEXED_ENTRY
            // Free the three window pairs at 6, 14 and 22. Lanes 32
            // through 37 take their Q normalization and KV publication.
            const int logical = worker < 28 && (worker & 7) >= 6 ? 64
                                : worker >= 32 && worker < 38    ? 6 + (worker - 32) / 2 * 8 + lane
                                                                 : worker;
#else
            const int logical = worker;
#endif
            if (logical < 28)
                order<PIPE_V, PIPE_S>(4);
            mark(time, 2);
            if (logical < 20) {
                set_ctrl(sbitset1(ctrl, 60));
                stack_query::compute<false>(op(frame, 2), logical);
                pipe_barrier(PIPE_ALL);
                set_ctrl(ctrl);
            } else if (logical < (draft ? 27 : 28))
                live_kv::run(op(frame, 4), logical - 20);
#ifdef SWA_ENTRY
            else if (ngram::first(op(frame, 8)))
                ngram::send(op(frame, 7), worker);
#endif
            mark(time, 3);
            // The first consumers are Q_B on Cube and the window on MTE2.
            // Retain the local drain to allow the scratch area to change use.
            pipe_barrier(PIPE_ALL);
            ffts_cross_core_sync(PIPE_MTE3, (3u << 8) | 1u);
#ifdef STACK_INDEXED_ENTRY
            // The MTE2 wait below covers this step's KV stores. The
            // old rows of a full window can be staged before that wait.
            prefix::EarlyWindow early{};
            if ((group & 3) == 3) {
                set_ctrl(sbitset1(ctrl, 60));
                early = prefix::history(op(frame, 5), op(frame, 3), group / 4, lane);
                if (!early.page.count)
                    set_ctrl(ctrl);
            }
#endif
            wait_flag_dev(PIPE_MTE2, 3);
#ifdef SWA_ENTRY
            // Tag 3 covers the local puts. Notify each of the seven
            // peers only after the MTE2 wait for that barrier.
            if (worker >= 28 && worker < 35 && ngram::first(op(frame, 8)))
                ngram::notify(op(frame, 7), worker - 28);
#endif
            mark(time, 4);
#ifdef STACK_INDEXED_ENTRY
            finish_q(op(frame, 3), group, lane, op(frame, 5), early, ctrl);
#else
            finish_q(op(frame, 3), group, lane, window_only || draft ? nullptr : op(frame, 5));
#endif
            pipe_barrier(PIPE_ALL);
            ffts_cross_core_sync(PIPE_MTE3, (4u << 8) | 1u);
            wait_flag_dev(PIPE_MTE3, 4);
            if (worker != hc_lane)
                ffts_cross_core_sync(PIPE_MTE3, (13u << 8) | 1u);
            set_intra_block(PIPE_MTE3, 3);
#endif
        }
        mark(time, 5);
#ifdef __DAV_CUBE__
        warm_record<10>(frame);
        warm_record<12>(frame);
        warm_record<15>(frame);
#else
        warm_record<8, 23>(frame);
        warm_record<9, 9>(frame);
#endif
#ifdef SWA_ENTRY
        stack_window(op(frame, 5));
#elif defined(DRAFT_ENTRY)
        chained_spark(op(frame, 5));
#else
        stack_attention(op(frame, 5));
#endif
        mark(time, 6);
#ifdef __DAV_VEC__
        // An external indexer has already produced its own HC state.
        if (!indexed_first) {
            if (worker == hc_lane) {
                live_hc::run(op(frame, 7));
                ffts_cross_core_sync(PIPE_MTE3, (13u << 8) | 1u);
            }
            wait_flag_dev(PIPE_S, 13);
        }
        // WO_B continues on the Cube. This lane already owns a free UB.
        mesh::begin_fold(op(frame, 8), worker);
        wait_intra_block(PIPE_V, 5);
#endif
    }
    mark(time, 7);
    constexpr int MixFirst = 28;
    warm_record<17, 16>(frame);
#ifdef __DAV_VEC__
    warm_record<11>(frame);
    warm_record<13>(frame);
    warm_record<14>(frame);
    warm_record<16>(frame);
#endif
#ifdef __DAV_CUBE__
    // Tag 8 covers the router and shared expert. Tag 9 covers HC.
    // Each Cube contributes to the other group before its own work.
    if (group < MixFirst)
        ffts_cross_core_sync(PIPE_FIX, (9u << 8) | 1u);
    else
        ffts_cross_core_sync(PIPE_FIX, (8u << 8) | 1u);
    if (group < MixFirst) {
        set_ctrl(mxctrl);
        if (draft && group < 12) {
            if (group < 4)
                gate<128>(op(frame, 12), group);
            else
                recv2<PIPE_S>(6);
        } else if (group < 12)
            gate<384>(op(frame, 12), group);
        else
            common(op(frame, 10), group - 12);
    } else {
        set_ctrl(hfctrl);
        auto ffhc = op(frame, 15);
        early_hc::project(arg<uint32_t>(ffhc, 0), arg<uint32_t>(ffhc, 1), arg<float>(ffhc, 2), group - 28);
    }
    // FIX publishes the final store before releasing the first readers.
    if (group < MixFirst)
        ffts_cross_core_sync(PIPE_FIX, (8u << 8) | 1u);
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
    mark(time, 9);
    // The compact expert list has private, read-only scalar cache
    // lines. Discard them before W13 primes its first packets. The
    // compact list can only be read after both siblings see FFTS 15.
    invalidate_list(arg<int32_t>(op(frame, 17), 6), draft ? 24 : 48);
    if (group >= MixFirst) {
        ffts_cross_core_sync(PIPE_FIX, (9u << 8) | 1u);
        wait_flag_dev(PIPE_S, 9);
        if (group == 28)
            send2<PIPE_S>(5);
    }
    wait_flag_dev(PIPE_S, 8);
    send2<PIPE_S>(4);
    mark(time, 10);
    // Handoff 6 and the cube barrier prove the full quantized input has
    // arrived. W13 weights still wait for the real top-k and compact list.
    SetLoop3Para();
    nd_to_l1<up::K>(up::L1A, arg(op(frame, 17), 0));
    read_row_scales(up::L1Sa, arg(op(frame, 17), 1));
    // The first two K packets never move again until W2. The other
    // half of L0A is a two-packet ring. All three packet reloads run
    // through the normal MTE1 consumer path.
    order<PIPE_MTE2, PIPE_MTE1>(7);
    a_packets<up::Step, 8>(0, up::L1A, up::L1Sa);
    // The first six target IDs or three draft IDs cannot be reordered
    // by later token rows. Start the independent scales at the same
    // release as the matching FP4 payload on the two vector siblings.
    if (up::prefix_owner(group, draft)) {
        recv2<PIPE_S>(7);
        up::prefetch_scales<true>(arg(op(frame, 17), 3), group, 0, arg<int32_t>(op(frame, 14), 0),
                                  draft ? 3 : 6);
        set_ctrl(mxctrl);
        up::begin_projection(group);
    }
    // Retire this generation even on Cubes that never read the HC planes.
    if (group < MixFirst)
        wait_flag_dev(PIPE_S, 9);
    recv2<PIPE_S>(4);
#else
    // All output projections now publish their tile through FIX.
    mesh::share_tile(op(frame, 8), worker, down::Total);
    mesh::kernel(op(frame, 8), op(frame, 9));
    fold_release<5, 5>(!draft || worker < 56, group >= MixFirst);
    mark(time, 8);
    mesh::normalize_row(op(frame, 9), worker, draft ? 7 : 8, true);
    barrier<6>();
    if (group < MixFirst)
        set_intra_block(PIPE_S, 6);
    mark(time, 9);
    // FFTS 14 separates the local invalidation from the scan. The
    // list still cannot be read until its producer has released 15.
    invalidate_list(arg<int32_t>(op(frame, 17), 6), draft ? 24 : 48);
    // Only the eight top-k producers feed the scan. The other lanes can
    // release this barrier before their own shared and HC work starts.
    if (worker >= 8)
        ffts_cross_core_sync(PIPE_MTE3, (14u << 8) | 1u);
    // These eight lanes have finished normalization and have no HC
    // assignment. The router bias is immutable across token rows.
    if (worker < 8)
        to_ub(route::Bias, arg(op(frame, 13), 1), draft ? 128 * 4 : 384 * 4);
    // The norm above has published all eight inverse roots. Only the
    // four HC planes remain to be waited on, independently of top-k.
    if (group == 28) {
        wait_intra_block(PIPE_S, 5);
        if (!lane)
            live_hc::run(op(frame, 16));
    }
    // Both the router and shared expert consume the projected rows
    // through MTE2. Scalar address preparation can run ahead.
    wait_intra_block(PIPE_MTE2, 4);
    mark(time, 10);
    if (worker < 8) {
        if (draft)
            route::use<128, 3>(op(frame, 13), worker);
        else
            route::use<384, 6>(op(frame, 13), worker);
    } else if (worker >= 58 && worker < 63) {
        const int part = worker - 58;
        set_ctrl(sbitset1(ctrl, 60));
        if (part == 4)
            stack_shared::compute<true>(op(frame, 11), 4);
        else
            stack_shared::compute<false>(op(frame, 11), part);
        pipe_barrier(PIPE_ALL);
        set_ctrl(ctrl);
    }
    mark(time, 11);
    if (worker < 8)
        ffts_cross_core_sync(PIPE_MTE3, (14u << 8) | 1u);
    wait_flag_dev(PIPE_S, 14);
    // Worker 63 does not own a guaranteed W13 prefix, even for six
    // distinct experts. Its scan workspace can overlap the raw pages.
    if (worker == 63) {
        if (draft)
            select::compute<128, 3>(op(frame, 14));
        else
            select::compute<384, 6>(op(frame, 14));
    }
    // Publish all input edges, including slot metadata and the shared
    // activation. No other group consumes the first private packet.
    ffts_cross_core_sync(PIPE_MTE3, (15u << 8) | 1u);
    if (up::prefix_owner(group, draft)) {
        set_intra_block(PIPE_S, 7);
        up::begin_weights(arg(op(frame, 17), 2), arg<int32_t>(op(frame, 14), 0), group, lane);
    }
    wait_flag_dev(PIPE_S, 15);
    set_intra_block(PIPE_S, 4);
#endif
    mark(time, 12);
#ifdef __DAV_VEC__
    warm_record<18, 23>(frame);
#endif
    if (next)
        warm_start(frame + Pitch, false);
    stack_expert(op(frame, 17));
#ifdef __DAV_CUBE__
    set_ctrl(ctrl);
#endif
    mark(time, 13);
#ifdef __DAV_VEC__
    mark(time, 14);
    // Every lane publishes its tile, including on the seven-row draft.
    // The final fold omits the padded eighth token.
    mesh::share_tile(op(frame, 18), worker, down::Total);
    mesh::kernel(op(frame, 18), next ? op(frame + Pitch, 0) : nullptr);
    if (capture)
        save_hidden(op(frame, 15), worker);
    fold_release<2, 3>(next && (!draft || worker < 56), true);
#else
    if (next)
        next_panel(op(frame + Pitch, 1), op(frame + Pitch, 6), group, next == 1);
    recv2<PIPE_S>(3);
#endif
    mark(time, 15);
#ifdef __DAV_VEC__
    // The current lane already owns the next collapse and gamma.
    // W2 released the statistics above. Normalize before crossing
    // the layer call and allow the HC Cubes to advance independently.
    if (next) {
        mesh::normalize_row(op(frame + Pitch, 0), worker, draft ? 7 : 8, next == 2);
        ffts_cross_core_sync(PIPE_MTE3, (1u << 8) | 1u);
        // The Q_A and KV Cubes wait for both Vector producers on event
        // six. Complete the common row barrier on the same pipe as the
        // stores, so each caller can load the next frame during the wait.
        // The first lane-local VF depends on the projection's FIX result.
        wait_flag_dev(PIPE_MTE3, 1);
        if (group < 28)
            set_intra_block(PIPE_MTE3, 6);
    }
#endif
}
} // namespace fast::stacked
