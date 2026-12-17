// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One 32-cluster launch covers up to six consecutive layers. An indexing
// layer enters at the first exchange, then the following reuse layers run
// without returning the Cube or its two Vector lanes to the scheduler.
#define STATIC_LAYER_FRAME
#define BOUND_LAYER_VIEWS
#define STACK_MESH_TRACE
#define STACK_DETAIL_CLOCKS

// Write WO_B and W2 to the local receive window. After publication, read
// peer contributions in parallel and fold them in their original rank order.
#define PULL_LOCAL
#define STACK_LOCAL_FOLD
#define STACK_SHORT_RMS
#define STACK_ROW_MX

// Two resident key banks share L1 with the query and output projections.
#define AO_HEAD_FOLD
#define STACK_CACHED_KEYS
#define AO_PV128
#define WINDOW_PAGES
#define STACK_WINDOW_AHEAD

// During compaction, start the guaranteed W13 prefix. The two Vector
// siblings retire pairs of results from the six-stage W2 ring in order.
#define W13_HEAD_START
#define W13_PRIME
#ifdef __DAV_CUBE__
#define W13_SEGMENTS
#endif
#define W2_ROW_INPUT
#define PAIR_RETIRE
#define PREFETCH_W2_AT_TAIL
#define STACK_UP_READY

#define kernel_entry inline stack_expert
#include "routed_expert.hpp"
#undef kernel_entry
#define kernel_entry inline stack_attention
#include "attn_out.hpp"
#undef kernel_entry
#define kernel_entry inline stack_hc
#include "mix_whole.hpp"
#undef kernel_entry
#include "early_hc.hpp"
#include "hc_live.hpp"
#include "kv_live.hpp"
#include "stack_cube.hpp"
#include "stack_vector.hpp"

#define mx stack_query
#define kernel_entry inline stack_up_query
#include "mx_query.hpp"
#undef kernel_entry
#undef MX_QNORM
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
#define MESH_FRONT
#undef MX_CODE
#define MX_CODE(dst, peak, mask) MX_ROUNDED_CODE(dst, peak, mask)
#include "exchange.hpp"
#define kernel_entry inline stack_norm
#define get_block_idx(a) (2 * get_block_idx(a) + get_sub_block_id(a))
// Limit the mantissa shortcut to the BF16-rounded norm input.
#undef MX_CODE
#define MX_CODE(dst, peak, mask) MX_ROUNDED_CODE(dst, peak, mask)
#include "carry_norm.hpp"
#undef get_block_idx
#undef kernel_entry

namespace fast::stacked {
using stamps = __gm__ uint32_t *;
__aicore__ inline void mark(stamps base, int pos) {
    if (base)
        st_dev((uint32_t)get_sys_cnt(), base + pos, 0);
}

template <int Tag> __aicore__ inline void barrier() {
    pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
    ffts_cross_core_sync(PIPE_FIX, (Tag << 8) | 1u);
#else
    ffts_cross_core_sync(PIPE_MTE3, (Tag << 8) | 1u);
#endif
    wait_flag_dev(PIPE_S, Tag);
}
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

// Keep this option local to a binary. Outlining limits how many vector
// call descriptors the scalar compiler can hoist across layer iterations.
#define LAYER_ARGS , bool tail, bool draft, bool warm, bool next
#define LAYER_VALUES , tail && !i, draft, i > 0, i + 1 < n
__attribute__((noinline)) __aicore__ inline void layer(args_t frame, int group, int lane LAYER_ARGS);
} // namespace fast::stacked

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace fast;
    auto frame = (args_t)args[6];
    int n = (int)args[7], first = (int)args[8];
    bool tail = first < 37 || first >= 40;
    bool draft = first >= 40;
    stacked::warm_start(frame, tail);
    int group = get_block_idx(args);
    int lane = 0;
#ifdef __DAV_VEC__
    lane = get_sub_block_id(args);
#endif
#pragma unroll 1
    for (int i = 0; i < n; ++i)
        stacked::layer(frame + i * stacked::Pitch, group, lane LAYER_VALUES);
    pipe_barrier(PIPE_ALL);
}

namespace fast::stacked {
__aicore__ inline void layer(args_t frame, int group, int lane LAYER_ARGS) {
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
    if (!tail) {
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
                                    q ? group : group - 20, warm);
            dense::post<64>();
        } else {
            set_ctrl(hfctrl);
            if (warm) {
                auto stage = op(frame, 6);
                early_hc::project(arg<uint32_t>(stage, 0), arg<uint32_t>(stage, 1), arg<float>(stage, 2),
                                  group - 28, true);
            } else
                hc::partial<0, 24>(op(frame, 6), group - 28);
            pipe_barrier(PIPE_ALL);
            send2<PIPE_S>(5);
        }
        pipe_barrier(PIPE_ALL);
        mark(time, 2);
        auto query = op(frame, 3);
        set_ctrl(mxctrl);
        panel<1280, 128, 256, 4>(arg(query, 0), arg(query, 1), arg(query, 2), arg(query, 3), group, false,
                                 op(frame, 5));
        dense::post<128>();
        pipe_barrier(PIPE_ALL);
        recv2<PIPE_S>(3);
        set_ctrl(ctrl);
#else
        if (warm)
            mesh::normalize_row<false>(op(frame, 0), worker, 8);
        else if (worker < 41)
            stack_norm(op(frame, 0));
        barrier<1>();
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
        wait_flag_dev(PIPE_S, 2);
        mark(time, 2);
        if (worker < 20) {
            set_ctrl(sbitset1(ctrl, 60));
            stack_query::compute<false>(op(frame, 2), worker);
            pipe_barrier(PIPE_ALL);
            set_ctrl(ctrl);
        } else if (worker < 28)
            live_kv::run(op(frame, 4), worker - 20);
        mark(time, 3);
        barrier<3>();
        mark(time, 4);
        finish_q(op(frame, 3), group, lane, op(frame, 5));
        barrier<4>();
        if (worker != 36)
            ffts_cross_core_sync(PIPE_MTE3, (13u << 8) | 1u);
        set_intra_block(PIPE_S, 3);
#endif
        mark(time, 5);
#ifdef __DAV_CUBE__
        warm_record<10>(frame);
        warm_record<12>(frame);
        warm_record<15>(frame);
#else
        warm_record<8, 23>(frame);
        warm_record<9, 9>(frame);
#endif
        stack_attention(op(frame, 5));
        mark(time, 6);
#ifdef __DAV_CUBE__
        barrier<7>();
        send2<PIPE_S>(5);
#else
        // Tile 18 participates in neither WO_A layout. Its two siblings
        // finish about 6 us before the WO_B producers. Use one for HC.
        if (worker == 36) {
            live_hc::run(op(frame, 7));
            ffts_cross_core_sync(PIPE_MTE3, (13u << 8) | 1u);
        }
        wait_flag_dev(PIPE_S, 13);
        // WO_B continues on the Cube. This lane already owns a free UB.
        mesh::begin_fold(op(frame, 8), worker);
        wait_intra_block(PIPE_S, 5);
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
    // Contribute all non-HC groups before the large gate and shared
    // projections. The HC planes close the same rendezvous.
    if (group < MixFirst)
        ffts_cross_core_sync(PIPE_FIX, (9u << 8) | 1u);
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
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
    mark(time, 9);
    if (group >= MixFirst) {
        ffts_cross_core_sync(PIPE_FIX, (9u << 8) | 1u);
        wait_flag_dev(PIPE_S, 9);
        if (group == 28)
            send2<PIPE_S>(5);
    }
    barrier<8>();
    if (group < MixFirst)
        wait_flag_dev(PIPE_S, 9);
    send2<PIPE_S>(4);
    mark(time, 10);
    // Handoff 6 and the cube barrier prove the full quantized input has
    // arrived. W13 weights still wait for the real top-k and compact list.
    SetLoop3Para();
    nd_to_l1<up::K>(up::L1A, arg(op(frame, 17), 0));
    read_row_scales(up::L1Sa, arg(op(frame, 17), 1));
    recv2<PIPE_S>(4);
#else
    mesh::kernel(op(frame, 8), !tail, op(frame, 9));
    barrier<5>();
    if (group >= MixFirst)
        set_intra_block(PIPE_S, 5);
    mark(time, 8);
    mesh::normalize_row<true>(op(frame, 9), worker, draft ? 7 : 8);
    barrier<6>();
    if (group < MixFirst)
        set_intra_block(PIPE_S, 6);
    mark(time, 9);
    // Only the eight top-k producers feed the scan. The other lanes can
    // release this barrier before their own shared and HC work starts.
    if (worker >= 8)
        ffts_cross_core_sync(PIPE_MTE3, (14u << 8) | 1u);
    // The norm above has published all eight inverse roots. Only the
    // four HC planes remain to be waited on, independently of top-k.
    if (group == 28) {
        wait_intra_block(PIPE_S, 5);
        if (!lane)
            live_hc::run(op(frame, 16));
    }
    wait_intra_block(PIPE_S, 4);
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
    if (up::prefix_owner(group, draft))
        up::begin_weights(arg(op(frame, 17), 2), arg<int32_t>(op(frame, 14), 0), group, lane);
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
    mark(time, 13);
#ifdef __DAV_VEC__
    barrier<1>();
    mark(time, 14);
    mesh::kernel(op(frame, 18), true, next ? op(frame + Pitch, 0) : nullptr);
    barrier<2>();
    set_intra_block(PIPE_S, 3);
#else
    if (next)
        next_panel(op(frame + Pitch, 1), op(frame + Pitch, 6), group);
    recv2<PIPE_S>(3);
#endif
    mark(time, 15);
}
} // namespace fast::stacked
