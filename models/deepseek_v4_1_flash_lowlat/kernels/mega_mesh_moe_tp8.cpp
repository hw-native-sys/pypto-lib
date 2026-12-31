// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 attention mesh, HC update, routing and shared/routed expert projections.
#include "dspark_width.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "moe/target.hpp"

namespace {
enum Arg {
    X_HC_IN, ATTN_PRE, ATTN_POST, ATTN_COMB, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE, GATE_W, BIAS,
    W13, S13, W2, S2, W1_SHARED, S1_SHARED, SHARED_W, SHARED_SW, W3_SHARED, S3_SHARED,
#ifdef PAIRED_FFN
    MESH_WINDOW = 26, MESH_SIGNAL = 27, RESIDUAL = 23, OUT = 29, NEXT_MIX = 30, HC_MIX = 24, WORKSPACE = 31,
    WIN_CTX = 32, SIG_CTX = 33, RANK = 34, EPOCH = 37, TOKENS = 36, SLOTS = 38
#else
    MESH_WINDOW, MESH_SIGNAL, RESIDUAL, OUT,
    WORKSPACE = dspark::WIDTH == 7 ? 24 : 26, NEXT_MIX = dspark::WIDTH == 7 ? 25 : 24,
    HC_MIX = dspark::WIDTH == 7 ? 26 : 25,
    WIN_CTX = 27, SIG_CTX, RANK, EPOCH, TOKENS, SLOTS
#endif
};
#ifndef PAIRED_FFN
static_assert(MESH_WINDOW == 20 && RESIDUAL == 22 && OUT == 23 && WORKSPACE == (dspark::WIDTH == 7 ? 24 : 26));
static_assert(WIN_CTX == 27 && SIG_CTX == 28 && SLOTS == 32);
#endif
constexpr bool PRELOADED = true;
#include "moe/target_packet.hpp"
constexpr int SHARED_X_OFFSET = 0;
constexpr int Y_OFFSET = 0;
#ifdef PAIRED_FFN
template <class T> __aicore__ inline __gm__ T* data(reuse_pair::LayerArgs args, Field field);
#else
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);
#endif
} // namespace
#include "routed_nz_impl.hpp"
#include "mega_hc_mesh.hpp"
#define MEGA_MOE_PROLOG_IMPL
#include "mega_moe_prolog_vf.hpp"
#undef MEGA_MOE_PROLOG_IMPL
#include "moe/adapter.hpp"

#ifdef PAIRED_FFN
__aicore__ inline void run_moe(Args args) {
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#endif
    set_atomic_none();
    int worker = get_block_idx(args);
#ifdef PAIRED_FFN
    // The grouped MoE entry validates this layout once for the whole stack.
    constexpr int workers = 32;
    constexpr int active = 8;
    constexpr int slots = TARGET_SLOTS;
#else
    int workers = get_block_num(args);
    int active = static_cast<int>(args[TOKENS]);
    int slots = static_cast<int>(args[SLOTS]);
    active = active < 0 ? 0 : (active > dspark::WIDTH + 1 ? dspark::WIDTH + 1 : active);
#endif
    if constexpr (dspark::WIDTH == 7) {
        const int layer = static_cast<int>(args[EPOCH]) / 2 - 1;
        if (workers != 32 || active != 8 || slots != 48 || unsigned(layer) >= 40) {
            trap();
            return;
        }
#if defined(__DAV_CUBE__)
        target_cube(args, worker, layer);
#elif defined(__DAV_VEC__)
        target_vector(args, worker, layer);
#endif
    } else {
#if defined(__DAV_CUBE__)
        const bool s13_preloaded = moe_cube_prolog<384, 6, TARGET_SLOTS, true>(args, worker, active, slots);
#elif defined(__DAV_VEC__)
        set_ctrl(sbitset0(get_ctrl(), 60));
        set_mask_norm();
        set_vector_mask(-1, -1);
        const bool w13_preloaded = moe_vector_prolog<384, 6, TARGET_SLOTS, true>(args, worker, active, slots);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_ctrl(sbitset1(get_ctrl(), 60));
#endif
        auto count = data<int32_t>(args, COUNT);
        auto ids = data<int32_t>(args, IDS);
        dcci(count, cache_line_t::SINGLE_CACHE_LINE);
        for (int i = 0; i < slots; i += 16)
            dcci(ids + i, cache_line_t::SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
        int used = count[0];
        W13Pipe w13(nullptr, 0, 0);
        YPipe y(nullptr, Y_PIPE_BASE, Y_PIPE_BASE);
        OutPipe out(nullptr, OUT_PIPE_BASE, OUT_PIPE_BASE);
#if defined(__DAV_CUBE__)
        set_intra_block(PIPE_MTE1, 14);
        set_intra_block(PIPE_MTE1, 30);
        const bool preloaded = worker < 32;
        project(args, worker, workers, used, w13, y, out, preloaded, preloaded, s13_preloaded);
#elif defined(__DAV_VEC__)
        wait_intra_block(PIPE_MTE3, 14);
        activate(args, worker, workers, used, w13, y, out, hc_output(args), active, w13_preloaded);
#endif
    }
#ifndef PAIRED_FFN
    pipe_barrier(PIPE_ALL);
#endif
}
