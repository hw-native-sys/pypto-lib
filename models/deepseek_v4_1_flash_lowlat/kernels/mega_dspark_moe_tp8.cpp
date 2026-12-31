// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// DSpark TP8 attention mesh, HC update, Top3 routing and shared/routed expert projections.
// Launch with 32 mixed clusters and sync_start=True.
#include "dspark_width.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace {
enum Arg {
    X_HC_IN, ATTN_PRE, ATTN_POST, ATTN_COMB, NORM_WEIGHT, FUNCTION, HC_SCALE, HC_BASE, GATE_W, BIAS,
    W13, S13, W2, S2, W1_SHARED, S1_SHARED, SHARED_W, SHARED_SW, W3_SHARED, S3_SHARED,
    MESH_WINDOW, MESH_SIGNAL, RESIDUAL, OUT, NEXT_MIX, HC_MIX, WORKSPACE,
    WIN_CTX, SIG_CTX, RANK, EPOCH, TOKENS, SLOTS
};
static_assert(MESH_WINDOW == 20 && RESIDUAL == 22 && OUT == 23 && WORKSPACE == 26);
static_assert(WIN_CTX == 27 && SIG_CTX == 28 && SLOTS == 32);
constexpr int N_EXPERTS = 128;
constexpr uint16_t TOPK = 3;
constexpr int DRAFT_SLOTS = dspark::WIDTH == 5 ? 16 : 24;
static_assert(dspark::WIDTH * TOPK <= DRAFT_SLOTS && N_EXPERTS == 4 * 32);
constexpr bool PRELOADED = true;
constexpr int ROUTE_LANES = (dspark::WIDTH + 1) * 8;
static_assert(ROUTE_LANES <= 64);
#if defined(__DAV_CUBE__)
constexpr int SHARED_X_OFFSET = 0;
#endif
constexpr int Y_OFFSET = 0;

// Workspace byte offsets. Each scale bank and scalar result starts on a separate 512-byte boundary.
constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
enum Field {
    COLLAPSED = 0,
    SQ = COLLAPSED + 16 * 5120 * 2,
    NORMALIZED = SQ + 16 * 20 * 16 * 4,
    X = NORMALIZED + 16 * 5120 * 2,
    SX = X + 16 * 5120,
    INV_RMS = SX + 16 * 160,
    SHARED_X = INV_RMS + aligned(16 * 4),
    SHARED_SX = SHARED_X + 16 * 320,
    Y = SHARED_SX + aligned(16 * 10),
    SY = Y + DRAFT_SLOTS * 16 * 320,
    IDS = SY + aligned(DRAFT_SLOTS * 16 * 10),
    COEFF = IDS + aligned(DRAFT_SLOTS * 4),
    COUNT = COEFF + DRAFT_SLOTS * 16 * 4,
    LOGITS = COUNT + aligned(4),
    GATE = LOGITS + 16 * N_EXPERTS * 4,
    UP = GATE + 16 * 320 * 2,
    MIXES = UP + 16 * 320 * 2,
    ROW_IDS = MIXES + 64 * 32 * 4,
    ROW_WEIGHTS = ROW_IDS + aligned(ROUTE_LANES * 4)
};
constexpr int WORKSPACE_BYTES = ROW_WEIGHTS + aligned(ROUTE_LANES * 4) + 512;
static_assert(WORKSPACE_BYTES == (dspark::WIDTH == 5 ? 563712 : 606720) && LOGITS % 512 == 0 && MIXES % 512 == 0);
static_assert(2 * 16 * 512 * 2 <= 65536 && 2 * 512 * 32 * 2 <= 65536);
#ifdef GROUP_DRAFT_MOE
template <class T> __aicore__ inline __gm__ T* data(draft_group::Layer<true> args, Field field);
#else
template <class T> __aicore__ inline __gm__ T* data(__gm__ int64_t* args, Field field);
#endif
} // namespace
#include "routed_nz_impl.hpp"
#define DSPARK_HC_PRODUCER
#include "mega_hc_mesh.hpp"
#undef DSPARK_HC_PRODUCER
#define MEGA_MOE_PROLOG_IMPL
#include "mega_moe_prolog_vf.hpp"
#undef MEGA_MOE_PROLOG_IMPL

#ifdef GROUP_DRAFT_MOE
__aicore__ inline void run_draft_moe(Args args) {
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#endif
    set_atomic_none();
    int worker = get_block_idx(args);
    int workers = get_block_num(args);
    int active = static_cast<int>(args[TOKENS]);
    int slots = static_cast<int>(args[SLOTS]);
    active = active < 0 ? 0 : (active > dspark::WIDTH + 1 ? dspark::WIDTH + 1 : active);
#if defined(__DAV_CUBE__)
    static_assert(ACC_STRIDE + 16 * 160 * 4 <= 256 * 1024);
    const bool s13_preloaded = moe_cube_prolog<N_EXPERTS, TOPK, DRAFT_SLOTS, false>(args, worker, active, slots);
#elif defined(__DAV_VEC__)
    set_ctrl(sbitset0(get_ctrl(), 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    const bool w13_preloaded = moe_vector_prolog<N_EXPERTS, TOPK, DRAFT_SLOTS, false>(args, worker, active, slots);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    set_ctrl(sbitset1(get_ctrl(), 60));
#endif
    auto count = data<int32_t>(args, COUNT);
    auto ids = data<int32_t>(args, IDS);
    dcci(count, cache_line_t::SINGLE_CACHE_LINE);
    static_assert(IDS % 64 == 0 && COUNT % 64 == 0);
    for (int i = 0; i < DRAFT_SLOTS; i += 16)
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
    publish_draft_hc(args, worker * 2 + get_sub_block_id(args));
#endif
    pipe_barrier(PIPE_ALL);
}
