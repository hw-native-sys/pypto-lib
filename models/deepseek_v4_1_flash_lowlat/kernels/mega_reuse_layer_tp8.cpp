// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// A source attention tail and its reuse layers share one 32-cluster launch.
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#define K7_RESIDENT_GROUP
#include "pure_k7_moe/target.hpp"

namespace reuse_pair {
// The host graph payload is immutable. Each iteration advances only the
// two HC epochs, the weight bank and the window-cache origin.
struct LayerArgs {
    __gm__ int64_t* raw;
    int iteration;
    int bank;
    int count;
    bool source;

    __aicore__ inline operator __gm__ int64_t*() const { return raw; }
    __aicore__ inline int64_t operator[](int index) const {
        // Slot 18 is the virtual sine/source-mix argument. The Source
        // kernel reuses MOE_MIX after the preceding mesh has consumed it.
        if (index == 18) return raw[24];
        if (index >= 19 && index <= 22) return raw[index - 1];
        return raw[index] + ((index == 35 || index == 37) ? 2 * iteration : 0);
    }
};

constexpr uint16_t LayerDone = 10;
constexpr int SourceMix = 18;
constexpr int Capture = 22;
// Gate uses the 320 KiB between resident OB and its input. In V2
// the last OA extract releases that span on all twelve Gate owners.
// The first ten low-half clusters project Shared Gate and Up.
constexpr int GateIndex = 4;
constexpr int GateBase = 168960;
constexpr int ObActivation = GateBase + 32 * 5120 * sizeof(bfloat16_t);
constexpr int ObScales = ObActivation + 16 * 1024;
__aicore__ inline bool hc_projection(unsigned block) { return (block & 22u) == 18u; }
__aicore__ inline int hc_split(unsigned block) { return ((block >> 2) & 2) | (block & 1); }
static_assert(ObScales + 512 <= 512 * 1024);
__aicore__ inline bool gate_owner(unsigned block) { return (block & 4) && block < 24; }
__aicore__ inline int panel_id(unsigned block) { return (block >> 3) * 4 + (block & 3); }

constexpr int Publisher = 7;
constexpr int ObTicket = 15;
static_assert(Publisher % 2 == 1);
constexpr int MixOffset = 1249792;
constexpr int WeightsOffset = MixOffset + 6 * 16 * 4 * sizeof(float);
constexpr int WeightCount = 16;
constexpr int WorkspaceBytes = WeightsOffset + 40 * WeightCount * sizeof(uint64_t);
static_assert(WorkspaceBytes == k7_moe::Lut);

__aicore__ inline __gm__ uint8_t* workspace(__gm__ int64_t* args, int index) {
    auto t = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ uint8_t*>(t->buffer.addr) + t->start_offset;
}

__aicore__ inline __gm__ uint64_t* weights(__gm__ int64_t* args, int index, int layer) {
    auto ptr = workspace(args, index) + WeightsOffset;
    return reinterpret_cast<__gm__ uint64_t*>(ptr) + layer * WeightCount;
}
} // namespace reuse_pair

#include "routed_nz_vf.hpp"
#include "mega_moe_prolog_vf.hpp"
#define PAIRED_REUSE
#include "mega_mesh_reuse_attn_tp8.cpp"
#include "pure_k7_mla/direct_hc.hpp"
#ifdef K7_REUSE_V2
#include "pure_k7_mla/reuse_v2_adapter.hpp"
#else
#include "pure_k7_mla/reuse_s8.hpp"
#endif
#undef PAIRED_REUSE

namespace ffn {
#define PAIRED_FFN
#include "mega_mesh_moe_tp8.cpp"
#undef PAIRED_FFN
} // namespace ffn

#if defined(__DAV_VEC__)
#ifdef K7_REUSE_V2
using GroupPlan = k7_mla::kv::OrderedPlan;
#else
using GroupPlan = k7_mla::kv::Plan;
#endif
#else
struct GroupPlan {};
#endif
__aicore__ inline void reuse_layer(reuse_pair::LayerArgs args, const GroupPlan& plan) {
    constexpr uint16_t ObDone = 9;
    set_atomic_none();
    const int worker = get_block_idx(args);
#if defined(__DAV_CUBE__)
#ifdef K7_REUSE_V2
    k7_mla::cube(args, worker);
#else
    k7_mla::cube_layer(args, worker);
#endif
    mega_sync::aic_signal<ObDone>();
    mega_sync::aic_wait<ObDone, PIPE_FIX>();
    if (worker == reuse_pair::Publisher / 2)
        set_intra_block(PIPE_FIX, reuse_pair::ObTicket + mega_sync::AIV1_OFFSET);
    // Release L1 after its final extract and L0 after the last matrix read.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
#ifdef K7_REUSE_V2
    k7_mla::vector_stream(args, worker, plan);
#else
    k7_mla::vector_layer(args, worker, plan);
#endif
    // Retire this lane's merge, latent and mix stores before reusing UB.
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
#endif
    ffn::run_moe(args);
}

#ifdef K7_REUSE_V2
// Keep validation, physical key planning and W2 binding out of the
// repeated instruction stream, including their scalar callees.
static __aicore__ __attribute__((noinline, minsize)) void run_group(
    __gm__ int64_t* args, const GroupPlan& plan, int start, int count, int banks);
static __aicore__ __attribute__((noinline, minsize, section(".text.source"))) void start_group(
    __gm__ int64_t* args) {
#elif defined(K7_BLOCK)
static __aicore__ __attribute__((noinline, minsize)) void run_group(__gm__ int64_t* args) {
#else
extern "C" __aicore__ __attribute__((minsize)) void kernel_entry(__gm__ int64_t* args) {
#endif
    if (dspark::WIDTH != 7 || args[TOKENS] != 8 || args[38] != 48 || get_block_num(args) != 32) {
        trap();
        return;
    }
    // The binder owns all 40 rows for this invocation. Invalidate once
    // at task entry so the next QA preload never waits for a scalar DSB.
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    const int start = static_cast<int>(args[EPOCH]) / 2;
    const int count = static_cast<int>(args[39]);
    const int banks = static_cast<int>(args[40]);
    if (count != (start < 20 ? 6 : 4) || start < 2 || start + count > 40) {
        trap();
        return;
    }
#if defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    const int worker = get_block_idx(args), lane = get_sub_block_id(args);
#ifdef K7_REUSE_V2
    set_ctrl(sbitset0(get_ctrl(), 60));
    const auto bank = reinterpret_cast<__gm__ Tensor*>(args[WQA]);
    if (bank->strides[0] != reuse_v2::Bank::bytes || bank->shapes[0] != (banks == 1 ? 1 : 38)) trap();
    const GroupPlan plan = k7_mla::kv::order({args, 0, 0, count, true}, worker, lane);
#else
    const GroupPlan plan = k7_mla::kv::prepare({args, 0, 0, count, true}, worker, lane);
#endif
    // Each W2 has its own generation and destination. Bind each packet
    // once on a different V1 before the first JointStats publication.
    // No HC consumer can advance a future generation before that vote.
    if (lane && worker < count) {
        reuse_pair::LayerArgs layer{args, worker, 0, count, worker == 0};
        ffn::bind_target(layer, ffn::target_packet(layer, start + worker));
        PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    }
#else
    const GroupPlan plan{};
#endif
#ifdef K7_REUSE_V2
    run_group(args, plan, start, count, banks);
}

static __aicore__ __attribute__((noinline, minsize)) void run_group(
    __gm__ int64_t* args, const GroupPlan& plan, int start, int count, int banks) {
#endif
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
        reuse_layer({args, i, banks == 1 ? 0 : start + i, count, i == 0}, plan);
        if (i + 1 == count)
            break;
#if defined(__DAV_CUBE__)
        // W2 already releases L1 on MTE1 -> MTE2 #6, L0A/B on M ->
        // MTE1 #6 and L0C on FIX -> M #6. Only the next FIX publication
        // needs the quorum. MTE2 can prime QA/KV during the W2 tail.
        mega_sync::aic_signal<reuse_pair::LayerDone>();
        mega_sync::aic_wait<reuse_pair::LayerDone, PIPE_FIX>();
#elif defined(__DAV_VEC__)
        // Publish every W2 panel, residual and HC coefficient before the next pull.
        mega_sync::aiv_signal<reuse_pair::LayerDone>();
        // V0 returned low UB on V -> MTE2 #5, and V1 retired its last
        // insert before returning. Order CTRL changes after SharedReady
        // and the final restore VF. H1 never aliases the high wire UB.
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
#endif
    }
    // The terminal W2 has no next H1 to consume a LayerDone ticket.
    pipe_barrier(PIPE_ALL);
}
