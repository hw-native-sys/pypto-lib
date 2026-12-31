// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One Target layer per mixed launch.
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "mla/block_layout.hpp"
#define DSPARK_RESIDENT_GROUP
#ifndef MLA_HOST_ENGRAM
// Route the device Engram followers to the private HC ring.
#define MLA_LAYER_BLOCK
#endif
#include "moe/target.hpp"

namespace reuse_pair {
enum Slot {
#ifdef MLA_SOURCE_KIND
    BoundWeights, Projections = BoundWeights,
#else
    Norm, Function, Scale, Base, Projections, QueryNorm, KvNorm, Sink,
#endif
    RopePair, SlidingSlots, SlidingIds, KeyIds, Cache, CaptureView,
    HiddenState, MoeMix, WindowView, MeshView, SignalView, ResidualState, PartialState, PreMix,
    LayerWorkspace, LayerScratch, WindowContext, SignalContext, RankId, LayerEpoch, WeightBanks, SlotCount
};
#ifdef MLA_SOURCE_KIND
static_assert(LayerWorkspace == 15 && LayerEpoch == 20);
#else
static_assert(LayerScratch == 23 && LayerEpoch == 27);
#endif

// Shared by the graph Reuse task and the invocation-local Source tail packet.
struct LayerArgs {
    __gm__ int64_t* raw;
    int bank;
    int iteration;
    int count;
#ifdef MLA_HOST_ENGRAM
    bool source;
#elif defined(MLA_SOURCE_KIND)
    static constexpr bool source = true;
#else
    static constexpr bool source = false;
#endif

    __aicore__ inline operator __gm__ int64_t*() const { return raw; }
    __aicore__ inline int64_t operator[](int index) const {
        if (index < 17) {
#ifndef MLA_SOURCE_KIND
            // Both MLA layouts receive seven direct uncompressed weights.
            if (index < 4) return raw[index];
            if (index == 6) return raw[QueryNorm];
            if (index == 11) return raw[KvNorm];
            if (index == 12) return raw[Sink];
#endif
#if defined(MLA_PACKED_REUSE) && !defined(MLA_SOURCE_KIND)
            if (index != 4) trap();
            return raw[Projections];
#else
            auto t = reinterpret_cast<__gm__ Tensor*>(raw[Projections]);
            return t->buffer.addr + t->start_offset + block_layout::WeightViews +
                   index * block_layout::ViewBytes;
#endif
        }
        if (index == 17) return raw[RopePair];
        if (index == 18) return raw[MoeMix];
        if (index <= 22) return raw[SlidingSlots + index - 19];
        if (index <= 31) return raw[HiddenState + index - 23];
        if (index <= 35) return raw[WindowContext + index - 32];
        if (index == 36) return 8;
        if (index == 37) return raw[LayerEpoch] + 1;
        return 48;
    }
};

constexpr int SourceMix = 18;
// Gate uses the 320 KiB between resident OB and its input. With packed weights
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
static_assert(WorkspaceBytes == moe_workspace::Lut);

__aicore__ inline __gm__ uint8_t* buffer(int64_t arg) {
    auto t = reinterpret_cast<__gm__ Tensor*>(arg);
    return reinterpret_cast<__gm__ uint8_t*>(t->buffer.addr) + t->start_offset;
}

__aicore__ inline __gm__ uint8_t* workspace(LayerArgs args, int index) {
    return buffer(args[index]);
}

__aicore__ inline __gm__ uint8_t* scratch(LayerArgs args) {
    return buffer(args.raw[LayerScratch]);
}

__aicore__ inline __gm__ uint64_t* weights(LayerArgs args, int index, int layer) {
    auto ptr = workspace(args, index) + WeightsOffset;
    return reinterpret_cast<__gm__ uint64_t*>(ptr) + layer * WeightCount;
}
} // namespace reuse_pair

#include "routed_nz_vf.hpp"
#include "mega_moe_prolog_vf.hpp"
#define PAIRED_REUSE
#include "mega_mesh_reuse_attn_tp8.cpp"
#include "mla/direct_hc.hpp"
#ifdef MLA_PACKED_REUSE
#include "mla/packed/adapter.hpp"
#else
#include "mla/reuse.hpp"
#endif
#undef PAIRED_REUSE

namespace ffn {
#define PAIRED_FFN
#include "mega_mesh_moe_tp8.cpp"
#undef PAIRED_FFN
} // namespace ffn

#if defined(__DAV_VEC__)
#ifdef MLA_PACKED_REUSE
using GroupPlan = mla_reuse::kv::OrderedPlan;
#else
using GroupPlan = mla_reuse::kv::Plan;
#endif
#else
struct GroupPlan {};
#endif
#ifdef MLA_HOST_ENGRAM
static __aicore__ __attribute__((noinline, minsize))
#else
static __aicore__ __attribute__((always_inline, minsize))
#endif
void reuse_layer(reuse_pair::LayerArgs args, const GroupPlan& plan) {
    constexpr uint16_t ObDone = 9;
    const int worker = get_block_idx(args);
#if defined(__DAV_CUBE__)
#ifdef MLA_PACKED_REUSE
    mla_reuse::cube(args, worker);
#else
    mla_reuse::cube_layer(args, worker);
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
#ifdef MLA_PACKED_REUSE
    mla_reuse::vector_stream(args, worker, plan);
#else
    mla_reuse::vector_layer(args, worker, plan);
#endif
    // Retire this lane's merge, latent and mix stores before reusing UB.
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
#endif
    ffn::run_moe(args);
}

template<bool Source>
static __aicore__ __attribute__((noinline, minsize, section(".text.source"))) void run_layer(__gm__ int64_t* raw) {
    using namespace reuse_pair;
    set_atomic_none();
    const int layer = static_cast<int>(raw[LayerEpoch]) / 2;
    const int group_size = layer < 20 ? 6 : 4;
    const int group_offset = (layer - 2 * (layer < 20)) % group_size;
    const int banks = static_cast<int>(raw[WeightBanks]);
    // Group coordinates retire HC progress at the original boundaries.
#ifdef MLA_HOST_ENGRAM
    const LayerArgs args{raw, banks == 1 ? 0 : layer, group_offset, group_size, Source};
#else
    static_assert(LayerArgs::source == Source);
    const LayerArgs args{raw, banks == 1 ? 0 : layer, group_offset, group_size};
#endif
#if defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    const int worker = get_block_idx(raw), lane = get_sub_block_id(raw);
#if defined(MLA_PACKED_REUSE) && defined(MLA_SOURCE_KIND)
    const auto bank = reinterpret_cast<__gm__ Tensor*>(args[WQA]);
    if (bank->strides[0] != packed_reuse::Bank::bytes || bank->shapes[0] != (banks == 1 ? 1 : 38)) trap();
#endif
    const GroupPlan plan = mla_reuse::kv::layer_plan(args, worker, lane);
#else
    const GroupPlan plan{};
#endif
    reuse_layer(args, plan);
    // Retire W2 on every pipe before the dispatcher resets the core state.
    pipe_barrier(PIPE_ALL);
}

#ifndef MLA_SOURCE_KIND
extern "C" __aicore__ __attribute__((minsize)) void kernel_entry(__gm__ int64_t* args) {
    const int layer = static_cast<int>(args[reuse_pair::LayerEpoch]) / 2;
    const bool source = layer < 20 ? (layer - 2) % 6 == 0 : layer % 4 == 0;
#ifdef MLA_HOST_ENGRAM
    const bool valid_layer = layer >= 2 && layer < 40;
#else
    const bool valid_layer = layer >= 3 && layer < 40 && !source;
#endif
    if (dspark::WIDTH != 7 || get_block_num(args) != 32 || !valid_layer) {
        trap();
        return;
    }
#ifdef MLA_HOST_ENGRAM
    // Host Engram has no fresh-entry kernel. Acquire bindings and IDs
    // on the Source invocation before scalar stride inspection.
    if (source) {
        dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
        dsb(DSB_DDR);
        run_layer<true>(args);
        return;
    }
#endif
    run_layer<false>(args);
}
#endif
