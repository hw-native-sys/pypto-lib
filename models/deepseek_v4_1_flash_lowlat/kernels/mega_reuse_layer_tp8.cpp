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
        return raw[index] + ((index == 35 || index == 37) ? 2 * iteration : 0);
    }
};

constexpr uint16_t LayerDone = 10;
constexpr int SourceMix = 18;
constexpr int Publisher = 7;
constexpr int ObTicket = 15;
static_assert(Publisher % 2 == 1);
constexpr int MixOffset = 1249792;
constexpr int WeightsOffset = MixOffset + 6 * 16 * 4 * sizeof(float);
constexpr int WeightCount = 16;
constexpr int WorkspaceBytes = WeightsOffset + 40 * WeightCount * sizeof(uint64_t);
static_assert(WorkspaceBytes == 1256448);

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
#undef PAIRED_REUSE

namespace ffn {
#define PAIRED_FFN
#include "mega_mesh_moe_tp8.cpp"
#undef PAIRED_FFN
} // namespace ffn

__aicore__ inline void reuse_layer(reuse_pair::LayerArgs args) {
    constexpr uint16_t ObDone = 9;
    set_atomic_none();
    const int worker = get_block_idx(args);
    const int layer = static_cast<int>(args[EPOCH]) / 2;
    auto weights = reuse_pair::weights(args, WORKSPACE, layer);
    dcci(weights, cache_line_t::SINGLE_CACHE_LINE);
    dcci(weights + 7, cache_line_t::SINGLE_CACHE_LINE);
    dcci(weights + 15, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
#if defined(__DAV_CUBE__)
    if (args.source)
        attn_v2::standalone_cube(args, worker, PARTS, OUT, hc_output(args));
    else
        reuse_v2::cube_layer(args, worker);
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
    if (args.source)
        attn_v2::standalone_vector(args, worker, PARTS, OUT, COMPRESSED, COMPRESSED_INDICES);
    else
        reuse_v2::vector_layer(args, worker);
    // Retire this lane's merge, latent and mix stores before reusing UB.
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
#endif
    ffn::run_moe(args);
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    if (dspark::WIDTH != 7 || args[TOKENS] != 8 || args[38] != 48 || get_block_num(args) != 32) {
        trap();
        return;
    }
    const int start = static_cast<int>(args[EPOCH]) / 2;
    const int count = static_cast<int>(args[39]);
    const int banks = static_cast<int>(args[40]);
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
        // Only the two final single-layer groups start without a source.
        reuse_layer({args, i, banks == 1 ? 0 : start + i, count, i == 0 && count > 1});
        if (i + 1 == count)
            break;
#if defined(__DAV_CUBE__)
        // The next layer signals its Cube quorums on FIX. Keep them behind
        // this wait while MTE2 primes the next layer's private L1 banks.
        mega_sync::aic_signal<reuse_pair::LayerDone>();
        mega_sync::aic_wait<reuse_pair::LayerDone, PIPE_FIX>();
#elif defined(__DAV_VEC__)
        // Publish every W2 panel, residual and HC coefficient before the next pull.
        mega_sync::aiv_signal<reuse_pair::LayerDone>();
#endif
    }
}
