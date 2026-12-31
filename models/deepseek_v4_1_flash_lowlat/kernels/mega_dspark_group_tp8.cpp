// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One TP8 draft layer on 32 mixed clusters.
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "draft/context_layout.hpp"
#include "intrinsic.h"

namespace draft_group {
constexpr int Layers = 3;
constexpr int WeightCount = 16;
constexpr int ScratchBytes = AttentionBytes;
constexpr int Workspace = 28;

// Assign HC and gate to eight clusters with no PV or OA. The last
// two N32 shared panels fit behind their respective OA projections.
__aicore__ inline int ffn_owner(int block) {
    if (block < 8) return block + 4 + (block >= 4);
    if (block < 12) return block + 6;
    if (block < 16) return block - 12;
    if (block < 18) return block == 16 ? 8 : 13;
    return block;
}

__aicore__ inline __gm__ uint64_t* weights(__gm__ int64_t* args, int index, int layer) {
    auto t = reinterpret_cast<__gm__ Tensor*>(args[index]);
    auto ws = reinterpret_cast<__gm__ uint8_t*>(t->buffer.addr) + t->start_offset;
    return reinterpret_cast<__gm__ uint64_t*>(ws + ScratchBytes) + layer * WeightCount;
}

// Construct the two layer-local views without copying the host argument frame.
template <bool Moe>
struct Layer {
    __gm__ int64_t* raw;
    int layer;
    int bank;

    __aicore__ inline operator __gm__ int64_t*() const { return raw; }
    __aicore__ inline int64_t operator[](int i) const {
        if constexpr (Moe) {
            if (i == 0) return raw[25];
            if (i >= 1 && i <= 3) return raw[27];
            if (i == 20 || i == 21) return raw[i + 2];
            if (i == 22) return raw[30];
            if (i == 23) return raw[24];
            if (i == 24) return raw[26];
            if (i == 25) return raw[31];
            if (i == 26) return raw[29];
            if (i == 30) return 83 + 2 * layer;
            if (i == 31) return 7;
            if (i == 32) return 24;
            return raw[i + 5];
        } else {
            if (i == 0) return raw[layer ? 30 : 25];
            if (i == 1) return raw[layer ? 31 : 26];
#ifdef DSPARK_BOUND_EMBED
            if (i == 9 || i == 10) return raw[i + 1];  // QB and its scale.
            if (i >= 11 && i <= 18) {
                auto* views = reinterpret_cast<__gm__ Tensor*>(weights(raw, Workspace, Layers));
                return reinterpret_cast<int64_t>(views + i - 11);
            }
#endif
            if (i <= 27) return raw[i - 2];
            if (i <= 29) return raw[i - 1];
            if (i == 33) return 82 + 2 * layer;
            if (i == 34) return 7;
            if (i == 35) return layer != 0;
            return raw[i + 2];
        }
    }
};

#ifdef DSPARK_BOUND_EMBED
// The step binder finishes before L0 acquires both tables on all 96 cores.
static_assert(sizeof(Tensor) == 128 && ViewOffset == ScratchBytes + Layers * WeightCount * 8);
#endif
} // namespace draft_group

#include "routed_nz_vf.hpp"
#include "draft/arguments.hpp"
#define GROUP_DRAFT_ATTN
#include "mega_dspark_attn_tp8.cpp"
#undef GROUP_DRAFT_ATTN
#include "draft/hc_project.hpp"

namespace draft_ffn {
#define GROUP_DRAFT_MOE
#include "mega_dspark_moe_tp8.cpp"
#undef GROUP_DRAFT_MOE
} // namespace draft_ffn

#include "draft/layer.hpp"

static_assert(WORKSPACE_BYTES == draft_group::ScratchBytes);
static_assert(lowlat::kDraftLayers == draft_group::Layers);
static_assert(lowlat::kSpecDraftTokens == dspark::WIDTH);
static_assert(HC_RING_ROWS == 3088 && HC_SLOT_ROWS == 16);

extern "C" __aicore__ __attribute__((minsize)) void kernel_entry(__gm__ int64_t* args) {
    const int banks = static_cast<int>(args[35]);
    const int layer_id = static_cast<int>(args[36]);
    const int bank = layer_id % banks;
#ifndef DSPARK_BOUND_EMBED
    // The dense graph binds the three rows after the Target stack.
    if (layer_id == 0) {
        auto* table = draft_group::weights(args, draft_group::Workspace, 0);
#pragma unroll
        for (int i = 0; i < draft_group::Layers * draft_group::WeightCount; i += 8)
            dcci(table + i, SINGLE_CACHE_LINE);
        dcci(table + draft_group::Layers * draft_group::WeightCount - 1, SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
#endif
    lowlat::draft::DraftLayerStages{}.attention({args, layer_id, bank});
    draft_ffn::moe({args, layer_id, bank});
#if defined(__DAV_CUBE__)
    // Retire W2 and all deferred FIX waits before the task returns.
    pipe_barrier(PIPE_ALL);
#endif
}
