// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Three consecutive TP8 draft layers on the same 32 mixed clusters.
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "pure_k7_draft/context_layout.hpp"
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
            if (i >= 9 && i <= 18) {
                auto* views = reinterpret_cast<__gm__ Tensor*>(weights(raw, Workspace, Layers));
                return reinterpret_cast<int64_t>(views + i - 9);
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

__aicore__ inline void prime_layer_tables(__gm__ int64_t* args) {
#ifdef __DAV_VEC__
    // Both layer views use the same immutable TP8 peer table.
    auto* ctx = reinterpret_cast<__gm__ uint64_t*>(args[32]);
    dcci(ctx, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 7, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ctx + 9, cache_line_t::SINGLE_CACHE_LINE);
#endif
#ifdef DSPARK_BOUND_EMBED
    static_assert(sizeof(Tensor) == 128 && ViewOffset == ScratchBytes + Layers * WeightCount * 8);
    auto* views = weights(args, Workspace, Layers);
#pragma clang loop unroll(disable)
    for (int i = 0; i < 20; ++i) dcci(views + i * 8, cache_line_t::SINGLE_CACHE_LINE);
#endif
#pragma clang loop unroll(disable)
    for (int layer = 0; layer < Layers; ++layer) {
        auto table = weights(args, Workspace, layer);
        dcci(table, cache_line_t::SINGLE_CACHE_LINE);
        dcci(table + 7, cache_line_t::SINGLE_CACHE_LINE);
        dcci(table + 15, cache_line_t::SINGLE_CACHE_LINE);
    }
    dsb(DSB_DDR);
}
} // namespace draft_group

#include "routed_nz_vf.hpp"
#include "pure_k7_draft/draft_if.hpp"
#define GROUP_DRAFT_ATTN
#include "mega_dspark_attn_tp8.cpp"
#undef GROUP_DRAFT_ATTN
#include "pure_k7_draft/hc_project.hpp"

namespace draft_ffn {
#define GROUP_DRAFT_MOE
#include "mega_dspark_moe_tp8.cpp"
#undef GROUP_DRAFT_MOE
} // namespace draft_ffn

#include "pure_k7_draft/native_draft_bindings_mla.hpp"

static_assert(WORKSPACE_BYTES == draft_group::ScratchBytes);
static_assert(dsv41_k7::kDraftLayers == draft_group::Layers);
static_assert(dsv41_k7::kSpecDraftTokens == dspark::WIDTH);
static_assert(HC_RING_ROWS == 3088 && HC_SLOT_ROWS == 16);

extern "C" __aicore__ __attribute__((minsize)) void kernel_entry(__gm__ int64_t* args) {
    const int banks = static_cast<int>(args[35]);
    draft_group::prime_layer_tables(args);
#pragma unroll 1
    for (int i = 0; i < draft_group::Layers; ++i) {
        const int bank = i % banks;
        dsv41_k7::draft::DraftLayerStages{}.attention({args, i, bank});
        draft_ffn::moe({args, i, bank});
#if defined(__DAV_CUBE__)
        // All next-layer pre-arrivals use FIX. Gate that pipe alone
        // behind the previous deferred waits and W2 retirement. The
        // next QA/KV weights can already be in flight on MTE2.
        if (i + 1 < draft_group::Layers) {
            mega_sync::aic_signal<13>();
            mega_sync::aic_wait<13, PIPE_FIX>();
        } else {
            pipe_barrier(PIPE_ALL);
        }
#endif
    }
}
