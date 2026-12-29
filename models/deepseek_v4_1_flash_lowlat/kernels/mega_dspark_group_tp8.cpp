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
#include "intrinsic.h"

namespace draft_group {
constexpr int Layers = 3;
constexpr int WeightCount = 16;
constexpr int ScratchBytes = 901632;
constexpr int Workspace = 28;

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
            if (i <= 27) return raw[i - 2];
            if (i <= 29) return raw[i - 1];
            if (i == 33) return 82 + 2 * layer;
            if (i == 34) return 7;
            if (i == 35) return layer != 0;
            return raw[i + 2];
        }
    }
};
} // namespace draft_group

#include "routed_nz_vf.hpp"
#include "mega_moe_prolog_vf.hpp"
#define GROUP_DRAFT_ATTN
#include "mega_dspark_attn_tp8.cpp"
#undef GROUP_DRAFT_ATTN

namespace draft_ffn {
#define GROUP_DRAFT_MOE
#include "mega_dspark_moe_tp8.cpp"
#undef GROUP_DRAFT_MOE
} // namespace draft_ffn

static_assert(WORKSPACE_BYTES == draft_group::ScratchBytes);

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int banks = static_cast<int>(args[35]);
#pragma unroll 1
    for (int i = 0; i < draft_group::Layers; ++i) {
        auto table = draft_group::weights(args, draft_group::Workspace, i);
        dcci(table, cache_line_t::SINGLE_CACHE_LINE);
        dcci(table + 7, cache_line_t::SINGLE_CACHE_LINE);
        dcci(table + 15, cache_line_t::SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
        const int bank = i % banks;
        run_draft_attention({args, i, bank});
        draft_ffn::run_draft_moe({args, i, bank});
#if defined(__DAV_CUBE__)
        // The attention projection and the MoE use independent generations
        // of the same Cube tickets. W2 already retires all AIVs on V12.
        if (i + 1 < draft_group::Layers) {
            mega_sync::aic_signal<13>();
            mega_sync::aic_wait<13, PIPE_S>();
        }
#endif
    }
}
