// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Three consecutive TP8 draft layers on the same 32 mixed clusters.
#include "mega_dspark_group.hpp"
#include "routed_nz_vf.hpp"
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
