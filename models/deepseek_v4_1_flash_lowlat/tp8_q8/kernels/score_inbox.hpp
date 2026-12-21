// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "core.hpp"
namespace fast::scores {
#ifdef __DAV_VEC__
constexpr int Shard = 16160, All = 129280;
constexpr uint32_t TokenMask = (1u << 17) - 1;
constexpr int Mail = 65536, Pick = Mail + 512, Zeros = Pick + 256;

// Read eight (ID, FP32 score) records at once. Masks are applied only
// to the ID word. Exactly tied logits choose the smallest global ID.
template <int Pitch, int Count = 8>
__aicore__ inline void best(__ubuf__ uint32_t *src, __ubuf__ uint32_t *out) {
    static_assert(Count == 8 || Count == 32);
    __VEC_SCOPE__ {
        auto live = pset_b32(PAT_VL8);
        if constexpr (Count == 32)
            live = pset_b32(PAT_VL32);
        auto one = pset_b32(PAT_VL1);
        vector_s32 i, ids, selected;
        vector_u32 mask;
        vector_f32 values, top, level;
        vci(i, 0, INC_ORDER);
        vshls(i, i, (uint16_t)Pitch, live, MODE_ZEROING);
        vgather2((vector_u32 &)ids, src, (vector_u32 &)i, live);
        vgather2((vector_u32 &)values, src + 1, (vector_u32 &)i, live);
        vbr(mask, TokenMask);
        vand((vector_u32 &)ids, (vector_u32 &)ids, mask, live, MODE_ZEROING);
        vcmax(top, values, live, MODE_ZEROING);
        vdup(level, top, live, POS_LOWEST, MODE_ZEROING);
        MaskReg same;
        vcmp_eq(same, values, level, live);
        vcmin(selected, ids, same, MODE_ZEROING);
        vsts((vector_u32 &)selected, out, 0, ONEPT_B32, one);
        vsts((vector_u32 &)top, out, 1, ONEPT_B32, one);
    }
}
__aicore__ inline void zero_pad() {
    __VEC_SCOPE__ {
        vector_u32 z;
        vbr(z, 0U);
        auto p = pset_b32(PAT_ALL);
        vsts(z, (__ubuf__ uint32_t *)Zeros, 0, NORM_B32, p);
        vsts(z, (__ubuf__ uint32_t *)Zeros, 64, NORM_B32, p);
    }
}

template <bool Reset = true, int Stride = 64>
__aicore__ inline int receive(__gm__ uint64_t *src, uint32_t tag) {
    static_assert(Stride == 64 || (!Reset && Stride == 128));
    auto start = get_sys_cnt();
    const auto words = (volatile __ubuf__ uint32_t *)Mail;
    for (;;) {
        copy_gm_to_ubuf_align_v2((row)Mail, (bytes)src, 0, 8, 8, 0, 0, false, 0, Stride, 32);
        order<PIPE_MTE2, PIPE_S>();
        uint32_t changed = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            changed |= (words[i * 8] & ~TokenMask) ^ tag;
        if (!changed)
            break;
        if (get_sys_cnt() - start > 10000000u)
            return -1;
        order<PIPE_S, PIPE_MTE2>();
    }
    order<PIPE_S, PIPE_V>();
    best<3>((__ubuf__ uint32_t *)Mail, (__ubuf__ uint32_t *)Pick);
    if constexpr (Reset) {
        order<PIPE_V, PIPE_MTE3>();
        // Clear exactly this token's eight inbox lines before reuse.
        to_gm((bytes)src, Zeros, 1, 512, 512);
        order<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
    } else
        order<PIPE_V, PIPE_S>();
    return (int)*((__ubuf__ uint32_t *)Pick);
}
#endif
} // namespace fast::scores
