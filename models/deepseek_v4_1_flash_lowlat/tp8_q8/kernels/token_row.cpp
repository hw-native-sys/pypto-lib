// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// A vocabulary row has exactly one TP owner. Deliver that BF16 row
// directly and initialize all four HC planes in the same AIV launch.
#include "core.hpp"
namespace fast::embed {
#ifdef __DAV_VEC__
constexpr int D = 5120, Shard = 16160, World = 8, Width = D / World;
constexpr int Stride = 2 * D, Page = World * 16 * Stride, Flags = 8 * Stride + 128;
constexpr int Data = 0, Row = 12288, Zero = Row + 4 * Width * 4, Mix = Zero + 4 * Width * 4,
              Ready = Mix + 256;
static_assert(Ready + 512 <= 64 * 1024 && Flags + 7 * Stride + 512 < 16 * Stride);
__aicore__ inline void constants(uint32_t epoch) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_u32 flag;
        vbr(flag, epoch);
        vsts(flag, (__ubuf__ uint32_t *)Ready, 0, NORM_B32, p);
        vsts(flag, (__ubuf__ uint32_t *)Ready, 64, NORM_B32, p);
        vector_f32 z, one;
        vbr(z, 0.f);
        vbr(one, 1.f);
        for (uint16_t j = 0; j < 40; ++j)
            vsts(z, (__ubuf__ float *)Zero, j * 64, NORM_B32, p);
        vector_s32 lane, mod, mask;
        vci(lane, 0, INC_ORDER);
        vbr(mask, 3);
        vand(mod, lane, mask, p, MODE_ZEROING);
        MaskReg first;
        vcmps_eq(first, mod, 0, p);
        vsel(one, one, z, first);
        vsts(one, (__ubuf__ float *)Mix, 0, NORM_B32, p);
    }
}
__aicore__ inline void expand(__ubuf__ bfloat16_t *input) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        for (uint16_t j = 0; j < 10; ++j) {
            vector_bf16 value;
            vector_f32 f;
            vlds(value, input, j * 64, UNPK_B16);
            vcvt(f, value, p, PART_EVEN);
            // Include the zero contribution of the unowned shards.
            vadds(f, f, 0.f, p, MODE_ZEROING);
            vcvt(value, f, p, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(f, value, p, PART_EVEN);
#pragma unroll
            for (uint16_t stream = 0; stream < 4; ++stream)
                vsts(f, (__ubuf__ float *)Row, stream * Width + j * 64, NORM_B32, p);
        }
    }
}
using word = __gm__ uint32_t *;
__aicore__ inline void run(args_t a) {
    const int i = get_block_idx(a), t = i / 8, lane = i & 7;
    const int rank = (int)a[5], epoch = (int)a[6], rows = (int)a[7];
    auto ctx = (__gm__ uint64_t *)a[8];
    auto local = (bytes)arg<bfloat16_t>(a, 2) + (epoch - 1) * Page + t * Stride;
    uint32_t id = (uint32_t)ld_dev((__gm__ uint64_t *)(arg<int64_t>(a, 0) + t), 0);
    const bool valid = t < rows && id < Shard * World;
    const int owner = valid ? int(id) / Shard : -1;
    const uint32_t tag = uint32_t(epoch) << 20 | id;
    constants(tag);
    if (i == 0) {
        order<PIPE_V, PIPE_MTE3>(1);
        to_gm(arg(a, 4), Mix, 1, 256, 256);
    }
    // Assemble the row once on the owner's local page. Only the epoch
    // notification travels before a reader issues its own remote DMA.
    // All 64 lanes participate, including the draft's unused last row.
    const int col = lane * Width * 2;
    if (owner == rank) {
        to_ub(Data, arg(a, 1) + (id - owner * Shard) * Stride + col, Width * 2);
        order<PIPE_MTE2, PIPE_MTE3>();
        to_gm(local + col, Data, 1, Width * 2, Width * 2);
    }
    ffts_cross_core_sync(PIPE_MTE3, (10u << 8) | 1u);
    wait_flag_dev(PIPE_S, 10);
    if (valid) {
        if (owner == rank) {
            if (lane != rank) {
                auto dst = (bytes)(ctx[2 + lane] - ctx[2 + rank] + (uint64_t)local);
                order<PIPE_S, PIPE_MTE3>();
                order<PIPE_V, PIPE_MTE3>();
                to_gm(dst + Flags, Ready, 1, 512, 512);
            }
            order<PIPE_MTE2, PIPE_V>();
        } else {
            auto entered = get_sys_cnt();
            auto flag = (word)(local + Flags + lane * 64);
            while (ld_dev(flag, 0) != tag) {
                if (get_sys_cnt() - entered > 10000000UL) {
                    st_dev(0x7fc00000u, (word)(arg<float>(a, 3) + t * 4 * D + lane * Width), 0);
                    dsb(DSB_DDR);
                    return;
                }
            }
            st_dev(0u, flag, 0);
            dsb(DSB_DDR);
            order<PIPE_S, PIPE_MTE2>();
            const auto source = (bytes)(ctx[2 + owner] - ctx[2 + rank] + (uint64_t)local);
            to_ub(Data, source + col, Width * 2);
            order<PIPE_MTE2, PIPE_V>();
        }
        expand((__ubuf__ bfloat16_t *)Data);
    }
    order<PIPE_V, PIPE_MTE3>();
    auto dst = (bytes)(arg<float>(a, 3) + t * 4 * D + lane * Width);
    to_gm(dst, valid ? Row : Zero, 4, Width * 4, D * 4);
    to_gm(dst + 8 * 4 * D * 4, Zero, 4, Width * 4, D * 4);
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace fast::embed
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
#ifdef __DAV_VEC__
    fast::embed::run(args);
#endif
}
