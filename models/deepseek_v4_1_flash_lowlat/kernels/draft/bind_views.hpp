// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Only graph-lifetime inputs cross the task boundary. Copy the eight
// attention views themselves because the original call frame can retire.
#pragma once
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "context_layout.hpp"

__aicore__ inline void bind_draft_views(__gm__ int64_t* args) {
    const int worker = get_block_idx(args);
    auto* ws = reinterpret_cast<__gm__ Tensor*>(args[24]);
    auto* base = reinterpret_cast<__gm__ uint8_t*>(ws->buffer.addr) + ws->start_offset;
    if (worker < 3) {
        const int banks = static_cast<int>(args[25]), bank = worker % banks;
        auto* dst = reinterpret_cast<__gm__ uint64_t*>(base + draft_group::AttentionBytes) + worker * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            auto* t = reinterpret_cast<__gm__ Tensor*>(args[i]);
            const int bytes = i == 0 || i == 4 ? 2 : (i <= 5 ? 4 : 1);
            const uint64_t step = static_cast<uint64_t>(t->shapes[0] / banks) * t->strides[0];
            st_dev(static_cast<uint64_t>(t->buffer.addr) + (t->start_offset + bank * step) * bytes, dst + i, 0);
        }
        dsb(DSB_DDR);
    } else {
        const int index = 2 * (worker - 3);
        static_assert(sizeof(Tensor) == 128);
        using Word = pto::GlobalTensor<uint8_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>>;
        // The four copy workers each own two disjoint 128-byte UB slots.
        pto::Tile<pto::TileType::Vec, uint8_t, 1, 128> view[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            Word source(reinterpret_cast<__gm__ uint8_t*>(args[16 + index + i]));
            pto::TASSIGN(view[i], i * 128);
            pto::TLOAD(view[i], source);
        }
        pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            Word target(base + draft_group::ViewOffset + (index + i) * sizeof(Tensor));
            pto::TSTORE(target, view[i]);
        }
        pipe_barrier(PIPE_ALL);
    }
}
