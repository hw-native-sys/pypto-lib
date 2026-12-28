// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// 12 Target lanes leave room for all 32 Engram, eight Source binder,
// eight RoPE and three independent draft weight tasks at entry.
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "schedule.hpp"
#include "schedule_vf.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    using namespace k7_moe;
    constexpr int Workers = 12;
    const int lane = get_block_idx(args);
    auto ws = reinterpret_cast<__gm__ Tensor*>(args[16]);
    if (get_block_num(args) != Workers || ws->shapes[0] != WorkspaceBytes) {
        trap();
        return;
    }
    auto raw = ws->buffer.addr + ws->start_offset;
    auto base = (raw + 511) & ~uint64_t(511);
    auto table = reinterpret_cast<__gm__ uint64_t*>(base + Lut);
    set_mask_norm();
    set_vector_mask(-1, -1);
    // Distinct staging buffers let the next owner's constants issue
    // while V expands this schedule and MTE3 publishes its predecessor.
#pragma clang loop unroll(disable)
    for (int owner = lane; owner < shape::Owners; owner += Workers) {
        const int stage = owner / Workers;
        Codes codes;
        Rows rows;
        TASSIGN(codes, stage * 512);
        TASSIGN(rows, 2048 + stage * shape::Slots * OwnerBytes);
        TEXPANDS(rows, uint32_t{0});
        placements(owner, codes);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        PtoSetWaitFlag<PIPE_S, PIPE_V>();
        expand_rows(codes.data(), rows.data());
        PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
        auto dst = reinterpret_cast<__gm__ uint8_t*>(base + Schedule + owner * OwnerBytes);
        pto_copy_ubuf_to_gm_align_v2(dst, reinterpret_cast<__ubuf__ uint8_t*>(rows.data()),
                                     0, shape::Slots, OwnerBytes, 0, 32 * OwnerBytes, OwnerBytes);
#pragma unroll
        for (int c = 0; c < 6; ++c) st_dev(codes.GetValue(shape::Slots + c), table + c * 32 + owner, 0);
    }
    // One descriptor load per tensor, with the extra four on two-owner
    // lanes. Only graph-lifetime addresses cross the task boundary.
    auto dst = reinterpret_cast<__gm__ uint64_t*>(raw + args[18]);
    const bool shared = args[17] == 1;
    for (int i = (lane + 4) % Workers; i < 16; i += Workers) {
        const int index = i;
        auto t = reinterpret_cast<__gm__ Tensor*>(args[index]);
        const int bytes = index == 0 || index == 4 ? 2 : index <= 5 ? 4 : 1;
        const uint64_t step = shared ? 0 : uint64_t(t->shapes[0] / 40) * t->strides[0] * bytes;
        uint64_t address = t->buffer.addr + t->start_offset * bytes;
#pragma clang loop unroll(disable)
        for (int layer = 0; layer < 40; ++layer, address += step) st_dev(address, dst + layer * 16 + index, 0);
    }
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}
