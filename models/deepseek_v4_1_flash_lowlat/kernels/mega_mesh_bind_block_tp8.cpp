// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "pure_k7_mla/block_layout.hpp"
#include "pure_k7_mla/reuse_v2/packet.hpp"
#define kernel_entry inline bind_source_row
#include "pure_k7_source/bind_source.cpp"
#undef kernel_entry

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int lane = get_block_idx(args);
    if (get_block_num(args) != 10) trap();
    bind_source_row(args);
    auto base = reinterpret_cast<__gm__ uint8_t*>(source_bank::row(args, 26, 10));
    // The v2 weight carrier starts with the four unchanged compressor
    // gains. Its trailing bank bytes do not contribute to the gain stride.
    auto carrier = reinterpret_cast<__gm__ Tensor*>(args[17]);
    const bool packed = carrier->shapes[0] > 4 * 512;
    const uint64_t gains = carrier->buffer.addr + carrier->start_offset * sizeof(bfloat16_t);
    if (packed && lane < 4) {
        st_dev(gains + lane * 512 * sizeof(bfloat16_t),
               source_bank::row(args, 26, lane) + source_bank::CMP_NORM, 0);
    }
    for (int i = lane; i < 17; i += 10) {
        auto src = reinterpret_cast<__gm__ Tensor*>(args[i < 12 ? i : i + 9]);
        auto dst = reinterpret_cast<__gm__ Tensor*>(base + i * block_layout::ViewBytes);
        if (packed && i == source_bank::WQA) {
            // Reuse reads all ten projections from this single view.
            // Fresh and Source still use their own original NZ rows.
            const uint32_t count = args[27] == 1 ? 1 : 38;
            if (carrier->shapes[0] * 2 != reuse_v2::GainBytes + count * reuse_v2::Bank::bytes) trap();
            st_dev(gains + reuse_v2::GainBytes, &dst->buffer.addr, 0);
            st_dev(uint64_t{0}, &dst->start_offset, 0);
            st_dev(count, dst->shapes, 0);
            st_dev(uint32_t{reuse_v2::Bank::bytes}, dst->strides, 0);
            continue;
        }
        st_dev(src->buffer.addr, &dst->buffer.addr, 0);
        st_dev(src->start_offset, &dst->start_offset, 0);
        st_dev(src->shapes[0], dst->shapes, 0);
        st_dev(src->strides[0], dst->strides, 0);
    }
    dsb(DSB_DDR);
}
