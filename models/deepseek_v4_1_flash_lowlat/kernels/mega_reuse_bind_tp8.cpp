// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One row per layer. Only graph-lifetime input addresses cross the task boundary.
#include "mega_reuse_pair_layout.hpp"

namespace {
template <int Index, int Bytes, uint64_t Elements>
__aicore__ inline void bind_weight(__gm__ int64_t* args, __gm__ uint64_t* table, int bank) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[Index]);
    uint64_t offset = (tensor->start_offset + bank * Elements) * Bytes;
    st_dev(static_cast<uint64_t>(tensor->buffer.addr) + offset, table + Index, 0);
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    constexpr uint64_t D = 5120;
    constexpr int Experts = 384;
    const int layer = get_block_idx(args);
    const int bank = args[17] == 1 ? 0 : layer;
    auto table = reuse_pair::weights(args, 16, layer);
    bind_weight<0, 2, D>(args, table, bank);
    bind_weight<1, 4, 24 * 4 * D>(args, table, bank);
    bind_weight<2, 4, 3>(args, table, bank);
    bind_weight<3, 4, 24>(args, table, bank);
    bind_weight<4, 2, Experts * D>(args, table, bank);
    bind_weight<5, 4, Experts>(args, table, bank);
    bind_weight<6, 1, Experts * D * 320>(args, table, bank);
    bind_weight<7, 1, Experts * D * 640 / 32>(args, table, bank);
    bind_weight<8, 1, Experts * D * 320 / 2>(args, table, bank);
    bind_weight<9, 1, Experts * D * 320 / 32>(args, table, bank);
    bind_weight<10, 1, D * 288>(args, table, bank);
    bind_weight<11, 1, D * 288 / 32>(args, table, bank);
    bind_weight<12, 1, D * 320>(args, table, bank);
    bind_weight<13, 1, D * 320 / 32>(args, table, bank);
    bind_weight<14, 1, D * 288>(args, table, bank);
    bind_weight<15, 1, D * 288 / 32>(args, table, bank);
    dsb(DSB_DDR);
}
