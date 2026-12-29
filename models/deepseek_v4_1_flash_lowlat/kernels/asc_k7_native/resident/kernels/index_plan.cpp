// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "resident_kernel_entry.hpp"
#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace dsv41;
using namespace pto;

DSV41_KERNEL_ENTRY(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    constexpr int Pool = 2048;
    int row = get_block_idx(args);
    auto* source = phase2_data<int32_t>(args, 0) + row * Pool;
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* out = phase2_data<int32_t>(args, 3) + row * (Pool + 16);
    const int req_anchor = ::dsv41::load_device_i32(request);
    const int req_width = ::dsv41::load_device_i32(request + 1);
    int length = row < req_width ? req_anchor + row + 1 : 0;
    if (length < 0) length = 0;
    int blocks = (length + 7) / 8;
    int count = 0;
    bool identity = blocks <= Pool;
    int page_rows = args[4], page_count = args[5], history = args[6];
    using Input = Tile<TileType::Vec, int32_t, 1, Pool>;
    using Plan = Tile<TileType::Vec, int32_t, 1, Pool + 16>;
    using Source = GlobalTensor<int32_t, TileShape2D<int32_t, 1, Pool>, BaseShape2D<int32_t, 1, Pool>>;
    using Destination = GlobalTensor<int32_t, TileShape2D<int32_t, 1, Pool + 16>,
                                    BaseShape2D<int32_t, 1, Pool + 16>>;
    Input pool;
    Plan plan;
    TASSIGN(pool, 0);
    TASSIGN(plan, Pool * sizeof(int32_t));
    Source src(source);
    TLOAD(pool, src);
    TEXPANDS(plan, -1);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    for (int i = 0; i < Pool; ++i) {
        int id = pool.GetValue(i);
        if (id < 0) break;
        if (id >= blocks) continue;
        identity = identity && id == count;
        plan.SetValue(count++, id);
    }
    identity = identity && count == blocks;
    int committed_pages = (req_anchor + page_rows - 1) / page_rows;
    if (committed_pages > page_count) identity = false;
    for (int page = 0; identity && page < committed_pages; ++page) {
        identity = pages[page] >= 0 && pages[page] < history / page_rows;
        if (page > 0) identity = identity && pages[page] == pages[page - 1] + 1;
    }
    plan.SetValue(Pool, identity);
    plan.SetValue(Pool + 1, count);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    Destination dst(out);
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(dst, plan);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
#endif
}
