// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "phase2_codec.hpp"

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    constexpr int Pool = 2048;
    int row = get_block_idx(args);
    auto* source = phase2_data<int32_t>(args, 0) + row * Pool;
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* out = phase2_data<int32_t>(args, 3) + row * (Pool + 16);
    int length = row < request[1] ? request[0] + row + 1 : 0;
    if (length < 0) length = 0;
    int blocks = (length + 7) / 8;
    int count = 0;
    bool identity = blocks <= Pool;
    int page_rows = args[4], page_count = args[5], history = args[6];
    for (int i = 0; i < Pool; ++i) {
        int id = source[i];
        if (id < 0) break;
        if (id >= blocks) continue;
        identity = identity && id == count;
        out[count++] = id;
    }
    identity = identity && count == blocks;
    int committed_pages = (request[0] + page_rows - 1) / page_rows;
    if (committed_pages > page_count) identity = false;
    for (int page = 0; identity && page < committed_pages; ++page) {
        identity = pages[page] >= 0 && pages[page] < history / page_rows;
        if (page > 0) identity = identity && pages[page] == pages[page - 1] + 1;
    }
    for (int i = count; i < Pool; ++i) out[i] = -1;
    out[Pool] = identity;
    out[Pool + 1] = count;
    flush_row(out, (Pool + 16) * sizeof(int));
#endif
}
