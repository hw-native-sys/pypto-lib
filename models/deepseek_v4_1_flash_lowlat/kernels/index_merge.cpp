// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "index_candidates.hpp"

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    int row = get_block_idx(args);
    int rows = args[5], keep = args[6], tp = args[7];
    auto* input = phase2_data<IndexPair>(args, 0);
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* scratch = phase2_data<IndexPair>(args, 3) + row * keep;
    auto* out = phase2_data<int32_t>(args, 4) + row * keep;
    int page_rows = args[8], page_count = args[9], history = args[10], ratio = args[11];
    bool physical = args[12];
    int count = 0;
    bool sorted = true;
    if (row < request[1]) {
        if (tp == 1) {
            auto* source = input + row * keep;
            int previous = -1;
            for (int col = 0; col < keep; ++col) {
                int id = source[col].id;
                if (id < 0) break;
                sorted = sorted && previous < id;
                previous = id;
                out[count++] = id;
            }
        } else {
            for (int rank = 0; rank < tp; ++rank) {
                auto* source = input + (rank * rows + row) * keep;
                for (int col = 0; col < keep; ++col) {
                    IndexPair candidate = read_pair(source, col);
                    if (candidate.id < 0) break;
                    add_pair(scratch, keep, count, candidate);
                }
            }
            for (int i = 0; i < count; ++i) out[i] = scratch[i].id;
            sorted = false;
        }
    }
    if (!sorted) sort_ids(out, count);
    for (int i = 0; i < count && physical; ++i) {
        out[i] = physical_key(out[i], request[0], ratio, row, page_rows, pages, page_count, history);
    }
    for (int i = count; i < keep; ++i) out[i] = -1;
    flush_row(out, keep * sizeof(int));
#endif
}
