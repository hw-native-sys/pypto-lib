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
    auto* ids = phase2_data<int32_t>(args, 0);
    auto* slots = phase2_data<int32_t>(args, 1);
    auto* indices = phase2_data<int32_t>(args, 2);
    auto* total = phase2_data<int32_t>(args, 3);
    auto* hash = phase2_data<int32_t>(args, 4);
    int keys = args[5], limit = args[6], capacity = args[7];
    int size = 2 * limit;
    for (int i = 0; i < size; ++i) hash[i] = -1;
    int count = 0;
    for (int i = 0; i < keys; ++i) {
        int id = ids[i];
        indices[i] = -1;
        if (id < 0 || id >= capacity) continue;
        unsigned bucket = (static_cast<unsigned>(id) * 2654435761u) & (size - 1);
        while (hash[bucket] >= 0 && slots[hash[bucket]] != id) bucket = (bucket + 1) & (size - 1);
        if (hash[bucket] < 0) {
            if (count == limit) {
                count = -1;
                break;
            }
            slots[count] = id;
            hash[bucket] = count++;
        }
        indices[i] = hash[bucket];
    }
    total[0] = count;
    if (count >= 0) {
        flush_row(slots, count * sizeof(int32_t));
        flush_row(indices, keys * sizeof(int32_t));
    }
    flush_row(total, 64);
#endif
}
