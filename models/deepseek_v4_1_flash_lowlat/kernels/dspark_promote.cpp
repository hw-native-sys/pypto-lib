// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "dspark_state.hpp"

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* cache = phase2_data<uint8_t>(args, 0);
    auto* cmp = phase2_data<uint8_t>(args, 1);
    auto* idx = phase2_data<uint8_t>(args, 2);
    auto* ring = phase2_data<float>(args, 3);
    auto* journal = phase2_data<float>(args, 4);
    auto* pages = phase2_data<int32_t>(args, 5);
    auto* request = phase2_data<int32_t>(args, 6);
    auto* acceptance = phase2_data<int32_t>(args, 7);
    int history = args[8];
    int per_source = history + M;
    int pages_per_source = args[9];
    int pos = request[0];
    int accepted = acceptance[Accepted];
    for (int layer = get_block_idx(args); layer < TargetLayers + 4; layer += get_block_num(args)) {
        if (layer < TargetLayers) {
            auto* base = reinterpret_cast<__gm__ uint32_t*>(cache + layer * WindowCarrier * CacheBytes);
            for (int row = 0; row < accepted; ++row) {
                int committed = (pos + row) % Window;
                copy_words(base + committed * (CacheBytes / 4), base + (Window + row) * (CacheBytes / 4), CacheBytes / 4);
            }
        } else {
            int source = layer - TargetLayers;
            int ratio = source == 3 ? 1 : 2;
            int page_size = source == 3 ? 128 : 64;
            for (int row = 0; row < accepted; ++row) {
                int absolute = pos + row;
                if (ratio == 2) {
                    copy_words(ring + (source * Ring + absolute % Ring) * RingWidth,
                               journal + (source * M + row) * RingWidth, RingWidth);
                }
                if ((absolute + 1) % ratio != 0) continue;
                int logical = absolute / ratio;
                int page = logical / page_size;
                if (page >= pages_per_source) continue;
                int target = pages[source * pages_per_source + page];
                if (target < 0 || target >= history / page_size) continue;
                int dst = source * per_source + target * page_size + logical % page_size;
                int src = source * per_source + history + row;
                copy_words(reinterpret_cast<__gm__ uint32_t*>(cmp + dst * CmpBytes),
                           reinterpret_cast<__gm__ uint32_t*>(cmp + src * CmpBytes), CmpBytes / 4);
                copy_words(reinterpret_cast<__gm__ uint32_t*>(idx + dst * IndexBytes),
                           reinterpret_cast<__gm__ uint32_t*>(idx + src * IndexBytes), IndexBytes / 4);
            }
        }
    }
#endif
}
