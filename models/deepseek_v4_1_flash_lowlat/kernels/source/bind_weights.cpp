// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Bind only immutable graph inputs. The Source and fresh SWA rows are cache-line disjoint.
#include <pto/pto-inst.hpp>
#include "weights.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    using namespace source_bank;
    int source = get_block_idx(args);
    int layer = source < 3 ? 2 + source * 6 : 20 + (source - 3) * 4;
    int banks = static_cast<int>(args[27]);
    auto dst = row(args, 26, source);
    if (source >= 8) {
        // The two fresh layers share the QKV prefix and append sink and O-A/B.
        for (int i = 0; i < 17; ++i) {
            auto t = reinterpret_cast<__gm__ Tensor*>(args[i < 12 ? i : i + 9]);
            int bytes = (i >= FUNCTION && i <= HC_BASE) || i == 12 ? 4 :
                        i == NORM_WEIGHT || i == Q_NORM || i == KV_NORM ? 2 : 1;
            uint64_t offset = source == 9 && banks == 40 ? uint64_t(t->shapes[0] / 40) * t->strides[0] : 0;
            st_dev(t->buffer.addr + (t->start_offset + offset) * bytes, dst + i, 0);
        }
        dsb(DSB_DDR);
        return;
    }
#pragma unroll
    for (int i = 0; i <= INDEX_NORM; ++i) {
        // C2A has three separate compressor banks. L20 has a single WKV.
        if (source >= 4 && i >= CMP_WKV) break;
        int input = (i == CMP_WKV && source == 3) ? 20 : i;
        if (i == CMP_WGATE && source == 3) continue;
        auto t = reinterpret_cast<__gm__ Tensor*>(args[input]);
        int count = i < INDEX_WQB ? banks : (i == CMP_WKV || i == CMP_WGATE) ? (source == 3 ? 1 : 3)
                                           : i == CMP_NORM ? 4 : 8;
        int index = count == 1 ? 0 : i < INDEX_WQB ? layer : source;
        int bytes = i >= FUNCTION && i <= HC_BASE ? 4 :
                    i == NORM_WEIGHT || i == Q_NORM || i == KV_NORM || i >= INDEX_W ? 2 : 1;
        uint64_t stride = uint64_t(t->shapes[0] / count) * t->strides[0];
        uint64_t address = t->buffer.addr + (t->start_offset + index * stride) * bytes;
        st_dev(address, dst + i, 0);
    }
    dsb(DSB_DDR);
}
