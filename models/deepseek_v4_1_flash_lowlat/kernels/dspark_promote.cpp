// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "dspark_state.hpp"

using namespace dsv41;
using namespace pto;

#ifdef __DAV_VEC__
namespace {
template <int Bytes>
__aicore__ inline void promote_row(__gm__ uint8_t* dst, __gm__ uint8_t* src)
{
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    if constexpr (Bytes == CmpBytes) {
        static_assert(CmpBytes == 320);
        ::pypto_direct::promote_compressed_row(src, dst);
        return;
    }
#endif
    constexpr int Padded = (Bytes + 31) / 32 * 32;
    Tile<TileType::Vec, uint8_t, 1, Padded, BLayout::RowMajor, 1, Bytes> tile;
    using Row = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, Bytes>, BaseShape2D<uint8_t, 1, Bytes>>;
    TASSIGN(tile, 0);
    Row input(src), output(dst);
    TLOAD(tile, input);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(output, tile);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
__aicore__ inline void promote_window(__gm__ uint8_t* dst, __gm__ uint8_t* src, int rows)
{
    if (rows == 0) return;
    using Chunk = Tile<TileType::Vec, uint8_t, Verify, CacheBytes, BLayout::RowMajor, DYNAMIC, CacheBytes>;
    using Shape = TileShape2D<uint8_t, DYNAMIC, CacheBytes>;
    using Stride = BaseShape2D<uint8_t, Verify, CacheBytes>;
    using Rows = GlobalTensor<uint8_t, Shape, Stride>;
    Chunk tile(rows);
    TASSIGN(tile, 0);
    Rows input(src, Shape(rows, CacheBytes)), output(dst, Shape(rows, CacheBytes));
    TLOAD(tile, input);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(output, tile);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
}  // namespace
#endif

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
    int pos = ::dsv41::load_device_i32(request);
    int accepted = ::dsv41::load_device_i32(acceptance + Accepted);
    const int workers = get_block_num(args);
    for (int job = get_block_idx(args); job < TargetLayers + 4 * accepted; job += workers) {
        if (job < TargetLayers) {
            auto* base = cache + job * WindowCarrier * CacheBytes;
            const int committed = pos % Window;
            const int prefix = min_int(accepted, Window - committed);
            promote_window(base + committed * CacheBytes, base + Window * CacheBytes, prefix);
            promote_window(base, base + (Window + prefix) * CacheBytes, accepted - prefix);
        } else {
            int source = (job - TargetLayers) / accepted;
            int row = (job - TargetLayers) % accepted;
            int ratio = source == 3 ? 1 : 2;
            int page_size = source == 3 ? 128 : 64;
            int absolute = pos + row;
            if (ratio == 2) {
                promote_row<RingWidth * sizeof(float)>(
                    reinterpret_cast<__gm__ uint8_t*>(ring + (source * Ring + absolute % Ring) * RingWidth),
                    reinterpret_cast<__gm__ uint8_t*>(journal + (source * M + row) * RingWidth));
            }
            if ((absolute + 1) % ratio != 0) continue;
            int logical = absolute / ratio;
            int page = logical / page_size;
            if (page >= pages_per_source) continue;
            int target = pages[source * pages_per_source + page];
            if (target < 0 || target >= history / page_size) continue;
            int dst = source * per_source + target * page_size + logical % page_size;
            int src = source * per_source + history + row;
            promote_row<CmpBytes>(cmp + dst * CmpBytes, cmp + src * CmpBytes);
            promote_row<IndexBytes>(idx + dst * IndexBytes, idx + src * IndexBytes);
        }
    }
#endif
}
