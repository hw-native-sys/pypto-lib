// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "index_candidates.hpp"

using namespace dsv41;
using namespace pto;

#ifdef __DAV_VEC__
namespace {
template <int Width>
using WordTile = Tile<TileType::Vec, int32_t, 1, Width>;
template <int Width>
using GlobalRow = GlobalTensor<int32_t, TileShape2D<int32_t, 1, Width>, BaseShape2D<int32_t, 1, Width>>;

template <int Keep>
__aicore__ inline void load_candidates(WordTile<2 * Keep>& tile, __gm__ int32_t* input, event_t event)
{
    GlobalRow<2 * Keep> source(input);
    TLOAD(tile, source);
    set_flag(PIPE_MTE2, PIPE_S, event);
}

template <int Keep>
__aicore__ inline void merge(__gm__ int64_t* args, int row)
{
    const int rows = args[4], sources = args[6];
    auto* input = phase2_data<int32_t>(args, 0);
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* out = phase2_data<int32_t>(args, 3) + row * Keep;
    const int page_rows = args[7], page_count = args[8], history = args[9], ratio = args[10];
    const bool physical = args[11];

    WordTile<2 * Keep> buffers[2], retained;
    WordTile<Keep> result;
    TASSIGN(buffers[0], 0);
    TASSIGN(buffers[1], 2 * Keep * sizeof(int32_t));
    TASSIGN(retained, 4 * Keep * sizeof(int32_t));
    TASSIGN(result, 6 * Keep * sizeof(int32_t));
    auto* heap = reinterpret_cast<__ubuf__ IndexPair*>(retained.data());
    auto* ids = reinterpret_cast<__ubuf__ int32_t*>(result.data());
    TEXPANDS(result, -1);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

    int count = 0;
    bool heapified = false;
    if (row < request[1]) {
        for (int peer = 0; peer < sources && peer < 2; ++peer)
            load_candidates<Keep>(buffers[peer], input + (peer * rows + row) * Keep * 2, static_cast<event_t>(peer));
        for (int peer = 0; peer < sources; ++peer) {
            const auto event = static_cast<event_t>(peer % 2);
            wait_flag(PIPE_MTE2, PIPE_S, event);
            auto* data = reinterpret_cast<__ubuf__ IndexPair*>(buffers[peer % 2].data());
            for (int col = 0; col < Keep; ++col) {
                const IndexPair value = read_pair(data, col);
                if (value.id < 0) break;
                if (!heapified && count < Keep) {
                    write_pair(heap, count++, value);
                    continue;
                }
                if (!heapified) {
                    for (int node = count / 2 - 1; node >= 0; --node) {
                        sift(heap, count, read_pair(heap, node), node);
                    }
                    heapified = true;
                }
                add_pair(heap, Keep, count, value);
            }
            if (peer + 2 < sources) {
                set_flag(PIPE_S, PIPE_MTE2, event);
                wait_flag(PIPE_S, PIPE_MTE2, event);
                load_candidates<Keep>(buffers[peer % 2], input + ((peer + 2) * rows + row) * Keep * 2, event);
            }
        }
        bool sorted = true;
        for (int i = 0; i < count; ++i) {
            ids[i] = heap[i].id;
            if (i > 0) sorted = sorted && ids[i - 1] < ids[i];
        }
        if (!sorted) sort_ids(ids, count);
        if (physical) {
            const int anchor = request[0];
            for (int i = 0; i < count; ++i)
                ids[i] = physical_key(ids[i], anchor, ratio, row, page_rows, pages, page_count, history);
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    GlobalRow<Keep> dst(out);
    TSTORE(dst, result);
    pipe_barrier(PIPE_MTE3);
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    const int row = get_block_idx(args);
    if (args[5] == 512) merge<512>(args, row);
    else merge<2048>(args, row);
#endif
}
