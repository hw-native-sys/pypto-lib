// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "mesh_peer_put.hpp"

using namespace dsv41;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* scores = data<int32_t>(args, 0);
    auto* ids = data<int32_t>(args, 1);
    auto* inbox = data<int32_t>(args, 2);
    auto* signal = data<int32_t>(args, 3);
    auto* state = data<int32_t>(args, 4);
    const int rank = args[5], tp = args[6], rows = args[7];
    auto* inbox_ctx = reinterpret_cast<__gm__ int64_t*>(args[9]);
    auto* signal_ctx = reinterpret_cast<__gm__ int64_t*>(args[10]);
    dcci(state, SINGLE_CACHE_LINE);
    dcci(scores, SINGLE_CACHE_LINE);
    dcci(ids, SINGLE_CACHE_LINE);
    const int epoch = state[0] + static_cast<int>(args[8]);
    const int lane = (epoch - 1) % 2;
    auto* payload = reinterpret_cast<__ubuf__ int32_t*>(0);
    for (int word = 0; word < 16; ++word) payload[word] = 0;
    for (int row = 0; row < rows; ++row) {
        payload[2 * row] = scores[row];
        payload[2 * row + 1] = ids[row];
    }
    Tile<TileType::Vec, int32_t, 1, 16> buffer;
    TASSIGN(buffer, 0);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    for (int link = get_block_idx(args); link < tp - 1; link += get_block_num(args)) {
        const int peer = link + (link >= rank);
        auto* target = mesh_peer_address(inbox, inbox_ctx, peer) + (lane * tp + rank) * 16;
        GM<int32_t, 1, 16> dst(target);
        TSTORE(dst, buffer);
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        auto* arrival = mesh_peer_address(signal, signal_ctx, peer) + (lane * 2 * tp + rank) * 32;
        mesh_peer_epoch(arrival, epoch);
    }
#endif
}
