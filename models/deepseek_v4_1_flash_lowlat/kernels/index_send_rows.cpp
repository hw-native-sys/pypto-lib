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

#ifdef __DAV_VEC__
namespace {

template <int Words>
__aicore__ inline void copy_index_rows(__gm__ int32_t* target, __gm__ int32_t* source, int rows)
{
    using Chunk = Tile<TileType::Vec, int32_t, 1, Words>;
    Chunk ping, pong;
    TASSIGN(ping, 0);
    TASSIGN(pong, Words * sizeof(int32_t));
    GM<int32_t, DYNAMIC, Words> src(source, {rows, Words}, {rows, Words});
    GM<int32_t, DYNAMIC, Words> dst(target, {rows, Words}, {rows, Words});
    pto::comm::TPUT(dst, src, ping, pong);
    pipe_barrier(PIPE_ALL);
    dcci(target, SINGLE_CACHE_LINE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* local = data<int32_t>(args, 0);
    auto* inbox = data<int32_t>(args, 1);
    auto* signal = data<int32_t>(args, 2);
    auto* state = data<int32_t>(args, 3);
    const int rank = args[4], tp = args[5], rows = args[6], words = args[7], section = args[8];
    auto* inbox_ctx = reinterpret_cast<__gm__ int64_t*>(args[10]);
    auto* signal_ctx = reinterpret_cast<__gm__ int64_t*>(args[11]);
    dcci(state, SINGLE_CACHE_LINE);
    const int epoch = state[0] + static_cast<int>(args[9]);
    const int lane = (epoch - 1) % 2;
    for (int link = get_block_idx(args); link < tp - 1; link += get_block_num(args)) {
        const int peer = link + (link >= rank);
        auto* target = mesh_peer_address(inbox, inbox_ctx, peer) + (lane * tp + rank) * rows * words;
        if (words == 1024) copy_index_rows<1024>(target, local, rows);
        else copy_index_rows<4096>(target, local, rows);
        auto* arrival = mesh_peer_address(signal, signal_ctx, peer) + (lane * 3 * tp + section + rank) * 32;
        mesh_peer_epoch(arrival, epoch);
    }
#endif
}
