// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "mxfp8_projection_m16.hpp"
#include <pto/comm/pto_comm_inst.hpp>

using namespace dsv41;

#ifdef __DAV_VEC__
namespace {

template <typename T>
__aicore__ inline __gm__ T* peer_view(__gm__ T* local, __gm__ int64_t* ctx, int peer)
{
    const auto home = static_cast<int>(ctx[0]);
    const auto offset = ctx[peer + 2] - ctx[home + 2];
    return reinterpret_cast<__gm__ T*>(reinterpret_cast<uint64_t>(local) + offset);
}

__aicore__ inline void notify(__gm__ int32_t* flag, int epoch)
{
    using Flag = GlobalTensor<int32_t, TileShape2D<int32_t, 1, 1>, BaseShape2D<int32_t, 1, 1>>;
    Flag target(flag);
    pto::comm::TNOTIFY(target, epoch, pto::comm::NotifyOp::Set);
}

template <int ChunkRows, int ChunkCols, int Words>
__aicore__ __attribute__((always_inline)) inline void copy_rows(
    __gm__ float* target, __gm__ float* source, int count, int stages)
{
    constexpr int Width = 5120;
    using Chunk = Tile<TileType::Vec, float, ChunkRows, ChunkCols, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
    using View = GM<float, DYNAMIC, Words>;
    Chunk ping(stages, ChunkCols), pong(stages, ChunkCols);
    TASSIGN(ping, 0);
    TASSIGN(pong, ChunkRows * ChunkCols * sizeof(float));
    View src(source, {count, Words}, {count, Words});
    View dst(target, {count, Words}, {count, Width});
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
    auto* local = data<float>(args, 0);
    auto* inbox = data<float>(args, 1);
    auto* signal = data<int32_t>(args, 2);
    auto* base = data<int32_t>(args, 3);
    const int rank = args[4], ranks = args[5], rows = args[6], shards = args[7];
    const int words = args[8];
    auto* inbox_ctx = reinterpret_cast<__gm__ int64_t*>(args[10]);
    auto* signal_ctx = reinterpret_cast<__gm__ int64_t*>(args[11]);
    dcci(base, SINGLE_CACHE_LINE);
    const int epoch = base[0] + static_cast<int>(args[9]);
    const int lane = (epoch - 1) % 2;
    for (int job = get_block_idx(args); job < (ranks - 1) * shards; job += get_block_num(args)) {
        const int link = job / shards;
        const int shard = job % shards;
        const int peer = link + (link >= rank);
        const int first = shard * rows / shards;
        const int count = (shard + 1) * rows / shards - first;
        auto* target = peer_view(inbox, inbox_ctx, peer) + (((lane * ranks + rank) * rows) + first) * 5120;
        if (words == 2560) copy_rows<M, 1280, 2560>(target, local + first * words, count, count);
        else copy_rows<1, 5120, 5120>(target, local + first * words, count, 1);
        auto* flag = peer_view(signal, signal_ctx, peer) + (lane * 3 * ranks + shard * ranks + rank) * 32;
        notify(flag, epoch);
    }
#endif
}
