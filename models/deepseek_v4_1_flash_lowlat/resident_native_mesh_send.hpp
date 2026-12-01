// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "kernels/mxfp8_projection_m16.hpp"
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
    __gm__ float* target, __gm__ float* source, int count, int stages, int pitch)
{
    using Chunk = Tile<TileType::Vec, float, ChunkRows, ChunkCols, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
    using View = GM<float, DYNAMIC, Words>;
    Chunk ping(stages, ChunkCols);
    TASSIGN(ping, 0);
#ifndef RESIDENT_WIDE_SEND
    Chunk pong(stages, ChunkCols);
    TASSIGN(pong, ChunkRows * ChunkCols * sizeof(float));
#endif
    View src(source, {count, Words}, {count, Words});
    View dst(target, {count, Words}, {count, pitch});
#ifdef RESIDENT_WIDE_SEND
    pto::comm::TPUT(dst, src, ping);
#else
    pto::comm::TPUT(dst, src, ping, pong);
#endif
    pipe_barrier(PIPE_ALL);
    dcci(target, SINGLE_CACHE_LINE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

constexpr int MeshWireWords = 2560;
constexpr int MeshSignalPitch = 32;

__aicore__ __attribute__((noinline)) void send_resident_shard(
    __gm__ float* target, __gm__ float* source, __gm__ int32_t* flag, int count, int epoch)
{
    constexpr int MaxRows = 3;
    constexpr int SignalWords = 8;
    static_assert(SignalWords < MeshSignalPitch);
    using Payload = Tile<TileType::Vec, float, MaxRows, MeshWireWords, BLayout::RowMajor, DYNAMIC, MeshWireWords>;
    using Signal = Tile<TileType::Vec, int32_t, 1, SignalWords>;
    Payload ping(count);
    Signal ready;
    TASSIGN(ping, 0);
    TASSIGN(ready, MaxRows * MeshWireWords * sizeof(float));
    GM<float, DYNAMIC, MeshWireWords> src(source, {count, MeshWireWords}, {count, MeshWireWords});
    GM<float, DYNAMIC, MeshWireWords> dst(target, {count, MeshWireWords}, {count, MeshWireWords});
    GM<int32_t, 1, SignalWords> signal_dst(flag);
    TLOAD(ping, src);
    auto* signal = (__ubuf__ int32_t*)ready.data();
    signal[0] = epoch;
    for (int word = 1; word < SignalWords; ++word) signal[word] = 0;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE<TStoreL2Hint::NotAllocClean>(dst, ping);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
    // The scalar fence must complete before MTE3 can publish the peer epoch.
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    TSTORE<TStoreL2Hint::NotAllocClean>(signal_dst, ready);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    dsb(DSB_DDR);
}

}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args, bool tight, int packet_rows = 0,
                                      int guard_rows = 0, bool direct = false, int explicit_job = -1)
{
#ifdef __DAV_VEC__
    auto* local = resident::mesh_data<float>(args, 0);
    auto* inbox = resident::mesh_data<float>(args, 1);
    auto* signal = resident::mesh_data<int32_t>(args, 2);
    auto* base = resident::mesh_data<int32_t>(args, 3);
    const int rank = args[4], ranks = args[5], rows = packet_rows ? packet_rows : args[6], shards = args[7];
    const int words = args[8];
    auto* inbox_ctx = reinterpret_cast<__gm__ int64_t*>(args[10]);
    auto* signal_ctx = reinterpret_cast<__gm__ int64_t*>(args[11]);
#if defined(RESIDENT_FAST) && !defined(RESIDENT_DEVICE_EPOCH)
    const int epoch = args[13];
#else
    dcci(base, SINGLE_CACHE_LINE);
    const int epoch = base[0] + static_cast<int>(args[9]);
#endif
    const int lane = (epoch - 1) % args[12];
#ifdef RESIDENT_EVEN_SEND
    const int worker = get_block_idx(args) / 2;
#else
    const int worker = get_block_idx(args);
#endif
    const int pitch = tight ? words : 5120;
    const int rank_pitch = (rows + guard_rows) * pitch;
    const int own_offset = (lane * ranks + rank) * rank_pitch;
    if (direct) local = inbox + own_offset;
    const int total_jobs = (ranks - 1) * shards;
    const int start_job = explicit_job >= 0 ? explicit_job : worker;
    const int stride = explicit_job >= 0 ? total_jobs : get_block_num(args);
    for (int job = start_job; job < total_jobs; job += stride) {
        const int link = job / shards;
        const int shard = job % shards;
        const int peer = link + (link >= rank);
        const int first = shard * rows / shards;
        const int count = (shard + 1) * rows / shards - first;
        auto* target = peer_view(inbox, inbox_ctx, peer) + own_offset + first * pitch;
        auto* flag = peer_view(signal, signal_ctx, peer) + (lane * 3 * ranks + shard * ranks + rank) * MeshSignalPitch;
        if (tight && direct && shards == 2 && words == MeshWireWords && (rows == 5 || rows == 6)) {
            send_resident_shard(target, local + first * words, flag, count, epoch);
            continue;
        }
#ifdef RESIDENT_WIDE_SEND
        if (words == 2560) copy_rows<6, 2560, 2560>(target, local + first * words, count, count, pitch);
#else
        if (words == 2560) copy_rows<M, 1280, 2560>(target, local + first * words, count, count, pitch);
#endif
        else copy_rows<1, 5120, 5120>(target, local + first * words, count, 1, pitch);
        notify(flag, epoch);
    }
#endif
}
