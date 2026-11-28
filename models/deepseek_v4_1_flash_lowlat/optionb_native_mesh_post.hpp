// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "kernels/mesh_poll_hc_post.hpp"

#ifdef __DAV_VEC__
namespace dsv41::comm {
namespace {

constexpr int Workers = 32;
constexpr int Columns = Width / Workers;
constexpr int MaxRows = 6;
using Wire = bfloat16_t;
using Bank = PostBank<Wire, Columns>;

template <typename T, int C>
using Row = Tile<TileType::Vec, T, 1, C>;
template <typename T, int C>
using RowGM = GlobalTensor<T, TileShape2D<T, 1, C>, BaseShape2D<T, 1, C>>;

template <typename T, int H, int C>
using Rows = Tile<TileType::Vec, T, H, C, BLayout::RowMajor, DYNAMIC, C>;
template <typename T, int C>
using RowsGM = GlobalTensor<T, TileShape2D<T, DYNAMIC, C>, BaseShape2D<T, DYNAMIC, DYNAMIC>>;

__aicore__ void post_and_collapse(__gm__ int64_t* args, int role, __gm__ uint64_t *stamp)
{
    constexpr int CoeffOffset = MaxRows * Bank::Bytes;
    constexpr int CollapsedOffset = CoeffOffset + MaxRows * 32;
    constexpr int PartialOffset = CollapsedOffset + MaxRows * Columns * sizeof(float);
    constexpr int ResultOffset = PartialOffset + MaxRows * 32;
    static_assert(ResultOffset + MaxRows * Streams * Columns * sizeof(float) <= 192 * 1024);
    auto* local = reinterpret_cast<__gm__ Wire*>(optionb::mesh_data<float>(args, 0));
    auto* inbox = reinterpret_cast<__gm__ Wire*>(optionb::mesh_data<float>(args, 1));
    auto* signals = optionb::mesh_data<int32_t>(args, 2);
    auto* x = optionb::mesh_data<float>(args, 3);
    auto* post = optionb::mesh_data<float>(args, 4);
    auto* mix = optionb::mesh_data<float>(args, 5);
    auto* epoch = optionb::mesh_data<int32_t>(args, 6);
    auto* output = optionb::mesh_data<float>(args, 7);
    auto* pre = optionb::mesh_data<float>(args, 8);
    auto* collapsed = optionb::mesh_data<float>(args, 9);
    auto* partials = optionb::mesh_data<float>(args, 10);
    const int rank = args[11], tp = args[12], rows = args[13], offset = args[14];
    const int worker = get_block_idx(args), col = worker * Columns;
#if defined(OPTIONB_FAST) && !defined(OPTIONB_DEVICE_EPOCH)
    const int expected = args[17];
#else
    dcci(epoch, SINGLE_CACHE_LINE);
    const int expected = epoch[0] + offset;
#endif
    const int lane = (expected - 1) % args[16];
#if defined(OPTIONB_SPLIT_AIV)
    const int total_rows = rows;
    const int half = rows / 2;
    const int first = (role == 2) * half;
    const int limit = role == 2 ? rows : half;
#else
    const int total_rows = rows;
    const int first = 0, limit = rows;
#endif
    const int local_rows = limit - first;
#ifdef OPTIONB_TIGHT_INBOX
    constexpr int pitch = Width;
#else
    constexpr int pitch = Width * 2;
#endif
    x += first * Streams * Width;
    post += first * Streams;
    mix += first * Streams * Streams;
    output += first * Streams * Width;
    pre += first * Streams;
    collapsed += first * Width;
    partials += first * Workers;
    local += first * Width;
    uint64_t poll = 0, invalidation = 0, issues = 0;
    for (int row = 0; row < local_rows; ++row) {
        Bank bank(tp, row * Bank::Bytes);
        load_panel<Wire, Columns, Source::Mesh, false>(bank, local, inbox, x, post, mix,
                                                      rank, tp, total_rows, lane, Width, row * Workers + worker);
        PostCoeff incoming;
        TASSIGN(incoming, CoeffOffset + row * 32);
        RowGM<float, Streams> coefficients(pre + row * Streams);
        TLOAD(incoming, coefficients);
    }
    // These epochs belong to the existing asynchronous inter-card send task.
    // Each block consumes its own slice and has no dependency on another receive block.
    unsigned pending = ((1u << tp) - 1) & ~(1u << rank);
#ifdef OPTIONB_PROFILE
    const uint64_t poll_begin = get_sys_cnt();
#endif
    const uint64_t deadline = get_sys_cnt() + 8000000;
    while (pending != 0) {
        if (get_sys_cnt() >= deadline) {
            auto *status = optionb::mesh_data<uint32_t>(args, 15);
            status[worker] = pending;
            dcci(status + worker, SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
            return;
        }
        unsigned ready = 0;
        for (int peer = 0; peer < tp; ++peer) {
            const unsigned bit = 1u << peer;
            if ((pending & bit) == 0) continue;
            auto* peer_data = inbox + ((lane * tp + peer) * total_rows + first) * pitch;
#ifdef OPTIONB_SEND_SHARDS
            const int shard = role == 2;
#else
            constexpr int shard = 0;
#endif
            auto* flag = signals + ((lane * 3 + shard) * tp + peer) * SignalPitch;
            dcci(flag, SINGLE_CACHE_LINE);
            if (*reinterpret_cast<__gm__ volatile int32_t*>(flag) != expected) continue;
#ifndef OPTIONB_BULK
            // The scalar signal and payload use separate peer addresses.
            // Invalidate the receiver's old parity-slot cache lines after
            // consuming the exact epoch, then avoid filling them during MTE2.
#ifdef OPTIONB_PROFILE
            const uint64_t acquire_begin = get_sys_cnt();
#endif
#ifndef OPTIONB_SKIP_DCCI
            for (int row = 0; row < local_rows; ++row) {
                auto *panel = peer_data + row * pitch + col;
                for (int c = 0; c < Columns; c += 32) dcci(panel + c, SINGLE_CACHE_LINE);
            }
#endif
            dsb(DSB_DDR);
#ifdef OPTIONB_PROFILE
            invalidation += get_sys_cnt() - acquire_begin;
            const uint64_t load_begin = get_sys_cnt();
#endif
            for (int row = 0; row < local_rows; ++row) {
                WirePanel<Wire, Columns> tile;
                TASSIGN(tile, row * Bank::Bytes + (1 + peer) * Bank::PanelBytes);
                RowGM<Wire, Columns> source(peer_data + row * pitch + col);
                TLOAD<TLoadL2Hint::NotAllocDrop>(tile, source);
            }
#ifdef OPTIONB_PROFILE
            issues += get_sys_cnt() - load_begin;
#endif
#endif
            ready |= bit;
        }
        pending &= ~ready;
    }
#ifdef OPTIONB_PROFILE
    const uint64_t post_begin = get_sys_cnt();
    poll = post_begin - poll_begin - invalidation - issues;
#endif
#ifdef OPTIONB_BULK
    dsb(DSB_DDR);
    using PeerRows = GlobalTensor<Wire, TileShape2D<Wire, DYNAMIC, Columns>, BaseShape2D<Wire, DYNAMIC, DYNAMIC>>;
    for (int row = 0; row < local_rows; ++row) {
        Bank bank(tp, row * Bank::Bytes);
        auto *panel = inbox + ((lane * tp) * total_rows + first + row) * pitch + col;
        PeerRows view(panel, {tp, Columns}, {tp, total_rows * pitch});
        TLOAD<TLoadL2Hint::NotAllocDrop>(bank.remote, view);
    }
#endif
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (int row = 0; row < local_rows; ++row) {
        Bank bank(tp, row * Bank::Bytes);
        TASSIGN(bank.result, ResultOffset + row * Streams * Columns * sizeof(float));
        const int in = CoeffOffset + row * 32, out = CollapsedOffset + row * Columns * sizeof(float);
        const int square = PartialOffset + row * 32;
        reduce_post<Wire, Columns, Source::Mesh, false, true>(bank.result.data(), bank.own.data(), bank.remote.data(),
            bank.residual.data(), bank.post.data(), bank.mix.data(), rank, tp, in, out, square);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Rows<float, MaxRows * Streams, Columns> residual(local_rows * Streams);
    TASSIGN(residual, ResultOffset);
    RowsGM<float, Columns> destination(output + col, {local_rows * Streams, Columns}, {local_rows * Streams, Width});
    TSTORE(destination, residual);
    Rows<float, MaxRows, Columns> values(local_rows);
    TASSIGN(values, CollapsedOffset);
    RowsGM<float, Columns> z(collapsed + col, {local_rows, Columns}, {local_rows, Width});
    TSTORE(z, values);
    Row<float, 8> partial;
    TASSIGN(partial, PartialOffset);
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(partials + worker),
        (__ubuf__ uint8_t*)partial.data(), 0, local_rows, sizeof(float), 0, Workers * sizeof(float), 32);
    pipe_barrier(PIPE_MTE3);
#ifdef OPTIONB_PROFILE
    stamp[2] = poll;
    stamp[3] = invalidation;
    stamp[4] = get_sys_cnt() - post_begin + issues;
#endif
}

}  // namespace
}  // namespace dsv41::comm
#endif
