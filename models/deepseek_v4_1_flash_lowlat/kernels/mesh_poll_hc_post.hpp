// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "comm_hc_post.hpp"

#ifdef __DAV_VEC__
namespace dsv41::comm {
constexpr int SignalPitch = 32;

template <typename Wire, int Columns>
__aicore__ __attribute__((always_inline)) inline void poll_mesh_panel(
    __gm__ int32_t* signals, __gm__ Wire* inbox, int rank, int tp, int rows, int lane, int expected,
    int row, int col, int bank_base)
{
    constexpr int Pitch = Width * sizeof(float) / sizeof(Wire);
    using Panel = GlobalTensor<Wire, TileShape2D<Wire, 1, Columns>, BaseShape2D<Wire, 1, Columns>>;
    unsigned pending = ((1u << tp) - 1) & ~(1u << rank);
    while (pending != 0) {
        for (int peer = 0; peer < tp; ++peer) {
            const unsigned bit = 1u << peer;
            if ((pending & bit) == 0) continue;
            auto* flag = signals + (lane * 3 * tp + peer) * SignalPitch;
            dcci(flag, SINGLE_CACHE_LINE);
            if (*reinterpret_cast<__gm__ volatile int32_t*>(flag) < expected) continue;
            WirePanel<Wire, Columns> tile;
            TASSIGN(tile, bank_base + (1 + peer) * Columns * sizeof(Wire));
            Panel source(inbox + ((lane * tp + peer) * rows + row) * Pitch + col);
            TLOAD(tile, source);
            pending &= ~bit;
        }
    }
}

template <int Columns>
using Products = Tile<TileType::Vec, float, Streams * Streams, Columns>;

template <int Columns>
__tf__ __aicore__ inline void prepare_products(
    typename Products<Columns>::TileDType __out__ products_arg,
    typename Residual<Columns>::TileDType __in__ residual_arg,
    Mix::TileDType __in__ mix_arg)
{
    auto* products = (__ubuf__ float*)__cce_get_tile_ptr(products_arg);
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual_arg);
    auto* mix = (__ubuf__ float*)__cce_get_tile_ptr(mix_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        for (uint16_t source = 0; source < Streams; ++source) {
            for (uint16_t stream = 0; stream < Streams; ++stream) {
                RegTensor<float> coefficient;
                vlds(coefficient, mix, source * Streams + stream, BRC_B32);
                for (uint16_t col = 0; col < Columns; col += 64) {
                    RegTensor<float> input;
                    vlds(input, x, source * Columns + col, NORM);
                    vmul(input, input, coefficient, full, MODE_ZEROING);
                    vsts(input, products, (source * Streams + stream) * Columns + col, NORM_B32, full);
                }
            }
        }
        mem_bar(VST_VLD);
    }
}

template <typename Wire>
__aicore__ __attribute__((always_inline)) inline void poll_post(__gm__ int64_t* args)
{
    constexpr int Columns = 256;
    using Bank = PostBank<Wire, Columns>;
    auto* local = reinterpret_cast<__gm__ Wire*>(data<float>(args, 0));
    auto* inbox = reinterpret_cast<__gm__ Wire*>(data<float>(args, 1));
    auto* signals = data<int32_t>(args, 2);
    auto* x = data<float>(args, 3);
    auto* post = data<float>(args, 4);
    auto* mix = data<float>(args, 5);
    auto* epoch = data<int32_t>(args, 6);
    auto* output = data<float>(args, 7);
    const int rank = args[8], tp = args[9], rows = args[10], offset = args[11], shards = args[13];
    dcci(epoch, SINGLE_CACHE_LINE);
    const int current_epoch = epoch[0] + offset;
    const int lane = (current_epoch - 1) % 2;
    const int expected = shards == 0 ? current_epoch : ((current_epoch - 1) / 2 + 1) * shards;
    const int workers = get_block_num(args);
    const int items = rows * (Width / Columns);
    int item = get_block_idx(args);
    if (item >= items) return;
    Bank first(tp, 0), second(tp, Bank::Bytes);
    Products<Columns> products;
    Residual<Columns> products_alias;
    TASSIGN(products, 2 * Bank::Bytes);
    TASSIGN(products_alias, 2 * Bank::Bytes);
    load_panel<Wire, Columns, Source::Mesh, false>(first, local, inbox, x, post, mix,
                                                  rank, tp, rows, lane, Width, item);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // Cache products separately to preserve the original order of additions.
    prepare_products<Columns>(products.data(), first.residual.data(), first.mix.data());
    const int row = item / (Width / Columns);
    const int col = (item % (Width / Columns)) * Columns;
    poll_mesh_panel<Wire, Columns>(signals, inbox, rank, tp, rows, lane, expected, row, col, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    reduce_post<Wire, Columns, Source::Mesh, true>(first.result.data(), first.own.data(), first.remote.data(),
                                                  products_alias.data(), first.post.data(), first.mix.data(), rank, tp);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    ResidualGM<Columns> dst(output + row * Streams * Width + col);
    TSTORE(dst, first.result);
    item += workers;
    if (item < items) pipe_barrier(PIPE_ALL);
    // The local consumer keeps this receive lane live until this dispatch finishes.
    for (; item < items; item += 2 * workers) {
        const int next = item + workers;
        load_panel<Wire, Columns, Source::Mesh>(first, local, inbox, x, post, mix,
                                               rank, tp, rows, lane, Width, item);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (next < items) {
            load_panel<Wire, Columns, Source::Mesh>(second, local, inbox, x, post, mix,
                                                   rank, tp, rows, lane, Width, next);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        store_panel<Wire, Columns, Source::Mesh, EVENT_ID0>(first, output, rank, tp, item);
        if (next < items) store_panel<Wire, Columns, Source::Mesh, EVENT_ID1>(second, output, rank, tp, next);
        if (item + 2 * workers < items) pipe_barrier(PIPE_ALL);
    }
    pipe_barrier(PIPE_MTE3);
}
}  // namespace dsv41::comm
#endif
