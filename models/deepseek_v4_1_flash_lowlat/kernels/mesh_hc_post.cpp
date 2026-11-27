// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "mxfp8_projection_m16.hpp"

using namespace dsv41;

#ifdef __DAV_VEC__
namespace {
constexpr int Width = 5120;
constexpr int Columns = 256;
constexpr int Streams = 4;
constexpr int MaxRanks = 8;
constexpr int PanelBytes = Columns * sizeof(float);
constexpr int ResidualBytes = Streams * PanelBytes;
constexpr int RemoteBytes = MaxRanks * PanelBytes;
using Panel = Tile<TileType::Vec, float, 1, Columns>;
using Remote = Tile<TileType::Vec, float, MaxRanks, Columns, BLayout::RowMajor, DYNAMIC, Columns>;
using Residual = Tile<TileType::Vec, float, Streams, Columns>;
using PostCoeff = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, Streams>;
using Mix = Tile<TileType::Vec, float, 1, Streams * Streams>;

__tf__ __aicore__ void reduce_post(
    Residual::TileDType __out__ output, Panel::TileDType __in__ partial, Remote::TileDType __in__ inbox,
    Residual::TileDType __in__ residual, PostCoeff::TileDType __in__ post, Mix::TileDType __in__ mix, int rank, int tp)
{
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(output);
    auto* own = (__ubuf__ float*)__cce_get_tile_ptr(partial);
    auto* remote = (__ubuf__ float*)__cce_get_tile_ptr(inbox);
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* p = (__ubuf__ float*)__cce_get_tile_ptr(post);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(mix);
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_ALL);
        for (uint16_t at = 0; at < Columns / 64; ++at) {
            int col = at * 64;
            RegTensor<float> value, self, x0, x1, x2, x3, coefficient, product, result;
            vlds(self, own, col, NORM);
            if (rank == 0) value = self;
            else vlds(value, remote, col, NORM);
            for (uint16_t source = 1; source < tp; ++source) {
                if (source == rank) vadd(value, value, self, lanes, MODE_ZEROING);
                else {
                    RegTensor<float> next;
                    vlds(next, remote, source * Columns + col, NORM);
                    vadd(value, value, next, lanes, MODE_ZEROING);
                }
            }
            RegTensor<bfloat16_t> narrowed;
            vcvt(narrowed, value, lanes, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(value, narrowed, lanes, PART_EVEN);
            vlds(x0, x, col, NORM);
            vlds(x1, x, Columns + col, NORM);
            vlds(x2, x, 2 * Columns + col, NORM);
            vlds(x3, x, 3 * Columns + col, NORM);
            for (uint16_t stream = 0; stream < Streams; ++stream) {
                vlds(coefficient, p, stream, BRC_B32);
                vmul(result, value, coefficient, lanes, MODE_ZEROING);
                vlds(coefficient, c, stream, BRC_B32);
                vmul(product, x0, coefficient, lanes, MODE_ZEROING);
                vadd(result, result, product, lanes, MODE_ZEROING);
                vlds(coefficient, c, Streams + stream, BRC_B32);
                vmul(product, x1, coefficient, lanes, MODE_ZEROING);
                vadd(result, result, product, lanes, MODE_ZEROING);
                vlds(coefficient, c, 2 * Streams + stream, BRC_B32);
                vmul(product, x2, coefficient, lanes, MODE_ZEROING);
                vadd(result, result, product, lanes, MODE_ZEROING);
                vlds(coefficient, c, 3 * Streams + stream, BRC_B32);
                vmul(product, x3, coefficient, lanes, MODE_ZEROING);
                vadd(result, result, product, lanes, MODE_ZEROING);
                vsts(result, out, stream * Columns + col, NORM_B32, lanes);
            }
        }
    }
}
using OwnGM = GlobalTensor<float, TileShape2D<float, 1, Columns>, BaseShape2D<float, 1, Width>>;
using RemoteGM = GlobalTensor<float, TileShape2D<float, DYNAMIC, Columns>, BaseShape2D<float, DYNAMIC, DYNAMIC>>;
using ResidualGM = GlobalTensor<float, TileShape2D<float, Streams, Columns>, BaseShape2D<float, Streams, Width>>;
using PostGM = GlobalTensor<float, TileShape2D<float, 1, Streams>, BaseShape2D<float, 1, Streams>>;
using MixGM = GlobalTensor<float, TileShape2D<float, 1, Streams * Streams>,
                           BaseShape2D<float, 1, Streams * Streams>>;

constexpr int PostBytes = 32;
constexpr int MixBytes = Streams * Streams * sizeof(float);
constexpr int BankBytes = PanelBytes + RemoteBytes + 2 * ResidualBytes + PostBytes + MixBytes;
constexpr int Tiles = Width / Columns;

struct PostBank {
    Panel own;
    Remote remote;
    Residual residual;
    Residual result;
    PostCoeff post;
    Mix mix;

    __aicore__ PostBank(int tp, int base) : remote(tp)
    {
        TASSIGN(own, base);
        TASSIGN(remote, base + PanelBytes);
        TASSIGN(residual, base + PanelBytes + RemoteBytes);
        TASSIGN(result, base + PanelBytes + RemoteBytes + ResidualBytes);
        TASSIGN(post, base + PanelBytes + RemoteBytes + 2 * ResidualBytes);
        TASSIGN(mix, base + PanelBytes + RemoteBytes + 2 * ResidualBytes + PostBytes);
    }
};

__aicore__ inline void load_panel(PostBank& bank, __gm__ float* part, __gm__ float* inbox, __gm__ float* x,
                                  __gm__ float* post, __gm__ float* mix, int tp, int rows, int lane, int item)
{
    const int row = item / Tiles;
    const int col = item % Tiles * Columns;
    OwnGM local(part + row * Width + col);
    ResidualGM source(x + row * Streams * Width + col);
    PostGM p(post + row * Streams);
    MixGM m(mix + row * Streams * Streams);
    TLOAD(bank.own, local);
    TLOAD(bank.residual, source);
    TLOAD(bank.post, p);
    TLOAD(bank.mix, m);
    if (tp > 1) {
        RemoteGM peers(inbox + ((lane * tp * rows + row) * Width + col),
                       RemoteGM::Shape(tp, Columns), RemoteGM::Stride(tp, rows * Width));
        TLOAD(bank.remote, peers);
    }
}

template <event_t Event>
__aicore__ inline void compute_panel(PostBank& bank, __gm__ float* output, int rank, int tp, int item)
{
    wait_flag(PIPE_MTE2, PIPE_V, Event);
    reduce_post(bank.result.data(), bank.own.data(), bank.remote.data(), bank.residual.data(),
                bank.post.data(), bank.mix.data(), rank, tp);
    set_flag(PIPE_V, PIPE_MTE3, Event);
    wait_flag(PIPE_V, PIPE_MTE3, Event);
    ResidualGM dst(output + item / Tiles * Streams * Width + item % Tiles * Columns);
    TSTORE(dst, bank.result);
}

}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* part = data<float>(args, 0);
    auto* rs = data<float>(args, 1);
    auto* x = data<float>(args, 2);
    auto* post = data<float>(args, 3);
    auto* mix = data<float>(args, 4);
    auto* epoch = data<int32_t>(args, 5);
    auto* output = data<float>(args, 6);
    const int rank = args[7], tp = args[8], rows = args[9];
    dcci(epoch, SINGLE_CACHE_LINE);
    const int lane = (epoch[0] + args[10] - 1) % 2;
    const int workers = get_block_num(args);
    const int items = rows * Tiles;
    PostBank first(tp, 0);
    PostBank second(tp, BankBytes);
    for (int item = get_block_idx(args); item < items; item += 2 * workers) {
        const int next = item + workers;
        load_panel(first, part, rs, x, post, mix, tp, rows, lane, item);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (next < items) {
            load_panel(second, part, rs, x, post, mix, tp, rows, lane, next);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        compute_panel<EVENT_ID0>(first, output, rank, tp, item);
        if (next < items) {
            compute_panel<EVENT_ID1>(second, output, rank, tp, next);
        }
        pipe_barrier(PIPE_ALL);
    }
#endif
}
