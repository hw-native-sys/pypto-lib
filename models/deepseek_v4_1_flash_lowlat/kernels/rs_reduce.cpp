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
enum class Reduction { Scatter, Mesh, Group, Pair };

template <typename T, int Columns>
using Panel = Tile<TileType::Vec, T, 1, Columns, BLayout::RowMajor, 1, Columns>;
template <typename T, int Columns>
using Peers = Tile<TileType::Vec, T, 8, Columns, BLayout::RowMajor, DYNAMIC, Columns>;

template <typename Wire, typename Result, int Columns, Reduction Kind>
__tf__ __aicore__ void sum_panel(typename Panel<Result, Columns>::TileDType __out__ out,
                               typename Panel<Wire, Columns>::TileDType __in__ local,
                               typename Peers<Wire, Columns>::TileDType __in__ inbox,
                               int rank, int ranks)
{
    auto* result = (__ubuf__ Result*)__cce_get_tile_ptr(out);
    auto* own = (__ubuf__ Wire*)__cce_get_tile_ptr(local);
    auto* peer = (__ubuf__ Wire*)__cce_get_tile_ptr(inbox);
    __VEC_SCOPE__ {
        uint32_t active_lanes = Columns == 32 ? 32 : 64;
        const MaskReg lanes = plt_b32(active_lanes, POST_UPDATE);
        for (uint16_t offset = 0; offset < Columns; offset += 64) {
            RegTensor<float> self;
            if constexpr (std::is_same_v<Wire, float>) {
                vlds(self, own, offset, NORM);
            } else {
                RegTensor<bfloat16_t> bf;
                vlds(bf, own, offset, UNPK_B16);
                vcvt(self, bf, lanes, PART_EVEN);
            }
            RegTensor<float> value = self;
            for (uint16_t source = 0; source < ranks; ++source) {
                RegTensor<float> next = self;
                if (source != rank) {
                    const int at = (Kind == Reduction::Pair ? 0 : source * Columns) + offset;
                    if constexpr (std::is_same_v<Wire, float>) {
                        vlds(next, peer, at, NORM);
                    } else {
                        RegTensor<bfloat16_t> bf;
                        vlds(bf, peer, at, UNPK_B16);
                        vcvt(next, bf, lanes, PART_EVEN);
                    }
                }
                if (source == 0) value = next;
                else vadd(value, value, next, lanes, MODE_ZEROING);
            }
            if constexpr (std::is_same_v<Result, float>) {
                vsts(value, result, offset, NORM_B32, lanes);
            } else {
                RegTensor<bfloat16_t> bf;
                vcvt(bf, value, lanes, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(bf, result, offset, PK_B32, lanes);
            }
        }
    }
}

template <typename Wire, typename Result, int Columns>
struct ReduceBank {
    static constexpr int PanelBytes = Columns * sizeof(Wire);
    static constexpr int PeerBytes = 8 * PanelBytes;
    static constexpr int ResultBytes = Columns * sizeof(Result);
    static constexpr int Bytes = PanelBytes + PeerBytes + ResultBytes;
    Panel<Wire, Columns> local;
    Peers<Wire, Columns> inbox;
    Panel<Result, Columns> result;

    __aicore__ ReduceBank(int ranks, int start) : inbox(ranks)
    {
        TASSIGN(local, start);
        TASSIGN(inbox, start + PanelBytes);
        TASSIGN(result, start + PanelBytes + PeerBytes);
    }
};

template <typename Wire, typename Result, int Columns, Reduction Kind>
__aicore__ inline void load(ReduceBank<Wire, Result, Columns>& bank, __gm__ Wire* own, __gm__ Wire* window,
                            int row, int col, int width, int group, int rank, int ranks, int tp, int rows, int lane)
{
    using One = GlobalTensor<Wire, TileShape2D<Wire, 1, Columns>, BaseShape2D<Wire, 1, Columns>>;
    One a(own + row * Width + (Kind == Reduction::Scatter ? rank * width : 0) + col);
    TLOAD(bank.local, a);
    if (tp > 1) {
        const int pitched = width * sizeof(float) / sizeof(Wire);
        const int first = Kind == Reduction::Pair ? (rank + 4) % 8 : group;
        const int count = Kind == Reduction::Pair ? 1 : ranks;
        using GM = GlobalTensor<Wire, TileShape2D<Wire, DYNAMIC, Columns>, BaseShape2D<Wire, DYNAMIC, DYNAMIC>>;
        GM b(window + ((lane * tp + first) * rows + row) * pitched + col,
             typename GM::Shape(count, Columns), typename GM::Stride(count, rows * pitched));
        TLOAD(bank.inbox, b);
    }
}

template <typename Wire, typename Result, int Columns, Reduction Kind, event_t Event>
__aicore__ inline void store(ReduceBank<Wire, Result, Columns>& bank, __gm__ Result* output, int rank, int ranks)
{
    wait_flag(PIPE_MTE2, PIPE_V, Event);
    sum_panel<Wire, Result, Columns, Kind>(bank.result.data(), bank.local.data(), bank.inbox.data(), rank, ranks);
    set_flag(PIPE_V, PIPE_MTE3, Event);
    wait_flag(PIPE_V, PIPE_MTE3, Event);
    using GM = GlobalTensor<Result, TileShape2D<Result, 1, Columns>, BaseShape2D<Result, 1, Columns>>;
    GM c(output);
    TSTORE(c, bank.result);
}

template <typename Wire, typename Result, int Columns, Reduction Kind>
__aicore__ void run(__gm__ int64_t* args)
{
    auto* local = reinterpret_cast<__gm__ Wire*>(data<float>(args, 0));
    auto* inbox = reinterpret_cast<__gm__ Wire*>(data<float>(args, 1));
    auto* epoch = data<int32_t>(args, 2);
    using Carrier = std::conditional_t<Kind == Reduction::Group, float, Result>;
    auto* out = reinterpret_cast<__gm__ Result*>(data<Carrier>(args, 3));
    const int rank = args[4], tp = args[5], rows = args[6], width = args[7];
    const int local_row = args[8], out_row = args[9];
    dcci(epoch, SINGLE_CACHE_LINE);
    const int lane = (epoch[0] + args[10] - 1) % 2;
    const int group = Kind == Reduction::Group ? rank / 4 * 4 : 0;
    const int ranks = Kind == Reduction::Pair ? 2 : Kind == Reduction::Group ? 4 : tp;
    const int local_rank = Kind == Reduction::Pair ? rank / 4 : rank - group;
    const int workers = get_block_num(args);
    const int tiles = width / Columns;
    auto* own = local + local_row * Width;
    auto* output = out + out_row * width;
    ReduceBank<Wire, Result, Columns> first(Kind == Reduction::Pair ? 1 : ranks, 0);
    ReduceBank<Wire, Result, Columns> second(Kind == Reduction::Pair ? 1 : ranks, first.Bytes);
    for (int item = get_block_idx(args); item < rows * tiles; item += 2 * workers) {
        const int next = item + workers;
        load<Wire, Result, Columns, Kind>(first, own, inbox, item / tiles, item % tiles * Columns, width,
                                         group, rank, ranks, tp, rows, lane);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (next < rows * tiles) {
            load<Wire, Result, Columns, Kind>(second, own, inbox, next / tiles, next % tiles * Columns, width,
                                             group, rank, ranks, tp, rows, lane);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        store<Wire, Result, Columns, Kind, EVENT_ID0>(first, output + item * Columns, local_rank, ranks);
        if (next < rows * tiles) {
            store<Wire, Result, Columns, Kind, EVENT_ID1>(second, output + next * Columns, local_rank, ranks);
        }
        pipe_barrier(PIPE_ALL);
    }
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    switch (args[11]) {
    case 1: run<float, bfloat16_t, 256, Reduction::Mesh>(args); break;
    case 2: run<bfloat16_t, bfloat16_t, 256, Reduction::Mesh>(args); break;
    case 3: run<float, float, 256, Reduction::Group>(args); break;
    case 4: run<bfloat16_t, bfloat16_t, 256, Reduction::Group>(args); break;
    case 5: run<float, bfloat16_t, 256, Reduction::Pair>(args); break;
    case 6: run<bfloat16_t, bfloat16_t, 256, Reduction::Pair>(args); break;
    default: run<float, bfloat16_t, 32, Reduction::Scatter>(args); break;
    }
#endif
}
