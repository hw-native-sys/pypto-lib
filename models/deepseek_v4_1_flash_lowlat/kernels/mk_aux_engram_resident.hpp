// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "mk_aux_shared.hpp"
#include "../optionb_native_engram_lookup.hpp"

#ifdef __DAV_CUBE__
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
namespace dsv41::aux::engram_project {
using ::dsv41::GM;
#define kernel_entry optionb_engram_project
#include "mxfp8_projection_m16.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#endif

#ifdef __DAV_VEC__
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
namespace dsv41::aux::engram_quant {
#define kernel_entry optionb_engram_quant
#include "activation_mxfp8_m16.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (2 * get_block_idx() + get_subblockid())
#define get_block_num(args) 64
namespace dsv41::aux::engram_quant_parallel {
#define kernel_entry optionb_engram_quant_parallel
#include "activation_mxfp8_m16.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#include "optionb_native_generated_engram.hpp"
#endif

namespace dsv41::aux {
struct EngramArgs {
    Mesh values;
    Mesh statistics;
    uint64_t lookup;
    uint64_t quantize;
    uint64_t project;
    uint64_t squares;
    uint64_t dot;
    uint64_t gate;
    uint64_t apply;
    uint64_t local_stats;
    uint64_t packed_stats;
    uint64_t bank;
};
static_assert(sizeof(EngramArgs) == 176);

#ifdef __DAV_VEC__
__aicore__ inline void send_engram_values(const __gm__ EngramArgs &a, int link)
{
    if (link >= a.values.ranks - 1) return;
    const int peer = link + (link >= a.values.rank);
    constexpr int Rows = 6, Width = 640, ProjectionWidth = 3200;
    auto *projection = dsv41::data<bfloat16_t>(pointer<int64_t>(a.project), 4);
    auto *slot = pointer<bfloat16_t>(a.values.inbox) +
                 (a.values.phase * a.values.ranks + a.values.rank) * Rows * Width;
    dsv41::GM<bfloat16_t, Rows, Width> src(projection + 4 * Width, {Rows, Width}, {Rows, ProjectionWidth});
    dsv41::GM<bfloat16_t, Rows, Width> dst(peer_address(slot, a.values, peer));
    pto::Tile<pto::TileType::Vec, bfloat16_t, Rows, Width> tile;
    TASSIGN(tile, 0);
    pto::comm::TPUT(dst, src, tile);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    dsv41::GM<int32_t, 1, 1> ready(peer_address(flag_slot(a.values, a.values.phase, a.values.rank), a.values, peer));
    pto::comm::TNOTIFY(ready, a.values.epoch, pto::comm::NotifyOp::Set);
}
#endif

__aicore__ inline void run_engram(const __gm__ EngramArgs &a)
{
    const int block = get_block_idx();
    const int lane = role();
#ifdef __DAV_VEC__
    if (lane == 1 && block < 24) {
        engram_squares::optionb_engram_squares(pointer<int64_t>(a.squares));
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        dsb(DSB_DDR);
        engram_dot::optionb_engram_dot(pointer<int64_t>(a.dot));
#ifdef DSPARK_OPTIONB_PACK_ENGRAM_STATS
        auto *from = pointer<uint32_t>(a.local_stats) + 16 * block;
        auto *to = pointer<uint64_t>(a.packed_stats) + block;
        const auto low = static_cast<uint32_t>(__builtin_cce_ld_dev(from, 0));
        const auto high = static_cast<uint32_t>(__builtin_cce_ld_dev(from + 1, 0));
        __builtin_cce_st_dev(low | (static_cast<uint64_t>(high) << 32), to, 0);
#endif
    }
    if (lane == 2) send_engram_values(a, block);
#endif
    join();
#ifndef DSPARK_OPTIONB_PACK_ENGRAM_STATS
#ifdef __DAV_VEC__
    if (lane == 1 && block == 0) {
        auto *from = pointer<int32_t>(a.local_stats);
        auto *to = pointer<int32_t>(a.packed_stats);
        for (int i = 0; i < 24; ++i) {
            dcci(from + 16 * i, SINGLE_CACHE_LINE);
            to[2 * i] = from[16 * i];
            to[2 * i + 1] = from[16 * i + 1];
        }
        for (int i = 0; i < 48; i += 16) dcci(to + i, SINGLE_CACHE_LINE);
    }
#endif
    join();
#endif
#ifdef __DAV_VEC__
    if (lane == 2) send<48>(a.statistics, pointer<int32_t>(a.packed_stats), a.statistics.phase, block);
    if (lane == 1 && block < 24) {
        bool ready = true;
        for (int peer = 0; peer < a.statistics.ranks; ++peer) {
            if (peer != a.statistics.rank &&
                !wait_peer(a.statistics, a.statistics.phase, peer, block)) ready = false;
        }
        if (ready) {
            if (a.bank == 0) engram_gate::optionb_engram_gate(pointer<int64_t>(a.gate));
            else engram_gate_1::optionb_engram_gate_1(pointer<int64_t>(a.gate));
        }
    }
#endif
    join();
#ifdef __DAV_VEC__
    // The stats release on every peer follows the joined value send.
    if (a.bank == 0) engram_apply::optionb_engram_apply(pointer<int64_t>(a.apply));
    else engram_apply_1::optionb_engram_apply_1(pointer<int64_t>(a.apply));
#endif
    join();
}
} // namespace dsv41::aux
