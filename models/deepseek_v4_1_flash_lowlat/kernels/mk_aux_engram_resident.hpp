// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "mk_aux_shared.hpp"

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
#include "optionb_native_generated_engram.hpp"
#endif

namespace dsv41::aux {
struct EngramArgs {
    Mesh values;
    Mesh statistics;
    uint64_t lookup;
    uint64_t quantize;
    uint64_t project;
    uint64_t value;
    uint64_t squares;
    uint64_t dot;
    uint64_t gate;
    uint64_t apply;
    uint64_t local_stats;
    uint64_t packed_stats;
    uint64_t packed_values;
    uint64_t lookup_workers;
    uint64_t bank;
};
static_assert(sizeof(EngramArgs) == 200);

__aicore__ inline void run_engram(const __gm__ EngramArgs &a)
{
    const int block = get_block_idx();
    const int lane = role();
#ifdef __DAV_VEC__
    const int logical = 2 * block + lane - 1;
    if (logical < a.lookup_workers) {
        if (a.bank == 0) engram_lookup::optionb_engram_lookup(pointer<int64_t>(a.lookup));
        else engram_lookup_1::optionb_engram_lookup_1(pointer<int64_t>(a.lookup));
    }
#endif
    join();
#ifdef __DAV_VEC__
    if (lane == 1) engram_quant::optionb_engram_quant(pointer<int64_t>(a.quantize));
#endif
    join();
#ifdef __DAV_CUBE__
    engram_project::optionb_engram_project(pointer<int64_t>(a.project));
#endif
    join();
#ifdef __DAV_VEC__
    if (lane == 1 && block < 24) engram_squares::optionb_engram_squares(pointer<int64_t>(a.squares));
    if (lane == 2 && block < 6) engram_value::optionb_engram_value(pointer<int64_t>(a.value));
#endif
    join();
#ifdef __DAV_VEC__
    if (lane == 1 && block < 24) engram_dot::optionb_engram_dot(pointer<int64_t>(a.dot));
    if (lane == 2) send<1920>(a.values, pointer<int32_t>(a.packed_values), a.values.phase, block);
#endif
    join();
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
    if (lane == 1) {
        bool ready = true;
        for (int peer = 0; peer < a.values.ranks; ++peer) {
            if (peer != a.values.rank && !wait_peer(a.values, a.values.phase, peer, block)) ready = false;
        }
        if (ready) {
            if (a.bank == 0) engram_apply::optionb_engram_apply(pointer<int64_t>(a.apply));
            else engram_apply_1::optionb_engram_apply_1(pointer<int64_t>(a.apply));
        }
    }
#endif
    join();
}
} // namespace dsv41::aux
