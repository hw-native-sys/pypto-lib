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
    dsv41::GM<bfloat16_t, Rows, Width> dst(peer_address(slot, a.values, peer), {Rows, Width}, {Rows, Width});
    pto::Tile<pto::TileType::Vec, bfloat16_t, Rows, Width> tile;
    TASSIGN(tile, 0);
    pto::comm::TPUT(dst, src, tile);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    dsv41::GM<int32_t, 1, 1> ready(peer_address(flag_slot(a.values, a.values.phase, a.values.rank), a.values, peer));
    pto::comm::TNOTIFY(ready, a.values.epoch, pto::comm::NotifyOp::Set);
}

#ifdef DSPARK_OPTIONB_FAST_ENGRAM
namespace engram_resident {
using namespace pto;
constexpr int Width = 5120, Band = 640, Streams = 4, Rows = 6;
constexpr int Step = 128, SumColumns = 8;
using Hidden = Tile<TileType::Vec, float, 1, Width>;
using Square = Tile<TileType::Vec, float, 1, Step>;

__tf__ __aicore__ inline void square_hidden(Hidden::TileDType __in__ in, Square::TileDType __out__ out)
{
    auto *hidden = (__ubuf__ float *)__cce_get_tile_ptr(in);
    auto *square = (__ubuf__ float *)__cce_get_tile_ptr(out);
    __VEC_SCOPE__ {
        const auto mask = pset_b32(PAT_ALL);
        RegTensor<float> low, high, x, product;
        vbr(low, 0.0f);
        vbr(high, 0.0f);
        for (uint16_t offset = 0; offset < Width; offset += Step) {
            vlds(x, hidden, offset, NORM);
            vmul(product, x, x, mask, MODE_ZEROING);
            vadd(low, low, product, mask, MODE_ZEROING);
            vlds(x, hidden, offset + 64, NORM);
            vmul(product, x, x, mask, MODE_ZEROING);
            vadd(high, high, product, mask, MODE_ZEROING);
        }
        vsts(low, square, 0, NORM_B32, mask);
        vsts(high, square, 64, NORM_B32, mask);
    }
}

template <int Elements>
__aicore__ inline float sum_columns(int offset, int scratch)
{
    Tile<TileType::Vec, float, Elements / SumColumns, SumColumns> values;
    Tile<TileType::Vec, float, 1, SumColumns> sums;
    TASSIGN(values, offset);
    TASSIGN(sums, scratch);
    TCOLSUM(sums, values);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float result = 0.0f;
#pragma unroll
    for (int i = 0; i < SumColumns; ++i) result += sums.GetValue(i);
    return result;
}

__aicore__ inline void dot(const __gm__ EngramArgs &a, int item)
{
    auto *args = pointer<int64_t>(a.dot);
    const int row = item / Streams, channel = item % Streams;
    constexpr int Raw = Width * sizeof(float), Key = Raw + Band * sizeof(bfloat16_t);
    constexpr int Gain = Key + Band * sizeof(float), Work = Gain + Band * sizeof(float);
    constexpr int Sums = Work + Band * sizeof(float);
    using FloatBand = Tile<TileType::Vec, float, 1, Band>;
    using WireBand = Tile<TileType::Vec, bfloat16_t, 1, Band>;
    Hidden hidden;
    WireBand raw;
    FloatBand slice, key, gain, work;
    Square xsq;
    TASSIGN(hidden, 0);
    TASSIGN(raw, Raw);
    TASSIGN(slice, a.values.rank * Band * sizeof(float));
    TASSIGN(key, Key);
    TASSIGN(gain, Gain);
    TASSIGN(work, Work);
    TASSIGN(xsq, Work);
    dsv41::GM<float, 1, Width> source(dsv41::data<float>(args, 1) + item * Width);
    dsv41::GM<float, 1, Band> scale(dsv41::data<float>(args, 2) + channel * Width + a.values.rank * Band);
    dsv41::GM<bfloat16_t, 1, Band> encoded(dsv41::data<bfloat16_t>(args, 0) + (row * (Streams + 1) + channel) * Band);
    TLOAD(hidden, source);
    TLOAD(gain, scale);
    TLOAD(raw, encoded);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(key, raw, RoundMode::CAST_NONE);
    TMUL(work, key, key);
    const float key_square = sum_columns<Band>(Work, Sums);
    TMUL(work, slice, gain);
    TMUL(work, work, key);
    const float product = sum_columns<Band>(Work, Sums);
    square_hidden(hidden.data(), xsq.data());
    const float hidden_square = sum_columns<Step>(Work, Sums);
    const uint32_t kbits = __builtin_bit_cast(uint32_t, key_square);
    const uint32_t dbits = __builtin_bit_cast(uint32_t, product);
    const uint32_t xbits = __builtin_bit_cast(uint32_t, hidden_square);
    const uint64_t pair = kbits | (static_cast<uint64_t>(dbits) << 32);
    __builtin_cce_st_dev(pair, pointer<uint64_t>(a.local_stats) + 8 * item, 0);
    __builtin_cce_st_dev(pair, pointer<uint64_t>(a.packed_stats) + item, 0);
    __builtin_cce_st_dev(xbits, dsv41::data<uint32_t>(args, 5) + 16 * item, 0);
}

__aicore__ inline void apply(const __gm__ EngramArgs &a, int worker)
{
    const auto &mesh = a.values;
    const int row = worker / mesh.ranks;
    if (row >= Rows) return;
    const int peer = worker % mesh.ranks;
    const int band = peer * Band;
    const bool local = peer == mesh.rank;
    auto *args = pointer<int64_t>(a.apply);
    auto *gates = dsv41::data<float>(args, 2) + row * Streams * 16;
    auto *value = local ? dsv41::data<bfloat16_t>(args, 3) + (row * (Streams + 1) + Streams) * Band
                        : pointer<bfloat16_t>(mesh.inbox) + ((mesh.phase * mesh.ranks + peer) * Rows + row) * Band;
    using Row = Tile<TileType::Vec, float, 1, Band>;
    using Wire = Tile<TileType::Vec, bfloat16_t, 1, Band>;
    using StreamsTile = Tile<TileType::Vec, float, Streams, Band>;
    constexpr int RowBytes = Band * sizeof(float), ValueUb = Streams * RowBytes;
    StreamsTile hidden;
    Row decoded, input, update;
    Wire payload;
    TASSIGN(hidden, 0);
    TASSIGN(decoded, ValueUb);
    TASSIGN(update, ValueUb + RowBytes);
    TASSIGN(payload, ValueUb + 2 * RowBytes);
    const int offset = row * Streams * Width + band;
    dsv41::GM<float, Streams, Band> source(dsv41::data<float>(args, 1) + offset,
                                           {Streams, Band}, {Streams, Width});
    dsv41::GM<float, Streams, Band> output(dsv41::data<float>(args, 5) + offset, {Streams, Band}, {Streams, Width});
    dsv41::GM<bfloat16_t, 1, Band> wire(value);
    TLOAD(hidden, source);
    TLOAD(payload, wire);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    TCVT(decoded, payload, RoundMode::CAST_NONE);
    for (int channel = 0; channel < Streams; ++channel) {
        TASSIGN(input, channel * RowBytes);
        const auto gate_bits = __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(gates + 16 * channel), 0);
        const auto gate = __builtin_bit_cast(float, static_cast<uint32_t>(gate_bits));
        TMULS(update, decoded, gate);
        TADD(update, update, input);
        TCVT(payload, update, RoundMode::CAST_RINT);
        TCVT(input, payload, RoundMode::CAST_NONE);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(output, hidden);
}

} // namespace engram_resident
#endif
#endif

template <bool VectorRetire = false>
__aicore__ inline void run_engram(const __gm__ EngramArgs &a)
{
    const int block = get_block_idx();
    const int lane = role();
#ifdef __DAV_VEC__
    if (lane == 1 && block < 24) {
#ifdef DSPARK_OPTIONB_FAST_ENGRAM
        engram_resident::dot(a, block);
#else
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
#if defined(DSPARK_OPTIONB_FAST_ENGRAM)
    engram_resident::apply(a, 2 * block + lane - 1);
#else
    if (a.bank == 0) engram_apply::optionb_engram_apply(pointer<int64_t>(a.apply));
    else engram_apply_1::optionb_engram_apply_1(pointer<int64_t>(a.apply));
#endif
#endif
    if constexpr (VectorRetire) {
#ifdef __DAV_VEC__
        // The first attention setup consumes the completed vector outputs.
        // Cube meets those consumers at the input-preparation join.
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#endif
    } else {
        join();
    }
}
} // namespace dsv41::aux
