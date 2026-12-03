// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "mk_aux_shared.hpp"
#include "../resident_native_engram_lookup.hpp"

#ifdef __DAV_CUBE__
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
namespace dsv41::aux::engram_project {
using ::dsv41::GM;
#define kernel_entry resident_engram_project
#include "mxfp8_projection_m16.cpp"
#undef kernel_entry

__aicore__ inline void project_wt12(__gm__ int64_t* args)
{
    if (args[8] == 0 && args[9] == 64)
        run<64, bfloat16_t, WtShareStoreHint>(args);
    else
        resident_engram_project(args);
}

// The last five N128 tiles are the value band. Write their six active rows
// straight into the rank's owned communication slot during L0/L13 lookahead.
__aicore__ inline void project_with_value_slot(__gm__ int64_t* args, __gm__ bfloat16_t* value)
{
    constexpr int Rows = 6, Tile = 128, Keys = 2560, Band = 640, Width = Keys + Band, K = 6144;
    auto* a = data<F>(args, 0);
    auto* as = data<S>(args, 1);
    auto* b = data<F>(args, 2);
    auto* bs = data<S>(args, 3);
    auto* keys = data<bfloat16_t>(args, 4);
    const int col = get_block_idx() * Tile;
    if (col >= Width) return;
    Acc<Tile> acc;
    TASSIGN(acc, 0);
    project_fp8_acc(acc, a, as, b, bs, K, Width, col);
    if (col < Keys) {
        store_acc(acc, keys + col, Width);
    } else {
        pto::TileAcc<float, M, Tile, pto::DYNAMIC> active(Rows);
        TASSIGN(active, 0);
        store_acc_wt12(active, value + col - Keys, Band);
    }
}
}
#undef get_block_idx
#undef get_block_num
#endif

#ifdef __DAV_VEC__
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
namespace dsv41::aux::engram_quant {
#define kernel_entry resident_engram_quant
#include "activation_mxfp8_m16.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#define get_block_idx(args) (2 * get_block_idx() + get_subblockid())
#define get_block_num(args) 64
namespace dsv41::aux::engram_quant_parallel {
#define kernel_entry resident_engram_quant_parallel
#include "activation_mxfp8_m16.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num
#include "resident_native_generated_engram.hpp"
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
    uint64_t owned_value_slot;
};
static_assert(sizeof(EngramArgs) == 184);

#ifdef __DAV_VEC__
namespace engram_resident {
using namespace pto;
constexpr int Width = 5120, Band = 640, Streams = 4, Rows = 6;
constexpr int ValueWords = Rows * Band * sizeof(bfloat16_t) / sizeof(int32_t);
constexpr int StatsWords = Rows * Streams * 2;

struct Epoch {
    uint32_t number;
    int phase;
};

__aicore__ inline __gm__ int32_t* value_flag(const __gm__ Mesh& mesh, int phase, int rank, bool retired)
{
    const int row = (2 * phase + static_cast<int>(retired)) * mesh.ranks + rank;
    return pointer<int32_t>(mesh.flags) + row * SignalWords;
}

__aicore__ inline void notify_value(const __gm__ Mesh& mesh, Epoch epoch, int peer, bool retired)
{
    auto* local = value_flag(mesh, epoch.phase, mesh.rank, retired);
    auto* address = peer == mesh.rank ? local : peer_address(local, mesh, peer);
    dsv41::GM<int32_t, 1, 1> ready(address);
    pto::comm::TNOTIFY(ready, epoch.number, pto::comm::NotifyOp::Set);
}

__aicore__ inline void value_fault(const __gm__ Mesh& mesh, int peer, uint32_t reason)
{
    auto* error = pointer<uint32_t>(mesh.fault) + get_block_idx() * SignalWords + get_subblockid();
    __builtin_cce_st_dev(reason | static_cast<uint32_t>(peer + 1), error, 0);
}

__aicore__ inline bool wait_signal(const __gm__ Mesh& mesh, __gm__ int32_t* signal,
                                  int peer, uint32_t epoch, bool retired)
{
    auto* flag = reinterpret_cast<__gm__ uint32_t*>(signal);
    const auto start = get_sys_cnt();
    while (true) {
        const auto observed = static_cast<uint32_t>(__builtin_cce_ld_dev(flag, 0));
        if (observed == epoch || (retired && observed > epoch)) {
            dsb(DSB_DDR);
            return true;
        }
        if (observed > epoch || get_sys_cnt() - start > MeshTimeoutTicks) {
            value_fault(mesh, peer, retired ? 0xe100u : 0xe200u);
            return false;
        }
    }
}

__aicore__ inline bool send_value(const __gm__ EngramArgs& a, Epoch epoch, int peer)
{
    const auto& mesh = a.values;
    if (peer >= mesh.ranks) return false;
    auto* owned = reinterpret_cast<__gm__ uint32_t*>(value_flag(mesh, epoch.phase, mesh.rank, false));
    const auto prior = static_cast<uint32_t>(__builtin_cce_ld_dev(owned, 0));
    if (prior && (prior >= epoch.number || ((epoch.number - prior) % 2) != 0)) {
        value_fault(mesh, peer, 0xe300u);
        return false;
    }
    if (peer == mesh.rank) return true;
    if (prior && !wait_signal(mesh, value_flag(mesh, epoch.phase, peer, true), peer, prior, true)) return false;
    auto* packed = pointer<int32_t>(a.owned_value_slot);
    auto* slot = payload_slot<ValueWords>(mesh, epoch.phase, mesh.rank);
    auto* address = peer_address(slot, mesh, peer);
    dsv41::GM<int32_t, 1, ValueWords> src(packed);
    dsv41::GM<int32_t, 1, ValueWords> dst(address);
    Tile<TileType::Vec, int32_t, 1, ValueWords> tile;
    TASSIGN(tile, 0);
    TLOAD(tile, src);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(dst, tile);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    notify_value(mesh, epoch, peer, false);
    return true;
}

__aicore__ inline void publish_stats(const __gm__ EngramArgs& a, int item, uint64_t pair)
{
    __builtin_cce_st_dev(pair, pointer<uint64_t>(a.packed_stats) + item, 0);
}

__aicore__ inline void send_stats(const __gm__ EngramArgs& a, Epoch epoch, int peer)
{
    const auto& mesh = a.statistics;
    auto* slot = payload_slot<StatsWords>(mesh, epoch.phase, mesh.rank);
    auto* ready_slot = flag_slot(mesh, epoch.phase, mesh.rank);
    using Words = dsv41::GM<int32_t, 1, StatsWords>;
    Words source(pointer<int32_t>(a.packed_stats));
    Words destination(peer == mesh.rank ? slot : peer_address(slot, mesh, peer));
    Tile<TileType::Vec, int32_t, 1, StatsWords> payload;
    TASSIGN(payload, 0);
    TLOAD(payload, source);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(destination, payload);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    dsv41::GM<int32_t, 1, 1> ready(peer == mesh.rank ? ready_slot : peer_address(ready_slot, mesh, peer));
    pto::comm::TNOTIFY(ready, epoch.number, pto::comm::NotifyOp::Set);
}

#ifdef DSPARK_RESIDENT_FAST_ENGRAM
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
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    ::pypto_direct::engram_weighted_dot((__ubuf__ float*)slice.data(), (__ubuf__ float*)gain.data(),
                                        (__ubuf__ float*)key.data(), (__ubuf__ float*)work.data());
    // The column reduction reads the product through a separate VF.
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
#else
    TMUL(work, slice, gain);
    TMUL(work, work, key);
#endif
    const float product = sum_columns<Band>(Work, Sums);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    ::pypto_direct::engram_hidden_squares((__ubuf__ float*)hidden.data(), (__ubuf__ float*)xsq.data());
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
#else
    square_hidden(hidden.data(), xsq.data());
#endif
    const float hidden_square = sum_columns<Step>(Work, Sums);
    const uint32_t kbits = __builtin_bit_cast(uint32_t, key_square);
    const uint32_t dbits = __builtin_bit_cast(uint32_t, product);
    const uint32_t xbits = __builtin_bit_cast(uint32_t, hidden_square);
    const uint64_t pair = kbits | (static_cast<uint64_t>(dbits) << 32);
    publish_stats(a, item, pair);
    __builtin_cce_st_dev(xbits, dsv41::data<uint32_t>(args, 5) + 16 * item, 0);
}

#endif  // DSPARK_RESIDENT_FAST_ENGRAM

__aicore__ inline void gate(const __gm__ EngramArgs& a, Epoch epoch, int item, bool ready)
{
    const auto& mesh = a.statistics;
    auto* args = pointer<int64_t>(a.gate);
    using Gate = Tile<TileType::Vec, float, 1, 16>;
    Gate key_norm, hidden_norm;
    TASSIGN(key_norm, 0);
    TASSIGN(hidden_norm, 64);
    if (ready) {
        float key_square = 0.0f, dot = 0.0f;
        for (int source = 0; source < mesh.ranks; ++source) {
            auto* pair = reinterpret_cast<__gm__ uint64_t*>(payload_slot<StatsWords>(mesh, epoch.phase, source));
            const auto packed = static_cast<uint64_t>(__builtin_cce_ld_dev(pair + item, 0));
            const auto k = __builtin_bit_cast(float, static_cast<uint32_t>(packed));
            const auto d = __builtin_bit_cast(float, static_cast<uint32_t>(packed >> 32));
            key_square = source == 0 ? k : key_square + k;
            dot = source == 0 ? d : dot + d;
        }
        auto* hidden_square_address = dsv41::data<uint32_t>(args, 1) + 16 * item;
        const auto hidden_bits = static_cast<uint32_t>(__builtin_cce_ld_dev(hidden_square_address, 0));
        const auto hidden_square = __builtin_bit_cast(float, hidden_bits);
        constexpr float InvWidth = 1.0f / Width, Eps = 1.0e-6f, DotScale = 0.0139754247f;
        TEXPANDS(key_norm, key_square * InvWidth + Eps);
        TEXPANDS(hidden_norm, hidden_square * InvWidth + Eps);
        TRSQRT(key_norm, key_norm);
        TRSQRT(hidden_norm, hidden_norm);
        TMUL(key_norm, key_norm, hidden_norm);
        TMULS(key_norm, key_norm, dot * DotScale);
        TABS(key_norm, key_norm);
        TMAXS(key_norm, key_norm, Eps);
        TSQRT(key_norm, key_norm);
        if (dot >= 0.0f) TNEG(key_norm, key_norm);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
        // The prefix, denominator and reciprocal share key_norm across VFs.
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        ::pypto_direct::engram_gate_denominator((__ubuf__ float*)key_norm.data());
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
#else
        TEXP(key_norm, key_norm);
        TADDS(key_norm, key_norm, 1.0f);
#endif
        TRECIP(hidden_norm, key_norm);
    } else {
        TEXPANDS(hidden_norm, 0.0f);
    }
    dsv41::GM<float, 1, 16> out(dsv41::data<float>(args, 4) + 16 * item);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    constexpr auto gate_wt = static_cast<pto::TStoreL2Hint>(12);
    TSTORE<gate_wt>(out, hidden_norm);
}

__aicore__ inline void apply(const __gm__ EngramArgs &a, Epoch epoch, int worker)
{
    const auto &mesh = a.values;
    const int row = worker / mesh.ranks;
    if (row >= Rows) return;
    const int peer = worker % mesh.ranks;
    const int band = peer * Band;
    if (!wait_signal(mesh, value_flag(mesh, epoch.phase, peer, false), peer, epoch.number, false)) return;
    PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
    auto* args = pointer<int64_t>(a.apply);
    auto* gates = dsv41::data<float>(args, 2) + row * Streams * 16;
    auto* value = reinterpret_cast<__gm__ bfloat16_t*>(payload_slot<ValueWords>(mesh, epoch.phase, peer)) + row * Band;
    using Row = Tile<TileType::Vec, float, 1, Band>;
    using Wire = Tile<TileType::Vec, bfloat16_t, 1, Band>;
    using StreamsTile = Tile<TileType::Vec, float, Streams, Band>;
    constexpr int RowBytes = Band * sizeof(float), ValueUb = Streams * RowBytes;
    StreamsTile hidden;
    Row input, decoded, update;
    Wire payload;
    TASSIGN(hidden, 0);
    TASSIGN(decoded, ValueUb);
    TASSIGN(update, ValueUb + RowBytes);
    TASSIGN(payload, ValueUb + 2 * RowBytes);
    const int offset = row * Streams * Width + band;
    dsv41::GM<float, Streams, Band> source(dsv41::data<float>(args, 1) + offset,
                                         {Streams, Band}, {Streams, Width});
    dsv41::GM<float, Streams, Band> output(dsv41::data<float>(args, 5) + offset,
                                         {Streams, Band}, {Streams, Width});
    dsv41::GM<bfloat16_t, 1, Band> wire(value);
    TLOAD(hidden, source);
    TLOAD<TLoadL2Hint::NotAllocKeep>(payload, wire);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    TCVT(decoded, payload, RoundMode::CAST_NONE);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    // Each generated residual VF reads the decoded band.
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
#endif
    for (int channel = 0; channel < Streams; ++channel) {
        TASSIGN(input, channel * RowBytes);
        const auto gate_bits = __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(gates + 16 * channel), 0);
        const auto gate = __builtin_bit_cast(float, static_cast<uint32_t>(gate_bits));
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
        ::pypto_direct::engram_residual((__ubuf__ float*)input.data(), (__ubuf__ float*)decoded.data(), gate);
#else
        TMULS(update, decoded, gate);
        TADD(update, update, input);
        TCVT(payload, update, RoundMode::CAST_RINT);
        TCVT(input, payload, RoundMode::CAST_NONE);
#endif
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(output, hidden);
}

} // namespace engram_resident
#endif

template <bool VectorRetire = false>
__aicore__ inline void run_engram(const __gm__ EngramArgs &a, uint32_t epoch_number)
{
    const int block = get_block_idx();
    const int lane = role();
#ifdef __DAV_VEC__
    using namespace engram_resident;
    const Epoch epoch{epoch_number, static_cast<int>((epoch_number - 1) % 2)};
    if (lane == 1 && block < 24) {
#ifdef DSPARK_RESIDENT_FAST_ENGRAM
        dot(a, block);
#else
        engram_squares::resident_engram_squares(pointer<int64_t>(a.squares));
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        dsb(DSB_DDR);
        engram_dot::resident_engram_dot(pointer<int64_t>(a.dot));
#ifdef DSPARK_RESIDENT_PACK_ENGRAM_STATS
        auto *from = pointer<uint32_t>(a.local_stats) + 16 * block;
        const auto low = static_cast<uint32_t>(__builtin_cce_ld_dev(from, 0));
        const auto high = static_cast<uint32_t>(__builtin_cce_ld_dev(from + 1, 0));
        publish_stats(a, block, low | (static_cast<uint64_t>(high) << 32));
#endif
#endif
    }
    // Mesh1's mixed join retired the lookahead Cube stores into the own slot.
    const bool value_sent = lane == 2 && send_value(a, epoch, block);
#endif
    join();
#if !defined(DSPARK_RESIDENT_PACK_ENGRAM_STATS) && !defined(DSPARK_RESIDENT_FAST_ENGRAM)
#ifdef __DAV_VEC__
    if (lane == 1 && block == 0) {
        auto *from = pointer<int32_t>(a.local_stats);
        for (int i = 0; i < 24; ++i) {
            const auto low = static_cast<uint32_t>(__builtin_cce_ld_dev(from + 16 * i, 0));
            const auto high = static_cast<uint32_t>(__builtin_cce_ld_dev(from + 16 * i + 1, 0));
            publish_stats(a, i, low | (static_cast<uint64_t>(high) << 32));
        }
    }
#endif
    join();
#endif
#ifdef __DAV_VEC__
    if (lane == 2) {
        // Remote value writers examined the previous owner epoch before this join.
        if (value_sent && block == a.values.rank) notify_value(a.values, epoch, a.values.rank, false);
        if (value_sent) send_stats(a, epoch, block);
    }
    if (lane == 1 && block < 24) {
        bool ready = true;
        for (int peer = 0; peer < a.statistics.ranks; ++peer) {
            if (!wait_signal(a.statistics, flag_slot(a.statistics, epoch.phase, peer), peer, epoch.number, false))
                ready = false;
        }
        gate(a, epoch, block, ready);
    }
#endif
    join();
#ifdef __DAV_VEC__
    apply(a, epoch, 2 * block + lane - 1);
#endif
    if constexpr (VectorRetire) {
#ifdef __DAV_VEC__
        pipe_barrier(PIPE_MTE3);
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#endif
    } else {
        join();
    }
#ifdef __DAV_VEC__
    if (lane == 2 && block < a.values.ranks && block != a.values.rank)
        notify_value(a.values, epoch, block, true);
#endif
}
} // namespace dsv41::aux
