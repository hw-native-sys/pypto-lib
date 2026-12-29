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
#include "../resident_target_geometry.hpp"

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

// Compact MXFP8 projection (K=6144 = 12*512, N=3200 = 2560 Keys + 640 Band):
// 4-slot L1 ring (fast first-tile fill, bitmask slot index, zero PIPE_ALL)
// with 8-card HBM-bandwidth-aware N split (measured on v34-mega: C00..08 ran
// 2.6-2.9 us slower than C16..23 & C26..31 at equal N96):
//   AIC  0.. 8: Keys  9 x N64  (cols    0.. 576, relieves slow C00..08 tail!)
//   AIC  9..15: Keys  7 x N96  (cols  576..1248)
//   AIC 16..21: Keys  6 x N128 (cols 1248..2016, fast Keys cores!)
//   AIC 22    : Keys  1 x N96  (cols 2016..2112)
//   AIC 23    : Keys  1 x N128 (cols 2112..2240)
//   AIC 24..25: Keys  2 x N96  (cols 2240..2432)
//   AIC 26..30: Band  5 x N128 (cols    0.. 640 into owned_value_slot, fastest!)
//   AIC 31    : Keys  1 x N128 (cols 2432..2560, frees 27th fast core for Keys!)
template <int NT>
__aicore__ __attribute__((noinline)) inline void project_engram_panel_k512(
    __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs,
    int col, __gm__ bfloat16_t* keys, __gm__ bfloat16_t* value, bool is_band)
{
    constexpr int Rows = ::resident::TargetRows;
    constexpr int Keys = 2560, Band = 640, Width = Keys + Band, K = 6144;
    constexpr int KT = 512, Steps = K / KT, Groups = K / Group, Slots = 4;
    constexpr int AScaleOff = M * KT;                       // 8192
    constexpr int WeightOff = AScaleOff + 512;              // 8704 (512B aligned)
    constexpr int BScaleOff = WeightOff + KT * NT;          // 57856 (N96) / 74240 (N128)
    constexpr int SlotBytes = 96 * 1024;
    static_assert(K % KT == 0 && KT % 256 == 0);
    static_assert(BScaleOff + (KT / Group) * NT <= SlotBytes);
    static_assert(Slots * SlotBytes <= 512 * 1024);

    auto issue = [&](int step, int slot) __aicore__ {
        const int base = slot * SlotBytes;
        const int offset = step * KT;
        const int scale_col = offset / Group;
        MatNZ<F, M, KT> am;
        MatAS<KT> asm_t;
        MatNZ<F, KT, NT> bm;
        ProjectBS<NT, KT> bsm;
        TASSIGN(am, base);
        TASSIGN(asm_t, base + AScaleOff);
        TASSIGN(bm, base + WeightOff);
        TASSIGN(bsm, base + BScaleOff);
        GM<F, M, KT> ag(a + offset, {M, KT}, {M, K});
        GM<S, M, KT / Group, Layout::MX_A_ZZ> asg(as + scale_col * M, {M, KT / Group}, {M, Groups});
        GM<F, KT, NT, Layout::NZ> bg(b + int64_t{col} * K + offset * 32, {KT, NT}, {K, Width});
        GM<S, KT / Group, NT, Layout::MX_B_NN> bsg(
            bs + int64_t{col} * Groups + scale_col * 16, {KT / Group, NT}, {Groups, Width});
        TLOAD(am, ag);
        TLOAD(asm_t, asg);
        TLOAD<TLoadL2Hint::NotAllocKeep>(bm, bg);
        TLOAD(bsm, bsg);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    };

    Acc<NT> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    for (int s = 0; s < Slots; ++s) issue(s, s);

    for (int step = 0; step < Steps; ++step) {
        const int slot = step & (Slots - 1);
        const int base = slot * SlotBytes;
        MatNZ<F, M, KT> am;
        MatAS<KT> asm_t;
        MatNZ<F, KT, NT> bm;
        ProjectBS<NT, KT> bsm;
        TASSIGN(am, base);
        TASSIGN(asm_t, base + AScaleOff);
        TASSIGN(bm, base + WeightOff);
        TASSIGN(bsm, base + BScaleOff);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        cube.multiply<NT, KT, 256>(acc, am, asm_t, bm, bsm, 0, 0);
        cube.multiply<NT, KT, 256>(acc, am, asm_t, bm, bsm, 256, 256);
        if (step + Slots < Steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            issue(step + Slots, slot);
        }
    }
    cube.drain();
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    if (!is_band) {
        GM<bfloat16_t, M, NT> dst(keys + col, {M, NT}, {M, Width});
        TSTORE(dst, acc);
    } else {
        pto::TileAcc<float, M, NT, pto::DYNAMIC> active(Rows);
        TASSIGN(active, 0);
        GM<bfloat16_t, pto::DYNAMIC, NT> dst(value + col - Keys, {Rows, NT}, {Rows, Band});
        TSTORE<WtShareStoreHint>(dst, active);
    }
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
    dsb(DSB_DDR);
}

__aicore__ inline void project_with_value_slot(__gm__ int64_t* args, __gm__ bfloat16_t* value)
{
    auto* a = data<F>(args, 0);
    auto* as = data<S>(args, 1);
    auto* b = data<F>(args, 2);
    auto* bs = data<S>(args, 3);
    auto* keys = data<bfloat16_t>(args, 4);
    const int blk = get_block_idx();
    if (blk < 9) {
        project_engram_panel_k512<64>(a, as, b, bs, blk * 64, keys, value, false);
    } else if (blk < 16) {
        project_engram_panel_k512<96>(a, as, b, bs, 576 + (blk - 9) * 96, keys, value, false);
    } else if (blk < 22) {
        project_engram_panel_k512<128>(a, as, b, bs, 1248 + (blk - 16) * 128, keys, value, false);
    } else if (blk == 22) {
        project_engram_panel_k512<96>(a, as, b, bs, 2016, keys, value, false);
    } else if (blk == 23) {
        project_engram_panel_k512<128>(a, as, b, bs, 2112, keys, value, false);
    } else if (blk < 26) {
        project_engram_panel_k512<96>(a, as, b, bs, 2240 + (blk - 24) * 96, keys, value, false);
    } else if (blk < 31) {
        project_engram_panel_k512<128>(a, as, b, bs, 2560 + (blk - 26) * 128, keys, value, true);
    } else if (blk == 31) {
        project_engram_panel_k512<128>(a, as, b, bs, 2432, keys, value, false);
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
constexpr int Width = 5120, Band = 640, Streams = 4, Rows = ::resident::TargetRows;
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

__aicore__ __attribute__((always_inline)) inline bool wait_signal(
    const __gm__ Mesh& mesh, __gm__ int32_t* signal,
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

__aicore__ inline bool send_value_with_prior(const __gm__ EngramArgs& a, Epoch epoch, int peer, uint32_t prior)
{
    const auto& mesh = a.values;
    if (peer >= mesh.ranks) return false;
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
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    notify_value(mesh, epoch, peer, false);
    return true;
}

__aicore__ inline bool send_value(const __gm__ EngramArgs& a, Epoch epoch, int peer)
{
    const auto& mesh = a.values;
    if (peer >= mesh.ranks) return false;
    auto* owned = reinterpret_cast<__gm__ uint32_t*>(value_flag(mesh, epoch.phase, mesh.rank, false));
    const auto prior = static_cast<uint32_t>(__builtin_cce_ld_dev(owned, 0));
    return send_value_with_prior(a, epoch, peer, prior);
}

__aicore__ inline void publish_stats(const __gm__ EngramArgs& a, int item, uint64_t pair)
{
    __builtin_cce_st_dev(pair, pointer<uint64_t>(a.packed_stats) + item, 0);
}

template <int UbOffset = 0>
__aicore__ inline void send_stats(const __gm__ EngramArgs& a, Epoch epoch, int peer)
{
    const auto& mesh = a.statistics;
    auto* slot = payload_slot<StatsWords>(mesh, epoch.phase, mesh.rank);
    auto* ready_slot = flag_slot(mesh, epoch.phase, mesh.rank);
    using Words = dsv41::GM<int32_t, 1, StatsWords>;
    Words source(pointer<int32_t>(a.packed_stats));
    Words destination(peer == mesh.rank ? slot : peer_address(slot, mesh, peer));
    Tile<TileType::Vec, int32_t, 1, StatsWords> payload;
    TASSIGN(payload, UbOffset);
    TLOAD(payload, source);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(destination, payload);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    dsv41::GM<int32_t, 1, 1> ready(peer == mesh.rank ? ready_slot : peer_address(ready_slot, mesh, peer));
    pto::comm::TNOTIFY(ready, epoch.number, pto::comm::NotifyOp::Set);
}

constexpr int Step = 128, SumColumns = 8;
using Hidden = Tile<TileType::Vec, float, 1, Width>;
using Square = Tile<TileType::Vec, float, 1, Step>;
using FloatBand = Tile<TileType::Vec, float, 1, Band>;
using WireBand = Tile<TileType::Vec, bfloat16_t, 1, Band>;
using DotOut = Tile<TileType::Vec, float, 1, 8>;

// Exact 0-ULP bit-identical hidden_square matching a84432f v32-mega reduction order.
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

// Critical-path-first stats dot (only 6.4 KiB: 640-elem slice + gain + raw):
// releases StatsLocalReady ~3-4 us earlier so send_stats fires over HCCS while
// hsq_only (exact 0-ULP 5120-elem square_hidden) runs overlapped with HCCS RTT.
__aicore__ inline void dot_stats_only(const __gm__ EngramArgs &a, int item)
{
    auto *args = pointer<int64_t>(a.dot);
    const int row = item / Streams, channel = item % Streams;
    constexpr int SliceOff = 0;
    constexpr int Raw = Band * sizeof(float);
    constexpr int Key = Raw + Band * sizeof(bfloat16_t);
    constexpr int Gain = Key + Band * sizeof(float);
    constexpr int Work = Gain + Band * sizeof(float);
    constexpr int Sums = Work + Band * sizeof(float);
    FloatBand slice, key, gain, work;
    WireBand raw;
    TASSIGN(slice, SliceOff);
    TASSIGN(raw, Raw);
    TASSIGN(key, Key);
    TASSIGN(gain, Gain);
    TASSIGN(work, Work);
    dsv41::GM<float, 1, Band> source(dsv41::data<float>(args, 1) + item * Width + a.values.rank * Band);
    dsv41::GM<float, 1, Band> scale(dsv41::data<float>(args, 2) + channel * Width + a.values.rank * Band);
    dsv41::GM<bfloat16_t, 1, Band> encoded(dsv41::data<bfloat16_t>(args, 0) + (row * (Streams + 1) + channel) * Band);
    TLOAD(slice, source);
    TLOAD(gain, scale);
    TLOAD(raw, encoded);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Tile<TileType::Vec, float, Band / SumColumns, SumColumns> band_vals;
    Tile<TileType::Vec, float, 1, SumColumns> sk, sd;
    TASSIGN(band_vals, Work);
    TASSIGN(sk, Sums);
    TASSIGN(sd, Sums + 32);
    TCVT(key, raw, RoundMode::CAST_NONE);
    TMUL(work, key, key);
    TCOLSUM(sk, band_vals);
    TMUL(work, slice, gain);
    TMUL(work, work, key);
    TCOLSUM(sd, band_vals);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float key_square = 0.0f, product = 0.0f;
#pragma unroll
    for (int i = 0; i < SumColumns; ++i) {
        key_square += sk.GetValue(i);
        product += sd.GetValue(i);
    }
    const uint32_t kbits = __builtin_bit_cast(uint32_t, key_square);
    const uint32_t dbits = __builtin_bit_cast(uint32_t, product);
    const uint64_t pair = kbits | (static_cast<uint64_t>(dbits) << 32);
    publish_stats(a, item, pair);
}

// Exact 0-ULP hidden_square matching a84432f v32-mega reduction order, overlapped
// completely with the remote send_stats HCCS RTT after StatsLocalReady fires.
__aicore__ inline void hsq_only(const __gm__ EngramArgs &a, int item)
{
    auto *args = pointer<int64_t>(a.dot);
    constexpr int Work = Width * sizeof(float);
    constexpr int Sums = Work + Step * sizeof(float);
    Hidden hidden;
    Square xsq;
    TASSIGN(hidden, 0);
    TASSIGN(xsq, Work);
    dsv41::GM<float, 1, Width> source(dsv41::data<float>(args, 1) + item * Width);
    TLOAD(hidden, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Tile<TileType::Vec, float, Step / SumColumns, SumColumns> step_vals;
    Tile<TileType::Vec, float, 1, SumColumns> sx;
    TASSIGN(step_vals, Work);
    TASSIGN(sx, Sums);
    square_hidden(hidden.data(), xsq.data());
    TCOLSUM(sx, step_vals);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float hidden_square = 0.0f;
#pragma unroll
    for (int i = 0; i < SumColumns; ++i)
        hidden_square += sx.GetValue(i);
    const uint32_t xbits = __builtin_bit_cast(uint32_t, hidden_square);
    __builtin_cce_st_dev(xbits, dsv41::data<uint32_t>(args, 5) + 16 * item, 0);
}

__aicore__ inline void dot(const __gm__ EngramArgs &a, int item)
{
    auto *args = pointer<int64_t>(a.dot);
    const int row = item / Streams, channel = item % Streams;
    constexpr int Raw = Width * sizeof(float), Key = Raw + Band * sizeof(bfloat16_t);
    constexpr int Gain = Key + Band * sizeof(float), Work = Gain + Band * sizeof(float);
    constexpr int Sums = Work + Band * sizeof(float);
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
    // Exact a84432f TCOLSUM reduction order with a single batched V->S drain (0 ULP!).
    Tile<TileType::Vec, float, Band / SumColumns, SumColumns> band_vals;
    Tile<TileType::Vec, float, Step / SumColumns, SumColumns> step_vals;
    Tile<TileType::Vec, float, 1, SumColumns> sk, sd, sx;
    TASSIGN(band_vals, Work);
    TASSIGN(step_vals, Work);
    TASSIGN(sk, Sums);
    TASSIGN(sd, Sums + 32);
    TASSIGN(sx, Sums + 64);
    TCVT(key, raw, RoundMode::CAST_NONE);
    TMUL(work, key, key);
    TCOLSUM(sk, band_vals);
    TMUL(work, slice, gain);
    TMUL(work, work, key);
    TCOLSUM(sd, band_vals);
    square_hidden(hidden.data(), xsq.data());
    TCOLSUM(sx, step_vals);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float key_square = 0.0f, product = 0.0f, hidden_square = 0.0f;
#pragma unroll
    for (int i = 0; i < SumColumns; ++i) {
        key_square += sk.GetValue(i);
        product += sd.GetValue(i);
        hidden_square += sx.GetValue(i);
    }
    const uint32_t kbits = __builtin_bit_cast(uint32_t, key_square);
    const uint32_t dbits = __builtin_bit_cast(uint32_t, product);
    const uint32_t xbits = __builtin_bit_cast(uint32_t, hidden_square);
    const uint64_t pair = kbits | (static_cast<uint64_t>(dbits) << 32);
    publish_stats(a, item, pair);
    __builtin_cce_st_dev(xbits, dsv41::data<uint32_t>(args, 5) + 16 * item, 0);
}

using StreamsTile = Tile<TileType::Vec, float, Streams, Band>;
using StatsGatherTile = Tile<TileType::Vec, float, MaxRanks, 8>;
using HsqGatherTile = Tile<TileType::Vec, float, 1, Streams * 16>;
using GateScratchTile = Tile<TileType::Vec, float, 1, 32>;

// Fused 8-rank stats reduction + 4-stream gate + 4-channel apply in a single VF:
// eliminates all 36 scalar LD_DEV payload/hsq reads, HBM gates roundtrip,
// vector_fence #2, and 4x TMULS/TADD/TCVT loop while preserving exact 0..ranks-1 sum order.
__tf__ __aicore__ inline void gate_and_apply_vf(
    StreamsTile::TileDType hidden_arg,
    WireBand::TileDType __in__ payload_arg,
    StatsGatherTile::TileDType __in__ stats_arg,
    HsqGatherTile::TileDType __in__ hsq_arg,
    GateScratchTile::TileDType scratch_arg,
    int ranks,
    bool ready)
{
    auto* hidden = (__ubuf__ float*)__cce_get_tile_ptr(hidden_arg);
    auto* payload = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(payload_arg);
    auto* st = (__ubuf__ float*)__cce_get_tile_ptr(stats_arg);
    auto* hsq_ub = (__ubuf__ float*)__cce_get_tile_ptr(hsq_arg);
    auto* scr = (__ubuf__ float*)__cce_get_tile_ptr(scratch_arg);
    __VEC_SCOPE__ {
        const MaskReg one_lane = pset_b32(PAT_VL1);
        const MaskReg q4 = pset_b32(PAT_VL4);
        const MaskReg q8 = pset_b32(PAT_VL8);
        const MaskReg all = pset_b32(PAT_ALL);
        if (ready) {
            constexpr float InvWidth = 1.0f / Width, Eps = 1.0e-6f, DotScale = 0.0139754247f;
            RegTensor<float> acc, cur, ksq, dp, hsq, prod, mag, one, gates;
            vlds(acc, st, 0, NORM);
            for (uint16_t s = 1; s < static_cast<uint16_t>(ranks); ++s) {
                vlds(cur, st, static_cast<uint16_t>(s * 8u), NORM);
                vadd(acc, acc, cur, q8, MODE_ZEROING);
            }
            vdintlv(ksq, dp, acc, acc);
#pragma unroll
            for (uint16_t c = 0; c < Streams; ++c) {
                RegTensor<float> hc;
                vlds(hc, hsq_ub, static_cast<uint16_t>(c * 16u), BRC_B32);
                vsts(hc, scr, c, ONEPT_B32, one_lane);
            }
            mem_bar(VST_VLD);
            vlds(hsq, scr, 0, NORM);
            // Match a84432f gate() TRSQRT(ksq)*TRSQRT(hsq) + TRECIP instruction-for-instruction (0 ULP!).
            vbr(one, 1.0f);
            vmuls(ksq, ksq, InvWidth, q4, MODE_ZEROING);
            vadds(ksq, ksq, Eps, q4, MODE_ZEROING);
            vsqrt(ksq, ksq, q4, MODE_ZEROING);
            vdiv(ksq, one, ksq, q4, MODE_ZEROING);
            vmuls(hsq, hsq, InvWidth, q4, MODE_ZEROING);
            vadds(hsq, hsq, Eps, q4, MODE_ZEROING);
            vsqrt(hsq, hsq, q4, MODE_ZEROING);
            vdiv(hsq, one, hsq, q4, MODE_ZEROING);
            vmul(prod, ksq, hsq, q4, MODE_ZEROING);
            vmuls(dp, dp, DotScale, q4, MODE_ZEROING);
            vmul(prod, prod, dp, q4, MODE_ZEROING);
            vabs(mag, prod, q4, MODE_ZEROING);
            vmaxs(mag, mag, Eps, q4, MODE_ZEROING);
            vsqrt(mag, mag, q4, MODE_ZEROING);
            MaskReg nonneg;
            vcmps_ge(nonneg, dp, 0.0f, q4);
            RegTensor<float> neg_mag;
            vneg(neg_mag, mag, q4, MODE_ZEROING);
            vsel(mag, neg_mag, mag, nonneg);
            vexp(mag, mag, q4, MODE_ZEROING);
            vadds(mag, mag, 1.0f, q4, MODE_ZEROING);
            vdiv(gates, one, mag, q4, MODE_ZEROING);
            vsts(gates, scr, 8, NORM_B32, q4);
            mem_bar(VST_VLD);
        }
        RegTensor<float> g[Streams];
#pragma unroll
        for (uint16_t c = 0; c < Streams; ++c) {
            if (ready) vlds(g[c], scr, 8 + c, BRC_B32);
            else vbr(g[c], 0.0f);
        }
        for (uint16_t off = 0; off < Band; off += 64) {
            RegTensor<bfloat16_t> raw, rounded;
            RegTensor<float> dec;
            vlds(raw, payload, off, UNPK_B16);
            vcvt(dec, raw, all, PART_EVEN);
#pragma unroll
            for (uint16_t c = 0; c < Streams; ++c) {
                RegTensor<float> h, upd;
                vlds(h, hidden, c * Band + off, NORM);
                vmul(upd, dec, g[c], all, MODE_ZEROING);
                vadd(upd, upd, h, all, MODE_ZEROING);
                vcvt(rounded, upd, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(upd, rounded, all, PART_EVEN);
                vsts(upd, hidden, c * Band + off, NORM_B32, all);
            }
        }
    }
}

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
        TEXP(key_norm, key_norm);
        TADDS(key_norm, key_norm, 1.0f);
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
    for (int channel = 0; channel < Streams; ++channel) {
        TASSIGN(input, channel * RowBytes);
        const auto gate_bits = __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(gates + 16 * channel), 0);
        const auto gate = __builtin_bit_cast(float, static_cast<uint32_t>(gate_bits));
        TMULS(update, decoded, gate);
        TADD(update, update, input);
        TCVT(payload, update, RoundMode::CAST_RINT);
        TCVT(input, payload, RoundMode::CAST_NONE);
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(output, hidden);
}

// Arrival-order stats flag poll + pipelined MTE2 DMA + fused gate/apply:
// - Starts hidden (10 KiB) and hsq (256 B) MTE2 DMA immediately so HBM reads
//   overlap with remote stats/value flag waits.
// - Polls statistics flags in arrival order (2 SYS_CNT watchdog) with ZERO
//   scalar LD_DEV payload/hsq reads, then pulls all ranks' row stats in ONE
//   256-byte 2D TLOAD and reduces in exact 0..ranks-1 order inside gate_and_apply_vf.
__aicore__ inline void apply_fused(const __gm__ EngramArgs &a, Epoch epoch, int worker)
{
    const auto &mesh = a.values;
    const auto &smesh = a.statistics;
    const int row = worker / mesh.ranks;
    if (row >= Rows) return;
    const int peer = worker % mesh.ranks;
    const int band = peer * Band;
    constexpr int RowBytes = Band * sizeof(float);
    constexpr int PayloadUb = Streams * RowBytes;
    constexpr int StatsUb = PayloadUb + Band * sizeof(bfloat16_t);
    constexpr int HsqUb = StatsUb + MaxRanks * 8 * sizeof(float);
    constexpr int ScratchUb = HsqUb + Streams * 16 * sizeof(float);
    static_assert(ScratchUb + 32 * sizeof(float) <= 16384);

    auto* apply_args = pointer<int64_t>(a.apply);
    auto* gate_args = pointer<int64_t>(a.gate);
    const int offset = row * Streams * Width + band;
    StreamsTile hidden;
    WireBand payload;
    StatsGatherTile stats_tile;
    HsqGatherTile hsq_tile;
    GateScratchTile scratch;
    TASSIGN(hidden, 0);
    TASSIGN(payload, PayloadUb);
    TASSIGN(stats_tile, StatsUb);
    TASSIGN(hsq_tile, HsqUb);
    TASSIGN(scratch, ScratchUb);

    // Overlap hidden + local hsq MTE2 loads with remote flag polling.
    dsv41::GM<float, Streams, Band> source(dsv41::data<float>(apply_args, 1) + offset,
                                         {Streams, Band}, {Streams, Width});
    dsv41::GM<float, 1, Streams * 16> hsq_gm(dsv41::data<float>(gate_args, 1) + row * Streams * 16);
    TLOAD(hidden, source);
    TLOAD(hsq_tile, hsq_gm);

    // Arrival-order statistics flag poll across all ranks (2 SYS_CNT watchdog).
    uint32_t remaining = (1u << smesh.ranks) - 1u;
    bool stats_ready = true;
    const auto start = get_sys_cnt();
    while (remaining) {
        bool progressed = false;
        for (int s = 0; s < smesh.ranks; ++s) {
            if (!(remaining & (1u << s))) continue;
            const auto obs = static_cast<uint32_t>(__builtin_cce_ld_dev(
                reinterpret_cast<__gm__ uint32_t*>(flag_slot(smesh, epoch.phase, s)), 0));
            if (obs == epoch.number) {
                remaining &= ~(1u << s);
                progressed = true;
            } else if (obs > epoch.number) {
                value_fault(smesh, s, 0xe200u);
                stats_ready = false;
                remaining = 0;
                break;
            }
        }
        if (remaining && !progressed && get_sys_cnt() - start > MeshTimeoutTicks) {
            value_fault(smesh, __builtin_ctz(remaining), 0xe200u);
            stats_ready = false;
            break;
        }
    }

    if (stats_ready) {
        dsb(DSB_DDR);
        PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
        auto* stats_base = reinterpret_cast<__gm__ float*>(payload_slot<StatsWords>(smesh, epoch.phase, 0)) + row * 8;
        dsv41::GM<float, MaxRanks, 8> stats_gm(stats_base, {MaxRanks, 8}, {MaxRanks, StatsWords});
        TLOAD<TLoadL2Hint::NotAllocKeep>(stats_tile, stats_gm);
    }

    if (!wait_signal(mesh, value_flag(mesh, epoch.phase, peer, false), peer, epoch.number, false)) {
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        return;
    }
    PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
    auto* value = reinterpret_cast<__gm__ bfloat16_t*>(payload_slot<ValueWords>(mesh, epoch.phase, peer)) + row * Band;
    dsv41::GM<bfloat16_t, 1, Band> wire(value);
    TLOAD<TLoadL2Hint::NotAllocKeep>(payload, wire);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    gate_and_apply_vf(hidden.data(), payload.data(), stats_tile.data(), hsq_tile.data(), scratch.data(),
                      smesh.ranks, stats_ready);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    dsv41::GM<float, Streams, Band> output(dsv41::data<float>(apply_args, 5) + offset,
                                         {Streams, Band}, {Streams, Width});
    TSTORE(output, hidden);
}

// Observer-assisted fused gate/apply:
// - Preloads hidden (10 KiB) immediately during HsqLocalReady/StatsRemoteReady waits.
// - Consumes single hardware FFTS StatsRemoteReady (observed 1-peer-per-AIV by
//   V1 16..23, eliminating 64x8 LD_DEV flag storm) and pulls all ranks' row stats
//   in ONE 256-byte 2D TLOAD, preserving exact 0..ranks-1 0-ULP sum order.
template <int HsqLocalReady, int StatsRemoteReady>
__aicore__ inline void apply_fused_v2(const __gm__ EngramArgs &a, Epoch epoch, int worker,
                                      __gm__ uint32_t *stats_fail_word)
{
    const auto &mesh = a.values;
    const auto &smesh = a.statistics;
    const int row = worker / mesh.ranks;
    const int peer = worker % mesh.ranks;
    const int band = peer * Band;
    constexpr int RowBytes = Band * sizeof(float);
    constexpr int PayloadUb = Streams * RowBytes;
    constexpr int StatsUb = PayloadUb + Band * sizeof(bfloat16_t);
    constexpr int HsqUb = StatsUb + MaxRanks * 8 * sizeof(float);
    constexpr int ScratchUb = HsqUb + Streams * 16 * sizeof(float);
    static_assert(ScratchUb + 32 * sizeof(float) <= 16384);

    auto* apply_args = pointer<int64_t>(a.apply);
    auto* gate_args = pointer<int64_t>(a.gate);
    const int offset = row * Streams * Width + band;
    StreamsTile hidden;
    WireBand payload;
    StatsGatherTile stats_tile;
    HsqGatherTile hsq_tile;
    GateScratchTile scratch;
    TASSIGN(hidden, 0);
    TASSIGN(payload, PayloadUb);
    TASSIGN(stats_tile, StatsUb);
    TASSIGN(hsq_tile, HsqUb);
    TASSIGN(scratch, ScratchUb);

    if (row < Rows) {
        dsv41::GM<float, Streams, Band> source(dsv41::data<float>(apply_args, 1) + offset,
                                             {Streams, Band}, {Streams, Width});
        TLOAD(hidden, source);
    }
    wait_flag_dev(PIPE_S, HsqLocalReady);
    dsb(DSB_DDR);
    if (row < Rows) {
        PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
        dsv41::GM<float, 1, Streams * 16> hsq_gm(dsv41::data<float>(gate_args, 1) + row * Streams * 16);
        TLOAD(hsq_tile, hsq_gm);
    }
    wait_flag_dev(PIPE_S, StatsRemoteReady);
    dsb(DSB_DDR);
    if (row >= Rows) return;

    const bool stats_ready = static_cast<uint32_t>(__builtin_cce_ld_dev(stats_fail_word, 0)) != epoch.number;
    if (stats_ready) {
        PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
        auto* stats_base = reinterpret_cast<__gm__ float*>(payload_slot<StatsWords>(smesh, epoch.phase, 0)) + row * 8;
        dsv41::GM<float, MaxRanks, 8> stats_gm(stats_base, {MaxRanks, 8}, {MaxRanks, StatsWords});
        TLOAD<TLoadL2Hint::NotAllocKeep>(stats_tile, stats_gm);
    }
    if (!wait_signal(mesh, value_flag(mesh, epoch.phase, peer, false), peer, epoch.number, false)) {
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        return;
    }
    PtoSetWaitFlag<PIPE_S, PIPE_MTE2>();
    auto* value = reinterpret_cast<__gm__ bfloat16_t*>(payload_slot<ValueWords>(mesh, epoch.phase, peer)) + row * Band;
    dsv41::GM<bfloat16_t, 1, Band> wire(value);
    TLOAD<TLoadL2Hint::NotAllocKeep>(payload, wire);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    gate_and_apply_vf(hidden.data(), payload.data(), stats_tile.data(), hsq_tile.data(), scratch.data(),
                      smesh.ranks, stats_ready);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    dsv41::GM<float, Streams, Band> output(dsv41::data<float>(apply_args, 5) + offset,
                                         {Streams, Band}, {Streams, Width});
    TSTORE(output, hidden);
}

} // namespace engram_resident
#endif

template <bool VectorRetire = false, bool VectorInterior = false>
__aicore__ inline void run_engram(const __gm__ EngramArgs &a, uint32_t epoch_number)
{
    const int block = get_block_idx();
    const int lane = role();
#ifdef __DAV_VEC__
    using namespace engram_resident;
    const Epoch epoch{epoch_number, static_cast<int>((epoch_number - 1) % 2)};
    if constexpr (VectorInterior) {
        constexpr int StatsLocalReady = 8;
        constexpr int HsqLocalReady = 9;
        constexpr int StatsRemoteReady = 10;
        constexpr int EngramApplyDone = 11;
        static_assert(EngramApplyDone < pto::SYNC_AIV_ONLY_ALL);
        // Reuse dead legacy gates buffer word 0 as per-epoch local stats failure marker.
        auto* gate_args = pointer<int64_t>(a.gate);
        auto* stats_fail_word = dsv41::data<uint32_t>(gate_args, 4);
        if (lane == 1 && block < Rows * Streams) {
            // Fast 6.4 KiB dot -> immediate StatsLocalReady so send_stats fires ~3-4 us earlier.
            dot_stats_only(a, block);
            dsb(DSB_DDR);
            PtoSetWaitFlag<PIPE_S, PIPE_V>();
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsLocalReady));
            // Compute exact 0-ULP 5120-elem hidden_square overlapped with HCCS stats flight.
            hsq_only(a, block);
            dsb(DSB_DDR);
            PtoSetWaitFlag<PIPE_S, PIPE_V>();
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, HsqLocalReady));
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsRemoteReady));
            wait_flag_dev(PIPE_S, StatsLocalReady);
        } else if (lane == 2 && block < a.values.ranks) {
            // Read prior own epoch BEFORE releasing StatsLocalReady so V1 8+rank
            // can safely overwrite owned value_flag after StatsLocalReady.
            auto* owned = reinterpret_cast<__gm__ uint32_t*>(value_flag(a.values, epoch.phase, a.values.rank, false));
            const auto prior = static_cast<uint32_t>(__builtin_cce_ld_dev(owned, 0));
            PtoSetWaitFlag<PIPE_S, PIPE_V>();
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsLocalReady));
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, HsqLocalReady));
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsRemoteReady));
            send_value_with_prior(a, epoch, block, prior);
            wait_flag_dev(PIPE_S, StatsLocalReady);
        } else if (lane == 2 && block >= 8 && block < 8 + a.statistics.ranks) {
            const int peer = block - 8;
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsLocalReady));
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, HsqLocalReady));
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsRemoteReady));
            wait_flag_dev(PIPE_S, StatsLocalReady);
            dsb(DSB_DDR);
            if (peer == a.values.rank)
                notify_value(a.values, epoch, a.values.rank, false);
            send_stats<0>(a, epoch, peer);
        } else if (lane == 2 && block >= 16 && block < 24) {
            // Dedicated 1-peer-per-AIV smesh observers starting immediately at t=0:
            // eliminates 64x8 LD_DEV flag storm across all 64 AIVs.
            const int peer = block - 16;
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsLocalReady));
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, HsqLocalReady));
            if (peer < a.statistics.ranks) {
                if (!wait_signal(a.statistics, flag_slot(a.statistics, epoch.phase, peer), peer, epoch.number, false)) {
                    __builtin_cce_st_dev(epoch.number, stats_fail_word, 0);
                    dsb(DSB_DDR);
                }
            }
            PtoSetWaitFlag<PIPE_S, PIPE_V>();
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsRemoteReady));
            wait_flag_dev(PIPE_S, StatsLocalReady);
        } else {
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsLocalReady));
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, HsqLocalReady));
            ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, StatsRemoteReady));
            wait_flag_dev(PIPE_S, StatsLocalReady);
        }
        apply_fused_v2<HsqLocalReady, StatsRemoteReady>(a, epoch, 2 * block + lane - 1, stats_fail_word);
        if constexpr (VectorRetire) {
            pipe_barrier(PIPE_MTE3);
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, EngramApplyDone));
            wait_flag_dev(PIPE_S, EngramApplyDone);
            dsb(DSB_DDR);
        } else {
            join();
        }
        if (lane == 2 && block < a.values.ranks && block != a.values.rank)
            notify_value(a.values, epoch, block, true);
        return;
    }
    if (lane == 1 && block < Rows * Streams) {
        dot(a, block);
    }
    // Mesh1 retired the lookahead Cube stores into the own slot.
    const bool value_sent = lane == 2 && send_value(a, epoch, block);
#endif
    if constexpr (!VectorInterior) {
        join();
#ifdef __DAV_VEC__
        if (lane == 2) {
            // Remote value writers examined the previous owner epoch before this join.
            if (value_sent && block == a.values.rank) notify_value(a.values, epoch, a.values.rank, false);
            if (value_sent) send_stats(a, epoch, block);
        }
        if (lane == 1 && block < Rows * Streams) {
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
}
} // namespace dsv41::aux
