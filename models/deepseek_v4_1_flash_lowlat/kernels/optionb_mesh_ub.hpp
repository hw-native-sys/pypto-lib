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
#include "optionb_mesh_prenorm.hpp"

namespace dsv41::mesh_ub {

inline constexpr int ShardAcquired = 9;
inline constexpr int BothShardsReady = 10;

#ifdef __DAV_CUBE__
__aicore__ inline void release_acquired_shards()
{
    wait_intra_block(PIPE_S, ShardAcquired);
    wait_intra_block(PIPE_S, ShardAcquired + 16);
    set_intra_block(PIPE_S, BothShardsReady);
    set_intra_block(PIPE_S, BothShardsReady + 16);
}
#endif

#ifdef __DAV_VEC__
struct MeshPanel {
    __gm__ bfloat16_t* local;
    __gm__ bfloat16_t* inbox;
    __gm__ float* residual;
    __gm__ float* pre;
    __gm__ float* post;
    __gm__ float* mix;
    __gm__ float* output;
    __gm__ float* next_squares;
    mesh_prenorm::resident::ResidentRms rms;
    int rank;
    int peers;
    int slot;
    // The next MK2 gates the residual consumer at its full-MIX Gate join.
    bool publish_before_residual = false;
};

__aicore__ inline void publish_acquired_shard()
{
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, ShardAcquired);
    wait_intra_block(PIPE_S, BothShardsReady);
    dsb(DSB_DDR);
}
#endif

#ifdef __DAV_VEC__
template <int Columns>
__tf__ __aicore__ inline void residual_squares(
    typename dsv41::comm::Residual<Columns>::TileDType __in__ residual,
    pto::Tile<pto::TileType::Vec, float, 1, 8>::TileDType __out__ partial)
{
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* sums = (__ubuf__ float*)__cce_get_tile_ptr(partial);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const auto lanes = pset_b32(PAT_ALL);
        RegTensor<float> acc, values;
        vbr(acc, 0.0f);
        for (uint16_t i = 0; i < 4 * Columns; i += 64) {
            vlds(values, x, i, NORM);
            vmula(acc, values, values, lanes, MODE_ZEROING);
        }
        vcadd(acc, acc, lanes, MODE_ZEROING);
        vsts(acc, sums, 0, ONEPT_B32, pset_b32(PAT_VL1));
    }
}

template <int Columns>
__tf__ __aicore__ inline void contract_residual_panel(
    typename dsv41::comm::Residual<Columns>::TileDType __in__ residual,
    dsv41::comm::PostCoeff::TileDType __in__ prior, int contracted, int partial)
{
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* pre = (__ubuf__ float*)__cce_get_tile_ptr(prior);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const auto lanes = pset_b32(PAT_ALL);
        RegTensor<float> squares;
        vbr(squares, 0.0f);
        for (uint16_t col = 0; col < Columns; col += 64) {
            RegTensor<float> x0, x1, x2, x3, c;
            vlds(x0, x, col, NORM);
            vlds(x1, x, Columns + col, NORM);
            vlds(x2, x, 2 * Columns + col, NORM);
            vlds(x3, x, 3 * Columns + col, NORM);
            vlds(c, pre, 0, BRC_B32);
            vmul(x0, x0, c, lanes, MODE_ZEROING);
            vlds(c, pre, 1, BRC_B32);
            vmul(x1, x1, c, lanes, MODE_ZEROING);
            vlds(c, pre, 2, BRC_B32);
            vmul(x2, x2, c, lanes, MODE_ZEROING);
            vlds(c, pre, 3, BRC_B32);
            vmul(x3, x3, c, lanes, MODE_ZEROING);
            vadd(x0, x0, x1, lanes, MODE_ZEROING);
            vadd(x2, x2, x3, lanes, MODE_ZEROING);
            vadd(x0, x0, x2, lanes, MODE_ZEROING);
            vsts(x0, reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(contracted)), col, NORM_B32, lanes);
            vmul(x0, x0, x0, lanes, MODE_ZEROING);
            vadd(squares, squares, x0, lanes, MODE_ZEROING);
        }
        vcadd(squares, squares, lanes, MODE_ZEROING);
        vsts(squares, reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(partial)), 0, NORM_B32, pset_b32(PAT_VL1));
    }
}

template <int Columns, typename Acquire, typename Join, typename Retire>
__aicore__ inline void process_mesh_panel(const MeshPanel& panel, int column, int worker,
                                         __gm__ uint64_t* stamp, Acquire acquire, Join join, Retire retire)
{
    using namespace pto;
    using namespace dsv41::comm;
    constexpr int Rows = 6;
    constexpr int Width = 5120;
    constexpr int Workers = 64;
    using Wire = bfloat16_t;
    using Bank = PostBank<Wire, Columns>;
    constexpr int Pre = Rows * Bank::Bytes;
    constexpr int Contracted = Pre + Rows * 32;
    constexpr int Partials = Contracted + Rows * Columns * sizeof(float);
    constexpr int HcParts = Partials + Rows * 32;
    constexpr int Result = HcParts + Rows * 32;
    constexpr int RmsScratch = Result + Rows * Streams * Columns * sizeof(float);
    static_assert(RmsScratch + 32 * 1024 <= 192 * 1024);

    auto* local = panel.local;
    auto* inbox = panel.inbox;
    auto* residual = panel.residual;
    auto* post = panel.post;
    auto* mix = panel.mix;
    auto* output = panel.output;
    auto* pre = panel.pre;
    auto* sums = panel.rms.squares;
    const int rank = panel.rank, peers = panel.peers, slot = panel.slot;

    using WireGM = GlobalTensor<Wire, TileShape2D<Wire, 1, Columns>, BaseShape2D<Wire, 1, Columns>>;
    using GainGM = GlobalTensor<float, TileShape2D<float, 1, Streams>, BaseShape2D<float, 1, Streams>>;
    using MixGM = GlobalTensor<float, TileShape2D<float, 1, Streams * Streams>,
                               BaseShape2D<float, 1, Streams * Streams>>;
    using PeerGM = GlobalTensor<Wire, TileShape2D<Wire, DYNAMIC, Columns>,
                               BaseShape2D<Wire, DYNAMIC, DYNAMIC>>;
    dsv41::mesh_prenorm::resident::RmsRow<float, 8> partial;
    for (int row = 0; row < Rows; ++row) {
        Bank bank(peers, row * Bank::Bytes);
        WireGM part(local + row * Width + column);
        ResidualGM<Columns> x(residual + row * Streams * Width + column);
        GainGM p(post + row * Streams);
        MixGM m(mix + row * Streams * Streams);
        GainGM h(pre + row * Streams);
        PostCoeff prior;
        TASSIGN(prior, Pre + row * 32);
        TLOAD(bank.own, part);
        TLOAD(bank.residual, x);
        TLOAD(bank.post, p);
        TLOAD(bank.mix, m);
        TLOAD(prior, h);
    }

#ifdef OPTIONB_PROFILE
    const auto poll_begin = get_sys_cnt();
#endif
    acquire();
#ifdef OPTIONB_PROFILE
    const auto post_begin = get_sys_cnt();
    stamp[2] = post_begin - poll_begin;
#endif

    for (int row = 0; row < Rows; ++row) {
        Bank bank(peers, row * Bank::Bytes);
        PeerGM source(inbox + ((slot * peers) * Rows + row) * Width + column,
                      {peers, Columns}, {peers, Rows * Width});
        TLOAD<TLoadL2Hint::NotAllocDrop>(bank.remote, source);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (int row = 0; row < Rows; ++row) {
        Bank bank(peers, row * Bank::Bytes);
        TASSIGN(bank.result, Result + row * Streams * Columns * sizeof(float));
        reduce_post<Wire, Columns, Source::Mesh, false, false>(
            bank.result.data(), bank.own.data(), bank.remote.data(), bank.residual.data(),
            bank.post.data(), bank.mix.data(), rank, peers);
    }

    if (panel.next_squares != nullptr) {
        for (int row = 0; row < Rows; ++row) {
            Bank bank(peers, row * Bank::Bytes);
            TASSIGN(bank.result, Result + row * Streams * Columns * sizeof(float));
            TASSIGN(partial, HcParts + row * 32);
            residual_squares<Columns>(bank.result.data(), partial.data());
        }
    }

    // Separate the contraction so the post vector body holds fewer live registers.
    for (int row = 0; row < Rows; ++row) {
        Bank bank(peers, row * Bank::Bytes);
        TASSIGN(bank.result, Result + row * Streams * Columns * sizeof(float));
        PostCoeff prior;
        TASSIGN(prior, Pre + row * 32);
        contract_residual_panel<Columns>(bank.result.data(), prior.data(),
            Contracted + row * Columns * sizeof(float), Partials + row * 32);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    using Output = Tile<TileType::Vec, float, Rows * Streams, Columns>;
    using OutputGM = GlobalTensor<float, TileShape2D<float, Rows * Streams, Columns>,
                                  BaseShape2D<float, Rows * Streams, Width>>;
    Output x;
    TASSIGN(x, Result);
    OutputGM dest(output + column);
    if (!panel.publish_before_residual) TSTORE(dest, x);
#ifdef DSPARK_OPTIONB_OMIT_UNUSED_RMS
    if (!panel.rms.normalized) return;
#endif
    TASSIGN(partial, Partials);
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(sums + worker),
        (__ubuf__ uint8_t*)partial.data(), 0, Rows, sizeof(float), 0, Workers * sizeof(float), 32);
    if (panel.next_squares != nullptr) {
        auto* next = panel.next_squares;
        TASSIGN(partial, HcParts);
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(next + worker),
            (__ubuf__ uint8_t*)partial.data(), 0, Rows, sizeof(float), 0, Workers * sizeof(float), 32);
    }
    retire();
#ifdef OPTIONB_PROFILE
    const auto join_begin = get_sys_cnt();
    stamp[4] = join_begin - post_begin;
#endif
    join();
#ifdef OPTIONB_PROFILE
    const auto emit_begin = get_sys_cnt();
    stamp[5] = emit_begin - join_begin;
#endif
    mesh_prenorm::resident::emit_resident<Columns>(panel.rms, column, Contracted, RmsScratch);
    if (panel.publish_before_residual) {
        dsv41::mesh_publication::publish_rms();
        TSTORE(dest, x);
    }
    retire();
#ifdef OPTIONB_PROFILE
    stamp[6] = get_sys_cnt() - emit_begin;
#endif
}

template <typename Acquire, typename Join, typename Retire>
__aicore__ inline void run(const MeshPanel& panel, int worker, __gm__ uint64_t* stamp,
                           Acquire acquire, Join join, Retire retire)
{
    const int base = worker / 4 * 320;
    const int lane = worker % 4;
    if (lane == 3)
        process_mesh_panel<128>(panel, base + 192, worker, stamp, acquire, join, retire);
    else
        process_mesh_panel<64>(panel, base + lane * 64, worker, stamp, acquire, join, retire);
}
#endif

}  // namespace dsv41::mesh_ub
