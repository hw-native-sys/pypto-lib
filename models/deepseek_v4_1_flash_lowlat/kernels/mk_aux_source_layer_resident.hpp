// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_shared.hpp"
#include "phase2_codec.hpp"
#include "bf16_proj_pipeline.hpp"
#include "index_candidates.hpp"
#include "index_merge_common.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#if defined(__DAV_CUBE__)
namespace dsv41::aux::source_pair {
#define kernel_entry mk_aux_source_pair
#include "compressor_pair.cpp"
#undef kernel_entry
}
namespace dsv41::aux::source_projection {
#define kernel_entry mk_aux_source_projection
#include "bf16_proj_fast.cpp"
#undef kernel_entry
}
#endif
namespace dsv41::aux::source_scan {
#define kernel_entry mk_aux_source_scan
#include "index_scan.cpp"
#undef kernel_entry
}
#if defined(__DAV_VEC__)
namespace dsv41::aux::source_pack {
#define kernel_entry mk_aux_source_pack
#include "compressor_pack.cpp"
#undef kernel_entry
}
namespace dsv41::aux::source_query {
#define kernel_entry mk_aux_source_query
#include "index_query.cpp"
#undef kernel_entry
}
namespace dsv41::aux::source_plan {
#define kernel_entry mk_aux_source_plan
#include "index_plan.cpp"
#undef kernel_entry
}
namespace dsv41::aux::source_merge {
#define kernel_entry mk_aux_source_merge
#include "index_merge.cpp"
#undef kernel_entry
}
#endif
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux {

struct SourceArgs {
    Mesh fine;
    Mesh coarse;
    uint64_t pair;
    uint64_t latent_projection;
    uint64_t index_projection;
    uint64_t publish;
    uint64_t query;
    uint64_t plan;
    uint64_t scan;
    uint64_t merge_fine;
    uint64_t merge_coarse;
    uint64_t projected;
    uint64_t gates;
    uint64_t gamma;
    uint64_t request;
    uint64_t ring;
    uint64_t provisional;
    uint64_t latent;
    uint64_t projected_index;
    uint64_t index_gamma;
    uint64_t index;
    uint64_t local_top;
    uint64_t local_pool;
    uint64_t receipt;
    uint32_t rows;
    uint32_t ratio;
    uint32_t reindex;
    uint32_t coarse_enabled;
};
static_assert(sizeof(SourceArgs) == 288);

#if defined(__DAV_VEC__)
template <int Width>
__aicore__ inline void normalise(__gm__ bfloat16_t* gain, __gm__ bfloat16_t* output)
{
    Tile<TileType::Vec, float, 1, Width> f, square, gamma;
    Tile<TileType::Vec, bfloat16_t, 1, Width> bf, weight;
    Tile<TileType::Vec, float, Width / 8, 8> panels;
    Tile<TileType::Vec, float, 1, 8> sum;
    TASSIGN(f, 0);
    TASSIGN(square, 8192);
    TASSIGN(panels, 8192);
    TASSIGN(bf, 12288);
    TASSIGN(weight, 14336);
    TASSIGN(gamma, 16384);
    TASSIGN(sum, 20480);
    GM<bfloat16_t, 1, Width> from_gain(gain);
    GM<bfloat16_t, 1, Width> dst(output);
    TLOAD(weight, from_gain);
    TCVT(bf, f, RoundMode::CAST_RINT);
    TCVT(f, bf, RoundMode::CAST_RINT);
    TMUL(square, f, f);
    TCOLSUM(sum, panels);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float energy = 0;
    for (int i = 0; i < 8; ++i) energy += sum.GetValue(i);
    const float factor = energy * (1.0f / Width) + 0.000001f;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    TEXPANDS(sum, factor);
    TRSQRT(sum, sum);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const auto inverse = sum.GetValue(0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(gamma, weight, RoundMode::CAST_RINT);
    TMULS(f, f, inverse);
    TMUL(f, f, gamma);
    TCVT(bf, f, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dst, bf);
}

__aicore__ inline void pool_row(const __gm__ SourceArgs& args, int row)
{
    constexpr int Width = 512;
    constexpr int StateRing = 8;
    auto* request = pointer<int32_t>(args.request);
    dcci(request, SINGLE_CACHE_LINE);
    using Line = Tile<TileType::Vec, float, 1, Width>;
    Line current, previous, score, previous_score, high, denom;
    TASSIGN(current, 0);
    TASSIGN(previous, 2048);
    TASSIGN(score, 4096);
    TASSIGN(previous_score, 6144);
    TASSIGN(high, 8192);
    TASSIGN(denom, 10240);
    if (row >= args.rows || row >= request[1]) {
        TEXPANDS(current, 0.0f);
    } else {
        auto* values = pointer<float>(args.projected) + row * Width;
        auto* gates = pointer<float>(args.gates) + row * Width;
        GM<float, 1, Width> cur(values), cur_gate(gates);
        TLOAD(current, cur);
        if (args.ratio == 2) {
            TLOAD(score, cur_gate);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            auto* provisional = pointer<float>(args.provisional) + row * 2 * Width;
            GM<float, 1, Width> kv(provisional), gate(provisional + Width);
            TSTORE(kv, current);
            TSTORE(gate, score);
            // The pooling operation mutates the same UB rows.
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            if ((request[0] + row) % 2 == 1) {
                auto* state = pointer<float>(args.ring) + ((request[0] - 1) % StateRing) * 2 * Width;
                GM<float, 1, Width> old(row == 0 ? state : values - Width);
                GM<float, 1, Width> old_gate(row == 0 ? state + Width : gates - Width);
                TLOAD(previous, old);
                TLOAD(previous_score, old_gate);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                TMAX(high, previous_score, score);
                TSUB(previous_score, previous_score, high);
                TSUB(score, score, high);
                TEXP(previous_score, previous_score);
                TEXP(score, score);
                TADD(denom, previous_score, score);
                TDIV(previous_score, previous_score, denom);
                TDIV(score, score, denom);
                TMUL(previous, previous, previous_score);
                TMUL(current, current, score);
                TADD(current, previous, current);
            }
        } else {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
    }
    normalise<Width>(pointer<bfloat16_t>(args.gamma), pointer<bfloat16_t>(args.latent) + row * Width);
}

__aicore__ inline void index_row(const __gm__ SourceArgs& args, int row)
{
    constexpr int Width = 128;
    Tile<TileType::Vec, float, 1, Width> projected;
    TASSIGN(projected, 0);
    GM<float, 1, Width> src(pointer<float>(args.projected_index) + row * Width);
    TLOAD(projected, src);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    normalise<Width>(pointer<bfloat16_t>(args.index_gamma), pointer<bfloat16_t>(args.index) + row * Width);
}

template <int MaxWords>
__aicore__ inline void send_index(const __gm__ Mesh& mesh, uint64_t local, int words, int link)
{
    if (link >= mesh.ranks - 1) return;
    const int peer = link + (link >= mesh.rank);
    using Data = GM<int32_t, 1, DYNAMIC>;
    auto* row = pointer<int32_t>(mesh.inbox) + (mesh.phase * mesh.ranks + mesh.rank) * words;
    auto* destination = peer_address(row, mesh, peer);
    Data src(pointer<int32_t>(local), {1, words}, {1, words});
    Data dst(destination, {1, words}, {1, words});
    // The 2048-candidate pool can exceed one UB stage at larger row counts.
    using Buffer = Tile<TileType::Vec, int32_t, 1, MaxWords, BLayout::RowMajor, 1, DYNAMIC>;
    Buffer wire(words < MaxWords ? words : MaxWords);
    TASSIGN(wire, 0);
    pto::comm::TPUT(dst, src, wire);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    GM<int32_t, 1, 1> ready(peer_address(flag_slot(mesh, mesh.phase, mesh.rank), mesh, peer));
    pto::comm::TNOTIFY(ready, mesh.epoch, pto::comm::NotifyOp::Set);
}
template <int Keep>
__aicore__ inline void merge_peer_rows(__gm__ int64_t* args, const __gm__ Mesh& mesh, int row)
{
    bool ready = true;
    for (int peer = 0; peer < mesh.ranks; ++peer) {
        if (peer != mesh.rank && !wait_peer(mesh, mesh.phase, peer, row + (Keep == 512 ? 0 : 8)))
            ready = false;
    }
    if (!ready) return;
    auto* local = phase2_data<int32_t>(args, 0);
    auto* request = phase2_data<int32_t>(args, 1);
    auto* pages = phase2_data<int32_t>(args, 2);
    auto* out = phase2_data<int32_t>(args, 3);
    const int rows = args[6];
    auto* inbox = pointer<int32_t>(mesh.inbox) + mesh.phase * mesh.ranks * rows * 2 * Keep;
    ShardEpoch epoch{flag_slot(mesh, mesh.phase, 0), static_cast<int>(mesh.rank), static_cast<int>(mesh.epoch)};
    merge<Keep>(inbox, request, pages, out, rows, mesh.ranks, args[9], args[10], args[11],
                args[12], args[13], row, local, mesh.rank, epoch);
}
#endif

// The controller binds existing Tensor-ABI packets, so the caller can reuse
// the query, projection and packed KV buffers owned by the MK1 split.
__aicore__ inline void run_source_layer(const __gm__ SourceArgs& args)
{
    const auto start = get_sys_cnt();
    const int block = get_block_idx();
    if (args.reindex == 0) {
#if defined(__DAV_CUBE__)
        if (args.ratio == 2) source_pair::mk_aux_source_pair(pointer<int64_t>(args.pair));
        else source_projection::mk_aux_source_projection(pointer<int64_t>(args.latent_projection));
#endif
        join();
#if defined(__DAV_VEC__)
        if (role() == 1 && block < M) pool_row(args, block);
#endif
        join();
#if defined(__DAV_CUBE__)
        source_projection::mk_aux_source_projection(pointer<int64_t>(args.index_projection));
#endif
        join();
#if defined(__DAV_VEC__)
        if (role() == 1 && block < args.rows) index_row(args, block);
#endif
        join();
#if defined(__DAV_VEC__)
        if (role() == 1) source_pack::mk_aux_source_pack(pointer<int64_t>(args.publish));
#endif
    }
#if defined(__DAV_VEC__)
    if (role() == 2 && args.query != 0) source_query::mk_aux_source_query(pointer<int64_t>(args.query));
    if (role() == 1 && block < args.rows && args.reindex != 0)
        source_plan::mk_aux_source_plan(pointer<int64_t>(args.plan));
#endif
    join();
    if (block < args.rows && role() != 2) source_scan::mk_aux_source_scan(pointer<int64_t>(args.scan));
    join();

#if defined(__DAV_VEC__)
    if (args.fine.ranks == 1) {
        if (role() == 1 && block < args.rows) {
            source_merge::mk_aux_source_merge(pointer<int64_t>(args.merge_fine));
            if (args.coarse_enabled != 0) source_merge::mk_aux_source_merge(pointer<int64_t>(args.merge_coarse));
        }
    } else {
        if (role() == 2) {
            send_index<8192>(args.fine, args.local_top, args.rows * 1024, block);
            if (args.coarse_enabled != 0)
                send_index<8192>(args.coarse, args.local_pool, args.rows * 4096, block);
        }
        if (role() == 1 && block < args.rows) {
            merge_peer_rows<512>(pointer<int64_t>(args.merge_fine), args.fine, block);
            if (args.coarse_enabled != 0)
                merge_peer_rows<2048>(pointer<int64_t>(args.merge_coarse), args.coarse, block);
        }
    }
#endif
    join();
    finish(args.receipt, args.fine.epoch, start);
}

}  // namespace dsv41::aux
