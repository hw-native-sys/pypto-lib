// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The compact draft group owns the final W2 slot. Pull its live rows
// directly into the head's existing rank-ordered HC collapse.
#pragma once

#include "../draft/context_layout.hpp"

#ifdef __DAV_VEC__
namespace fused_tail {
using namespace pto;
constexpr int Hidden = 5120;

template <int Rows>
__aicore__ inline void preload_local(Args args, int row, int col) {
    Tile<TileType::Vec, float, Rows * 4, 256> residual;
    Tile<TileType::Vec, float, Rows, 8, BLayout::RowMajor, Rows, 4> pre, post;
    Tile<TileType::Vec, float, Rows, 16> comb;
    auto* mix = tensor_data<float>(args, MESH_HC_MIX);
    auto* x = tensor_data<float>(args, MESH_RESIDUAL);
    mega_sync::load_vec<float, Rows * 4, 256, Hidden>(residual, 0, x + row * 4 * Hidden + col);
    mega_sync::load_vec<float, Rows, 4>(post, 12288, mix + 64 + row * 4);
    mega_sync::load_vec<float, Rows, 16>(comb, 12800, mix + 128 + row * 16);
    mega_sync::load_vec<float, Rows, 4>(pre, 13312, mix + row * 4);
}

template <int Rows>
__aicore__ inline void collapse_wire(Args args, int row, int col) {
    Tile<TileType::Vec, float, Rows * 4, 256> residual, hidden;
    Tile<TileType::Vec, float, Rows, 8, BLayout::RowMajor, Rows, 4> pre, post;
    Tile<TileType::Vec, float, Rows, 16> comb;
    Tile<TileType::Vec, BF, 8 * Rows, 256> strips;
    Tile<TileType::Vec, BF, Rows, 256> collapsed;
    static_assert(Rows == 1 || Rows == 3);
    TASSIGN(strips, 13824);
    TASSIGN(hidden, 26624);
    TASSIGN(collapsed, 39424);
    TASSIGN(residual, 0);
    TASSIGN(post, 12288);
    TASSIGN(comb, 12800);
    TASSIGN(pre, 13312);
    auto* wire = tensor_data<BF>(args, MESH_WINDOW) + (draft_group::FinalWireRow + row) * Hidden + col;
    mega_sync::aiv_wait<lm_head_impl::LM_AIV_MESH_READY, PIPE_MTE2>();
#pragma clang loop unroll(disable)
    for (int r = 0; r < TP; ++r) {
        Tile<TileType::Vec, BF, Rows, 256> block;
        auto* src = mega_sync::peer_address(wire, args[MESH_WIN_CTX], r);
        mega_sync::load_vec<BF, Rows, 256, Hidden>(block, 13824 + r * Rows * 512, src);
    }
    mega_sync::loaded();
    meshHcPostCollapseVF<true, decltype(strips), decltype(hidden), decltype(post), decltype(comb),
                         decltype(collapsed)>(
        hidden.data(), collapsed.data(), strips.data(), residual.data(), post.data(), comb.data(), pre.data());
    mega_sync::computed();
    mega_sync::store_vec<BF, Rows, 256, Hidden>(tensor_data<BF>(args, HEAD_HIDDEN) + row * Hidden + col, collapsed);
    mega_sync::drain_mte3<EVENT_ID7>();
}

__aicore__ inline void consume_wire(Args args, int worker, int lane, int rank) {
    const int v = worker * 2 + lane;
    const int col = v % 20 * 256;
    if (v < 40) preload_local<3>(args, v / 20 * 3, col);
    else if (v < 60) preload_local<1>(args, 6, col);
    // A peer cannot grant us its inbox until its whole preceding
    // mixed task, including the last W2 MTE3, has completed. Every
    // rank must consume every wire before the first Markov exchange.
    lowlat::draft::markov_table::grant_mailboxes(args, worker, lane, rank);
    if (lane && worker < TP - 1) mega_sync::aiv_signal_after_scalar<lm_head_impl::LM_AIV_MESH_READY>();
    else mega_sync::aiv_signal<lm_head_impl::LM_AIV_MESH_READY>();
    if (v < 60) {
        if (v < 40) collapse_wire<3>(args, v / 20 * 3, col);
        else collapse_wire<1>(args, 6, col);
    } else {
        mega_sync::aiv_wait<lm_head_impl::LM_AIV_MESH_READY, PIPE_MTE3>();
        auto* progress = tensor_data<int32_t>(args, MESH_SIGNAL) + (4 + v - 60) * 32;
        dcci(progress, SINGLE_CACHE_LINE);
        atomicAdd(progress, 7);
        dcci(progress, SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
    if (v < 60) mega_sync::aiv_signal<lm_head_impl::LM_AIV_MESH_DONE>();
    else mega_sync::aiv_signal_after_scalar<lm_head_impl::LM_AIV_MESH_DONE>();
    mega_sync::aiv_wait<lm_head_impl::LM_AIV_MESH_DONE, PIPE_MTE2>();
    if (v < 7) {
        // The externally visible collapsed row doubles as the RMS input.
        Tile<TileType::Vec, BF, 1, Hidden> input, gamma, out;
        Tile<TileType::Vec, float, 1, Hidden> fp;
        TASSIGN(fp, 20480);
        TASSIGN(out, 40960);
        mega_sync::load_vec<BF, 1, Hidden>(input, 0, tensor_data<BF>(args, HEAD_HIDDEN) + v * Hidden);
        mega_sync::load_vec<BF, 1, Hidden>(gamma, 10240, tensor_data<BF>(args, FINAL_NORM));
        mega_sync::loaded();
        TCVT(fp, input, RoundMode::CAST_NONE);
        rowRmsNorm5120VF<decltype(fp), decltype(out), true>(out.data(), fp.data(), fp.data(), gamma.data());
        mega_sync::computed();
        mega_sync::store_vec<BF, 1, Hidden>(lm_head_impl::workspace_ptr(args)->norm_x + v * Hidden, out);
        mega_sync::drain_mte3<EVENT_ID0>();
    }
}
} // namespace fused_tail
#endif
