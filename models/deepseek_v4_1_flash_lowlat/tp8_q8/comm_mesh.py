# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""TP embedding, BF16 mesh exchange and HC stream operations."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from ..comm_mesh import MESH_CHUNK_COLS, MESH_REDUCE_TILE, _mesh_sum
from ..config import T_PAD, TP_SIZE, VOCAB_PER_TP, D
from ..tp_embedding import HC_MULT, HIDDEN_TILE
from . import INCLUDES, KERNELS

MESH_SIGNAL_STEP = 1


@pl.jit.inline(auto_scope=False)
def _mesh_publish_worker(
    partial: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    lane: pl.Scalar[pl.INDEX],
    rows: pl.constexpr,
    worker: pl.Scalar[pl.INDEX],
):
    if worker < TP_SIZE - 1:
        peer = worker
        if worker >= rank:
            peer = worker + 1
        my_row = lane + pl.cast(rank, pl.INDEX) * T_PAD
        pld.tensor.put(
            dst=window,
            peer=peer,
            src=partial,
            dst_offsets=[my_row, 0],
            src_offsets=[0, 0],
            shape=[rows, D],
            chunk_rows=rows,
            chunk_cols=MESH_CHUNK_COLS,
        )
        pld.system.notify(
            target=signal, peer=peer, offsets=[rank, 0], value=MESH_SIGNAL_STEP, op=pld.NotifyOp.AtomicAdd
        )


@pl.jit.inline(auto_scope=False)
def _mesh_wait(mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
    for src in pl.range(TP_SIZE):
        if src != rank:
            pld.system.wait(signal=mesh_signal, offsets=[src, 0], expected=epoch, cmp=pld.WaitCmp.Ge)


@pl.jit.inline(auto_scope=False)
def all_reduce_mesh(
    partial_bf16: pl.Tensor,
    out_bf16: pl.Tensor,
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
):
    lane = pl.cast((epoch - 1) % 2, pl.INDEX) * (TP_SIZE * T_PAD)
    with pl.spmd(D // MESH_REDUCE_TILE, name_hint="mesh_reduce", allow_early_resolve=True) as completed:
        worker = pl.tile.get_block_idx()
        _mesh_publish_worker(partial_bf16, mesh_window, mesh_signal, rank, lane, rows, worker)
        _mesh_wait(mesh_signal, rank, epoch)
        d0 = worker * MESH_REDUCE_TILE
        value = _mesh_sum(partial_bf16, mesh_window, rank, lane, 0, d0, rows, MESH_REDUCE_TILE, rows)
        pl.store(value, [0, d0], out_bf16)
        if rows < T_PAD:
            zero = pl.tile.full([T_PAD - rows, MESH_REDUCE_TILE], dtype=pl.BF16, value=0.0)
            pl.store(zero, [rows, d0], out_bf16)
    return completed


@pl.jit.inline
def clear_mesh_signals(completion_anchor: pl.Tensor, mesh_signal: pld.DistributedTensor):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_mesh_signals"):
        anchor = pl.read(completion_anchor, [0])
        for peer in pl.range(TP_SIZE):
            pl.write(mesh_signal, [peer, 0], pl.cast(0, pl.INT32))
        pl.write(completion_anchor, [0], anchor)


SYNC = False
TP = 8


@pl.jit.extern(core_type="aiv", source=KERNELS / "exchange.hpp", include_dirs=INCLUDES)
def exchange(
    x: pl.Tensor,
    residual: pl.Tensor,
    post: pl.Tensor,
    mix: pl.Tensor,
    pre: pl.Tensor,
    window: pl.InOut[pld.DistributedTensor],
    y: pl.Out[pl.Tensor],
    z: pl.Out[pl.Tensor],
    sq: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INT32],
    group: pl.Scalar[pl.INT32],
    collapse: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def mesh_post(
    x: pl.Tensor,
    residual: pl.Tensor,
    post: pl.Tensor,
    mix: pl.Tensor,
    y: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
    pre: pl.Tensor,
    z: pl.Tensor,
    sq: pl.Tensor,
    active_only: pl.constexpr,
    collapse: pl.constexpr = True,
):
    with pl.spmd(64, name_hint="mesh_post", sync_start=SYNC, allow_early_resolve=True) as done:
        exchange(
            x,
            residual,
            post,
            mix,
            pre,
            window,
            y,
            z,
            sq,
            rank,
            epoch,
            pl.cast(rows, pl.INT32),
            pl.cast(TP, pl.INT32),
            pl.cast(collapse, pl.INT32),
        )
    return done


@pl.jit.inline
def tp_embedding(
    input_ids: pl.Tensor,
    embed_weight: pl.Tensor,
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
):
    partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    tiles = rows * (D // HIDDEN_TILE)
    workers = pl.max(1, pl.min(tiles, 64))
    for worker in pl.spmd(workers, name_hint="embedding_lookup"):
        for block in pl.range(worker, tiles, workers):
            row = block // (D // HIDDEN_TILE)
            column = block % (D // HIDDEN_TILE) * HIDDEN_TILE
            local = pl.read(input_ids, [row]) - rank * VOCAB_PER_TP
            value = pl.tile.full([1, HIDDEN_TILE], dtype=pl.BF16, value=0.0)
            if local >= 0 and local < VOCAB_PER_TP:
                value = pl.load(embed_weight, [local, column], [1, HIDDEN_TILE])
            pl.store(value, [row, column], partial)
    embedding = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    ready = all_reduce_mesh(partial, embedding, mesh_window, mesh_signal, rank, epoch, rows)
    flat = pl.reshape(x_hc, [T_PAD * HC_MULT, D])
    with pl.spmd(T_PAD, name_hint="embedding_pack_hc", deps=[ready]):
        row = pl.tile.get_block_idx()
        stream = pl.cast(embedding[row : row + 1, :], pl.FP32)
        for lane in pl.unroll(HC_MULT):
            flat[row * HC_MULT + lane : row * HC_MULT + lane + 1, :] = stream
        mix = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
        pl.write(mix, [0, 0], pl.cast(1.0, pl.FP32))
        pl.store(pl.set_validshape(mix, 1, HC_MULT), [row, 0], pre_mix)
    return x_hc, pre_mix


@pl.jit.extern(core_type="aic", source=KERNELS / "mix_whole.hpp", include_dirs=INCLUDES)
def hc_four(x: pl.Tensor, w: pl.Tensor, partial: pl.Out[pl.Tensor]): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "carry_norm.hpp", include_dirs=INCLUDES)
def up_hc(
    x: pl.Tensor,
    sums: pl.Tensor,
    gamma: pl.Tensor,
    bf: pl.Out[pl.Tensor],
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    inv: pl.Out[pl.Tensor],
    count: pl.Scalar[pl.INT32],
    store: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline
def hc_linear(
    x_hc: pl.Tensor,
    function: pl.Tensor,
    row_tile: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Project HC coefficients in FP32 split-K tiles."""
    mixes_partials = pl.create_tensor([64, 32], dtype=pl.FP32)
    with pl.spmd(4, name_hint="mix_columns", allow_early_resolve=True):
        hc_four(x_hc, function, mixes_partials)
    return mixes_partials


@pl.jit.inline(auto_scope=False)
def hc_norm_quant_from_collapsed(
    collapsed: pl.Tensor,
    sq_partials: pl.Tensor,
    norm_weight: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    x_norm: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    hc_inv_rms: pl.Tensor,
    write_bf16: pl.constexpr,
    emit_hc_inv_rms: pl.constexpr,
):
    store = pl.cast(1, pl.INT32)
    if not write_bf16:
        store = pl.cast(0, pl.INT32)
    with pl.spmd(41, name_hint="up_hc_quant", allow_early_resolve=True):
        up_hc(collapsed, sq_partials, norm_weight, x_norm, payload, scales, hc_inv_rms, num_tokens, store)
    return payload, scales
