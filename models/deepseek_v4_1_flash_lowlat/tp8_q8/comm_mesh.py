# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-hop BF16 mesh reduction and fused HC residual update."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..comm_mesh import MESH_CHUNK_COLS, MESH_REDUCE_TILE, _mesh_sum
from ..config import T_PAD, TP_SIZE, D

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
