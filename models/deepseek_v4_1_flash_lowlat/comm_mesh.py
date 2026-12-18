# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""Single-hop BF16 mesh reduction and fused HC residual update."""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import inspect
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

from .config import DRAFT_T, FLASH, T_PAD, TP_SIZE, D, T
from .hc import (
    HC_COL_TILE, HC_PARTIAL_STRIDE, NORM_EPS, ZERO_INV_RMS, golden_hc_head_norm, golden_hc_post,
    hc_norm_quant_from_collapsed, hc_post_preloaded_collapse, hc_post_tile_collapse,
)
from .quant import _quantize_mxfp8_activation, golden_mx_a_codes

HC_MULT = FLASH.hc_mult
MESH_WINDOW_ROWS = 2 * TP_SIZE * T_PAD
MESH_SIGNAL_STEP = 1
MESH_CHUNK_COLS = 2560
MESH_ROW_GROUPS = 3
MESH_REDUCE_TILE = 128
PULL_NOTIFY_AND_REDUCE = TP_SIZE == 8
PULL_NOTIFIER_BLOCKS = 0 if PULL_NOTIFY_AND_REDUCE else 4
PULL_ATTENTION_MESH = TP_SIZE == 8
REMOTE_LOAD_HAS_CACHE = "cache" in inspect.signature(pld.tile.remote_load).parameters


@pl.jit.inline(auto_scope=False)
def _mesh_publish_worker(partial: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor,
                         rank: pl.Scalar[pl.INT32], signal_slot: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
                         lane: pl.Scalar[pl.INDEX], rows: pl.constexpr, worker: pl.Scalar[pl.INDEX]):
    if worker < TP_SIZE - 1:
        peer = worker
        if worker >= rank:
            peer = worker + 1
        my_row = lane + pl.cast(rank, pl.INDEX) * T_PAD
        pld.tensor.put(dst=window, peer=peer, src=partial, dst_offsets=[my_row, 0], src_offsets=[0, 0],
                       shape=[rows, D], chunk_rows=rows, chunk_cols=MESH_CHUNK_COLS)
        _mesh_signal_peer(signal, rank, peer, signal_slot, epoch)


@pl.jit.inline(auto_scope=False)
def _mesh_signal_peer(signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], peer: pl.Scalar[pl.INT32],
                      signal_slot: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
    if TP_SIZE == 8:
        pld.system.notify(target=signal, peer=peer, offsets=[rank, 16 + signal_slot * 8],
                          value=epoch, op=pld.NotifyOp.Set)
    else:
        pld.system.notify(target=signal, peer=peer, offsets=[signal_slot, 0],
                          value=MESH_SIGNAL_STEP, op=pld.NotifyOp.AtomicAdd)


@pl.jit.inline(auto_scope=False)
def _mesh_wait(mesh_signal: pld.DistributedTensor, signal_slot: pl.Scalar[pl.INT32],
               epoch: pl.Scalar[pl.INT32], rank: pl.Scalar[pl.INT32]):
    if TP_SIZE == 8:
        for distance in pl.range(1, TP_SIZE):
            peer = pl.cast((rank + distance) % TP_SIZE, pl.INT32)
            pld.system.wait(signal=mesh_signal, offsets=[peer, 16 + signal_slot * 8],
                            expected=epoch, cmp=pld.WaitCmp.Eq)
    else:
        generation = (epoch + 1) // 2
        pld.system.wait(signal=mesh_signal, offsets=[signal_slot, 0],
                        expected=generation * (TP_SIZE - 1), cmp=pld.WaitCmp.Ge)


@pl.jit.inline(auto_scope=False)
def _mesh_sum_from_local(local: pl.Tile[[rows, width], pl.BF16, pl.Mem.Vec],  # noqa: F821
                         window: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
                         lane: pl.Scalar[pl.INDEX], t: pl.Scalar[pl.INDEX], d0: pl.Scalar[pl.INDEX], rows: pl.constexpr,
                         width: pl.constexpr, valid_rows: pl.Scalar[pl.INDEX]):
    banks = pl.tensor.view(window, [2 * TP_SIZE, T_PAD, D])
    strips = pl.load(banks, [lane // T_PAD, t, d0], [TP_SIZE, rows, width], target_memory=pl.Mem.Vec,
                     cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    packed = pl.reshape(strips, [TP_SIZE * rows, width])
    packed = pl.tile.assemble(packed, local, [pl.cast(rank, pl.INDEX) * rows, 0])
    values = pl.reshape(packed, [TP_SIZE * rows * width])
    result = pl.create_tile([rows * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        for segment in pl.hardware_loop(rows * width // 64):
            # FP32 addition order is observable in the rounded BF16 result.
            total = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for src in pl.unroll(TP_SIZE):
                part = pl.reg.load(values, src * rows * width + segment * 64, lanes=64)
                total = pl.reg.add(total, pl.reg.convert(part, dtype=pl.FP32), mask)
            rounded = pl.reg.convert(total, dtype=pl.BF16, rounding="R", saturate=False)
            _written = pl.reg.store(result, segment * 64, rounded, mask)
    return pl.set_validshape(pl.reshape(result, [rows, width]), valid_rows, width)


@pl.jit.inline(auto_scope=False)
def _mesh_sum(partial: pl.Tensor, window: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
              lane: pl.Scalar[pl.INDEX], t: pl.Scalar[pl.INDEX], d0: pl.Scalar[pl.INDEX], rows: pl.constexpr,
              width: pl.constexpr, valid_rows: pl.Scalar[pl.INDEX]):
    local = pl.load(partial, [t, d0], [rows, width], target_memory=pl.Mem.Vec)
    return _mesh_sum_from_local(local, window, rank, lane, t, d0, rows, width, valid_rows)


@pl.jit.inline(auto_scope=False)
def _mesh_publish_separate(
    partial_bf16: pl.Tensor, mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], signal_slot: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    lane: pl.Scalar[pl.INDEX], rows: pl.constexpr,
):
    # Complete all outbound puts and notifies before any worker waits when AIVs are oversubscribed.
    pub_workers = pl.min(TP_SIZE - 1, pl.system.available_aiv_count())
    with pl.spmd(pub_workers, name_hint="mesh_publish") as published:
        for send in pl.range(pl.tile.get_block_idx(), TP_SIZE - 1, pl.tile.get_block_num()):
            _mesh_publish_worker(partial_bf16, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows, send)
    return published


@pl.jit.inline(auto_scope=False)
def _all_reduce_mesh_worker(
    partial_bf16: pl.Tensor, out_bf16: pl.Tensor, mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    signal_slot: pl.Scalar[pl.INT32], lane: pl.Scalar[pl.INDEX],
    epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    worker: pl.Scalar[pl.INDEX], do_publish: pl.constexpr,
):
    d0 = worker * MESH_REDUCE_TILE
    if TP_SIZE > 1:
        if do_publish:
            _mesh_publish_worker(partial_bf16, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows, worker)
        local = pl.load(partial_bf16, [0, d0], [rows, MESH_REDUCE_TILE], target_memory=pl.Mem.Vec)
        _mesh_wait(mesh_signal, signal_slot, epoch, rank)
        value = _mesh_sum_from_local(local, mesh_window, rank, lane, 0, d0, rows, MESH_REDUCE_TILE, rows)
    else:
        value = _mesh_sum(partial_bf16, mesh_window, rank, lane, 0, d0, rows, MESH_REDUCE_TILE, rows)
    pl.store(value, [0, d0], out_bf16)
    if rows < T_PAD:
        zero = pl.tile.full([T_PAD - rows, MESH_REDUCE_TILE], dtype=pl.BF16, value=0.0)
        pl.store(zero, [rows, d0], out_bf16)


@pl.jit.inline(auto_scope=False)
def all_reduce_mesh(partial_bf16: pl.Tensor, out_bf16: pl.Tensor, mesh_window: pld.DistributedTensor,
                    mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
                    epoch: pl.Scalar[pl.INT32], rows: pl.constexpr):
    signal_slot = (epoch - 1) % 2
    lane = pl.cast(signal_slot, pl.INDEX) * (TP_SIZE * T_PAD)
    total_workers = D // MESH_REDUCE_TILE
    completed = pl.system.task_invalid()
    if TP_SIZE > 1:
        if pl.system.available_aiv_count() < total_workers:
            published = _mesh_publish_separate(partial_bf16, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows)
            reduce_workers = pl.min(total_workers, pl.system.available_aiv_count())
            with pl.spmd(reduce_workers, name_hint="mesh_reduce", deps=[published], allow_early_resolve=True) as completed:
                for worker in pl.range(pl.tile.get_block_idx(), total_workers, pl.tile.get_block_num()):
                    _all_reduce_mesh_worker(
                        partial_bf16, out_bf16, mesh_window, mesh_signal, rank, signal_slot, lane, epoch, rows,
                        worker, False,
                    )
        else:
            with pl.spmd(total_workers, name_hint="mesh_reduce", allow_early_resolve=True) as completed:
                _all_reduce_mesh_worker(
                    partial_bf16, out_bf16, mesh_window, mesh_signal, rank, signal_slot, lane, epoch, rows,
                    pl.tile.get_block_idx(), True,
                )
    else:
        reduce_workers = pl.min(total_workers, pl.system.available_aiv_count())
        with pl.spmd(reduce_workers, name_hint="mesh_reduce", allow_early_resolve=True) as completed:
            for worker in pl.range(pl.tile.get_block_idx(), total_workers, pl.tile.get_block_num()):
                _all_reduce_mesh_worker(
                    partial_bf16, out_bf16, mesh_window, mesh_signal, rank, signal_slot, lane, epoch, rows,
                    worker, False,
                )
    return completed


@pl.jit.inline(auto_scope=False)
def _draft_embedding_mesh_pack_worker(
    partial: pl.Tensor, flat: pl.Tensor, pre_mix: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], signal_slot: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    lane: pl.Scalar[pl.INDEX], rows: pl.constexpr, worker: pl.Scalar[pl.INDEX], do_publish: pl.constexpr,
):
    d0 = worker * MESH_REDUCE_TILE
    if TP_SIZE > 1:
        if do_publish:
            _mesh_publish_worker(partial, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows, worker)
        local = pl.load(partial, [0, d0], [rows, MESH_REDUCE_TILE], target_memory=pl.Mem.Vec)
        _mesh_wait(mesh_signal, signal_slot, epoch, rank)
        reduced = _mesh_sum_from_local(local, mesh_window, rank, lane, 0, d0, rows, MESH_REDUCE_TILE, rows)
    else:
        reduced = _mesh_sum(partial, mesh_window, rank, lane, 0, d0, rows, MESH_REDUCE_TILE, rows)
    streams = pl.cast(reduced, pl.FP32)
    for row in pl.range(rows):
        stream = pl.tile.slice(streams, [1, MESH_REDUCE_TILE], [row, 0])
        for h in pl.unroll(HC_MULT):
            pl.store(stream, [row * HC_MULT + h, d0], flat)
    zero = pl.tile.full([(T_PAD - rows) * HC_MULT, MESH_REDUCE_TILE], dtype=pl.FP32, value=0.0)
    pl.store(zero, [rows * HC_MULT, d0], flat)
    if worker == 0:
        mix = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
        pl.write(mix, [0, 0], pl.cast(1.0, pl.FP32))
        for row in pl.range(T_PAD):
            pl.store(pl.set_validshape(mix, 1, HC_MULT), [row, 0], pre_mix)


@pl.jit.inline(auto_scope=False)
def draft_embedding_mesh_pack(
    partial: pl.Tensor, x_hc: pl.Tensor, pre_mix: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
):
    signal_slot = (epoch - 1) % 2
    lane = pl.cast(signal_slot, pl.INDEX) * (TP_SIZE * T_PAD)
    flat = pl.reshape(x_hc, [T_PAD * HC_MULT, D])
    total_workers = D // MESH_REDUCE_TILE
    if TP_SIZE > 1 and pl.system.available_aiv_count() < total_workers:
        published = _mesh_publish_separate(partial, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows)
        reduce_workers = pl.min(total_workers, pl.system.available_aiv_count())
        with pl.spmd(reduce_workers, name_hint="draft_embedding_mesh_pack", deps=[published], allow_early_resolve=True):
            for worker in pl.range(pl.tile.get_block_idx(), total_workers, pl.tile.get_block_num()):
                _draft_embedding_mesh_pack_worker(
                    partial, flat, pre_mix, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows, worker, False,
                )
    else:
        with pl.spmd(total_workers, name_hint="draft_embedding_mesh_pack", allow_early_resolve=True):
            _draft_embedding_mesh_pack_worker(
                partial, flat, pre_mix, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows,
                pl.tile.get_block_idx(), TP_SIZE > 1,
            )
    return x_hc, pre_mix


@pl.jit.inline(auto_scope=False)
def _all_reduce_mesh_hc_post_worker(
    partial_bf16: pl.Tensor, residual_rows: pl.Tensor, post_mix: pl.Tensor, comb: pl.Tensor, output_rows: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    signal_slot: pl.Scalar[pl.INT32], lane: pl.Scalar[pl.INDEX], epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr, pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor,
    active_only: pl.constexpr, collapse: pl.constexpr,
    draft_hidden: pl.Tensor, draft_column: pl.Scalar[pl.INDEX],
    draft_rows: pl.Scalar[pl.INDEX], emit_draft: pl.constexpr,
    worker: pl.Scalar[pl.INDEX], do_publish: pl.constexpr,
):
    row_groups = pl.min(MESH_ROW_GROUPS, rows)
    group_rows = (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS
    strips = D // HC_COL_TILE
    preload_hc = TP_SIZE > 1 and rows == 6 and active_only and collapse
    if TP_SIZE > 1:
        if do_publish:
            _mesh_publish_worker(partial_bf16, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows, worker)
        if not preload_hc:
            _mesh_wait(mesh_signal, signal_slot, epoch, rank)
    group = worker // strips
    d0 = worker % strips * HC_COL_TILE
    start = group * group_rows
    count = group_rows
    if rows % MESH_ROW_GROUPS != 0:
        count = pl.max(0, pl.min(group_rows, rows - start))
    if preload_hc:
        # Preload local partial, residual, and HC coefficients to overlap with peer transfer latency.
        local_partial = pl.load(partial_bf16, [start, d0], [2, HC_COL_TILE], target_memory=pl.Mem.Vec)
        residual_panel = pl.load(
            residual_rows, [start * HC_MULT, d0], [2 * HC_MULT, HC_COL_TILE], target_memory=pl.Mem.Vec,
        )
        post_panel = pl.load(post_mix, [start, 0], [2, 8], valid_shape=[2, HC_MULT], target_memory=pl.Mem.Vec)
        mix_panel = pl.load(comb, [start, 0], [2, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec)
        pre_panel = pl.load(pre_mix, [start, 0], [2, 8], valid_shape=[2, HC_MULT], target_memory=pl.Mem.Vec)
        residual_flat = pl.reshape(residual_panel, [2 * HC_MULT * HC_COL_TILE])
        post_flat = pl.reshape(pl.set_validshape(post_panel, 2, 8), [16])
        pre_flat = pl.reshape(pl.set_validshape(pre_panel, 2, 8), [16])
        mix_flat = pl.reshape(mix_panel, [2 * HC_MULT * HC_MULT])
        _mesh_wait(mesh_signal, signal_slot, epoch, rank)
        preloaded_reduced = _mesh_sum_from_local(local_partial, mesh_window, rank, lane, start, d0, 2, HC_COL_TILE, count)
        reduced_flat = pl.reshape(pl.set_validshape(preloaded_reduced, 2, HC_COL_TILE), [2 * HC_COL_TILE])
        for local in pl.range(count):
            hc_post_preloaded_collapse(
                reduced_flat, residual_flat, post_flat, mix_flat, pre_flat,
                local, local, collapsed, sq_partials, collapse, output_rows,
                start + local, d0, 2, 2, HC_COL_TILE, draft_hidden, draft_column, draft_rows, emit_draft,
            )
    else:
        if count > 0:
            reduced = _mesh_sum(partial_bf16, mesh_window, rank, lane, start, d0,
                                (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE, count)
            # Register offsets use the physical stride. Only valid rows are consumed.
            reduced = pl.set_validshape(reduced, group_rows, HC_COL_TILE)
            for local in pl.range(count):
                hc_post_tile_collapse(
                    reduced, local, residual_rows, post_mix, comb, pre_mix, collapsed, sq_partials, collapse,
                    output_rows, start + local, d0, (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE,
                    draft_hidden, draft_column, draft_rows, emit_draft,
                )
    if not active_only:
        zero = pl.tile.full([1, HC_COL_TILE], dtype=pl.BF16, value=0.0)
        for t in pl.range(rows + group, T_PAD, row_groups):
            hc_post_tile_collapse(
                zero, 0, residual_rows, post_mix, comb, pre_mix, collapsed, sq_partials, False,
                output_rows, t, d0, 1, HC_COL_TILE,
                draft_hidden, 0, 0, False,
            )


@pl.jit.inline(auto_scope=False)
def all_reduce_mesh_hc_post_collapse(
    partial_bf16: pl.Tensor, residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, output: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32], rows: pl.constexpr, pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor,
    active_only: pl.constexpr, collapse: pl.constexpr = True,
    draft_hidden: pl.Tensor = None, draft_column: pl.Scalar[pl.INDEX] = 0,
    draft_rows: pl.Scalar[pl.INDEX] = 0, emit_draft: pl.constexpr = False,
):
    signal_slot = (epoch - 1) % 2
    lane = pl.cast(signal_slot, pl.INDEX) * (TP_SIZE * T_PAD)
    residual_rows = pl.reshape(residual, [T_PAD * HC_MULT, D])
    comb = pl.reshape(residual_mix, [T_PAD, HC_MULT * HC_MULT])
    output_rows = pl.reshape(output, [T_PAD * HC_MULT, D])
    row_groups = pl.min(MESH_ROW_GROUPS, rows)
    strips = D // HC_COL_TILE
    total_workers = strips * row_groups
    completed = pl.system.task_invalid()
    if TP_SIZE > 1:
        if pl.system.available_aiv_count() < total_workers:
            published = _mesh_publish_separate(partial_bf16, mesh_window, mesh_signal, rank, signal_slot, epoch, lane, rows)
            reduce_workers = pl.min(total_workers, pl.system.available_aiv_count())
            with pl.spmd(reduce_workers, name_hint="mesh_reduce_hc_post",
                         deps=[published], allow_early_resolve=True) as completed:
                for worker in pl.range(pl.tile.get_block_idx(), total_workers, pl.tile.get_block_num()):
                    _all_reduce_mesh_hc_post_worker(
                        partial_bf16, residual_rows, post_mix, comb, output_rows, mesh_window, mesh_signal, rank,
                        signal_slot, lane, epoch, rows, pre_mix, collapsed, sq_partials,
                        active_only, collapse, draft_hidden, draft_column, draft_rows, emit_draft,
                        worker, False,
                    )
        else:
            with pl.spmd(total_workers, name_hint="mesh_reduce_hc_post", allow_early_resolve=True) as completed:
                _all_reduce_mesh_hc_post_worker(
                    partial_bf16, residual_rows, post_mix, comb, output_rows, mesh_window, mesh_signal, rank,
                    signal_slot, lane, epoch, rows, pre_mix, collapsed, sq_partials,
                    active_only, collapse, draft_hidden, draft_column, draft_rows, emit_draft,
                    pl.tile.get_block_idx(), True,
                )
    else:
        reduce_workers = pl.min(total_workers, pl.system.available_aiv_count())
        with pl.spmd(reduce_workers, name_hint="mesh_reduce_hc_post", allow_early_resolve=True) as completed:
            for worker in pl.range(pl.tile.get_block_idx(), total_workers, pl.tile.get_block_num()):
                _all_reduce_mesh_hc_post_worker(
                    partial_bf16, residual_rows, post_mix, comb, output_rows, mesh_window, mesh_signal, rank,
                    signal_slot, lane, epoch, rows, pre_mix, collapsed, sq_partials,
                    active_only, collapse, draft_hidden, draft_column, draft_rows, emit_draft,
                    worker, False,
                )
    return completed


@pl.jit.inline(auto_scope=False)
def mesh_wire_row(rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
    """Compute the alternating 2-slot local wire row offset for direct producer writes."""
    signal_slot = (epoch - 1) % 2
    return pl.cast(signal_slot, pl.INDEX) * (TP_SIZE * T_PAD) + pl.cast(rank, pl.INDEX) * T_PAD


@pl.jit.inline(auto_scope=False)
def _mesh_notify_pull_4(
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    signal_slot: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], worker: pl.Scalar[pl.INDEX],
):
    """Four AIVs publish one signal to each peer in ring order."""
    if worker < 4:
        w0 = worker * 2
        if w0 < TP_SIZE - 1:
            p0 = pl.cast((rank + 1 + w0) % TP_SIZE, pl.INT32)
            _mesh_signal_peer(signal, rank, p0, signal_slot, epoch)
        if w0 + 1 < TP_SIZE - 1:
            p1 = pl.cast((rank + 1 + w0 + 1) % TP_SIZE, pl.INT32)
            _mesh_signal_peer(signal, rank, p1, signal_slot, epoch)


@pl.jit.inline(auto_scope=False)
def _mesh_sum_8_canon(
    a0: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    a1: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    a2: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    a3: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    a4: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    a5: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    a6: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    a7: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    result: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    rows: pl.constexpr, width: pl.constexpr,
):
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        for segment in pl.hardware_loop(rows * width // 64):
            off = segment * 64
            total = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a0, off, lanes=64), dtype=pl.FP32), mask)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a1, off, lanes=64), dtype=pl.FP32), mask)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a2, off, lanes=64), dtype=pl.FP32), mask)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a3, off, lanes=64), dtype=pl.FP32), mask)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a4, off, lanes=64), dtype=pl.FP32), mask)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a5, off, lanes=64), dtype=pl.FP32), mask)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a6, off, lanes=64), dtype=pl.FP32), mask)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a7, off, lanes=64), dtype=pl.FP32), mask)
            rounded = pl.reg.convert(total, dtype=pl.BF16, rounding="R", saturate=False)
            _written = pl.reg.store(result, off, rounded, mask)
    return result


@pl.jit.inline(auto_scope=False)
def _mesh_sum_2_canon(
    a0: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    a1: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    result: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    rows: pl.constexpr, width: pl.constexpr,
):
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        for segment in pl.hardware_loop(rows * width // 64):
            off = segment * 64
            total = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a0, off, lanes=64), dtype=pl.FP32), mask)
            total = pl.reg.add(total, pl.reg.convert(pl.reg.load(a1, off, lanes=64), dtype=pl.FP32), mask)
            rounded = pl.reg.convert(total, dtype=pl.BF16, rounding="R", saturate=False)
            _written = pl.reg.store(result, off, rounded, mask)
    return result


if REMOTE_LOAD_HAS_CACHE:
    @pl.jit.inline(auto_scope=False)
    def _remote_load_mesh_tile(
        window: pld.DistributedTensor, peer: pl.Scalar[pl.INT32],
        row: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
        rows: pl.constexpr, width: pl.constexpr, valid_rows: pl.Scalar[pl.INDEX],
    ):
        return pld.tile.remote_load(
            window, peer, [row, col], [rows, width],
            valid_shape=[valid_rows, width], cache=pl.CachePolicy.NOT_ALLOC_KEEP,
        )
else:
    @pl.jit.inline(auto_scope=False)
    def _remote_load_mesh_tile(
        window: pld.DistributedTensor, peer: pl.Scalar[pl.INT32],
        row: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
        rows: pl.constexpr, width: pl.constexpr, valid_rows: pl.Scalar[pl.INDEX],
    ):
        return pld.tile.remote_load(
            window, peer, [row, col], [rows, width], valid_shape=[valid_rows, width],
        )


@pl.jit.inline(auto_scope=False)
def _mesh_pull_sum_par(
    s_local: pl.Tile[[rows, width], pl.BF16, pl.Mem.Vec],  # noqa: F821
    window: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    lane: pl.Scalar[pl.INDEX], first: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
    rows: pl.constexpr, width: pl.constexpr, valid_rows: pl.Scalar[pl.INDEX],
):
    """Issue all TP_SIZE-1 remote peer loads back-to-back in ring order,
    then reduce in exact canonical rank order 0..TP_SIZE-1 without tile assembly."""
    f0 = pl.reshape(pl.set_validshape(s_local, rows, width), [rows * width])
    if TP_SIZE == 8:
        p1 = pl.cast((rank + 1) % 8, pl.INT32)
        p2 = pl.cast((rank + 2) % 8, pl.INT32)
        p3 = pl.cast((rank + 3) % 8, pl.INT32)
        p4 = pl.cast((rank + 4) % 8, pl.INT32)
        p5 = pl.cast((rank + 5) % 8, pl.INT32)
        p6 = pl.cast((rank + 6) % 8, pl.INT32)
        p7 = pl.cast((rank + 7) % 8, pl.INT32)
        s1 = _remote_load_mesh_tile(window, p1, lane + pl.cast(p1, pl.INDEX) * T_PAD + first, col, rows, width, valid_rows)
        s2 = _remote_load_mesh_tile(window, p2, lane + pl.cast(p2, pl.INDEX) * T_PAD + first, col, rows, width, valid_rows)
        s3 = _remote_load_mesh_tile(window, p3, lane + pl.cast(p3, pl.INDEX) * T_PAD + first, col, rows, width, valid_rows)
        s4 = _remote_load_mesh_tile(window, p4, lane + pl.cast(p4, pl.INDEX) * T_PAD + first, col, rows, width, valid_rows)
        s5 = _remote_load_mesh_tile(window, p5, lane + pl.cast(p5, pl.INDEX) * T_PAD + first, col, rows, width, valid_rows)
        s6 = _remote_load_mesh_tile(window, p6, lane + pl.cast(p6, pl.INDEX) * T_PAD + first, col, rows, width, valid_rows)
        s7 = _remote_load_mesh_tile(window, p7, lane + pl.cast(p7, pl.INDEX) * T_PAD + first, col, rows, width, valid_rows)
        f1 = pl.reshape(pl.set_validshape(pl.tile.move(s1, target_memory=pl.Mem.Vec), rows, width), [rows * width])
        f2 = pl.reshape(pl.set_validshape(pl.tile.move(s2, target_memory=pl.Mem.Vec), rows, width), [rows * width])
        f3 = pl.reshape(pl.set_validshape(pl.tile.move(s3, target_memory=pl.Mem.Vec), rows, width), [rows * width])
        f4 = pl.reshape(pl.set_validshape(pl.tile.move(s4, target_memory=pl.Mem.Vec), rows, width), [rows * width])
        f5 = pl.reshape(pl.set_validshape(pl.tile.move(s5, target_memory=pl.Mem.Vec), rows, width), [rows * width])
        f6 = pl.reshape(pl.set_validshape(pl.tile.move(s6, target_memory=pl.Mem.Vec), rows, width), [rows * width])
        f7 = pl.reshape(pl.set_validshape(pl.tile.move(s7, target_memory=pl.Mem.Vec), rows, width), [rows * width])
        result = pl.create_tile([rows * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        if rank == 0:
            result = _mesh_sum_8_canon(f0, f1, f2, f3, f4, f5, f6, f7, result, rows, width)
        elif rank == 1:
            result = _mesh_sum_8_canon(f7, f0, f1, f2, f3, f4, f5, f6, result, rows, width)
        elif rank == 2:
            result = _mesh_sum_8_canon(f6, f7, f0, f1, f2, f3, f4, f5, result, rows, width)
        elif rank == 3:
            result = _mesh_sum_8_canon(f5, f6, f7, f0, f1, f2, f3, f4, result, rows, width)
        elif rank == 4:
            result = _mesh_sum_8_canon(f4, f5, f6, f7, f0, f1, f2, f3, result, rows, width)
        elif rank == 5:
            result = _mesh_sum_8_canon(f3, f4, f5, f6, f7, f0, f1, f2, result, rows, width)
        elif rank == 6:
            result = _mesh_sum_8_canon(f2, f3, f4, f5, f6, f7, f0, f1, result, rows, width)
        else:
            result = _mesh_sum_8_canon(f1, f2, f3, f4, f5, f6, f7, f0, result, rows, width)
        return result
    elif TP_SIZE == 2:
        p1 = pl.cast(1 - rank, pl.INT32)
        s1 = _remote_load_mesh_tile(window, p1, lane + pl.cast(p1, pl.INDEX) * T_PAD + first, col, rows, width, valid_rows)
        f1 = pl.reshape(pl.set_validshape(pl.tile.move(s1, target_memory=pl.Mem.Vec), rows, width), [rows * width])
        result = pl.create_tile([rows * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        if rank == 0:
            result = _mesh_sum_2_canon(f0, f1, result, rows, width)
        else:
            result = _mesh_sum_2_canon(f1, f0, result, rows, width)
        return result
    else:
        return f0


@pl.jit.inline(auto_scope=False)
def _mesh_pull_hc_post_worker(
    residual_rows: pl.Tensor, post_mix: pl.Tensor, comb: pl.Tensor,
    output_rows: pl.Tensor, mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.constexpr,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, active_only: pl.constexpr, collapse: pl.constexpr,
    draft_hidden: pl.Tensor, draft_column: pl.Scalar[pl.INDEX], draft_rows: pl.Scalar[pl.INDEX], emit_draft: pl.constexpr,
    worker: pl.Scalar[pl.INDEX], notify_and_reduce: pl.constexpr, emit_notify: pl.constexpr = True,
):
    signal_slot = (epoch - 1) % 2
    lane = pl.cast(signal_slot, pl.INDEX) * (TP_SIZE * T_PAD)
    row_groups = pl.min(MESH_ROW_GROUPS, rows)
    group_rows = (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS
    strips = D // HC_COL_TILE
    if emit_notify:
        if worker < 4:
            if TP_SIZE > 1:
                _mesh_notify_pull_4(mesh_signal, rank, signal_slot, epoch, worker)
    # In a pure TP8 launch the first four strips notify before their own waits.
    # Mixed callers keep their dedicated notifier lanes.
    if not emit_notify or notify_and_reduce or worker >= 4:
        r = worker
        if emit_notify and not notify_and_reduce:
            r = worker - 4
        group = r // strips
        strip = r % strips
        d0 = strip * HC_COL_TILE
        start = group * group_rows
        count = pl.max(0, pl.min(group_rows, rows - start))
        if r < row_groups * strips and count > 0:
            s_local = pl.load(
                mesh_window, [lane + pl.cast(rank, pl.INDEX) * T_PAD + start, d0],
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS), HC_COL_TILE],
                valid_shape=[count, HC_COL_TILE], target_memory=pl.Mem.Vec,
            )
            residual_panel = pl.load(
                residual_rows, [start * HC_MULT, d0],
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS) * HC_MULT, HC_COL_TILE],
                valid_shape=[count * HC_MULT, HC_COL_TILE], target_memory=pl.Mem.Vec,
            )
            post_panel = pl.load(
                post_mix, [start, 0],
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS), 8],
                valid_shape=[count, HC_MULT], target_memory=pl.Mem.Vec,
            )
            mix_panel = pl.load(
                comb, [start, 0],
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS), HC_MULT * HC_MULT],
                valid_shape=[count, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec,
            )
            pre_panel = pl.load(
                pre_mix, [start, 0],
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS), 8],
                valid_shape=[count, HC_MULT], target_memory=pl.Mem.Vec,
            )
            residual_flat = pl.reshape(
                pl.set_validshape(residual_panel, ((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS) * HC_MULT, HC_COL_TILE),
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS) * HC_MULT * HC_COL_TILE],
            )
            post_flat = pl.reshape(
                pl.set_validshape(post_panel, ((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS), 8),
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS) * 8],
            )
            mix_flat = pl.reshape(
                pl.set_validshape(mix_panel, ((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS), HC_MULT * HC_MULT),
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS) * HC_MULT * HC_MULT],
            )
            pre_flat = pl.reshape(
                pl.set_validshape(pre_panel, ((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS), 8),
                [((rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS) * 8],
            )
            if TP_SIZE > 1:
                _mesh_wait(mesh_signal, signal_slot, epoch, rank)
            reduced_flat = _mesh_pull_sum_par(
                s_local, mesh_window, rank, lane, start, d0,
                (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE, count,
            )
            for local in pl.range(count):
                hc_post_preloaded_collapse(
                    reduced_flat, residual_flat, post_flat, mix_flat, pre_flat,
                    local, local, collapsed, sq_partials, collapse,
                    output_rows, start + local, d0,
                    (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS,
                    (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE,
                    draft_hidden, draft_column, draft_rows, emit_draft,
                )
        if not active_only and r < row_groups * strips:
            zero = pl.tile.full([1, HC_COL_TILE], dtype=pl.BF16, value=0.0)
            for t in pl.range(rows + group, T_PAD, row_groups):
                hc_post_tile_collapse(
                    zero, 0, residual_rows, post_mix, comb, pre_mix, collapsed, sq_partials, False,
                    output_rows, t, d0, 1, HC_COL_TILE,
                    draft_hidden, 0, 0, False,
                )


@pl.jit.extern(
    core_type="aiv",
    aiv_source=Path(__file__).parent / "kernels" / "pull60_stream.cpp",
    include_dirs=(pto_isa_include_dir(),),
)
def _mesh_pull_stream(
    wire: pld.DistributedTensor[[MESH_WINDOW_ROWS, D], pl.BF16],
    residual: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, pre: pl.Tensor,
    signal: pl.InOut[pld.DistributedTensor[[TP_SIZE, 32], pl.INT32]],
    collapsed: pl.InOut[pl.Tensor], squares: pl.InOut[pl.Tensor],
    output: pl.InOut[pl.Tensor], epoch: pl.Scalar[pl.INT32], rank: pl.Scalar[pl.INT32],
    collapse: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.inline(auto_scope=False)
def mesh_pull_hc_post_collapse(
    wire_ready: pl.Scalar[pl.TASK_ID], residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, output: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32], rows: pl.constexpr, pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor,
    active_only: pl.constexpr, collapse: pl.constexpr = True,
    draft_hidden: pl.Tensor = None, draft_column: pl.Scalar[pl.INDEX] = 0,
    draft_rows: pl.Scalar[pl.INDEX] = 0, emit_draft: pl.constexpr = False,
):
    residual_rows = pl.reshape(residual, [T_PAD * HC_MULT, D])
    comb = pl.reshape(residual_mix, [T_PAD, HC_MULT * HC_MULT])
    output_rows = pl.reshape(output, [T_PAD * HC_MULT, D])
    row_groups = pl.min(MESH_ROW_GROUPS, rows)
    strips = D // HC_COL_TILE
    signal_slot = (epoch - 1) % 2
    total_workers = PULL_NOTIFIER_BLOCKS + strips * row_groups
    completed = pl.system.task_invalid()
    if TP_SIZE == 8 and rows == 6 and active_only and not emit_draft:
        if pl.system.available_aiv_count() >= 2 * strips + 4:
            with pl.spmd(2 * strips + 4, name_hint="mesh_pull_stream", allow_early_resolve=True,
                         deps=[wire_ready]) as completed:
                _mesh_pull_stream(
                    mesh_window, residual_rows, post_mix, comb, pre_mix, mesh_signal,
                    collapsed, sq_partials, output_rows, epoch, rank, pl.cast(collapse, pl.INT32),
                )
        else:
            notify_workers = pl.min(4, pl.system.available_aiv_count())
            with pl.spmd(notify_workers, name_hint="mesh_pull_notify", deps=[wire_ready]) as notified:
                for notify_idx in pl.range(pl.tile.get_block_idx(), 4, pl.tile.get_block_num()):
                    _mesh_notify_pull_4(mesh_signal, rank, signal_slot, epoch, notify_idx)
            reduce_total = strips * row_groups
            reduce_workers = pl.min(reduce_total, pl.system.available_aiv_count())
            with pl.spmd(reduce_workers, name_hint="mesh_pull_hc_post",
                         allow_early_resolve=True, deps=[notified]) as completed:
                for worker in pl.range(pl.tile.get_block_idx(), reduce_total, pl.tile.get_block_num()):
                    _mesh_pull_hc_post_worker(
                        residual_rows, post_mix, comb, output_rows, mesh_window, mesh_signal, rank, epoch, rows,
                        pre_mix, collapsed, sq_partials, active_only, collapse, draft_hidden, draft_column, draft_rows,
                        emit_draft, worker, True, False,
                    )
    elif TP_SIZE > 1:
        if pl.system.available_aiv_count() < total_workers:
            notify_workers = pl.min(4, pl.system.available_aiv_count())
            with pl.spmd(notify_workers, name_hint="mesh_pull_notify", deps=[wire_ready]) as notified:
                for notify_idx in pl.range(pl.tile.get_block_idx(), 4, pl.tile.get_block_num()):
                    _mesh_notify_pull_4(mesh_signal, rank, signal_slot, epoch, notify_idx)
            reduce_total = strips * row_groups
            reduce_workers = pl.min(reduce_total, pl.system.available_aiv_count())
            with pl.spmd(reduce_workers, name_hint="mesh_pull_hc_post",
                         allow_early_resolve=True, deps=[notified]) as completed:
                for worker in pl.range(pl.tile.get_block_idx(), reduce_total, pl.tile.get_block_num()):
                    _mesh_pull_hc_post_worker(
                        residual_rows, post_mix, comb, output_rows, mesh_window, mesh_signal, rank, epoch, rows,
                        pre_mix, collapsed, sq_partials, active_only, collapse, draft_hidden, draft_column, draft_rows,
                        emit_draft, worker, True, False,
                    )
        else:
            with pl.spmd(total_workers, name_hint="mesh_pull_hc_post",
                         allow_early_resolve=True, deps=[wire_ready]) as completed:
                _mesh_pull_hc_post_worker(
                    residual_rows, post_mix, comb, output_rows, mesh_window, mesh_signal, rank, epoch, rows,
                    pre_mix, collapsed, sq_partials, active_only, collapse, draft_hidden, draft_column, draft_rows,
                    emit_draft, pl.tile.get_block_idx(), PULL_NOTIFY_AND_REDUCE, True,
                )
    else:
        reduce_total = strips * row_groups
        reduce_workers = pl.min(reduce_total, pl.system.available_aiv_count())
        with pl.spmd(reduce_workers, name_hint="mesh_pull_hc_post",
                     allow_early_resolve=True, deps=[wire_ready]) as completed:
            for worker in pl.range(pl.tile.get_block_idx(), reduce_total, pl.tile.get_block_num()):
                _mesh_pull_hc_post_worker(
                    residual_rows, post_mix, comb, output_rows, mesh_window, mesh_signal, rank, epoch, rows,
                    pre_mix, collapsed, sq_partials, active_only, collapse, draft_hidden, draft_column, draft_rows,
                    emit_draft, worker, True, False,
                )
    return completed



@pl.jit.inline
def clear_counter_signals(completion_anchor: pl.Tensor, signal: pld.DistributedTensor):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_counter_signals"):
        anchor = pl.read(completion_anchor, [0])
        for peer in pl.range(TP_SIZE):
            pl.write(signal, [peer, 0], pl.cast(0, pl.INT32))
        pl.write(completion_anchor, [0], anchor)


@pl.jit.inline
def clear_mesh_signals(completion_anchor: pl.Tensor, mesh_signal: pld.DistributedTensor):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_mesh_signals"):
        anchor = pl.read(completion_anchor, [0])
        for peer in pl.range(TP_SIZE):
            pl.write(mesh_signal, [peer, 0], pl.cast(0, pl.INT32))
            if TP_SIZE == 8:
                pl.write(mesh_signal, [peer, 16], pl.cast(0, pl.INT32))
                pl.write(mesh_signal, [peer, 24], pl.cast(0, pl.INT32))
        pl.write(completion_anchor, [0], anchor)


def golden_mesh(partials):
    """Accumulate BF16 rank partials in order and round the result to BF16."""
    total = partials[0].bfloat16().float()
    for partial in partials[1:]:
        total = total + partial.bfloat16().float()
    return total.bfloat16()


@pl.jit
def comm_rank(
    inputs: pl.Tensor[[4, T_PAD, D], pl.BF16],
    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_PAD, HC_MULT, HC_MULT], pl.FP32],
    pre: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    gamma: pl.Tensor[[D], pl.BF16],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    normalized: pl.Out[pl.Tensor[[T_PAD, D], pl.BF16]],
    payload: pl.Out[pl.Tensor[[T_PAD, D], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[1, T_PAD * (D // 32)], pl.FP8E8M0]],
    inverse: pl.Out[pl.Tensor[[T_PAD, 1], pl.FP32]],
    outputs: pl.Out[pl.Tensor[[4, T_PAD, D], pl.BF16]],
    states: pl.Out[pl.Tensor[[4, T_PAD, HC_MULT, D], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    squares = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    for step in pl.unroll(4):
        partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        for row in pl.spmd(T_PAD, name_hint="epoch_input"):
            value = pl.reshape(pl.load(inputs, [step, row, 0], [1, 1, D]), [1, D])
            if step > 0:
                previous = pl.reshape(pl.load(states, [step - 1, row, 0, 0], [1, 1, 1, D]), [1, D])
                value = pl.cast(pl.add(pl.cast(value, pl.FP32), previous), pl.BF16, mode="rint")
            pl.store(value, [row, 0], partial)
        all_reduce_mesh(partial, outputs[step], mesh_window, mesh_signal, rank, 2 * step + 1, T)
        hc_partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        for row in pl.spmd(T_PAD, name_hint="hc_epoch_input"):
            source = pl.reshape(pl.load(inputs, [step, row, 0], [1, 1, D]), [1, D])
            result = pl.reshape(pl.load(outputs, [step, row, 0], [1, 1, D]), [1, D])
            combined = pl.add(pl.cast(source, pl.FP32), pl.cast(result, pl.FP32))
            pl.store(pl.cast(combined, pl.BF16, mode="rint"), [row, 0], hc_partial)
        if step == 0:
            all_reduce_mesh_hc_post_collapse(
                hc_partial, residual, post, comb, states[step], mesh_window, mesh_signal, rank, 2 * step + 2, T,
                pre, collapsed, squares, active_only=False, collapse=True,
                draft_hidden=collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
            hc_norm_quant_from_collapsed(
                collapsed, squares, gamma, T, normalized, payload, scales, inverse, write_bf16=True, emit_hc_inv_rms=True,
            )
        elif step == 2:
            # Reuse the same counter bank for a draft exchange between two target exchanges.
            all_reduce_mesh_hc_post_collapse(
                hc_partial, states[step - 1], post, comb, states[step], mesh_window, mesh_signal, rank,
                2 * step + 2, DRAFT_T, pre, collapsed, squares, active_only=False, collapse=False,
                draft_hidden=collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
        else:
            all_reduce_mesh_hc_post_collapse(
                hc_partial, states[step - 1], post, comb, states[step], mesh_window, mesh_signal, rank,
                2 * step + 2, T, pre, collapsed, squares, active_only=False, collapse=False,
                draft_hidden=collapsed, draft_column=0, draft_rows=0, emit_draft=False,
            )
    anchor = pl.reshape(states[3], [T_PAD * HC_MULT * D])
    clear_mesh_signals(anchor, mesh_signal)
    return normalized, payload, scales, inverse, outputs, states


@pl.jit.host
def comm_test(
    inputs: pl.Tensor[[TP_SIZE, 4, T_PAD, D], pl.BF16],
    residual: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_PAD, HC_MULT, HC_MULT], pl.FP32],
    pre: pl.Tensor[[T_PAD, HC_MULT], pl.FP32],
    gamma: pl.Tensor[[D], pl.BF16],
    normalized: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, D], pl.BF16]],
    payload: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, D], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[TP_SIZE, 1, T_PAD * (D // 32)], pl.FP8E8M0]],
    inverse: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, 1], pl.FP32]],
    outputs: pl.Out[pl.Tensor[[TP_SIZE, 4, T_PAD, D], pl.BF16]],
    states: pl.Out[pl.Tensor[[TP_SIZE, 4, T_PAD, HC_MULT, D], pl.FP32]],
):
    window_buf = pld.alloc_window_buffer([MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    signal_buf = pld.alloc_window_buffer([TP_SIZE, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        window = pld.window(window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        signal = pld.window(signal_buf, [TP_SIZE, 32], dtype=pl.INT32)
        comm_rank(
            inputs[rank], residual, post, comb, pre, gamma,
            window, signal, normalized[rank], payload[rank], scales[rank], inverse[rank],
            outputs[rank], states[rank], rank, device=rank,
        )


def golden_comm(tensors):
    inputs = tensors["inputs"]
    state = tensors["residual"]
    for step in range(4):
        values = inputs[:, step].float()
        if step:
            values = values + state[:, 0]
        summed = golden_mesh(values)
        summed[T:] = 0
        tensors["outputs"][:, step] = summed
        reduced = golden_mesh(inputs[:, step].float() + summed.float())
        live_rows = DRAFT_T if step == 2 else T
        reduced[live_rows:] = 0
        state = golden_hc_post(reduced, state, tensors["post"], tensors["comb"])
        tensors["states"][:, step] = state


def golden_comm_boundary(tensors):
    import torch

    golden_comm(tensors)
    state = tensors["states"][0, 0]
    norm = golden_hc_head_norm(state, tensors["pre"], tensors["gamma"])
    norm[T:] = 0
    tensors["normalized"][:] = norm
    payload, _ = _quantize_mxfp8_activation(norm, scale_alg=0)
    tensors["payload"][:] = payload.flatten(-2)
    tensors["scales"].view(torch.uint8)[:] = golden_mx_a_codes(norm)
    inverse = torch.rsqrt(state.flatten(1).square().mean(1, keepdim=True) + NORM_EPS)
    inverse[T:] = ZERO_INV_RMS
    tensors["inverse"][:] = inverse


def mesh_case_inputs(tp):
    import torch

    values = torch.randn(tp, 4, T_PAD, D, dtype=torch.bfloat16)
    if tp >= 4:
        # In rank order the unit term next to 2**24 rounds away in FP32.
        values[:, 0, 0, 0] = 0
        values[:4, 0, 0, 0] = torch.tensor([2**24, 1, -(2**24), 1], dtype=torch.bfloat16)
    return values


def build_tensor_specs():
    import torch

    from .validation import operator_specs

    return operator_specs(comm_test, dict(inputs=lambda: mesh_case_inputs(TP_SIZE), residual=torch.randn, post=torch.rand, comb=torch.rand, pre=torch.rand, gamma=torch.randn))


if __name__ == "__main__":
    from golden.validation import ratio_allclose

    from .validation import exact_fp8_bytes, run_operator

    comparisons = dict(payload=exact_fp8_bytes, scales=exact_fp8_bytes,
                       inverse=ratio_allclose(atol=0.0, rtol=2e-7, max_error_ratio=0))
    run_operator(comm_test, build_tensor_specs, golden_comm_boundary, rtol=0.0, atol=0.0, compare_fn=comparisons)
