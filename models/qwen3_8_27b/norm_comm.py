# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
# ci: devices=2
"""RMSNorm, residual add, and L3 TP2 collective primitives for Qwen3.8-27B BF16."""

import pypto.language as pl
import pypto.language.distributed as pld

from config import (
    HIDDEN,
    PROJECTION_WINDOW_ROWS,
    R,
)

@pl.jit.inline
def rms_norm(x: pl.Tensor, gamma: pl.Tensor, out: pl.Tensor, apply_cols: pl.constexpr):
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(x, 1)
    with pl.spmd(rows // 16, name_hint='qwen_rms128'):
        row = pl.tile.get_block_idx() * 16
        total = pl.full([1, 16], dtype=pl.FP32, value=0.0)
        for k in pl.range(width // 128):
            a = pl.cast(pl.slice(x, [16, 128], [row, k * 128]), pl.FP32)
            total = pl.add(total, pl.reshape(pl.row_sum(pl.mul(a, a)), [1, 16]))
        inv = pl.reshape(pl.rsqrt(pl.add(pl.mul(total, 1.0 / 5120), 1e-06), high_precision=True), [16, 1])
        # Keep the ordered 128-column sums across apply layouts.
        for k in pl.pipeline(0, width // apply_cols, stage=2):
            values = pl.cast(pl.slice(x, [16, apply_cols], [row, k * apply_cols]), pl.FP32)
            g = pl.slice(gamma, [1, apply_cols], [0, k * apply_cols])
            out[row:row + 16, k * apply_cols:k * apply_cols + apply_cols] = pl.cast(pl.col_expand_mul(pl.row_expand_mul(values, inv), g), pl.BF16, mode='rint')
    return out


@pl.jit.inline
def residual_add(
    x: pl.Tensor, y: pl.Tensor, out: pl.InOut[pl.Tensor],
    active_rows: pl.Scalar[pl.INDEX], prune_rows: pl.constexpr,
):
    rows = pl.tensor.dim(x, 0)
    logical_tasks = rows // 16 * 10
    launch_blocks = pl.min(logical_tasks, 64)
    with pl.spmd(launch_blocks, name_hint='qwen_residual'):
        for t in pl.range(pl.tile.get_block_idx(), logical_tasks, launch_blocks):
            row = t // 10 * 16
            col = t % 10 * 512
            if prune_rows:
                x_tile = pl.slice(x, [16, 512], [row, col], valid_shape=[active_rows, 512])
                y_tile = pl.slice(y, [16, 512], [row, col], valid_shape=[active_rows, 512])
            else:
                x_tile = pl.slice(x, [16, 512], [row, col])
                y_tile = pl.slice(y, [16, 512], [row, col])
            summed = pl.cast(pl.add(pl.cast(x_tile, pl.FP32), pl.cast(y_tile, pl.FP32)), pl.BF16, mode='rint')
            out = pl.assemble(out, summed, [row, col])
    return out


@pl.jit.inline
def residual_add_rms_norm(
    x: pl.Tensor, y: pl.Tensor, gamma: pl.Tensor,
    residual: pl.Tensor, normalized: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX], add_residual: pl.constexpr,
):
    with pl.spmd(active_rows, name_hint='qwen_residual_rms_norm'):
        row = pl.tile.get_block_idx()
        if add_residual:
            left = pl.cast(pl.load(x, [row, 0], [1, 5120]), pl.FP32)
            right = pl.cast(pl.load(y, [row, 0], [1, 5120]), pl.FP32)
            rounded = pl.cast(pl.add(left, right), pl.BF16, mode='rint')
            residual = pl.store(rounded, [row, 0], residual)
        else:
            rounded = pl.load(x, [row, 0], [1, 5120])

        # Reduce the stored BF16 values using the same ordered 128-column sums.
        value = pl.cast(rounded, pl.FP32)
        squares = pl.tile.reshape(pl.mul(value, value), [40, 128])
        scratch = pl.tile.create([40, 128], dtype=pl.FP32)
        partial = pl.row_sum(squares, scratch)
        total = pl.cast(0.0, pl.FP32)
        for group in pl.range(40):
            total = total + pl.tile.read(partial, [group, 0])
        total_tile = pl.add(pl.tile.full([1, 8], dtype=pl.FP32, value=0.0), total)
        argument = pl.add(pl.mul(total_tile, 1.0 / 5120), 1e-06)
        inverse = pl.tile.rsqrt(argument)
        scale = pl.load(gamma, [0, 0], [1, 5120])
        result = pl.mul(pl.mul(value, pl.tile.read(inverse, [0, 0])), scale)
        normalized = pl.store(pl.cast(result, pl.BF16, mode='rint'), [row, 0], normalized)
    return residual, normalized


@pl.jit.inline(auto_scope=False)
def tp_sum_with_epilogue(
    partial: pl.Tensor, window: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signal: pld.DistributedTensor[[2, 1], pl.INT32], out: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INDEX], residual: pl.Tensor,
    add_residual: pl.constexpr, fuse_publish: pl.constexpr, clear_draft_tail: pl.constexpr,
    prefer_full_rows: pl.Scalar[pl.INT32],
):
    completion = pl.array.create(1, pl.TASK_ID)
    full_width = pl.cast(prefer_full_rows, pl.INT32)
    if rows >= 64:
        if rows <= 128:
            full_width = pl.cast(1, pl.INT32)
    bulk = 0
    if rows >= 2048:
        if rows % 4 == 0:
            bulk = 1
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_reuse', allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    if fuse_publish:
        # One publisher owns the complete short batch and sends a single ready credit per rank.
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_publish_ready', deps=[reuse]) as fused_ready:
            for row in pl.range(rows):
                publish_row = pl.load(partial, [row, 0], [1, 5120])
                pld.tile.remote_store(publish_row, window, peer=rank, offsets=[row, 0])
            for peer in pl.range(2):
                pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        ready = fused_ready
    else:
        if bulk == 1:
            with pl.spmd(32, name_hint='tp_publish_packed', deps=[reuse]) as publish:
                # Pack two logical BF16 rows into one contiguous FP32 window row.
                for bulk_pair in pl.range(pl.tile.get_block_idx(), rows // 2, 32):
                    bulk_value = pl.load(partial, [bulk_pair * 2, 0], [2, 5120])
                    bulk_narrowed = pl.tile.cast(bulk_value, pl.BF16, mode="rint")
                    bulk_packed = pl.tile.reinterpret_view(pl.tile.reshape(bulk_narrowed, [1, 10240]), pl.FP32)
                    pld.tile.remote_store(bulk_packed, window, peer=rank, offsets=[bulk_pair, 0])
            completion[0] = publish
        elif full_width == 2:
            with pl.spmd(32, name_hint='tp_publish_full_rows_pipelined', deps=[reuse]) as publish:
                for full_row in pl.pipeline(pl.tile.get_block_idx(), rows, 32, stage=2):
                    full_payload = pl.load(partial, [full_row, 0], [1, 5120])
                    pld.tile.remote_store(full_payload, window, peer=rank, offsets=[full_row, 0])
            completion[0] = publish
        elif full_width == 1:
            with pl.spmd(32, name_hint='tp_publish_full_rows', deps=[reuse]) as publish:
                for full_row in pl.range(pl.tile.get_block_idx(), rows, 32):
                    full_payload = pl.load(partial, [full_row, 0], [1, 5120])
                    pld.tile.remote_store(full_payload, window, peer=rank, offsets=[full_row, 0])
            completion[0] = publish
        else:
            with pl.spmd(32, name_hint='tp_publish', deps=[reuse]) as publish:
                for tile in pl.range(pl.tile.get_block_idx(), rows * 10, 32):
                    row = tile // 10
                    col = tile % 10 * 512
                    value = pl.load(partial, [row, col], [1, 512])
                    pld.tile.remote_store(value, window, peer=rank, offsets=[row, col])
            completion[0] = publish
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_ready', deps=[completion[0]]) as split_ready:
            for peer in pl.range(2):
                pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        ready = split_ready
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_wait', deps=[ready], allow_early_resolve=False) as wait:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    if bulk == 1:
        with pl.spmd(32, name_hint='tp_reduce_packed', deps=[wait]) as reduce:
            for bulk_pair in pl.range(pl.tile.get_block_idx(), rows // 2, 32):
                bulk_own_packed = pld.tile.remote_load(window, peer=rank, offsets=[bulk_pair, 0], shape=[1, 5120])
                bulk_remote_packed = pld.tile.remote_load(window, peer=1 - rank, offsets=[bulk_pair, 0], shape=[1, 5120])
                bulk_own_bf16 = pl.tile.reshape(pl.tile.reinterpret_view(bulk_own_packed, pl.BF16), [2, 5120])
                bulk_remote_bf16 = pl.tile.reshape(pl.tile.reinterpret_view(bulk_remote_packed, pl.BF16), [2, 5120])
                bulk_total = pl.add(pl.cast(bulk_own_bf16, pl.FP32), pl.cast(bulk_remote_bf16, pl.FP32))
                bulk_rounded = pl.cast(bulk_total, pl.BF16, mode='rint')
                if add_residual:
                    bulk_skip = pl.cast(pl.load(residual, [bulk_pair * 2, 0], [2, 5120]), pl.FP32)
                    bulk_rounded = pl.cast(pl.add(bulk_skip, pl.cast(bulk_rounded, pl.FP32)), pl.BF16, mode='rint')
                out = pl.store(bulk_rounded, [bulk_pair * 2, 0], out)
        completion[0] = reduce
    elif full_width == 2:
        with pl.spmd(32, name_hint='tp_reduce_full_rows_pipelined', deps=[wait]) as reduce:
            for full_row in pl.pipeline(pl.tile.get_block_idx(), rows, 32, stage=2):
                full_accumulator = pl.tile.full([1, 5120], dtype=pl.FP32, value=0.0)
                for peer in pl.range(2):
                    full_remote = pld.tile.remote_load(window, peer=peer, offsets=[full_row, 0], shape=[1, 5120])
                    full_accumulator = pl.add(full_accumulator, full_remote)
                full_rounded = pl.cast(full_accumulator, pl.BF16, mode='rint')
                if add_residual:
                    full_skip = pl.cast(pl.load(residual, [full_row, 0], [1, 5120]), pl.FP32)
                    full_rounded = pl.cast(pl.add(full_skip, pl.cast(full_rounded, pl.FP32)), pl.BF16, mode='rint')
                out = pl.store(full_rounded, [full_row, 0], out)
        completion[0] = reduce
    elif full_width == 1:
        with pl.spmd(32, name_hint='tp_reduce_full_rows', deps=[wait]) as reduce:
            for full_row in pl.range(pl.tile.get_block_idx(), rows, 32):
                full_accumulator = pl.tile.full([1, 5120], dtype=pl.FP32, value=0.0)
                for peer in pl.range(2):
                    full_remote = pld.tile.remote_load(window, peer=peer, offsets=[full_row, 0], shape=[1, 5120])
                    full_accumulator = pl.add(full_accumulator, full_remote)
                full_rounded = pl.cast(full_accumulator, pl.BF16, mode='rint')
                if add_residual:
                    full_skip = pl.cast(pl.load(residual, [full_row, 0], [1, 5120]), pl.FP32)
                    full_rounded = pl.cast(pl.add(full_skip, pl.cast(full_rounded, pl.FP32)), pl.BF16, mode='rint')
                out = pl.store(full_rounded, [full_row, 0], out)
        completion[0] = reduce
    else:
        with pl.spmd(32, name_hint='tp_reduce', deps=[wait]) as reduce:
            worker = pl.tile.get_block_idx()
            for tile in pl.range(worker, rows * 10, 32):
                row = tile // 10
                col = tile % 10 * 512
                accumulator = pl.tile.full([1, 512], dtype=pl.FP32, value=0.0)
                for peer in pl.range(2):
                    remote = pld.tile.remote_load(window, peer=peer, offsets=[row, col], shape=[1, 512])
                    accumulator = pl.add(accumulator, remote)
                rounded = pl.cast(accumulator, pl.BF16, mode='rint')
                if add_residual:
                    skip = pl.cast(pl.load(residual, [row, col], [1, 512]), pl.FP32)
                    rounded = pl.cast(pl.add(skip, pl.cast(rounded, pl.FP32)), pl.BF16, mode='rint')
                out = pl.store(rounded, [row, col], out)
            if clear_draft_tail:
                zero = pl.tile.full([1, 512], dtype=pl.BF16, value=0.0)
                for tile in pl.range(worker + rows * 10, 160, 32):
                    row = tile // 10
                    col = tile % 10 * 512
                    out = pl.store(zero, [row, col], out)
        completion[0] = reduce
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_release', deps=[completion[0]]) as release:
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    return out


@pl.jit.inline(auto_scope=False)
def tp_sum_short(
    partial: pl.Tensor, window: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signal: pld.DistributedTensor[[2, 512], pl.INT32], out: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INDEX], residual: pl.Tensor, gamma: pl.Tensor,
    normalized: pl.Tensor, normalize: pl.constexpr,
):
    # Each verification row uses its own cache-line-aligned peer credit.
    # Both ranks own the same rows and retire their read before reusing the slot.
    with pl.spmd(rows, name_hint="tp_sum_short", allow_early_resolve=False):
        row = pl.tile.get_block_idx()
        column = row * 16
        other = 1 - rank
        pld.system.wait(signal, offsets=[other, column], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
        payload = pl.load(partial, [row, 0], [1, 5120])
        pld.tile.remote_store(payload, window, peer=rank, offsets=[row, 0])
        pld.system.notify(signal, peer=other, offsets=[rank, column], value=1, op=pld.NotifyOp.AtomicAdd)
        pld.system.wait(signal, offsets=[other, column], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
        accumulator = pl.tile.full([1, 5120], dtype=pl.FP32, value=0.0)
        peer_payload = pld.tile.remote_load(window, peer=other, offsets=[row, 0], shape=[1, 5120])
        if rank == 0:
            accumulator = pl.add(pl.add(accumulator, payload), peer_payload)
        else:
            accumulator = pl.add(pl.add(accumulator, peer_payload), payload)
        rounded = pl.cast(accumulator, pl.BF16, mode='rint')
        skip = pl.cast(pl.load(residual, [row, 0], [1, 5120]), pl.FP32)
        rounded = pl.cast(pl.add(skip, pl.cast(rounded, pl.FP32)), pl.BF16, mode='rint')
        pl.store(rounded, [row, 0], out)
        if normalize:
            # Reduce the stored BF16 values using the same ordered 128-column sums.
            value = pl.cast(rounded, pl.FP32)
            squares = pl.tile.reshape(pl.mul(value, value), [40, 128])
            scratch = pl.tile.create([40, 128], dtype=pl.FP32)
            square_sums = pl.row_sum(squares, scratch)
            total = pl.cast(0.0, pl.FP32)
            for group in pl.range(40):
                total = total + pl.tile.read(square_sums, [group, 0])
            total_tile = pl.add(pl.tile.full([1, 8], dtype=pl.FP32, value=0.0), total)
            argument = pl.add(pl.mul(total_tile, 1.0 / 5120), 1e-06)
            inverse = pl.tile.rsqrt(argument)
            scale = pl.load(gamma, [0, 0], [1, 5120])
            result = pl.mul(pl.mul(value, pl.tile.read(inverse, [0, 0])), scale)
            pl.store(pl.cast(result, pl.BF16, mode='rint'), [row, 0], normalized)
        pld.system.notify(signal, peer=other, offsets=[rank, column], value=1, op=pld.NotifyOp.AtomicAdd)
        if epoch == 128:
            pld.system.wait(signal, offsets=[other, column], expected=epoch * 2, cmp=pld.WaitCmp.Ge)
            pld.system.notify(signal, peer=rank, offsets=[other, column], value=0 - epoch * 2,
                              op=pld.NotifyOp.AtomicAdd)
    return out, normalized


@pl.jit.inline(auto_scope=False)
def tp_sum_row_groups(
    partial: pl.Tensor, window: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signals: pld.DistributedTensor[[2, 512], pl.INT32], out: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], residual: pl.Tensor,
    gamma: pl.Tensor, normalized: pl.Tensor, normalize: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(partial, 0)
    with pl.spmd(32, name_hint="tp_sum_row_groups", allow_early_resolve=False):
        group = pl.tile.get_block_idx()
        first_row = group * rows // 32
        past_row = (group + 1) * rows // 32
        column = group * 16
        other = 1 - rank
        # Keep the local FP32 contribution in UB until the peer has published.
        payload = pl.load(partial, [first_row, 0], [4, 5120],
                          valid_shape=[past_row - first_row, 5120])
        pld.system.wait(signals, offsets=[other, column], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
        pld.tile.remote_store(payload, window, peer=rank, offsets=[first_row, 0])
        pld.system.notify(signals, peer=other, offsets=[rank, column], value=1, op=pld.NotifyOp.AtomicAdd)
        pld.system.wait(signals, offsets=[other, column], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
        for row in pl.range(first_row, past_row):
            local_contribution = pl.tile.slice(payload, [1, 5120], [row - first_row, 0],
                                               valid_shape=[1, 5120])
            peer_contribution = pld.tile.remote_load(window, peer=other, offsets=[row, 0], shape=[1, 5120])
            accumulator = pl.tile.full([1, 5120], dtype=pl.FP32, value=0.0)
            if rank == 0:
                accumulator = pl.add(pl.add(accumulator, local_contribution), peer_contribution)
            else:
                accumulator = pl.add(pl.add(accumulator, peer_contribution), local_contribution)
            rounded = pl.cast(accumulator, pl.BF16, mode="rint")
            skip = pl.cast(pl.load(residual, [row, 0], [1, 5120]), pl.FP32)
            rounded = pl.cast(pl.add(skip, pl.cast(rounded, pl.FP32)), pl.BF16, mode="rint")
            out = pl.store(rounded, [row, 0], out)
            if normalize == 1:
                value = pl.cast(rounded, pl.FP32)
                squares = pl.tile.reshape(pl.mul(value, value), [40, 128])
                scratch = pl.tile.create([40, 128], dtype=pl.FP32)
                partial_sums = pl.row_sum(squares, scratch)
                total = pl.cast(0.0, pl.FP32)
                for panel in pl.range(40):
                    total = total + pl.tile.read(partial_sums, [panel, 0])
                total_tile = pl.add(pl.tile.full([1, 8], dtype=pl.FP32, value=0.0), total)
                argument = pl.add(pl.mul(total_tile, 1.0 / 5120), 1e-06)
                inverse = pl.tile.rsqrt(argument)
                scale = pl.load(gamma, [0, 0], [1, 5120])
                result = pl.mul(pl.mul(value, pl.tile.read(inverse, [0, 0])), scale)
                pl.store(pl.cast(result, pl.BF16, mode="rint"), [row, 0], normalized)
        pld.system.notify(signals, peer=other, offsets=[rank, column], value=1, op=pld.NotifyOp.AtomicAdd)
        if epoch == 128:
            pld.system.wait(signals, offsets=[other, column], expected=epoch * 2, cmp=pld.WaitCmp.Ge)
            pld.system.notify(signals, peer=rank, offsets=[other, column], value=0 - epoch * 2,
                              op=pld.NotifyOp.AtomicAdd)
    return out, normalized


@pl.jit.inline(auto_scope=False)
def tp_sum_scatter_gather(partial: pl.Tensor, residual: pl.Tensor, out: pl.Tensor,
                   window: pld.DistributedTensor[[16384, 5120], pl.FP32],
                   signal: pld.DistributedTensor[[2, 1], pl.INT32],
                   rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
    half = pl.tensor.dim(partial, 0) // 2
    peer = 1 - rank
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="tp_scatter_reuse", allow_early_resolve=False) as reuse:
        pld.system.wait(signal, offsets=[peer, 0], expected=(epoch - 1) * 4, cmp=pld.WaitCmp.Ge)

    with pl.spmd(32, name_hint="tp_scatter_fp32_publish", deps=[reuse]) as publish:
        for index in pl.range(pl.tile.get_block_idx(), half, 32):
            send = pl.load(partial, [peer * half + index, 0], [1, 5120])
            pld.tile.remote_store(send, window, peer=rank, offsets=[index, 0])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="tp_scatter_fp32_ready", deps=[publish]) as published:
        pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="tp_scatter_fp32_wait",
               deps=[published], allow_early_resolve=False) as scatter_wait:
        pld.system.wait(signal, offsets=[peer, 0], expected=epoch * 4 - 3, cmp=pld.WaitCmp.Ge)

    with pl.spmd(32, name_hint="tp_scatter_reduce", deps=[scatter_wait]) as reduce:
        for index in pl.range(pl.tile.get_block_idx(), half, 32):
            row = rank * half + index
            own = pl.load(partial, [row, 0], [1, 5120])
            remote = pld.tile.remote_load(window, peer=peer, offsets=[index, 0], shape=[1, 5120])
            accumulator = pl.tile.full([1, 5120], dtype=pl.FP32, value=0.0)
            if rank == 0:
                accumulator = pl.add(pl.add(accumulator, own), remote)
            else:
                accumulator = pl.add(pl.add(accumulator, remote), own)
            rounded = pl.cast(accumulator, pl.BF16, mode="rint")
            skip = pl.cast(pl.load(residual, [row, 0], [1, 5120]), pl.FP32)
            result = pl.cast(pl.add(skip, pl.cast(rounded, pl.FP32)), pl.BF16, mode="rint")
            pl.store(result, [row, 0], out)
            packed = pl.tile.reinterpret_view(result, pl.FP32)
            pld.tile.remote_store(packed, window, peer=rank, offsets=[half + index, 0])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="tp_gather_bf16_ready", deps=[reduce]) as reduced:
        pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="tp_gather_bf16_wait",
               deps=[reduced], allow_early_resolve=False) as gather_wait:
        pld.system.wait(signal, offsets=[peer, 0], expected=epoch * 4 - 2, cmp=pld.WaitCmp.Ge)

    with pl.spmd(32, name_hint="tp_gather_bf16_copy", deps=[gather_wait]) as gather:
        for index in pl.range(pl.tile.get_block_idx(), half, 32):
            gathered = pld.tile.remote_load(window, peer=peer, offsets=[half + index, 0], shape=[1, 2560])
            pl.store(pl.tile.reinterpret_view(gathered, pl.BF16), [peer * half + index, 0], out)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="tp_gather_release", deps=[gather]):
        pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=2, op=pld.NotifyOp.AtomicAdd)
    return out


@pl.jit.inline(auto_scope=False)
def tp_sum_rounded(
    partial: pl.Tensor, window: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signal: pld.DistributedTensor[[2, 1], pl.INT32], out: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INDEX], residual: pl.Tensor,
    add_residual: pl.constexpr,
    reduce_stages: pl.constexpr,
):
    completion = pl.array.create(1, pl.TASK_ID)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_reuse', allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    with pl.spmd(32, name_hint='tp_publish_packed', deps=[reuse]) as publish:
        # Pack two logical BF16 rows into one contiguous FP32 window row.
        for bulk_pair in pl.range(pl.tile.get_block_idx(), rows // 2, 32):
            bulk_value = pl.load(partial, [bulk_pair * 2, 0], [2, 5120])
            bulk_packed = pl.tile.reinterpret_view(pl.tile.reshape(bulk_value, [1, 10240]), pl.FP32)
            pld.tile.remote_store(bulk_packed, window, peer=rank, offsets=[bulk_pair, 0])
    completion[0] = publish
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_ready', deps=[completion[0]]) as split_ready:
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    ready = split_ready
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_wait', deps=[ready], allow_early_resolve=False) as wait:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(32, name_hint='tp_reduce_packed', deps=[wait]) as reduce:
        for bulk_pair in pl.pipeline(pl.tile.get_block_idx(), rows // 2, 32, stage=reduce_stages):
            bulk_own_packed = pld.tile.remote_load(window, peer=rank, offsets=[bulk_pair, 0], shape=[1, 5120])
            bulk_remote_packed = pld.tile.remote_load(window, peer=1 - rank, offsets=[bulk_pair, 0], shape=[1, 5120])
            bulk_own_bf16 = pl.tile.reshape(pl.tile.reinterpret_view(bulk_own_packed, pl.BF16), [2, 5120])
            bulk_remote_bf16 = pl.tile.reshape(pl.tile.reinterpret_view(bulk_remote_packed, pl.BF16), [2, 5120])
            bulk_total = pl.add(pl.cast(bulk_own_bf16, pl.FP32), pl.cast(bulk_remote_bf16, pl.FP32))
            bulk_rounded = pl.cast(bulk_total, pl.BF16, mode='rint')
            if add_residual:
                bulk_skip = pl.cast(pl.load(residual, [bulk_pair * 2, 0], [2, 5120]), pl.FP32)
                bulk_rounded = pl.cast(pl.add(bulk_skip, pl.cast(bulk_rounded, pl.FP32)), pl.BF16, mode='rint')
            out = pl.store(bulk_rounded, [bulk_pair * 2, 0], out)
    completion[0] = reduce
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_release', deps=[completion[0]]) as release:
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    return out


@pl.jit.inline(auto_scope=False)
def prefill_gdn_projection_to_tp(
    x: pl.Tensor, weight: pl.Tensor, out: pl.Tensor,
    window: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signal: pld.DistributedTensor[[2, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(x, 0)
    panels = 40
    tasks = rows // 128 * panels
    blocks = pl.min(tasks, pl.system.available_cluster_count())
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_tp_window_reuse", allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    with pl.spmd(blocks, name_hint="qwen_gdn_projection_to_tp", deps=[reuse]) as published:
        for task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            row = task // panels * 128
            col = task % panels * 128
            first = pl.tile.create([64, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            second = pl.tile.create([64, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, 6, stage=2):
                matrix = pl.load(weight, [col, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                transposed = pl.tile.transpose_view(matrix)
                first_in = pl.load(x, [row, k * 512], [64, 512], target_memory=pl.MemorySpace.Mat)
                second_in = pl.load(x, [row + 64, k * 512], [64, 512], target_memory=pl.MemorySpace.Mat)
                first = pl.tile.matmul_acc(first, first_in, transposed, init_cond=k == 0)
                second = pl.tile.matmul_acc(second, second_in, transposed, init_cond=k == 0)
            pl.store(first, [row, col], window)
            pl.store(second, [row + 64, col], window)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_tp_window_ready", deps=[published]) as ready:
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_tp_window_wait", deps=[ready], allow_early_resolve=False) as wait:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(32, name_hint="gdn_tp_reduce_fp32_rows", deps=[wait]) as reduced:
        for row in pl.range(pl.tile.get_block_idx(), rows, 32):
            value = pl.tile.full([1, 5120], dtype=pl.FP32, value=0.0)
            for peer in pl.range(2):
                partial = pld.tile.remote_load(window, peer=peer, offsets=[row, 0], shape=[1, 5120])
                value = pl.add(value, partial)
            pl.store(pl.cast(value, pl.BF16, mode='rint'), [row, 0], out)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="gdn_tp_window_release", deps=[reduced]):
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)


@pl.jit.inline(auto_scope=False)
def mixed_attention_fixpipe(
    x: pl.Tensor, w: pl.Tensor,
    window: pld.DistributedTensor[[PROJECTION_WINDOW_ROWS, 5120], pl.BF16],
    signal: pld.DistributedTensor[[2, 1], pl.INT32],
    out: pl.Tensor, residual: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(x, 0)
    inner = pl.tensor.dim(w, 1)
    pairs = rows // 256
    blocks = pl.system.available_cluster_count()
    panels = 40
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_fixpipe_reuse', allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    with pl.spmd(blocks, name_hint='qwen_attention_fixpipe_publish', deps=[reuse]) as publish:
        worker = pl.tile.get_block_idx()
        for task in pl.range(worker, pairs * panels, blocks):
            band_start = task // (4 * panels) * 4
            band_pairs = pl.min(4, pairs - band_start)
            in_band = task - band_start * panels
            row = (band_start + in_band % band_pairs) * 256
            col = in_band // band_pairs * 128
            first_acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            second_acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, inner // 256, stage=2):
                weight = pl.load(w, [col, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                transposed = pl.tile.transpose_view(weight)
                first = pl.load(x, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                first_acc = pl.tile.matmul_acc(first_acc, first, transposed, init_cond=k == 0)
                second = pl.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                second_acc = pl.tile.matmul_acc(second_acc, second, transposed, init_cond=k == 0)
            pl.store(second_acc, [row + 128, col], window)
            pl.store(first_acc, [row, col], window)

        if rows % 256 >= 128:
            for wide_panel in pl.range(worker, panels // 2, blocks):
                wide_col = wide_panel * 256
                wide_row = pairs * 256
                wide_acc = pl.tile.create([128, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.pipeline(0, inner // 256, stage=2):
                    wide_input = pl.load(x, [wide_row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                    wide_weight = pl.load(w, [wide_col, k * 256], [256, 256], target_memory=pl.MemorySpace.Mat)
                    wide_acc = pl.tile.matmul_acc(wide_acc, wide_input, pl.tile.transpose_view(wide_weight), init_cond=k == 0)
                pl.store(wide_acc, [wide_row, wide_col], window)

        tail_base = rows // 128 * 128
        if rows % 128 == 96:
            for panel in pl.range(worker, panels, blocks):
                tail_col = panel * 128
                tail_row = tail_base
                acc96 = pl.tile.create([96, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.pipeline(0, inner // 512, stage=2):
                    x96 = pl.load(x, [tail_row, k * 512], [96, 512], target_memory=pl.MemorySpace.Mat)
                    w96 = pl.load(w, [tail_col, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                    acc96 = pl.tile.matmul_acc(acc96, x96, pl.tile.transpose_view(w96), init_cond=k == 0)
                pl.store(acc96, [tail_row, tail_col], window)
        else:
            for tail in pl.range(worker, (rows % 128) // 16 * panels, blocks):
                tail_row16 = tail_base + tail // panels * 16
                tail_col16 = tail % panels * 128
                acc16 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.range(inner // 512):
                    x16 = pl.load(x, [tail_row16, k * 512], [16, 512], target_memory=pl.MemorySpace.Mat)
                    w16 = pl.load(w, [tail_col16, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                    acc16 = pl.tile.matmul_acc(acc16, x16, pl.tile.transpose_view(w16), init_cond=k == 0)
                pl.store(acc16, [tail_row16, tail_col16], window)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_fixpipe_ready', deps=[publish]) as ready:
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_fixpipe_wait', deps=[ready], allow_early_resolve=False) as wait:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(32, name_hint='tp_fixpipe_reduce', deps=[wait]) as reduce:
        for pair in pl.pipeline(pl.tile.get_block_idx(), rows // 2, 32, stage=2):
            own = pl.load(window, [pair * 2, 0], [2, 5120])
            remote = pld.tile.remote_load(window, peer=1 - rank, offsets=[pair * 2, 0], shape=[2, 5120])
            total = pl.cast(pl.add(pl.cast(own, pl.FP32), pl.cast(remote, pl.FP32)), pl.BF16, mode='rint')
            skip = pl.cast(pl.load(residual, [pair * 2, 0], [2, 5120]), pl.FP32)
            result = pl.cast(pl.add(skip, pl.cast(total, pl.FP32)), pl.BF16, mode='rint')
            pl.store(result, [pair * 2, 0], out)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_fixpipe_release', deps=[reduce]):
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    return out


@pl.jit.inline(auto_scope=False)
def mixed_mlp_down_fixpipe(
    x: pl.Tensor, w: pl.Tensor,
    window: pld.DistributedTensor[[PROJECTION_WINDOW_ROWS, 5120], pl.BF16],
    signal: pld.DistributedTensor[[2, 1], pl.INT32],
    out: pl.Tensor, residual: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(x, 0)
    pairs = rows // 256
    blocks = pl.system.available_cluster_count()
    panels = 40
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_fixpipe_reuse', allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    with pl.spmd(blocks, name_hint='qwen_mlp_down_fixpipe_publish', deps=[reuse]) as publish:
        worker = pl.tile.get_block_idx()
        for task in pl.range(worker, pairs * panels, blocks):
            band_start = task // (4 * panels) * 4
            band_pairs = pl.min(4, pairs - band_start)
            in_band = task - band_start * panels
            row = (band_start + in_band % band_pairs) * 256
            col = in_band // band_pairs * 128
            first_acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            second_acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k in pl.pipeline(0, 34, stage=2):
                weight = pl.load(w, [col, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                transposed = pl.tile.transpose_view(weight)
                first = pl.load(x, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                first_acc = pl.tile.matmul_acc(first_acc, first, transposed, init_cond=k == 0)
                second = pl.load(x, [row + 128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                second_acc = pl.tile.matmul_acc(second_acc, second, transposed, init_cond=k == 0)
            pl.store(second_acc, [row + 128, col], window)
            pl.store(first_acc, [row, col], window)

        # The dispatch guard excludes an additional M128 block.
        if rows % 128 == 96:
            for panel in pl.range(worker, panels, blocks):
                tail_col = panel * 128
                tail_row = pairs * 256
                acc96 = pl.tile.create([96, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.pipeline(0, 17, stage=2):
                    x96 = pl.load(x, [tail_row, k * 512], [96, 512], target_memory=pl.MemorySpace.Mat)
                    w96 = pl.load(w, [tail_col, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                    acc96 = pl.tile.matmul_acc(acc96, x96, pl.tile.transpose_view(w96), init_cond=k == 0)
                pl.store(acc96, [tail_row, tail_col], window)
        else:
            for tail in pl.range(worker, (rows % 128) // 16 * panels, blocks):
                tail_row16 = pairs * 256 + tail // panels * 16
                tail_col16 = tail % panels * 128
                acc16 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.range(17):
                    x16 = pl.load(x, [tail_row16, k * 512], [16, 512], target_memory=pl.MemorySpace.Mat)
                    w16 = pl.load(w, [tail_col16, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                    acc16 = pl.tile.matmul_acc(acc16, x16, pl.tile.transpose_view(w16), init_cond=k == 0)
                pl.store(acc16, [tail_row16, tail_col16], window)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_fixpipe_ready', deps=[publish]) as ready:
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_fixpipe_wait', deps=[ready], allow_early_resolve=False) as wait:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(32, name_hint='tp_fixpipe_reduce', deps=[wait]) as reduce:
        for pair in pl.pipeline(pl.tile.get_block_idx(), rows // 2, 32, stage=2):
            own = pl.load(window, [pair * 2, 0], [2, 5120])
            remote = pld.tile.remote_load(window, peer=1 - rank, offsets=[pair * 2, 0], shape=[2, 5120])
            total = pl.cast(pl.add(pl.cast(own, pl.FP32), pl.cast(remote, pl.FP32)), pl.BF16, mode='rint')
            skip = pl.cast(pl.load(residual, [pair * 2, 0], [2, 5120]), pl.FP32)
            result = pl.cast(pl.add(skip, pl.cast(total, pl.FP32)), pl.BF16, mode='rint')
            pl.store(result, [pair * 2, 0], out)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_fixpipe_release', deps=[reduce]):
        for peer in pl.range(2):
            pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    return out


@pl.jit.inline(auto_scope=False)
def mixed_mlp_down_reduce(
    middle: pl.Tensor, weight: pl.Tensor,
    window: pld.DistributedTensor[[PROJECTION_WINDOW_ROWS, 5120], pl.BF16],
    signal: pld.DistributedTensor[[2, 1], pl.INT32],
    out: pl.Tensor, residual: pl.Tensor, rank: pl.Scalar[pl.INT32], first_epoch: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(middle, 0)
    first_rows = rows // 512 * 256
    blocks = pl.system.available_cluster_count()
    order = pl.array.create(1, pl.TASK_ID)
    release = pl.array.create(1, pl.TASK_ID)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_split_fixpipe_reuse', allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=(first_epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    order[0] = reuse
    release[0] = reuse
    for part in pl.unroll(2):
        start = part * first_rows
        count = first_rows + part * (rows - 2 * first_rows)
        pairs = count // 256
        epoch = first_epoch + pl.cast(part, pl.INT32)
        # Write disjoint rows so the next projection can run during the current TP reduce.
        with pl.spmd(blocks, name_hint='qwen_mlp_down_split_fixpipe', sync_start=True, deps=[order]) as publish:
            worker = pl.tile.get_block_idx()
            for task in pl.range(worker, pairs * 40, blocks):
                band_start = task // 160 * 4
                band_pairs = pl.min(4, pairs - band_start)
                in_band = task - band_start * 40
                row = start + (band_start + in_band % band_pairs) * 256
                col = in_band // band_pairs * 128
                acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                acc_next = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                for k in pl.pipeline(0, 34, stage=2):
                    wmat = pl.load(weight, [col, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                    wt = pl.tile.transpose_view(wmat)
                    xmat = pl.load(middle, [row, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                    acc = pl.tile.matmul_acc(acc, xmat, wt, init_cond=k == 0)
                    xnext = pl.load(middle, [row + 128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                    acc_next = pl.tile.matmul_acc(acc_next, xnext, wt, init_cond=k == 0)
                pl.store(acc_next, [row + 128, col], window)
                pl.store(acc, [row, col], window)

            if count % 256 >= 128:
                for panel in pl.range(worker, 20, blocks):
                    row128 = start + pairs * 256
                    col256 = panel * 256
                    acc128 = pl.tile.create([128, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                    for k in pl.pipeline(0, 34, stage=2):
                        x128 = pl.load(middle, [row128, k * 256], [128, 256], target_memory=pl.MemorySpace.Mat)
                        w256 = pl.load(weight, [col256, k * 256], [256, 256], target_memory=pl.MemorySpace.Mat)
                        acc128 = pl.tile.matmul_acc(acc128, x128, pl.tile.transpose_view(w256), init_cond=k == 0)
                    pl.store(acc128, [row128, col256], window)

            tail_row = start + count // 128 * 128
            if count % 128 == 96:
                for panel in pl.range(worker, 40, blocks):
                    col96 = panel * 128
                    acc96 = pl.tile.create([96, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                    for k in pl.pipeline(0, 17, stage=2):
                        x96 = pl.load(middle, [tail_row, k * 512], [96, 512], target_memory=pl.MemorySpace.Mat)
                        w96 = pl.load(weight, [col96, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                        acc96 = pl.tile.matmul_acc(acc96, x96, pl.tile.transpose_view(w96), init_cond=k == 0)
                    pl.store(acc96, [tail_row, col96], window)
            else:
                for tail in pl.range(worker, (count % 128) // 16 * 40, blocks):
                    row16 = tail_row + tail // 40 * 16
                    col16 = tail % 40 * 128
                    acc16 = pl.tile.create([16, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc)
                    for k in pl.range(17):
                        x16 = pl.load(middle, [row16, k * 512], [16, 512], target_memory=pl.MemorySpace.Mat)
                        w16 = pl.load(weight, [col16, k * 512], [128, 512], target_memory=pl.MemorySpace.Mat)
                        acc16 = pl.tile.matmul_acc(acc16, x16, pl.tile.transpose_view(w16), init_cond=k == 0)
                    pl.store(acc16, [row16, col16], window)
        order[0] = publish

        # Keep each rank's ready/release credits in epoch order.
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_split_fixpipe_ready', deps=[publish, release]) as ready:
            for peer in pl.range(2):
                pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_split_fixpipe_wait', deps=[ready], allow_early_resolve=False) as wait:
            for peer in pl.range(2):
                pld.system.wait(signal, offsets=[peer, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
        with pl.spmd(32, name_hint='tp_split_fixpipe_reduce', deps=[wait]) as reduce:
            for pair in pl.pipeline(pl.tile.get_block_idx(), count // 2, 32, stage=2):
                offset = start + pair * 2
                own = pl.load(window, [offset, 0], [2, 5120])
                remote = pld.tile.remote_load(window, peer=1 - rank, offsets=[offset, 0], shape=[2, 5120])
                total = pl.cast(pl.add(pl.cast(own, pl.FP32), pl.cast(remote, pl.FP32)), pl.BF16, mode='rint')
                skip = pl.cast(pl.load(residual, [offset, 0], [2, 5120]), pl.FP32)
                result = pl.cast(pl.add(skip, pl.cast(total, pl.FP32)), pl.BF16, mode='rint')
                pl.store(result, [offset, 0], out)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_split_fixpipe_release', deps=[reduce]) as released:
            for peer in pl.range(2):
                pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        release[0] = released
    return out


@pl.jit.inline(auto_scope=False)
def draft_tp_sum(
    partial: pl.Tensor, window: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signal: pld.DistributedTensor[[2, 1], pl.INT32], out: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], rows: pl.Scalar[pl.INDEX],
    batch: pl.Scalar[pl.INDEX],
):
    short_draft = 0
    if batch == 1:
        if rows == 16:
            short_draft = 1
    if short_draft == 1:
        # Draft inputs pack at most one token per request. Keep the padding zero
        # for the full-width projections and norms and retain all epoch signals.
        with pl.spmd(4, name_hint="draft_tp_sum_short", allow_early_resolve=False):
            worker = pl.tile.get_block_idx()
            if worker == 0:
                other = 1 - rank
                pld.system.wait(signal, offsets=[other, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
                local_payload = pl.load(partial, [0, 0], [1, 5120])
                pld.tile.remote_store(local_payload, window, peer=rank, offsets=[0, 0])
                for peer in pl.range(2):
                    pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
                pld.system.wait(signal, offsets=[other, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
                peer_payload = pld.tile.remote_load(window, peer=other, offsets=[0, 0], shape=[1, 5120])
                total = pl.tile.full([1, 5120], dtype=pl.FP32, value=0.0)
                if rank == 0:
                    total = pl.add(pl.add(total, local_payload), peer_payload)
                else:
                    total = pl.add(pl.add(total, peer_payload), local_payload)
                pl.store(pl.cast(total, pl.BF16, mode='rint'), [0, 0], out)
                for peer in pl.range(2):
                    pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
            else:
                zero = pl.tile.full([5, 5120], dtype=pl.BF16, value=0.0)
                pl.store(zero, [worker * 5 - 4, 0], out)
    else:
        out = tp_sum_with_epilogue(partial, window, signal, out, rank, epoch, rows, out,
                                  add_residual=False, fuse_publish=False, clear_draft_tail=False, prefer_full_rows=0)
    return out


@pl.jit.inline(auto_scope=False)
def tp_finish(signal: pld.DistributedTensor[[2, 1], pl.INT32], rank: pl.Scalar[pl.INT32], epochs: pl.Scalar[pl.INT32]):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_clear_credits', allow_early_resolve=False):
        for peer in pl.range(2):
            pld.system.wait(signal, offsets=[peer, 0], expected=epochs * 2, cmp=pld.WaitCmp.Ge)
        for peer in pl.range(2):
            pld.system.notify(signal, peer=rank, offsets=[peer, 0], value=0 - epochs * 2, op=pld.NotifyOp.AtomicAdd)


@pl.jit.inline
def zero_tail(
    out: pl.Tensor,
    counts: pl.Tensor,
    row_offsets: pl.Tensor,
    width_tag: pl.constexpr = 5120,
):
    rows = pl.tensor.dim(out, 0)
    width = pl.tensor.dim(out, 1)
    batch = pl.tensor.dim(counts, 0)
    total = pl.cast(pl.read(row_offsets, [batch - 1]), pl.INDEX) + pl.cast(pl.read(counts, [batch - 1]), pl.INDEX)
    if total < rows:
        with pl.spmd(32, name_hint='qwen_zero_packed_tail'):
            for task in pl.range(pl.tile.get_block_idx(), (rows - total) * (width // 128), 32):
                row = total + task // (width // 128)
                col = task % (width // 128) * 128
                out[row:row + 1, col:col + 128] = pl.full([1, 128], dtype=pl.BF16, value=0.0)
    return out


@pl.jit
def norm_residual_fwd(
    x: pl.Tensor[[R, HIDDEN], pl.BF16],
    y: pl.Tensor[[R, HIDDEN], pl.BF16],
    gamma: pl.Tensor[[1, HIDDEN], pl.FP32],
    out_rms: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_add: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_fused_res: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_fused_norm: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
):
    rows = pl.tensor.dim(x, 0)
    out_rms = rms_norm(x, gamma, out_rms, 128)
    out_add = residual_add(x, y, out_add, rows, False)
    out_fused_res, out_fused_norm = residual_add_rms_norm(
        x, y, gamma, out_fused_res, out_fused_norm, rows, True
    )
    return out_rms, out_add, out_fused_res, out_fused_norm


@pl.jit(auto_scope=False)
def tp_sum_test_fwd(
    partial: pl.Tensor[[R, HIDDEN], pl.FP32],
    residual: pl.Tensor[[R, HIDDEN], pl.BF16],
    gamma: pl.Tensor[[1, HIDDEN], pl.FP32],
    window: pld.DistributedTensor[[16384, HIDDEN], pl.FP32],
    signal: pld.DistributedTensor[[2, 1], pl.INT32],
    short_signal: pld.DistributedTensor[[2, 512], pl.INT32],
    out_rms: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_add: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_fused_res: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_fused_norm: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_epilogue: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_short: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    out_short_norm: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
    rank: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(partial, 0)
    out_rms = rms_norm(residual, gamma, out_rms, 128)
    tp_sum_with_epilogue(
        partial, window, signal, out_epilogue, rank, 1, rows, residual,
        add_residual=True, fuse_publish=False, clear_draft_tail=False, prefer_full_rows=0,
    )
    tp_finish(signal, rank, 1)
    out_add = residual_add(residual, out_epilogue, out_add, rows, False)
    out_fused_res, out_fused_norm = residual_add_rms_norm(
        residual, out_epilogue, gamma, out_fused_res, out_fused_norm, rows, True
    )
    tp_sum_short(
        partial, window, short_signal, out_short, rank, 1, rows, residual,
        gamma, out_short_norm, normalize=True,
    )
    with pl.spmd(rows, name_hint="tp_sum_short_reset", allow_early_resolve=False):
        row = pl.tile.get_block_idx()
        col = row * 16
        other = 1 - rank
        pld.system.wait(short_signal, offsets=[other, col], expected=2, cmp=pld.WaitCmp.Ge)
        pld.system.notify(short_signal, peer=rank, offsets=[other, col], value=-2, op=pld.NotifyOp.AtomicAdd)
    return out_rms, out_add, out_fused_res, out_fused_norm, out_epilogue, out_short, out_short_norm


@pl.jit.host
def tp_sum_test_host(
    partial: pl.Tensor[[2, R, HIDDEN], pl.FP32],
    residual: pl.Tensor[[2, R, HIDDEN], pl.BF16],
    gamma: pl.Tensor[[2, 1, HIDDEN], pl.FP32],
    out_rms: pl.Out[pl.Tensor[[2, R, HIDDEN], pl.BF16]],
    out_add: pl.Out[pl.Tensor[[2, R, HIDDEN], pl.BF16]],
    out_fused_res: pl.Out[pl.Tensor[[2, R, HIDDEN], pl.BF16]],
    out_fused_norm: pl.Out[pl.Tensor[[2, R, HIDDEN], pl.BF16]],
    out_epilogue: pl.Out[pl.Tensor[[2, R, HIDDEN], pl.BF16]],
    out_short: pl.Out[pl.Tensor[[2, R, HIDDEN], pl.BF16]],
    out_short_norm: pl.Out[pl.Tensor[[2, R, HIDDEN], pl.BF16]],
):
    data_buf = pld.alloc_window_buffer([16384, HIDDEN], dtype=pl.FP32)
    sig_buf = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
    short_sig_buf = pld.alloc_window_buffer([2, 512], dtype=pl.INT32)
    for rank in pl.range(2):
        data = pld.window(data_buf, [16384, HIDDEN], dtype=pl.FP32)
        sig = pld.window(sig_buf, [2, 1], dtype=pl.INT32)
        short_sig = pld.window(short_sig_buf, [2, 512], dtype=pl.INT32)
        tp_sum_test_fwd(
            partial[rank], residual[rank], gamma[rank], data, sig, short_sig,
            out_rms[rank], out_add[rank], out_fused_res[rank], out_fused_norm[rank],
            out_epilogue[rank], out_short[rank], out_short_norm[rank], rank, device=rank,
        )


def _rms_norm_ref(x_bf16, gamma_fp32):
    import torch

    xf = x_bf16.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (xf * inv * gamma_fp32.float()).to(torch.bfloat16)


def build_single_specs(rows: int = 16):
    import torch
    from golden import TensorSpec

    def init_bf16(seed):
        gen = torch.Generator().manual_seed(seed)
        return (torch.randn(rows, HIDDEN, generator=gen) * 0.5).to(torch.bfloat16)

    def init_gamma():
        gen = torch.Generator().manual_seed(303)
        return 1.0 + 0.1 * torch.randn(1, HIDDEN, generator=gen)

    return [
        TensorSpec("x", [rows, HIDDEN], torch.bfloat16, init_value=lambda: init_bf16(301 + rows)),
        TensorSpec("y", [rows, HIDDEN], torch.bfloat16, init_value=lambda: init_bf16(302 + rows)),
        TensorSpec("gamma", [1, HIDDEN], torch.float32, init_value=init_gamma),
        TensorSpec("out_rms", [rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_add", [rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_fused_res", [rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_fused_norm", [rows, HIDDEN], torch.bfloat16),
    ]


def golden_single(tensors):
    import torch

    x = tensors["x"]
    y = tensors["y"]
    gamma = tensors["gamma"]
    added = (x.float() + y.float()).to(torch.bfloat16)
    tensors["out_rms"].copy_(_rms_norm_ref(x, gamma))
    tensors["out_add"].copy_(added)
    tensors["out_fused_res"].copy_(added)
    tensors["out_fused_norm"].copy_(_rms_norm_ref(added, gamma))


def build_tp2_specs(rows: int = 16):
    import torch
    from golden import TensorSpec

    def init_partial():
        gen = torch.Generator().manual_seed(401 + rows)
        return torch.randn(2, rows, HIDDEN, generator=gen) * 0.5

    def init_residual():
        gen = torch.Generator().manual_seed(402 + rows)
        base = (torch.randn(rows, HIDDEN, generator=gen) * 0.5).to(torch.bfloat16)
        return base.unsqueeze(0).repeat(2, 1, 1).contiguous()

    def init_gamma():
        gen = torch.Generator().manual_seed(403)
        base = 1.0 + 0.1 * torch.randn(1, HIDDEN, generator=gen)
        return base.unsqueeze(0).repeat(2, 1, 1).contiguous()

    return [
        TensorSpec("partial", [2, rows, HIDDEN], torch.float32, init_value=init_partial),
        TensorSpec("residual", [2, rows, HIDDEN], torch.bfloat16, init_value=init_residual),
        TensorSpec("gamma", [2, 1, HIDDEN], torch.float32, init_value=init_gamma),
        TensorSpec("out_rms", [2, rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_add", [2, rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_fused_res", [2, rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_fused_norm", [2, rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_epilogue", [2, rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_short", [2, rows, HIDDEN], torch.bfloat16),
        TensorSpec("out_short_norm", [2, rows, HIDDEN], torch.bfloat16),
    ]


def golden_tp2(tensors):
    import torch

    res = tensors["residual"][0]
    gamma = tensors["gamma"][0]
    res_rms = _rms_norm_ref(res, gamma)
    summed = (tensors["partial"][0] + tensors["partial"][1]).to(torch.bfloat16)
    added = (res.float() + summed.float()).to(torch.bfloat16)
    normed = _rms_norm_ref(added, gamma)
    add2 = (res.float() + added.float()).to(torch.bfloat16)
    add2_norm = _rms_norm_ref(add2, gamma)
    for r in range(2):
        tensors["out_rms"][r].copy_(res_rms)
        tensors["out_add"][r].copy_(add2)
        tensors["out_fused_res"][r].copy_(add2)
        tensors["out_fused_norm"][r].copy_(add2_norm)
        tensors["out_epilogue"][r].copy_(added)
        tensors["out_short"][r].copy_(added)
        tensors["out_short_norm"][r].copy_(normed)


if __name__ == "__main__":
    import argparse

    from golden import ratio_reldiff, run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 norm and TP2 collective golden test.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=str, default="0,1")
    parser.add_argument("--tp", type=int, choices=[1, 2], default=None,
                        help="1 for single-card norms only; 2 (default when >=2 devices) runs L3 norms + TP2 collectives.")
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    tp = args.tp if args.tp is not None else (2 if len(device_ids) >= 2 else 1)
    if tp == 1:
        for rows in (16, 64):
            print(f"[case] norm_residual rows={rows}", flush=True)
            result = run(
                fn=norm_residual_fwd,
                specs=build_single_specs(rows=rows),
                golden_fn=golden_single,
                config=dict(backend_type=args.backend_type, execution_mode=False, device_id=device_ids[0]),
                compare_fn={
                    "out_rms": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                    "out_add": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                    "out_fused_res": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                    "out_fused_norm": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                },
                compile_only=args.compile_only,
            )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(f"FAILED norm_residual at rows={rows}")
    else:
        assert len(device_ids) >= 2, f"--tp 2 needs 2 devices, got {device_ids}"
        print("[case] norm_residual + tp_sum_epilogue + tp_sum_short rows=16", flush=True)
        result = run(
            fn=tp_sum_test_host,
            specs=build_tp2_specs(rows=16),
            golden_fn=golden_tp2,
            config=dict(
                backend_type=args.backend_type,
                execution_mode=False,
                distributed_config=DistributedConfig(device_ids=device_ids[:2], num_sub_workers=0),
            ),
            compare_fn={
                "out_rms": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                "out_add": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                "out_fused_res": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                "out_fused_norm": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                "out_epilogue": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                "out_short": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
                "out_short_norm": ratio_reldiff(diff_thd=0.01, pct_thd=0.01),
            },
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit("FAILED tp_sum_test_host")
