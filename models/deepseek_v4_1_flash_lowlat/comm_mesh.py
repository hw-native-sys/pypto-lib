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
"""BF16 mesh pull with rank-ordered reduction and fused HC residual update."""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import pypto.language as pl
import pypto.language.distributed as pld

from .config import D, DSPARK_DRAFT_LAYERS, FLASH, T, T_PAD, TP_SIZE
from .hc import (
    HC_COL_TILE,
    HC_PARTIAL_STRIDE,
    NORM_EPS,
    ZERO_INV_RMS,
    golden_hc_head_norm,
    golden_hc_post,
    hc_norm_quant_from_collapsed,
    hc_post_load_tiles,
    hc_post_tile_collapse,
)
from .quant import _quantize_mxfp8_activation, golden_mx_a_codes

HC_MULT = FLASH.hc_mult
# Each epoch owns its slot until the distributed dispatch completes on all ranks.
MESH_EPOCHS = 2 + 2 * (FLASH.num_hidden_layers + DSPARK_DRAFT_LAYERS)
MESH_WINDOW_ROWS = MESH_EPOCHS * T_PAD
MESH_SIGNAL_WIDTH = 32
MESH_HAS_PEER_PULL = hasattr(pld.tile, "peer_pull")
MESH_STORE_CACHE = getattr(pl.CachePolicy, "WT_SHARE_FIRST_VICTIM", pl.CachePolicy.DEFAULT)
MESH_ROW_GROUPS = 3
MESH_REDUCE_TILE = 128


@pl.jit.inline(auto_scope=False)
def _mesh_publish(
    partial: pl.Tensor,
    window: pld.DistributedTensor,
    slot: pl.Scalar[pl.INDEX],
    t: pl.Scalar[pl.INDEX],
    d0: pl.Scalar[pl.INDEX],
    rows: pl.constexpr,
    width: pl.constexpr,
    valid_rows: pl.Scalar[pl.INDEX],
):
    local = pl.load(partial, [t, d0], [rows, width], valid_shape=[valid_rows, width], target_memory=pl.Mem.Vec)
    pl.store(local, [slot + t, d0], window, cache=MESH_STORE_CACHE)
    return local


@pl.jit.inline(auto_scope=False)
def _mesh_notify(signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], worker: pl.Scalar[pl.INDEX]):
    if worker < TP_SIZE - 1:
        if MESH_HAS_PEER_PULL:
            peer = pld.ring_peer(rank, worker + 1, TP_SIZE)
        else:
            peer = (pl.cast(rank, pl.INDEX) + worker + 1) % TP_SIZE
        # Each peer contributes once to the counter for this epoch.
        pld.system.notify(signal, peer, [epoch - 1, 0], 1, op=pld.NotifyOp.AtomicAdd)
    return signal


@pl.jit.inline(auto_scope=False)
def _mesh_wait(signal: pld.DistributedTensor, epoch: pl.Scalar[pl.INT32]):
    pld.system.wait(signal, [epoch - 1, 0], TP_SIZE - 1, cmp=pld.WaitCmp.Eq)
    return signal


@pl.jit.inline(auto_scope=False)
def _mesh_pull(
    window: pld.DistributedTensor, source: pl.Scalar[pl.INDEX], t: pl.Scalar[pl.INDEX], d0: pl.Scalar[pl.INDEX],
    rows: pl.constexpr, width: pl.constexpr, valid_rows: pl.Scalar[pl.INDEX],
):
    if MESH_HAS_PEER_PULL:
        slab: pl.Tile[[rows, width], pl.BF16, pl.Mem.Vec] = pld.tile.peer_pull(  # noqa: F821 - inline constexpr
            window, source, [t, d0], [rows, width], valid_shape=[valid_rows, width],
        )
    else:
        slab: pl.Tile[[rows, width], pl.BF16, pl.Mem.Vec] = pld.tile.remote_load(  # noqa: F821 - inline constexpr
            window, source, [t, d0], [rows, width], valid_shape=[valid_rows, width],
        )
    slab = pl.tile.set_validshape(slab, rows, width)
    return pl.tile.reshape(slab, [rows * width])


@pl.jit.inline(auto_scope=False)
def _mesh_sum(
    window: pld.DistributedTensor,
    t: pl.Scalar[pl.INDEX],
    d0: pl.Scalar[pl.INDEX],
    rows: pl.constexpr,
    width: pl.constexpr,
    valid_rows: pl.Scalar[pl.INDEX],
):
    # Each DMA writes its final UB tile, including the local rank's published strip.
    slab0 = _mesh_pull(window, 0, t, d0, rows, width, valid_rows)
    slab1 = _mesh_pull(window, 1, t, d0, rows, width, valid_rows)
    if TP_SIZE >= 4:
        slab2 = _mesh_pull(window, 2, t, d0, rows, width, valid_rows)
        slab3 = _mesh_pull(window, 3, t, d0, rows, width, valid_rows)
    if TP_SIZE == 8:
        slab4 = _mesh_pull(window, 4, t, d0, rows, width, valid_rows)
        slab5 = _mesh_pull(window, 5, t, d0, rows, width, valid_rows)
        slab6 = _mesh_pull(window, 6, t, d0, rows, width, valid_rows)
        slab7 = _mesh_pull(window, 7, t, d0, rows, width, valid_rows)
    result = pl.create_tile([rows * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        for segment in pl.hardware_loop(rows * width // 64):
            # Keep the FP32 accumulation and final BF16 rounding in logical rank order.
            offset = segment * 64
            first = pl.reg.load(slab0, offset, lanes=64)
            total = pl.reg.convert(first, dtype=pl.FP32)
            second = pl.reg.load(slab1, offset, lanes=64)
            total = pl.reg.add(total, pl.reg.convert(second, dtype=pl.FP32), mask)
            if TP_SIZE >= 4:
                third = pl.reg.load(slab2, offset, lanes=64)
                total = pl.reg.add(total, pl.reg.convert(third, dtype=pl.FP32), mask)
                fourth = pl.reg.load(slab3, offset, lanes=64)
                total = pl.reg.add(total, pl.reg.convert(fourth, dtype=pl.FP32), mask)
            if TP_SIZE == 8:
                fifth = pl.reg.load(slab4, offset, lanes=64)
                total = pl.reg.add(total, pl.reg.convert(fifth, dtype=pl.FP32), mask)
                sixth = pl.reg.load(slab5, offset, lanes=64)
                total = pl.reg.add(total, pl.reg.convert(sixth, dtype=pl.FP32), mask)
                seventh = pl.reg.load(slab6, offset, lanes=64)
                total = pl.reg.add(total, pl.reg.convert(seventh, dtype=pl.FP32), mask)
                eighth = pl.reg.load(slab7, offset, lanes=64)
                total = pl.reg.add(total, pl.reg.convert(eighth, dtype=pl.FP32), mask)
            rounded = pl.reg.convert(total, dtype=pl.BF16, rounding="R", saturate=False)
            _written = pl.reg.store(result, offset, rounded, mask)
    tile = pl.reshape(result, [rows, width])
    return pl.set_validshape(tile, valid_rows, width)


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
    slot = pl.cast(epoch - 1, pl.INDEX) * T_PAD
    with pl.spmd(pl.system.available_aiv_count(), name_hint="mesh_reduce", sync_start=True) as completed:
        worker = pl.tile.get_block_idx()
        workers = pl.tile.get_block_num()
        for strip in pl.range(worker, D // MESH_REDUCE_TILE, workers):
            d0 = strip * MESH_REDUCE_TILE
            _mesh_publish(partial_bf16, mesh_window, slot, 0, d0, rows, MESH_REDUCE_TILE, rows)
        # All strip stores complete before the notifying workers release this epoch.
        pl.system.syncall(core_type=pl.KernelType.AIV)
        _mesh_notify(mesh_signal, rank, epoch, worker)
        if worker < D // MESH_REDUCE_TILE:
            _mesh_wait(mesh_signal, epoch)
        for strip in pl.range(worker, D // MESH_REDUCE_TILE, workers):
            d0 = strip * MESH_REDUCE_TILE
            value = _mesh_sum(mesh_window, slot, d0, rows, MESH_REDUCE_TILE, rows)
            pl.store(value, [0, d0], out_bf16)
            if rows < T_PAD:
                zero = pl.tile.full([T_PAD - rows, MESH_REDUCE_TILE], dtype=pl.BF16, value=0.0)
                pl.store(zero, [rows, d0], out_bf16)
    return completed


@pl.jit.inline(auto_scope=False)
def all_reduce_mesh_hc_post_collapse(
    partial_bf16: pl.Tensor,
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    output: pl.Tensor,
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
    pre_mix: pl.Tensor,
    collapsed: pl.Tensor,
    sq_partials: pl.Tensor,
    active_only: pl.constexpr,
    collapse: pl.constexpr = True,
):
    slot = pl.cast(epoch - 1, pl.INDEX) * T_PAD
    residual_rows = pl.reshape(residual, [T_PAD * HC_MULT, D])
    post_flat = pl.reshape(post_mix, [1, T_PAD * HC_MULT])
    pre_flat = pl.reshape(pre_mix, [1, T_PAD * HC_MULT])
    comb = pl.reshape(residual_mix, [T_PAD, HC_MULT * HC_MULT])
    output_rows = pl.reshape(output, [T_PAD * HC_MULT, D])
    row_groups = pl.min(MESH_ROW_GROUPS, rows)
    group_rows = (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS
    strips = D // HC_COL_TILE
    with pl.spmd(pl.system.available_aiv_count(), name_hint="mesh_reduce_hc_post", sync_start=True) as completed:
        worker = pl.tile.get_block_idx()
        workers = pl.tile.get_block_num()
        for panel in pl.range(worker, strips * row_groups, workers):
            group = panel // strips
            d0 = panel % strips * HC_COL_TILE
            start = group * group_rows
            count = pl.max(0, pl.min(group_rows, rows - start))
            if count > 0:
                _mesh_publish(
                    partial_bf16, mesh_window, slot, start, d0,
                    (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE, count,
                )
        # All strip stores complete before the notifying workers release this epoch.
        pl.system.syncall(core_type=pl.KernelType.AIV)
        _mesh_notify(mesh_signal, rank, epoch, worker)
        for panel in pl.range(worker, strips * row_groups, workers):
            group = panel // strips
            d0 = panel % strips * HC_COL_TILE
            start = group * group_rows
            count = pl.max(0, pl.min(group_rows, rows - start))
            if count > 0:
                post, mix, residual_tile, pre, load_offset = hc_post_load_tiles(
                    residual_rows, post_flat, comb, pre_flat, start, d0,
                    (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE, collapse,
                )
                if panel == worker:
                    _mesh_wait(mesh_signal, epoch)
                reduced = _mesh_sum(
                    mesh_window, slot + start, d0,
                    (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE, count,
                )
                reduced = pl.set_validshape(reduced, group_rows, HC_COL_TILE)
                for local in pl.range(count):
                    hc_post_tile_collapse(
                        reduced, local, post, mix, residual_tile, pre, load_offset, collapsed, sq_partials, collapse,
                        output_rows, start + local, d0, (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE,
                    )
            if not active_only:
                zero = pl.tile.full([1, HC_COL_TILE], dtype=pl.BF16, value=0.0)
                for t in pl.range(rows + group, T_PAD, row_groups):
                    pad_post, pad_mix, pad_residual, pad_pre, pad_offset = hc_post_load_tiles(
                        residual_rows, post_flat, comb, pre_flat, t, d0, 1, HC_COL_TILE, False,
                    )
                    hc_post_tile_collapse(
                        zero, 0, pad_post, pad_mix, pad_residual, pad_pre, pad_offset, collapsed, sq_partials, False,
                        output_rows, t, d0, 1, HC_COL_TILE,
                    )
    return completed


@pl.jit.inline
def clear_mesh_signals(completion_anchor: pl.Tensor, mesh_signal: pld.DistributedTensor):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_mesh_signals"):
        anchor = pl.read(completion_anchor, [0])
        for peer in pl.range(TP_SIZE):
            pl.write(mesh_signal, [peer, 0], pl.cast(0, pl.INT32))
        pl.write(completion_anchor, [0], anchor)


@pl.jit.inline
def clear_mesh_epoch_signals(completion_anchor: pl.Tensor, mesh_signal: pld.DistributedTensor):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_mesh_epoch_signals"):
        anchor = pl.read(completion_anchor, [0])
        zero = pl.tile.full([MESH_EPOCHS, MESH_SIGNAL_WIDTH], dtype=pl.INT32, value=0)
        pl.store(zero, [0, 0], mesh_signal)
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
            )
            hc_norm_quant_from_collapsed(
                collapsed, squares, gamma, T, normalized, payload, scales, inverse, write_bf16=True, emit_hc_inv_rms=True,
            )
        else:
            all_reduce_mesh_hc_post_collapse(
                hc_partial, states[step - 1], post, comb, states[step], mesh_window, mesh_signal, rank,
                2 * step + 2, T, pre, collapsed, squares, active_only=False, collapse=False,
            )
    anchor = pl.reshape(states[3], [T_PAD * HC_MULT * D])
    clear_mesh_epoch_signals(anchor, mesh_signal)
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
    signal_buf = pld.alloc_window_buffer([MESH_EPOCHS, MESH_SIGNAL_WIDTH], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        window = pld.window(window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        signal = pld.window(signal_buf, [MESH_EPOCHS, MESH_SIGNAL_WIDTH], dtype=pl.INT32)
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
        reduced[T:] = 0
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
