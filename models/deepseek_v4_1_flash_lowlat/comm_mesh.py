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

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import pypto.language as pl
import pypto.language.distributed as pld

from .config import FLASH, T_PAD, TP_SIZE, D, T
from .hc import (
    HC_COL_TILE, HC_PARTIAL_STRIDE, NORM_EPS, ZERO_INV_RMS, golden_hc_head_norm, golden_hc_post,
    hc_norm_quant_from_collapsed, hc_post_tile_collapse,
)
from .quant import _quantize_mxfp8_activation, golden_mx_a_codes

HC_MULT = FLASH.hc_mult
MESH_WINDOW_ROWS = 2 * TP_SIZE * T_PAD
MESH_SIGNAL_STEP = 1
MESH_CHUNK_COLS = 2560
MESH_ROW_GROUPS = 3
MESH_REDUCE_TILE = 128


@pl.jit.inline(auto_scope=False)
def _mesh_publish_worker(partial: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor,
                         rank: pl.Scalar[pl.INT32], lane: pl.Scalar[pl.INDEX], rows: pl.constexpr,
                         worker: pl.Scalar[pl.INDEX]):
    if worker < TP_SIZE - 1:
        peer = worker
        if worker >= rank:
            peer = worker + 1
        my_row = lane + pl.cast(rank, pl.INDEX) * T_PAD
        pld.tensor.put(dst=window, peer=peer, src=partial, dst_offsets=[my_row, 0], src_offsets=[0, 0],
                       shape=[rows, D], chunk_rows=rows, chunk_cols=MESH_CHUNK_COLS)
        pld.system.notify(target=signal, peer=peer, offsets=[rank, 0], value=MESH_SIGNAL_STEP, op=pld.NotifyOp.AtomicAdd)


@pl.jit.inline(auto_scope=False)
def _mesh_wait(mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
    for src in pl.range(TP_SIZE):
        if src != rank:
            pld.system.wait(signal=mesh_signal, offsets=[src, 0], expected=epoch, cmp=pld.WaitCmp.Ge)


@pl.jit.inline(auto_scope=False)
def _mesh_sum(partial: pl.Tensor, window: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
              lane: pl.Scalar[pl.INDEX], t: pl.Scalar[pl.INDEX], d0: pl.Scalar[pl.INDEX], rows: pl.constexpr,
              width: pl.constexpr, valid_rows: pl.Scalar[pl.INDEX]):
    # Gather all rank strips together. The local rank never sends to itself.
    banks = pl.tensor.view(window, [2 * TP_SIZE, T_PAD, D])
    strips = pl.load(banks, [lane // T_PAD, t, d0], [TP_SIZE, rows, width], target_memory=pl.Mem.Vec)
    packed = pl.reshape(strips, [TP_SIZE * rows, width])
    local = pl.load(partial, [t, d0], [rows, width], target_memory=pl.Mem.Vec)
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
def all_reduce_mesh(partial_bf16: pl.Tensor, out_bf16: pl.Tensor, mesh_window: pld.DistributedTensor,
                    mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
                    epoch: pl.Scalar[pl.INT32], rows: pl.constexpr):
    lane = pl.cast((epoch - 1) % 2, pl.INDEX) * (TP_SIZE * T_PAD)
    with pl.spmd(
        D // MESH_REDUCE_TILE, name_hint="mesh_reduce", sync_start=True, calendar_port="fused_peer_exchange",
        allow_early_resolve=True,
    ) as completed:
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


@pl.jit.inline(auto_scope=False)
def all_reduce_mesh_hc_post_collapse(
    partial_bf16: pl.Tensor, residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, output: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32], rows: pl.constexpr, pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor,
    active_only: pl.constexpr, collapse: pl.constexpr = True,
):
    lane = pl.cast((epoch - 1) % 2, pl.INDEX) * (TP_SIZE * T_PAD)
    residual_rows = pl.reshape(residual, [T_PAD * HC_MULT, D])
    comb = pl.reshape(residual_mix, [T_PAD, HC_MULT * HC_MULT])
    output_rows = pl.reshape(output, [T_PAD * HC_MULT, D])
    row_groups = pl.min(MESH_ROW_GROUPS, rows)
    group_rows = (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS
    strips = D // HC_COL_TILE
    with pl.spmd(
        strips * row_groups, name_hint="mesh_reduce_hc_post", sync_start=True, calendar_port="fused_peer_exchange",
        allow_early_resolve=True,
    ) as completed:
        worker = pl.tile.get_block_idx()
        _mesh_publish_worker(partial_bf16, mesh_window, mesh_signal, rank, lane, rows, worker)
        _mesh_wait(mesh_signal, rank, epoch)
        group = worker // strips
        d0 = worker % strips * HC_COL_TILE
        start = group * group_rows
        count = group_rows
        if rows % MESH_ROW_GROUPS != 0:
            count = pl.max(0, pl.min(group_rows, rows - start))
        if count > 0:
            reduced = _mesh_sum(partial_bf16, mesh_window, rank, lane, start, d0,
                                (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE, count)
            # Register offsets use the physical stride. Only valid rows are consumed.
            reduced = pl.set_validshape(reduced, group_rows, HC_COL_TILE)
            for local in pl.range(count):
                hc_post_tile_collapse(
                    reduced, local, residual_rows, post_mix, comb, pre_mix, collapsed, sq_partials, collapse,
                    output_rows, start + local, d0, (rows + MESH_ROW_GROUPS - 1) // MESH_ROW_GROUPS, HC_COL_TILE,
                )
        if not active_only:
            zero = pl.tile.full([1, HC_COL_TILE], dtype=pl.BF16, value=0.0)
            for t in pl.range(rows + group, T_PAD, row_groups):
                hc_post_tile_collapse(
                    zero, 0, residual_rows, post_mix, comb, pre_mix, collapsed, sq_partials, False,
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
