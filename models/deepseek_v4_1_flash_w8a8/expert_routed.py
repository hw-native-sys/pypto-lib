# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1 routed expert compute with distributed scatter."""

import argparse
import json
from pathlib import Path
import sys

import pypto.language as pl
import pypto.language.distributed as pld
import torch
import torch.nn.functional as F

from config import (
    EP_SIZE, N_LOCAL_EXPERTS, PACKED_ROUTED_WEIGHTS, ROUTE_T_DYN, ROUTED_WEIGHT_DTYPE, TP_SIZE, FLASH as M,
)
from gemm import EXPERT_K_TILE, EXPERT_N_TILE, expert_down, expert_swiglu, gemm_int8_tiled_nz, golden_dynamic_int8
from quant import VEC_M_TILE, _checkpoint_codes, _prefill_quant_params

D = M.hidden_size
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit
GROUPED_I4_ROW_TILE = 1024

PREFILL_GATE_UP_N_TILE = 128
PREFILL_GATE_UP_K_TILE = 512
PREFILL_ACT_TILE = 256
PREFILL_QUANT_TILE = 768
PREFILL_DOWN_N_TILE = 256
PREFILL_DOWN_K_TILE = 256
PREFILL_DOWN_ACT_TILE = 512
PREFILL_ROW_TILE = 16
PREFILL_FUSED_MAX_ROWS = 128
PREFILL_WIDE_GATE_N_TILE = 256
PREFILL_WIDE_GATE_K_TILE = 256
PREFILL_WIDE_DOWN_N_TILE = 128
PREFILL_WIDE_DOWN_K_TILE = 256
PREFILL_WIDE_GATE_CHUNK_TILE = 2048
PREFILL_WIDE_ACT_TILE = 768


@pl.jit.inline(auto_scope=False)
def hot_expert_tile_offsets(
    block: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    columns: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    col_tile: pl.constexpr,
    group_rows: pl.constexpr,
):
    """Schedule neighbouring Cube row tiles together on the same weight panel."""
    first = block // (group_rows * columns) * group_rows
    height = pl.min(group_rows, (rows + row_tile - 1) // row_tile - first)
    within = block % (group_rows * columns)
    return (first + within % height) * row_tile, within // height * col_tile


@pl.jit.inline(auto_scope=False)
def pack_expert_nz_panels(
    weight: pl.Tensor,
    second_weight: pl.Tensor,
    projections: pl.constexpr,
    output_width: pl.constexpr,
    input_width: pl.constexpr,
    n_tile: pl.constexpr,
    k_stage: pl.constexpr,
    copy_k: pl.constexpr,
):
    """Pack a projection, or consecutive gate/up projections, for all row chunks."""
    k_panels = input_width // k_stage
    panel_count = projections * output_width // n_tile * k_panels
    panels = pl.create_tensor([panel_count, k_stage, n_tile], dtype=pl.INT8, layout=pl.NZ)
    # A3 can load INT8 NZ into L1. Write its physical [N/32, K, 32] order
    # through the supported whole-allocation flatten, one 32-byte C0 at a time.
    flat = pl.reshape(panels, [projections * output_width * input_width])
    storage = pl.reshape(flat, [projections * output_width * input_width // 32, 32])
    k_copies = input_width // copy_k
    copies = output_width // 32 * k_copies
    workers = pl.min(copies, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_expert_pack_nz"):
        worker = pl.tile.get_block_idx()
        for job in pl.range(worker, copies, workers):
            column_block = job // k_copies
            k = job % k_copies * copy_k
            panel = column_block // (n_tile // 32) * k_panels + k // k_stage
            column_in_panel = column_block % (n_tile // 32)
            first = (panel * (n_tile // 32) + column_in_panel) * k_stage + k % k_stage
            values = pl.load(weight, [column_block * 32, k], [32, copy_k])
            pl.store(pl.tile.transpose(values, 0, 1), [first, 0], storage)
            if projections == 2:
                up = pl.load(second_weight, [column_block * 32, k], [32, copy_k])
                pl.store(pl.tile.transpose(up, 0, 1), [output_width * input_width // 32 + first, 0], storage)
    return panels


@pl.jit.inline(auto_scope=False)
def expert_nz_product(
    source: pl.Tensor,
    panels: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    live: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_stage: pl.constexpr,
    k_dot: pl.constexpr,
):
    """Double-buffer GM-to-L1 panels and L1-to-Cube dot products independently."""
    acc = pl.create_tile([m_tile, n_tile], dtype=pl.INT32, target_memory=pl.Mem.Acc, compact=True)
    for k in pl.pipeline(0, width, k_stage, stage=2):
        activation = pl.load(source, [row, k], [m_tile, k_stage], valid_shape=[live, k_stage],
                             target_memory=pl.Mem.Mat)
        index = col // n_tile * (width // k_stage) + k // k_stage
        weight = pl.load(panels, [index, 0, 0], [1, k_stage, n_tile], target_memory=pl.Mem.Mat)
        weight_l1 = pl.tile.reshape(weight, [k_stage, n_tile])
        for inner in pl.pipeline(0, k_stage, k_dot, stage=2):
            left = pl.tile.extract(activation, 0, inner, [m_tile, k_dot], target_memory=pl.Mem.Left)
            right = pl.tile.extract(weight_l1, inner, 0, [k_dot, n_tile], target_memory=pl.Mem.Right)
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=(k + inner == 0))
    return pl.set_validshape(acc, live, n_tile)



@pl.jit.inline(auto_scope=False)
def expert_nz_down(
    payload: pl.Tensor,
    activation_scale: pl.Tensor,
    panels: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    width: pl.constexpr,
    output_width: pl.constexpr,
    n_tile: pl.constexpr,
    k_stage: pl.constexpr,
    k_dot: pl.constexpr,
    row_tile: pl.constexpr,
):
    """Run the routed down projection from NZ panels and apply both scales."""
    columns = output_width // n_tile
    blocks = (count + row_tile - 1) // row_tile * columns
    workers = pl.max(1, pl.min(blocks, pl.system.available_cluster_count()))
    with pl.spmd(
        workers,
        name_hint="routed_down_nz",
        optimizations=[pl.cross_core_slot(slot_num=1)],
    ):
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, blocks, workers):
            row, col = hot_expert_tile_offsets(
                block, count, columns, row_tile, n_tile, 4,
            )
            live = pl.max(0, pl.min(row_tile, count - row))
            acc = expert_nz_product(
                payload, panels, row, live, col, width, row_tile, n_tile,
                k_stage, k_dot,
            )
            value = pl.cast(acc, pl.FP32)
            token_scale = pl.load(
                activation_scale, [row, 0], [row_tile, 1],
                valid_shape=[live, 1],
            )
            channel_scale = pl.load(weight_scale, [0, col], [1, n_tile])
            value = pl.row_expand_mul(value, token_scale)
            value = pl.col_expand_mul(value, channel_scale)
            value = pl.cast(value, pl.BF16, mode="rint")
            pl.store(pl.set_validshape(value, live, n_tile), [row, col], output)
    return output



@pl.jit.inline(auto_scope=False)
def _prefill_gate_up_nd(
    source: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w3: pl.Tensor,
    w13: pl.Tensor,
    tile_row_start: pl.Scalar[pl.INDEX],
    _valid_rows: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    _multi_tile: pl.constexpr,
):
    """Write the gate and up accumulators into the shared scratch."""
    column_tiles = 2 * MOE_INTER // n_tile
    gate_up_tiles = column_tiles
    gate_up_workers = pl.max(1, pl.min(gate_up_tiles, pl.system.available_cluster_count()))
    with pl.spmd(gate_up_workers,
                 name_hint="prefill_expert_gate_up") as mm_ready:
        gate_up_worker = pl.tile.get_block_idx()
        for block in pl.range(gate_up_worker, gate_up_tiles, gate_up_workers):
            live = row_tile
            col = block * n_tile
            acc_seed = pl.tile.create(
                [row_tile, n_tile], dtype=pl.INT32, target_memory=pl.Mem.Acc, compact=True,
            )
            acc = pl.set_validshape(acc_seed, live, n_tile)
            if col < MOE_INTER:
                for k in pl.pipeline(0, D, k_tile, stage=2):
                    source_tile = pl.load(
                        source, [tile_row_start, k], [row_tile, k_tile],
                        valid_shape=[live, k_tile],
                    )
                    weight_tile = pl.load(
                        routed_w1, [col, k], [n_tile, k_tile], target_memory=pl.Mem.Mat,
                    )
                    acc = pl.matmul_acc(
                        acc, source_tile, pl.tile.transpose_view(weight_tile), init_cond=(k == 0),
                    )
            else:
                up_col = col - MOE_INTER
                for k in pl.pipeline(0, D, k_tile, stage=2):
                    source_tile = pl.load(
                        source, [tile_row_start, k], [row_tile, k_tile],
                        valid_shape=[live, k_tile],
                    )
                    weight_tile = pl.load(
                        routed_w3, [up_col, k], [n_tile, k_tile], target_memory=pl.Mem.Mat,
                    )
                    acc = pl.matmul_acc(
                        acc, source_tile, pl.tile.transpose_view(weight_tile), init_cond=(k == 0),
                    )
            w13 = pl.store(acc, [0, col], w13)
    return mm_ready


@pl.jit.inline(auto_scope=False)
def _prefill_gate_up_staged(
    source: pl.Tensor,
    routed_w1: pl.Tensor,
    w13: pl.Tensor,
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Write the gate and up accumulators into the shared scratch."""
    column_tiles = 2 * MOE_INTER // n_tile
    padded_rows = pl.tensor.dim(source, 0)
    gate_up_tiles = (padded_rows + row_tile - 1) // row_tile * column_tiles
    gate_up_workers = pl.max(1, pl.min(gate_up_tiles, pl.system.available_cluster_count()))
    with pl.spmd(gate_up_workers,
                 name_hint="prefill_expert_gate_up") as mm_ready:
        gate_up_worker = pl.tile.get_block_idx()
        for block in pl.range(gate_up_worker, gate_up_tiles, gate_up_workers):
            # The packed tensor contains both projections in gate-then-up order.
            row, col = hot_expert_tile_offsets(
                block, padded_rows, column_tiles, row_tile, n_tile, 8,
            )
            live = pl.min(row_tile, padded_rows - row)
            acc = expert_nz_product(
                source, routed_w1, row, live, col, D, row_tile, n_tile, k_tile, 128,
            )
            pl.store(acc, [row, col], w13)
    return mm_ready


@pl.jit.inline(auto_scope=False)
def _prefill_gate_up_nz(
    source: pl.Tensor,
    routed_w1: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w3: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    w13: pl.Tensor,
    tile_row_start: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    multi_tile: pl.constexpr,
):
    """Write the gate and up accumulators into the shared scratch."""
    column_tiles = 2 * MOE_INTER // n_tile
    gate_up_tiles = column_tiles
    if multi_tile:
        gate_up_tiles = (valid_rows + row_tile - 1) // row_tile * column_tiles
    gate_up_workers = pl.max(1, pl.min(gate_up_tiles, pl.system.available_cluster_count()))
    with pl.spmd(gate_up_workers,
                 name_hint="prefill_expert_gate_up") as mm_ready:
        gate_up_worker = pl.tile.get_block_idx()
        row_blocks = 1
        if multi_tile:
            row_blocks = (valid_rows + row_tile - 1) // row_tile
        for projection in pl.range(0, 2):
            for projection_panel in pl.range(0, MOE_INTER // n_tile):
                matrix_col = projection_panel * n_tile
                col = projection * MOE_INTER + matrix_col
                index = projection * (MOE_INTER // n_tile) + projection_panel
                first_row = (gate_up_worker + gate_up_workers - (index * row_blocks) % gate_up_workers) % gate_up_workers
                for block in pl.range(first_row, row_blocks, gate_up_workers):
                    row = block * row_tile
                    live = row_tile
                    if multi_tile:
                        live = pl.min(row_tile, valid_rows - row)
                    acc_seed = pl.tile.create(
                        [row_tile, n_tile],
                        dtype=pl.INT32,
                        target_memory=pl.MemorySpace.Acc,
                        compact=True,
                    )
                    acc = pl.set_validshape(acc_seed, live, n_tile)
                    if projection == 0:
                        for k in pl.pipeline(0, D, k_tile, stage=2):
                            source_tile = pl.load(
                                source, [tile_row_start + row, k], [row_tile, k_tile], valid_shape=[live, k_tile],
                            )
                            weight_tile = pl.load(
                                routed_w1, [k, matrix_col], [k_tile, n_tile],
                                target_memory=pl.MemorySpace.Mat,
                            )
                            acc = pl.matmul_acc(
                                acc, source_tile, weight_tile, init_cond=(k == 0),
                            )
                    else:
                        for k in pl.pipeline(0, D, k_tile, stage=2):
                            source_tile = pl.load(
                                source, [tile_row_start + row, k], [row_tile, k_tile], valid_shape=[live, k_tile],
                            )
                            weight_tile = pl.load(
                                routed_w3, [k, matrix_col], [k_tile, n_tile],
                                target_memory=pl.MemorySpace.Mat,
                            )
                            acc = pl.matmul_acc(
                                acc, source_tile, weight_tile, init_cond=(k == 0),
                            )
                    w13 = pl.store(acc, [row, col], w13)
    return mm_ready


@pl.jit.inline(auto_scope=False)
def _prefill_quantize_swiglu(
    source_scale: pl.Tensor,
    route: pl.Tensor,
    routed_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32],
    routed_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32],
    payload: pl.Tensor,
    scale: pl.Tensor,
    w13: pl.Tensor,
    tile_row_start: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    mm_ready: pl.Scalar[pl.TASK_ID],
    row_tile: pl.constexpr,
    weighted: pl.constexpr,
    multi_tile: pl.constexpr,
    act_tile: pl.constexpr,
    consecutive_rows: pl.constexpr,
):
    """Round and quantize the weighted activation from either Cube projection."""
    gate_quant_tiles = row_tile // VEC_M_TILE
    if multi_tile:
        gate_quant_tiles = (valid_rows + VEC_M_TILE - 1) // VEC_M_TILE
    gate_quant_workers = pl.max(1, pl.min(gate_quant_tiles, pl.system.available_aiv_count()))
    with pl.spmd(gate_quant_workers,
                 name_hint="prefill_expert_gate_up_quant", deps=[mm_ready]):
        gate_quant_worker = pl.tile.get_block_idx()
        first, limit, stride = gate_quant_worker, gate_quant_tiles, gate_quant_workers
        if consecutive_rows:
            # Consecutive rows let each vector core stream the wide gate/up scratch.
            first = gate_quant_worker * gate_quant_tiles // gate_quant_workers
            limit = (gate_quant_worker + 1) * gate_quant_tiles // gate_quant_workers
            stride = 1
        for gate_quant_tile in pl.range(first, limit, stride):
            row = gate_quant_tile * VEC_M_TILE
            valid = pl.max(0, pl.min(VEC_M_TILE, valid_rows - row))
            x_scale = pl.load(source_scale, [tile_row_start + row, 0], [VEC_M_TILE, 1])
            if weighted:
                route_row = pl.load(route, [0, tile_row_start + row], [1, VEC_M_TILE])
                route_weight = pl.reshape(route_row, [VEC_M_TILE, 1])
            cached = pl.create_tile([VEC_M_TILE, MOE_INTER], dtype=pl.BF16)
            row_amax = pl.tile.full([1, VEC_M_TILE], dtype=pl.FP32, value=1e-30)
            row_max_scratch = pl.create_tile([VEC_M_TILE, act_tile], dtype=pl.FP32)
            for inter in pl.range(0, MOE_INTER, act_tile):
                gate_i32 = pl.load(w13, [row, inter], [VEC_M_TILE, act_tile])
                up_i32 = pl.load(w13, [row, MOE_INTER + inter], [VEC_M_TILE, act_tile])
                gate_scale = pl.load(routed_w1_scale, [0, inter], [1, act_tile])
                up_scale = pl.load(routed_w3_scale, [0, inter], [1, act_tile])
                gate_fp32 = pl.cast(gate_i32, pl.FP32)
                gate_fp32 = pl.row_expand_mul(gate_fp32, x_scale)
                gate_fp32 = pl.col_expand_mul(gate_fp32, gate_scale)
                up_fp32 = pl.cast(up_i32, pl.FP32)
                up_fp32 = pl.row_expand_mul(up_fp32, x_scale)
                up_fp32 = pl.col_expand_mul(up_fp32, up_scale)
                gate_bf16 = pl.cast(gate_fp32, pl.BF16, mode="rint")
                gate_value = pl.minimum(pl.cast(gate_bf16, pl.FP32), SWIGLU_LIMIT)
                up_bf16 = pl.cast(up_fp32, pl.BF16, mode="rint")
                up_value = pl.maximum(pl.cast(up_bf16, pl.FP32), -SWIGLU_LIMIT)
                up_value = pl.minimum(up_value, SWIGLU_LIMIT)
                neg_gate = pl.neg(gate_value)
                sigmoid = pl.recip(pl.add(pl.exp(neg_gate), 1.0))
                silu = pl.mul(gate_value, sigmoid)
                value = pl.mul(silu, up_value)
                if weighted:
                    value = pl.row_expand_mul(value, route_weight)
                value_bf16 = pl.cast(value, pl.BF16, mode="rint")
                cached[:, inter : inter + act_tile] = value_bf16
                magnitude = pl.abs(pl.cast(value_bf16, pl.FP32))
                panel_max = pl.row_max(magnitude, tmp_tile=row_max_scratch)
                row_amax = pl.maximum(row_amax, pl.reshape(panel_max, [1, VEC_M_TILE]))
            factor, inverse = _prefill_quant_params(pl.reshape(row_amax, [VEC_M_TILE, 1]))
            pl.store(pl.set_validshape(factor, valid, 1), [tile_row_start + row, 0], scale)
            for inter in pl.range(0, MOE_INTER, PREFILL_QUANT_TILE):
                panel = pl.tile.slice(cached, [VEC_M_TILE, PREFILL_QUANT_TILE], [0, inter])
                quant_value = pl.row_expand_mul(pl.cast(panel, pl.FP32), inverse)
                integer = pl.cast(quant_value, pl.INT16, mode="rint")
                exact_fp16 = pl.cast(integer, pl.FP16, mode="rint")
                codes = pl.cast(exact_fp16, pl.INT8, mode="trunc")
                pl.store(pl.set_validshape(codes, valid, PREFILL_QUANT_TILE), [tile_row_start + row, inter], payload)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _prefill_down_nd(
    payload: pl.Tensor,
    weight: pl.Tensor[[D, MOE_INTER], pl.INT8],
    y_i32: pl.Tensor,
    tile_row_start: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
):
    """Write the INT32 down projection into the shared scratch."""
    down_tiles = D // PREFILL_DOWN_N_TILE
    down_workers = pl.max(1, pl.min(down_tiles, pl.system.available_cluster_count()))
    with pl.spmd(down_workers,
                 name_hint="prefill_expert_down", allow_early_resolve=True) as down_tid:
        down_worker = pl.tile.get_block_idx()
        for down_tile in pl.range(down_worker, down_tiles, down_workers):
            d_base = down_tile * PREFILL_DOWN_N_TILE
            y_seed = pl.tile.create(
                [row_tile, PREFILL_DOWN_N_TILE],
                dtype=pl.INT32,
                target_memory=pl.MemorySpace.Acc,
                compact=True,
            )
            y_acc = pl.set_validshape(y_seed, row_tile, PREFILL_DOWN_N_TILE)
            for k in pl.pipeline(0, MOE_INTER, PREFILL_DOWN_K_TILE, stage=2):
                h_tile = pl.load(
                    payload, [tile_row_start, k], [row_tile, PREFILL_DOWN_K_TILE],
                )
                w_tile = pl.load(
                    weight, [d_base, k], [PREFILL_DOWN_N_TILE, PREFILL_DOWN_K_TILE],
                    target_memory=pl.MemorySpace.Mat,
                )
                y_acc = pl.matmul_acc(
                    y_acc, h_tile, pl.tile.transpose_view(w_tile), init_cond=(k == 0),
                )
            y_i32 = pl.store(y_acc, [0, d_base], y_i32)
    return down_tid


@pl.jit.inline(auto_scope=False)
def _prefill_down_nz(
    payload: pl.Tensor,
    weight: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    y_i32: pl.Tensor,
    tile_row_start: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
):
    """Write the INT32 down projection into the shared scratch."""
    down_tiles = D // PREFILL_DOWN_N_TILE
    down_workers = pl.max(1, pl.min(down_tiles, pl.system.available_cluster_count()))
    with pl.spmd(down_workers,
                 name_hint="prefill_expert_down", allow_early_resolve=True) as down_tid:
        down_worker = pl.tile.get_block_idx()
        for down_tile in pl.range(0, down_tiles):
            if down_tile % down_workers == down_worker:
                d_base = down_tile * PREFILL_DOWN_N_TILE
                y_seed = pl.tile.create(
                    [row_tile, PREFILL_DOWN_N_TILE],
                    dtype=pl.INT32,
                    target_memory=pl.MemorySpace.Acc,
                    compact=True,
                )
                y_acc = pl.set_validshape(y_seed, row_tile, PREFILL_DOWN_N_TILE)
                for k in pl.pipeline(0, MOE_INTER, PREFILL_DOWN_K_TILE, stage=2):
                    h_tile = pl.load(
                        payload, [tile_row_start, k], [row_tile, PREFILL_DOWN_K_TILE],
                    )
                    w_tile = pl.load(
                        weight, [k, d_base], [PREFILL_DOWN_K_TILE, PREFILL_DOWN_N_TILE],
                        target_memory=pl.MemorySpace.Mat,
                    )
                    y_acc = pl.matmul_acc(
                        y_acc, h_tile, w_tile, init_cond=(k == 0),
                    )
                y_i32 = pl.store(y_acc, [0, d_base], y_i32)
    return down_tid


@pl.jit.inline(auto_scope=False)
def _prefill_scale_down(
    y_i32: pl.Tensor,
    activation_scale: pl.Tensor,
    weight_scale: pl.Tensor[[1, D], pl.FP32],
    output: pl.Tensor,
    tile_row_start: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    down_tid: pl.Scalar[pl.TASK_ID],
    row_tile: pl.constexpr,
):
    blocks = D // PREFILL_DOWN_ACT_TILE
    down_scale_tiles = row_tile // PREFILL_ROW_TILE * blocks
    down_scale_workers = pl.max(1, pl.min(down_scale_tiles, pl.system.available_aiv_count()))
    with pl.spmd(down_scale_workers,
                 name_hint="prefill_expert_down_scale", deps=[down_tid]):
        down_scale_worker = pl.tile.get_block_idx()
        for block in pl.range(down_scale_worker, down_scale_tiles, down_scale_workers):
            row = block // blocks * PREFILL_ROW_TILE
            d_base = block % blocks * PREFILL_DOWN_ACT_TILE
            valid = pl.max(0, pl.min(PREFILL_ROW_TILE, valid_rows - row))
            value = pl.cast(
                pl.load(
                    y_i32, [row, d_base], [PREFILL_ROW_TILE, PREFILL_DOWN_ACT_TILE],
                ),
                pl.FP32,
            )
            value = pl.row_expand_mul(
                value,
                pl.load(
                    activation_scale, [tile_row_start + row, 0], [PREFILL_ROW_TILE, 1],
                    valid_shape=[valid, 1],
                ),
            )
            value = pl.col_expand_mul(
                value,
                pl.load(weight_scale, [0, d_base], [1, PREFILL_DOWN_ACT_TILE]),
            )
            value = pl.cast(value, pl.BF16, mode="rint")
            pl.store(
                pl.set_validshape(value, valid, PREFILL_DOWN_ACT_TILE),
                [tile_row_start + row, d_base], output,
            )
    return output


# Dynamic shape variables.
EXPERT_ROWS_DYN = pl.dynamic("A3_EXPERT_ROWS_DYN")

# tiling
PREFILL_ROUTED_DOWN_ROW_TILE = 128
PREFILL_ROUTED_GATE_ROW_TILE = 128
PREFILL_ROUTED_GATE_N_TILE = 64
PREFILL_PAIRED_MAX_ROWS = 192
PREFILL_PAIRED_TAIL = PREFILL_PAIRED_MAX_ROWS - PREFILL_FUSED_MAX_ROWS
PREFILL_WIDE_GATE_MIN_ROWS = 768
PREFILL_NZ_WIDE_GATE_MIN_ROWS = 4096


@pl.jit.inline(auto_scope=False)
def _wide_gate_staged(source: pl.Tensor, w1: pl.Tensor, w3: pl.Tensor, accum: pl.Tensor, count: pl.Scalar[pl.INT32]):
    return _prefill_gate_up_staged(
        source, w1, accum, PREFILL_FUSED_MAX_ROWS, PREFILL_WIDE_GATE_N_TILE, PREFILL_WIDE_GATE_K_TILE,
    )


@pl.jit.inline(auto_scope=False)
def _wide_gate_nz(source: pl.Tensor, w1: pl.Tensor, w3: pl.Tensor, accum: pl.Tensor, count: pl.Scalar[pl.INT32]):
    return _prefill_gate_up_nz(
        source, w1, w3, accum, 0, count, PREFILL_FUSED_MAX_ROWS,
        PREFILL_WIDE_GATE_N_TILE, PREFILL_WIDE_GATE_K_TILE, True,
    )


@pl.jit.inline(auto_scope=False)
def _wide_down_staged(
    payload: pl.Tensor, scale: pl.Tensor, weight: pl.Tensor, weight_scale: pl.Tensor,
    output: pl.Tensor, count: pl.Scalar[pl.INT32],
):
    expert_nz_down(
        payload, scale, weight, weight_scale, output, count,
        MOE_INTER, D, PREFILL_WIDE_DOWN_N_TILE, PREFILL_WIDE_DOWN_K_TILE, 128, PREFILL_ROUTED_DOWN_ROW_TILE,
    )


@pl.jit.inline(auto_scope=False)
def _wide_down_nz(
    payload: pl.Tensor, scale: pl.Tensor, weight: pl.Tensor, weight_scale: pl.Tensor,
    output: pl.Tensor, count: pl.Scalar[pl.INT32],
):
    gemm_int8_tiled_nz(
        payload, scale, weight, weight_scale, output, count, MOE_INTER, D,
        "routed_down", 128, 256, PREFILL_ROUTED_DOWN_ROW_TILE,
    )


def _make_expert_routed_compute(packed_weights):
    """Build one scheduler for each weight layout, binding its Cube projections."""
    project_gate_up = _prefill_gate_up_nz if packed_weights else _prefill_gate_up_nd
    project_down = _prefill_down_nz if packed_weights else _prefill_down_nd
    project_wide_gate_up = _wide_gate_nz if packed_weights else _wide_gate_staged
    project_wide_down = _wide_down_nz if packed_weights else _wide_down_staged
    consecutive_rows = not packed_weights
    output_major = not packed_weights
    wide_act_tile = PREFILL_ACT_TILE if packed_weights else PREFILL_WIDE_ACT_TILE
    wide_min_rows = PREFILL_NZ_WIDE_GATE_MIN_ROWS if packed_weights else PREFILL_WIDE_GATE_MIN_ROWS
    has_small_tile = packed_weights or TP_SIZE != 1
    paired_tail = PREFILL_PAIRED_TAIL if has_small_tile else PREFILL_FUSED_MAX_ROWS

    @pl.jit.inline(auto_scope=False)
    def _prefill_expert_single_tile(
        source: pl.Tensor,
        source_scale: pl.Tensor,
        route_weights: pl.Tensor,
        w1: pl.Tensor,
        scale1: pl.Tensor,
        w3: pl.Tensor,
        scale3: pl.Tensor,
        w2: pl.Tensor,
        scale2: pl.Tensor,
        output: pl.Tensor,
        valid_rows: pl.Scalar[pl.INDEX],
        row_tile: pl.constexpr,
        weighted: pl.constexpr,
    ):
        """Project and quantize a Prefill expert with one aligned row tile."""
        hidden = pl.create_tensor([row_tile, MOE_INTER], dtype=pl.INT8)
        # The payload and the scale are written by the same tile task.
        hidden_scale = pl.create_tensor([row_tile, 1], dtype=pl.FP32, manual_dep=True)
        w13 = pl.create_tensor([row_tile, 2 * MOE_INTER], dtype=pl.INT32)
        gate_tid = project_gate_up(
            source, w1, w3, w13, 0, valid_rows, row_tile, PREFILL_GATE_UP_N_TILE, PREFILL_GATE_UP_K_TILE, False,
        )
        _prefill_quantize_swiglu(
            source_scale, route_weights, scale1, scale3, hidden, hidden_scale, w13,
            0, valid_rows, gate_tid, row_tile, weighted, False, PREFILL_ACT_TILE, False,
        )
        y_i32 = pl.create_tensor([row_tile, D], dtype=pl.INT32)
        down_tid = project_down(hidden, w2, y_i32, 0, row_tile)
        return _prefill_scale_down(y_i32, hidden_scale, scale2, output, 0, valid_rows, down_tid, row_tile)

    @pl.jit.inline(auto_scope=False)
    def prefill_wide_routed_activation(
        source: pl.Tensor,
        source_scale: pl.Tensor,
        route: pl.Tensor,
        w1: pl.Tensor,
        scale1: pl.Tensor,
        w3: pl.Tensor,
        scale3: pl.Tensor,
        count: pl.Scalar[pl.INT32],
    ):
        """Encode one bounded chunk of routed expert rows from its Cube INT32 results."""
        padded = (count + 15) // 16 * 16
        payload = pl.create_tensor([padded, MOE_INTER], dtype=pl.INT8)
        scales = pl.create_tensor([padded, 1], dtype=pl.FP32)
        w13 = pl.create_tensor([padded, 2 * MOE_INTER], dtype=pl.INT32)
        gate_tid = project_wide_gate_up(source, w1, w3, w13, count)
        _prefill_quantize_swiglu(
            source_scale, route, scale1, scale3, payload, scales, w13,
            0, count, gate_tid, PREFILL_FUSED_MAX_ROWS, True, True, wide_act_tile, consecutive_rows,
        )
        return payload, scales


    @pl.jit.inline(auto_scope=False)
    def prefill_expert_tile_dispatch(
        source: pl.Tensor,
        source_scale: pl.Tensor,
        route_weights: pl.Tensor,
        w1: pl.Tensor,
        scale1: pl.Tensor,
        w3: pl.Tensor,
        scale3: pl.Tensor,
        w2: pl.Tensor,
        scale2: pl.Tensor,
        output: pl.Tensor,
        count: pl.Scalar[pl.INT32],
        weighted: pl.constexpr,
        max_partial_rows: pl.constexpr,
    ):
        """Dispatch a full 128-row tile or a nonempty tail of at most max_partial_rows."""
        valid_rows = pl.cast(count, pl.INDEX)
        if count <= PREFILL_ROW_TILE:
            _prefill_expert_single_tile(
                source, source_scale, route_weights,
                w1, scale1, w3, scale3, w2, scale2,
                output, valid_rows, PREFILL_ROW_TILE, weighted,
            )
        elif count <= 32:
            _prefill_expert_single_tile(
                source, source_scale, route_weights,
                w1, scale1, w3, scale3, w2, scale2,
                output, valid_rows, 32, weighted,
            )
        elif count <= 48:
            _prefill_expert_single_tile(
                source, source_scale, route_weights,
                w1, scale1, w3, scale3, w2, scale2,
                output, valid_rows, 48, weighted,
            )
        elif count <= 64:
            _prefill_expert_single_tile(
                source, source_scale, route_weights,
                w1, scale1, w3, scale3, w2, scale2,
                output, valid_rows, 64, weighted,
            )
        elif max_partial_rows > 64 and count <= 80:
            _prefill_expert_single_tile(
                source, source_scale, route_weights,
                w1, scale1, w3, scale3, w2, scale2,
                output, valid_rows, 80, weighted,
            )
        elif max_partial_rows > 80 and count <= 96:
            _prefill_expert_single_tile(
                source, source_scale, route_weights,
                w1, scale1, w3, scale3, w2, scale2,
                output, valid_rows, 96, weighted,
            )
        elif max_partial_rows > 96 and count <= 112:
            _prefill_expert_single_tile(
                source, source_scale, route_weights,
                w1, scale1, w3, scale3, w2, scale2,
                output, valid_rows, 112, weighted,
            )
        else:
            _prefill_expert_single_tile(
                source, source_scale, route_weights,
                w1, scale1, w3, scale3, w2, scale2,
                output, valid_rows, PREFILL_FUSED_MAX_ROWS, weighted,
            )
        return output


    @pl.jit.inline(auto_scope=False)
    def _prefill_wide_expert(
        source: pl.Tensor,
        source_scale: pl.Tensor,
        route: pl.Tensor,
        w1: pl.Tensor,
        scale1: pl.Tensor,
        w3: pl.Tensor,
        scale3: pl.Tensor,
        w2: pl.Tensor,
        scale2: pl.Tensor,
        output: pl.Tensor,
        count: pl.Scalar[pl.INT32],
    ):
        # Balance on Cube row tiles so a chunk boundary plus one row does not launch a separate chunk.
        chunks = (count + PREFILL_WIDE_GATE_CHUNK_TILE - 1) // PREFILL_WIDE_GATE_CHUNK_TILE
        tiles = (count + PREFILL_FUSED_MAX_ROWS - 1) // PREFILL_FUSED_MAX_ROWS
        for chunk in pl.parallel(chunks):
            begin = (chunk * tiles // chunks) * PREFILL_FUSED_MAX_ROWS
            end = pl.min(count, ((chunk + 1) * tiles // chunks) * PREFILL_FUSED_MAX_ROWS)
            live = end - begin
            padded = (live + 15) // 16 * 16
            chunk_x = pl.slice(source, [padded, D], [begin, 0])
            chunk_scale = pl.slice(source_scale, [padded, 1], [begin, 0])
            chunk_route = pl.slice(route, [1, padded], [0, begin])
            chunk_dest = pl.slice(output, [padded, D], [begin, 0])
            with pl.scope():
                payload, scale = prefill_wide_routed_activation(
                    chunk_x, chunk_scale, chunk_route, w1, scale1, w3, scale3, live,
                )
                project_wide_down(payload, scale, w2, scale2, chunk_dest, live)

    @pl.jit.inline(auto_scope=False)
    def run_wide_nd(
        source: pl.Tensor,
        source_scale: pl.Tensor,
        route: pl.Tensor,
        w1: pl.Tensor,
        scale1: pl.Tensor,
        w3: pl.Tensor,
        scale3: pl.Tensor,
        w2: pl.Tensor,
        scale2: pl.Tensor,
        output: pl.Tensor,
        count: pl.Scalar[pl.INT32],
    ):
        with pl.scope():
            gate_up_panels = pack_expert_nz_panels(
                w1, w3, 2, MOE_INTER, D, PREFILL_WIDE_GATE_N_TILE, PREFILL_WIDE_GATE_K_TILE, 256,
            )
            down_panels = pack_expert_nz_panels(
                w2, w2, 1, D, MOE_INTER, PREFILL_WIDE_DOWN_N_TILE, PREFILL_WIDE_DOWN_K_TILE, 256,
            )
            _prefill_wide_expert(
                source, source_scale, route, gate_up_panels, scale1, gate_up_panels, scale3,
                down_panels, scale2, output, count,
            )

    run_wide = _prefill_wide_expert if packed_weights else run_wide_nd

    up_k, up_n = (D, MOE_INTER) if packed_weights else (MOE_INTER, D)
    layout = pl.NZ if packed_weights else pl.ND

    @pl.jit.inline(auto_scope=False)
    def expert_routed_compute(
        source: pl.Tensor[[EXPERT_ROWS_DYN, D], pl.INT8],
        source_scale: pl.Tensor[[EXPERT_ROWS_DYN, 1], pl.FP32],
        route_weights: pl.Tensor[[1, EXPERT_ROWS_DYN], pl.FP32],
        w1: pl.Tensor[[up_k, up_n], pl.INT8, layout],
        scale1: pl.Tensor[[1, MOE_INTER], pl.FP32],
        w3: pl.Tensor[[up_k, up_n], pl.INT8, layout],
        scale3: pl.Tensor[[1, MOE_INTER], pl.FP32],
        w2: pl.Tensor[[up_n, up_k], pl.INT8, layout],
        scale2: pl.Tensor[[1, D], pl.FP32],
        output: pl.Tensor[[EXPERT_ROWS_DYN, D], pl.BF16],
        count: pl.Scalar[pl.INT32],
        prefill: pl.constexpr,
    ):
        """Apply a routed W8A8 expert with route weighting before hidden quantization."""
        # Packed NZ weights retain the column-first projection schedule and the
        # original large-expert crossover. ND stages weight panels for the wide path.
        if prefill and has_small_tile and count <= PREFILL_FUSED_MAX_ROWS:
            prefill_expert_tile_dispatch(
                source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
                output, count, True, PREFILL_FUSED_MAX_ROWS,
            )
        elif prefill and count <= PREFILL_PAIRED_MAX_ROWS:
            # Each tile owns whole rows through gate/up, quantization, and down.
            # Keep the smaller tail aligned for Cube and store only its live rows.
            for tile in pl.parallel((count + PREFILL_FUSED_MAX_ROWS - 1) // PREFILL_FUSED_MAX_ROWS):
                begin = tile * PREFILL_FUSED_MAX_ROWS
                live = pl.min(PREFILL_FUSED_MAX_ROWS, count - begin)
                padded = (live + 15) // 16 * 16
                prefill_expert_tile_dispatch(
                    pl.slice(source, [padded, D], [begin, 0]),
                    pl.slice(source_scale, [padded, 1], [begin, 0]),
                    pl.slice(route_weights, [1, padded], [0, begin]),
                    w1, scale1, w3, scale3, w2, scale2,
                    pl.slice(output, [padded, D], [begin, 0]), live, True,
                    paired_tail,
                )
        elif prefill and count >= wide_min_rows:
            run_wide(source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2, output, count)
        elif not prefill and TP_SIZE == 4 and count > 1 and count <= 16:
            _prefill_expert_single_tile(
                source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
                output, pl.cast(count, pl.INDEX), 16, True,
            )
        else:
            capacity = pl.max(16, (count + 15) // 16 * 16)
            hidden = pl.create_tensor([capacity, MOE_INTER], dtype=pl.BF16)
            expert_swiglu(
                source, source_scale, w1, scale1, w3, scale3, route_weights, hidden, count,
                D, MOE_INTER, EXPERT_N_TILE, EXPERT_K_TILE, SWIGLU_LIMIT, True, "routed_swiglu", output_major, prefill,
                PREFILL_ROUTED_GATE_ROW_TILE, PREFILL_ROUTED_GATE_N_TILE,
            )
            expert_down(
                hidden, w2, scale2, output, count, MOE_INTER, D, "routed_down", output_major, prefill, PREFILL_ROUTED_DOWN_ROW_TILE,
            )
        return output

    return expert_routed_compute


_expert_routed_nd = _make_expert_routed_compute(False)
_expert_routed_nz = _make_expert_routed_compute(True)
_target_expert = _expert_routed_nz if PACKED_ROUTED_WEIGHTS else _expert_routed_nd
_USE_I4_GROUPED_SCATTER = (ROUTED_WEIGHT_DTYPE == "I4") and bool(PACKED_ROUTED_WEIGHTS)
_W4_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"

if ROUTED_WEIGHT_DTYPE == "I4" or (__name__ == "__main__" and "--sim" not in sys.argv):
    from utils import cann_include_dirs

    _W4_INCLUDES = (_W4_KERNELS_DIR, *cann_include_dirs())

    @pl.jit.extern(
        core_type="aiv",
        source=_W4_KERNELS_DIR / "w4a8_grouped_split_x1_aiv.cpp",
        include_dirs=_W4_INCLUDES,
    )
    def w4a8_grouped_split_x1(
        recv_x: pl.Tensor,
        recv_count: pl.Tensor,
        x1_s4: pl.Out[pl.Tensor],
    ) -> None:
        ...

    @pl.jit.extern(
        core_type="aic",
        source=_W4_KERNELS_DIR / "w4a8_grouped_gate_up_aic.cpp",
        include_dirs=_W4_INCLUDES,
    )
    def w4a8_grouped_gate_up(
        x1_s4: pl.Tensor,
        w1: pl.Tensor,
        w3: pl.Tensor,
        recv_count: pl.Tensor,
        c13: pl.Out[pl.Tensor],
    ) -> None:
        ...

    @pl.jit.extern(
        core_type="aiv",
        source=_W4_KERNELS_DIR / "w4a8_grouped_swiglu_quant_aiv.cpp",
        include_dirs=_W4_INCLUDES,
    )
    def w4a8_grouped_swiglu_quant(
        c13: pl.Tensor,
        w1: pl.Tensor,
        w3: pl.Tensor,
        scale1: pl.Tensor,
        scale3: pl.Tensor,
        row_scale: pl.Tensor,
        route_w: pl.Tensor,
        recv_count: pl.Tensor,
        x2_s4: pl.Out[pl.Tensor],
        x2_scale: pl.Out[pl.Tensor],
    ) -> None:
        ...

    @pl.jit.extern(
        core_type="aic",
        source=_W4_KERNELS_DIR / "w4a8_grouped_down_aic.cpp",
        include_dirs=_W4_INCLUDES,
    )
    def w4a8_grouped_down(
        x2_s4: pl.Tensor,
        w2: pl.Tensor,
        recv_count: pl.Tensor,
        c2: pl.Out[pl.Tensor],
    ) -> None:
        ...

    @pl.jit.extern(
        core_type="aiv",
        source=_W4_KERNELS_DIR / "w4a8_grouped_down_dequant_aiv.cpp",
        include_dirs=_W4_INCLUDES,
    )
    def w4a8_grouped_down_dequant(
        c2: pl.Tensor,
        w2: pl.Tensor,
        scale2: pl.Tensor,
        x2_scale: pl.Tensor,
        recv_count: pl.Tensor,
        output: pl.Out[pl.Tensor],
    ) -> None:
        ...


@pl.jit.inline(auto_scope=False)
def _plan_w4a8_grouped_batches(
    recv_expert_count: pl.Tensor,
    batch_plans: pl.Tensor,
    num_batches: pl.Scalar[pl.INDEX],
    dep: pl.Scalar[pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    """Slice 24-expert (count, src_off) ranges into bounded 16-row-aligned batches."""
    batch_blocks = GROUPED_I4_ROW_TILE // 16
    with pl.spmd(1, deps=[dep], name_hint="w4a8_plan_batches") as planned:
        blk = pl.tile.get_block_idx()
        for b in pl.range(blk, num_batches, 1):
            b_blk0 = b * batch_blocks
            b_blk1 = (b + 1) * batch_blocks
            eb0 = pl.const(0, pl.INDEX)
            for expert in pl.range(local_experts):
                cnt = pl.cast(pl.read(recv_expert_count, [expert, 0]), pl.INDEX)
                src_off = pl.cast(pl.read(recv_expert_count, [expert, 1]), pl.INDEX)
                eb1 = eb0 + (cnt + 15) // 16
                lo = pl.max(eb0, b_blk0)
                hi = pl.min(eb1, b_blk1)
                if hi > lo:
                    r_start = (lo - eb0) * 16
                    r_end = pl.min((hi - eb0) * 16, cnt)
                    pl.write(batch_plans, [b, expert, 0], pl.cast(r_end - r_start, pl.INT32))
                    pl.write(batch_plans, [b, expert, 1], pl.cast(src_off + r_start, pl.INT32))
                else:
                    pl.write(batch_plans, [b, expert, 0], pl.const(0, pl.INT32))
                    pl.write(batch_plans, [b, expert, 1], pl.const(0, pl.INT32))
                eb0 = eb1
    return planned


@pl.jit.inline(auto_scope=False)
def _w4a8_grouped_batch_compute(
    recv_x: pl.Tensor,
    scales: pl.Tensor,
    recv_weights: pl.Tensor,
    batch_count: pl.Tensor,
    batch_padded: pl.Scalar[pl.INDEX],
    routed_w1: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_w3_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    output_batch: pl.Tensor,
    dep: pl.Scalar[pl.TASK_ID],
):
    """Execute the five W4A8 grouped AIC/AIV stages on one bounded row batch."""
    aiv_workers = pl.max(1, pl.min(batch_padded // 16, pl.system.available_aiv_count()))
    aic_workers = pl.system.available_cluster_count()

    x1_s4 = pl.create_tensor([2 * batch_padded, D // 2], dtype=pl.INT8)
    with pl.spmd(aiv_workers, deps=[dep], name_hint="w4a8_grouped_split_x1") as split_done:
        w4a8_grouped_split_x1(recv_x, batch_count, x1_s4)

    c13 = pl.create_tensor([2 * batch_padded, 2 * MOE_INTER], dtype=pl.INT32)
    with pl.spmd(aic_workers, deps=[split_done], name_hint="w4a8_grouped_gate_up") as mm1_done:
        w4a8_grouped_gate_up(x1_s4, routed_w1, routed_w3, batch_count, c13)

    x2_s4 = pl.create_tensor([2 * batch_padded, MOE_INTER // 2], dtype=pl.INT8)
    x2_scale = pl.create_tensor([batch_padded, 1], dtype=pl.FP32)
    with pl.spmd(aiv_workers, deps=[mm1_done], name_hint="w4a8_grouped_swiglu_quant") as sw_done:
        w4a8_grouped_swiglu_quant(
            c13,
            routed_w1, routed_w3,
            routed_w1_scale, routed_w3_scale,
            scales, recv_weights, batch_count,
            x2_s4, x2_scale,
        )

    c2 = pl.create_tensor([2 * batch_padded, D], dtype=pl.INT32)
    with pl.spmd(aic_workers, deps=[sw_done], name_hint="w4a8_grouped_down") as mm2_done:
        w4a8_grouped_down(x2_s4, routed_w2, batch_count, c2)

    with pl.spmd(aiv_workers, deps=[mm2_done], name_hint="w4a8_grouped_down_dequant") as dq_done:
        w4a8_grouped_down_dequant(c2, routed_w2, routed_w2_scale, x2_scale, batch_count, output_batch)
    return dq_done


@pl.jit.inline(auto_scope=False)
def _w4a8_grouped_batch_return(
    output_batch: pl.Tensor,
    batch_count: pl.Tensor,
    batch_padded: pl.Scalar[pl.INDEX],
    recv_route: pl.Tensor,
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    dep: pl.Scalar[pl.TASK_ID],
    prefill: pl.constexpr,
    routes_per_source: pl.constexpr,
    combine_arrived: pld.DistributedTensor,
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    route_signals: pl.Scalar[pl.BOOL],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    """Return one batch's compact BF16 expert outputs to distributed owners."""
    ret_workers = pl.max(1, pl.min(batch_padded, pl.system.available_aiv_count()))
    with pl.spmd(ret_workers, name_hint="w4a8_grouped_return", deps=[dep]) as returned:
        worker = pl.tile.get_block_idx()
        compact_off = pl.const(0, pl.INDEX)
        global_start = pl.const(0, pl.INDEX)
        for expert in pl.range(local_experts):
            count = pl.cast(pl.read(batch_count, [expert, 0]), pl.INDEX)
            if count > 0:
                src_off = pl.cast(pl.read(batch_count, [expert, 1]), pl.INDEX)
                rem = global_start % ret_workers
                first_row = (worker + ret_workers - rem) % ret_workers
                for row in pl.range(first_row, count, ret_workers):
                    address = pl.cast(pl.read(recv_route, [0, src_off + row]), pl.INDEX)
                    route = address % routes_per_source
                    source_rank = address // routes_per_source
                    pld.tensor.put(
                        dst=routed_output, peer=source_rank, src=output_batch,
                        dst_offsets=[route, 0], src_offsets=[compact_off + row, 0], shape=[1, D],
                    )
                    if not prefill and TP_SIZE == 1:
                        if route_signals and source_rank != my_rank:
                            pld.system.notify(
                                target=combine_arrived, peer=source_rank,
                                offsets=[my_rank, expert, 0], value=moe_epoch, op=pld.NotifyOp.Set,
                            )
                compact_off = compact_off + (count + 15) // 16 * 16
                global_start = global_start + count
    return returned


@pl.jit.inline(auto_scope=False)
def _w4a8_grouped_batch_local_store(
    output_batch: pl.Tensor,
    batch_count: pl.Tensor,
    batch_padded: pl.Scalar[pl.INDEX],
    recv_route: pl.Tensor,
    output: pl.Tensor,
    dep: pl.Scalar[pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    """Scatter one batch's compact BF16 expert outputs into a local L2 tensor."""
    ret_workers = pl.max(1, pl.min(batch_padded, pl.system.available_aiv_count()))
    with pl.spmd(ret_workers, name_hint="w4a8_grouped_local_store", deps=[dep]) as stored:
        worker = pl.tile.get_block_idx()
        compact_off = pl.const(0, pl.INDEX)
        global_start = pl.const(0, pl.INDEX)
        for expert in pl.range(local_experts):
            count = pl.cast(pl.read(batch_count, [expert, 0]), pl.INDEX)
            if count > 0:
                src_off = pl.cast(pl.read(batch_count, [expert, 1]), pl.INDEX)
                rem = global_start % ret_workers
                first_row = (worker + ret_workers - rem) % ret_workers
                for row in pl.range(first_row, count, ret_workers):
                    dst_row = pl.cast(pl.read(recv_route, [0, src_off + row]), pl.INDEX)
                    for col in pl.range(0, D, 1024):
                        panel = pl.load(output_batch, [compact_off + row, col], [1, 1024])
                        pl.store(panel, [dst_row, col], output)
                compact_off = compact_off + (count + 15) // 16 * 16
                global_start = global_start + count
    return stored


@pl.jit.inline(auto_scope=False)
def _expert_routed_i4_grouped_scatter(
    recv_x: pl.Tensor,
    recv_mx_scale: pl.Tensor,
    recv_weights: pl.Tensor,
    recv_expert_count: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_w3_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    recv_route: pl.Tensor,
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    input_ready: pl.Scalar[pl.TASK_ID],
    prefill: pl.constexpr,
    routes_per_source: pl.constexpr,
    recv_capacity: pl.constexpr,
    combine_arrived: pld.DistributedTensor,
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    route_signals: pl.Scalar[pl.BOOL],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    """Stream all 24 local W4A8 experts in bounded <=GROUPED_I4_ROW_TILE batches."""
    done = pl.array.create(1, pl.TASK_ID)
    done[0] = pl.system.task_dummy(deps=[input_ready])
    total_blocks = pl.const(0, pl.INDEX)
    for expert in pl.range(local_experts):
        c = pl.cast(pl.read(recv_expert_count, [expert, 0]), pl.INDEX)
        total_blocks = total_blocks + (c + 15) // 16
    if total_blocks > 0:
        scales = pl.reshape(recv_mx_scale, [recv_capacity, 1])
        batch_blocks = GROUPED_I4_ROW_TILE // 16
        if total_blocks <= batch_blocks:
            with pl.scope():
                total_padded = total_blocks * 16
                single_out = pl.create_tensor([total_padded, D], dtype=pl.BF16)
                single_dq = _w4a8_grouped_batch_compute(
                    recv_x, scales, recv_weights, recv_expert_count, total_padded,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    routed_w2, routed_w2_scale, single_out, input_ready,
                )
                done[0] = _w4a8_grouped_batch_return(
                    single_out, recv_expert_count, total_padded, recv_route, routed_output,
                    single_dq, prefill, routes_per_source,
                    combine_arrived, my_rank, moe_epoch, route_signals, local_experts=local_experts,
                )
        else:
            num_batches = (total_blocks + batch_blocks - 1) // batch_blocks
            batch_plans = pl.create_tensor([num_batches, local_experts, 2], dtype=pl.INT32)
            planned = _plan_w4a8_grouped_batches(
                recv_expert_count, batch_plans, num_batches, input_ready, local_experts=local_experts,
            )
            step_done = pl.array.create(1, pl.TASK_ID)
            step_done[0] = planned
            for b in pl.range(num_batches):
                with pl.scope():
                    b_blk0 = b * batch_blocks
                    b_blk1 = pl.min((b + 1) * batch_blocks, total_blocks)
                    b_padded = (b_blk1 - b_blk0) * 16
                    b_slice = pl.slice(batch_plans, [1, local_experts, 2], [b, 0, 0])
                    b_count = pl.reshape(b_slice, [local_experts, 2])
                    chunk_out = pl.create_tensor([b_padded, D], dtype=pl.BF16)
                    chunk_dq = _w4a8_grouped_batch_compute(
                        recv_x, scales, recv_weights, b_count, b_padded,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                        routed_w2, routed_w2_scale, chunk_out, step_done[0],
                    )
                    step_done[0] = _w4a8_grouped_batch_return(
                        chunk_out, b_count, b_padded, recv_route, routed_output,
                        chunk_dq, prefill, routes_per_source,
                        combine_arrived, my_rank, moe_epoch, route_signals, local_experts=local_experts,
                    )
            done[0] = step_done[0]
    return done[0]


@pl.jit.inline(auto_scope=False)
def _expert_routed_scatter_legacy(
    recv_x: pl.Tensor,
    recv_mx_scale: pl.Tensor,
    recv_weights: pl.Tensor,
    recv_expert_count: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_w3_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    recv_route: pl.Tensor,
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    input_ready: pl.Scalar[pl.TASK_ID],
    prefill: pl.constexpr,
    routes_per_source: pl.constexpr,
    recv_capacity: pl.constexpr,
    combine_arrived: pld.DistributedTensor,
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    route_signals: pl.Scalar[pl.BOOL],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    """Compute compact INT8 expert rows and return weighted outputs to their owners."""
    scales = pl.reshape(recv_mx_scale, [recv_capacity, 1])
    completion = pl.array.create(local_experts, pl.TASK_ID)
    for expert in pl.parallel(local_experts):
        completion[expert] = pl.system.task_dummy(deps=[input_ready])
        count = pl.read(recv_expert_count, [expert, 0])
        if count > 0:
            padded_count = (count + 15) // 16 * 16
            offset = pl.cast(pl.read(recv_expert_count, [expert, 1]), pl.INDEX)
            source = pl.slice(recv_x, [padded_count, D], [offset, 0])
            source_scale = pl.slice(scales, [padded_count, 1], [offset, 0])
            scale1 = pl.slice(routed_w1_scale, [1, MOE_INTER], [expert, 0])
            scale3 = pl.slice(routed_w3_scale, [1, MOE_INTER], [expert, 0])
            output = pl.create_tensor([padded_count, D], dtype=pl.BF16)
            scale2 = pl.slice(routed_w2_scale, [1, D], [expert, 0])
            route_weights = pl.slice(recv_weights, [1, padded_count], [0, offset])
            if local_experts == N_LOCAL_EXPERTS:
                _target_expert(
                    source, source_scale, route_weights,
                    routed_w1[expert], scale1, routed_w3[expert], scale3, routed_w2[expert], scale2,
                    output, count, prefill,
                )
            else:
                _expert_routed_nd(
                    source, source_scale, route_weights,
                    routed_w1[expert], scale1, routed_w3[expert], scale3, routed_w2[expert], scale2,
                    output, count, prefill,
                )
            workers = pl.min(pl.min(32, (count + 3) // 4), pl.system.available_aiv_count())
            with pl.spmd(workers, name_hint="routed_return") as returned:
                worker = pl.tile.get_block_idx()
                for row in pl.range(worker, count, workers):
                    address = pl.cast(pl.read(recv_route, [0, offset + row]), pl.INDEX)
                    route = address % routes_per_source
                    source_rank = address // routes_per_source
                    pld.tensor.put(
                        dst=routed_output, peer=source_rank, src=output,
                        dst_offsets=[route, 0], src_offsets=[row, 0], shape=[1, D],
                    )
                    if not prefill and TP_SIZE == 1:
                        # The gate selects each expert at most once per input
                        # row. This path has one input row per source rank.
                        if route_signals and source_rank != my_rank:
                            pld.system.notify(
                                target=combine_arrived, peer=source_rank,
                                offsets=[my_rank, expert, 0], value=moe_epoch, op=pld.NotifyOp.Set,
                            )
            completion[expert] = returned
    return pl.system.task_dummy(deps=[completion])


if _USE_I4_GROUPED_SCATTER:
    @pl.jit.inline(auto_scope=False)
    def expert_routed_scatter(
        recv_x: pl.Tensor,
        recv_mx_scale: pl.Tensor,
        recv_weights: pl.Tensor,
        recv_expert_count: pl.Tensor,
        routed_w1: pl.Tensor,
        routed_w1_scale: pl.Tensor,
        routed_w3: pl.Tensor,
        routed_w3_scale: pl.Tensor,
        routed_w2: pl.Tensor,
        routed_w2_scale: pl.Tensor,
        recv_route: pl.Tensor,
        routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
        input_ready: pl.Scalar[pl.TASK_ID],
        prefill: pl.constexpr,
        routes_per_source: pl.constexpr,
        recv_capacity: pl.constexpr,
        combine_arrived: pld.DistributedTensor,
        my_rank: pl.Scalar[pl.INT32],
        moe_epoch: pl.Scalar[pl.INT32],
        route_signals: pl.Scalar[pl.BOOL],
        local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    ):
        """Dispatch Target W4A8 Zn experts to grouped mad_s4 and Drafter W8A8 ND experts to legacy scatter."""
        done = pl.array.create(1, pl.TASK_ID)
        if local_experts == N_LOCAL_EXPERTS:
            done[0] = _expert_routed_i4_grouped_scatter(
                recv_x, recv_mx_scale, recv_weights, recv_expert_count,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale, recv_route, routed_output, input_ready,
                prefill, routes_per_source, recv_capacity,
                combine_arrived, my_rank, moe_epoch, route_signals,
                local_experts=local_experts,
            )
        else:
            done[0] = _expert_routed_scatter_legacy(
                recv_x, recv_mx_scale, recv_weights, recv_expert_count,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale, recv_route, routed_output, input_ready,
                prefill, routes_per_source, recv_capacity,
                combine_arrived, my_rank, moe_epoch, route_signals,
                local_experts=local_experts,
            )
        return done[0]
else:
    expert_routed_scatter = _expert_routed_scatter_legacy


GROUP_ROW_TILE = 16
# An expert receives at most one route from each of the two rows per source.
GROUPS_PER_EXPERT = (2 * EP_SIZE + GROUP_ROW_TILE - 1) // GROUP_ROW_TILE
MAX_GROUPS = N_LOCAL_EXPERTS * GROUPS_PER_EXPERT
GROUP_GATE_N_TILE = 128
GROUP_GATE_K_TILE = 512
GROUP_DOWN_N_TILE = 256
GROUP_DOWN_K_TILE = 256
VECTORS_PER_GROUP = GROUP_ROW_TILE // VEC_M_TILE


@pl.jit.inline(auto_scope=False)
def _plan_decode_groups(
    recv_count: pl.Tensor,
    plan: pl.Tensor,
    input_ready: pl.Scalar[pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    """Pack (expert, receive row offset, live rows) tiles for all four stages."""
    max_groups = local_experts * GROUPS_PER_EXPERT
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="routed_grouped_plan", deps=[input_ready]) as ready:
        group = pl.const(0, pl.INDEX)
        for expert in pl.range(local_experts):
            count = pl.cast(pl.read(recv_count, [expert, 0]), pl.INDEX)
            start = pl.cast(pl.read(recv_count, [expert, 1]), pl.INDEX)
            for row in pl.range(0, count, GROUP_ROW_TILE):
                pl.write(plan, [group, 0], pl.cast(expert, pl.INT32))
                pl.write(plan, [group, 1], pl.cast(start + row, pl.INT32))
                pl.write(plan, [group, 2], pl.cast(pl.min(GROUP_ROW_TILE, count - row), pl.INT32))
                group = group + 1
        pl.write(plan, [max_groups, 0], pl.cast(group, pl.INT32))
    return ready


@pl.jit.inline(auto_scope=False)
def _gate_up_nz(
    recv_x: pl.Tensor,
    w1: pl.Tensor,
    w3: pl.Tensor,
    plan: pl.Tensor,
    w13: pl.Tensor,
    planned: pl.Scalar[pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    max_groups = local_experts * GROUPS_PER_EXPERT
    panels = MOE_INTER // GROUP_GATE_N_TILE
    workers = pl.min(max_groups * panels, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_grouped_gate_up", deps=[planned]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [max_groups, 0]), pl.INDEX)
        for panel in pl.range(0, panels):
            col = panel * GROUP_GATE_N_TILE
            first_group = (worker + workers - (panel * groups) % workers) % workers
            for group in pl.range(first_group, groups, workers):
                expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
                start = pl.cast(pl.read(plan, [group, 1]), pl.INDEX)
                live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
                gate_seed = pl.tile.create([GROUP_ROW_TILE, GROUP_GATE_N_TILE], dtype=pl.INT32,
                                           target_memory=pl.MemorySpace.Acc, compact=True)
                up_seed = pl.tile.create([GROUP_ROW_TILE, GROUP_GATE_N_TILE], dtype=pl.INT32,
                                         target_memory=pl.MemorySpace.Acc, compact=True)
                gate = pl.set_validshape(gate_seed, live, GROUP_GATE_N_TILE)
                up = pl.set_validshape(up_seed, live, GROUP_GATE_N_TILE)
                for k in pl.pipeline(0, D, GROUP_GATE_K_TILE, stage=1):
                    x = pl.load(recv_x, [start, k], [GROUP_ROW_TILE, GROUP_GATE_K_TILE], valid_shape=[live, GROUP_GATE_K_TILE])
                    gate_w_pack = pl.load(w1, [pl.max(0, expert), k, pl.max(0, col)], [1, GROUP_GATE_K_TILE, GROUP_GATE_N_TILE],
                                          target_memory=pl.MemorySpace.Mat)
                    gate_w = pl.tile.reshape(gate_w_pack, [GROUP_GATE_K_TILE, GROUP_GATE_N_TILE])
                    up_w_pack = pl.load(w3, [pl.max(0, expert), k, pl.max(0, col)], [1, GROUP_GATE_K_TILE, GROUP_GATE_N_TILE],
                                          target_memory=pl.MemorySpace.Mat)
                    up_w = pl.tile.reshape(up_w_pack, [GROUP_GATE_K_TILE, GROUP_GATE_N_TILE])
                    gate = pl.matmul_acc(gate, x, gate_w, init_cond=(k == 0))
                    up = pl.matmul_acc(up, x, up_w, init_cond=(k == 0))
                w13 = pl.store(gate, [group * GROUP_ROW_TILE, col], w13)
                w13 = pl.store(up, [group * GROUP_ROW_TILE, MOE_INTER + col], w13)
    return ready


@pl.jit.inline(auto_scope=False)
def _gate_up_nd(
    recv_x: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w3: pl.Tensor,
    plan: pl.Tensor,
    w13: pl.Tensor,
    planned: pl.Scalar[pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    max_groups = local_experts * GROUPS_PER_EXPERT
    w1 = pl.reshape(routed_w1, [local_experts * MOE_INTER, D])
    w3 = pl.reshape(routed_w3, [local_experts * MOE_INTER, D])
    panels = MOE_INTER // GROUP_GATE_N_TILE
    workers = pl.min(max_groups * panels, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_grouped_gate_up", deps=[planned]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [max_groups, 0]), pl.INDEX)
        for index in pl.range(worker, groups * panels, workers):
            group = index // panels
            col = index % panels * GROUP_GATE_N_TILE
            expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
            start = pl.cast(pl.read(plan, [group, 1]), pl.INDEX)
            live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
            weight_row = expert * MOE_INTER + col
            gate_seed = pl.tile.create([GROUP_ROW_TILE, GROUP_GATE_N_TILE], dtype=pl.INT32,
                                       target_memory=pl.MemorySpace.Acc, compact=True)
            up_seed = pl.tile.create([GROUP_ROW_TILE, GROUP_GATE_N_TILE], dtype=pl.INT32,
                                     target_memory=pl.MemorySpace.Acc, compact=True)
            gate = pl.set_validshape(gate_seed, live, GROUP_GATE_N_TILE)
            up = pl.set_validshape(up_seed, live, GROUP_GATE_N_TILE)
            for k in pl.pipeline(0, D, GROUP_GATE_K_TILE, stage=1):
                x = pl.load(recv_x, [start, k], [GROUP_ROW_TILE, GROUP_GATE_K_TILE], valid_shape=[live, GROUP_GATE_K_TILE])
                gate_w = pl.load(w1, [weight_row, k], [GROUP_GATE_N_TILE, GROUP_GATE_K_TILE], target_memory=pl.MemorySpace.Mat)
                up_w = pl.load(w3, [weight_row, k], [GROUP_GATE_N_TILE, GROUP_GATE_K_TILE], target_memory=pl.MemorySpace.Mat)
                gate = pl.matmul_acc(gate, x, pl.tile.transpose_view(gate_w), init_cond=(k == 0))
                up = pl.matmul_acc(up, x, pl.tile.transpose_view(up_w), init_cond=(k == 0))
            w13 = pl.store(gate, [group * GROUP_ROW_TILE, col], w13)
            w13 = pl.store(up, [group * GROUP_ROW_TILE, MOE_INTER + col], w13)
    return ready


_gate_up = _gate_up_nz if PACKED_ROUTED_WEIGHTS else _gate_up_nd


@pl.jit.inline(auto_scope=False)
def _group_activation(
    source_scale: pl.Tensor,
    route: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w3_scale: pl.Tensor,
    plan: pl.Tensor,
    w13: pl.Tensor,
    payload: pl.Tensor,
    scale: pl.Tensor,
    gate_up_ready: pl.Scalar[pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    max_groups = local_experts * GROUPS_PER_EXPERT
    workers = pl.min(max_groups * VECTORS_PER_GROUP, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="routed_grouped_activation", deps=[gate_up_ready]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [max_groups, 0]), pl.INDEX)
        for index in pl.range(worker, groups * VECTORS_PER_GROUP, workers):
            group = index // VECTORS_PER_GROUP
            row = index % VECTORS_PER_GROUP * VEC_M_TILE
            rows = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
            if row < rows:
                expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
                start = pl.cast(pl.read(plan, [group, 1]), pl.INDEX)
                valid = pl.min(VEC_M_TILE, rows - row)
                scratch_row = group * GROUP_ROW_TILE + row
                x_scale = pl.load(source_scale, [start + row, 0], [VEC_M_TILE, 1])
                route_row = pl.load(route, [0, start + row], [1, VEC_M_TILE])
                route_weight = pl.reshape(route_row, [VEC_M_TILE, 1])
                cached = pl.create_tile([VEC_M_TILE, MOE_INTER], dtype=pl.BF16)
                row_amax = pl.tile.full([1, VEC_M_TILE], dtype=pl.FP32, value=1e-30)
                row_max_scratch = pl.create_tile([VEC_M_TILE, PREFILL_ACT_TILE], dtype=pl.FP32)
                for inter in pl.range(0, MOE_INTER, PREFILL_ACT_TILE):
                    gate_i32 = pl.load(w13, [scratch_row, inter], [VEC_M_TILE, PREFILL_ACT_TILE])
                    up_i32 = pl.load(w13, [scratch_row, MOE_INTER + inter], [VEC_M_TILE, PREFILL_ACT_TILE])
                    gate_scale = pl.load(routed_w1_scale, [expert, inter], [1, PREFILL_ACT_TILE])
                    up_scale = pl.load(routed_w3_scale, [expert, inter], [1, PREFILL_ACT_TILE])
                    gate_fp32 = pl.cast(gate_i32, pl.FP32)
                    gate_fp32 = pl.row_expand_mul(gate_fp32, x_scale)
                    gate_fp32 = pl.col_expand_mul(gate_fp32, gate_scale)
                    up_fp32 = pl.cast(up_i32, pl.FP32)
                    up_fp32 = pl.row_expand_mul(up_fp32, x_scale)
                    up_fp32 = pl.col_expand_mul(up_fp32, up_scale)
                    gate_bf16 = pl.cast(gate_fp32, pl.BF16, mode="rint")
                    gate_value = pl.minimum(pl.cast(gate_bf16, pl.FP32), SWIGLU_LIMIT)
                    up_bf16 = pl.cast(up_fp32, pl.BF16, mode="rint")
                    up_value = pl.maximum(pl.cast(up_bf16, pl.FP32), -SWIGLU_LIMIT)
                    up_value = pl.minimum(up_value, SWIGLU_LIMIT)
                    neg_gate = pl.neg(gate_value)
                    sigmoid = pl.recip(pl.add(pl.exp(neg_gate), 1.0))
                    silu = pl.mul(gate_value, sigmoid)
                    value = pl.mul(silu, up_value)
                    value = pl.row_expand_mul(value, route_weight)
                    value_bf16 = pl.cast(value, pl.BF16, mode="rint")
                    cached[:, inter : inter + PREFILL_ACT_TILE] = value_bf16
                    magnitude = pl.abs(pl.cast(value_bf16, pl.FP32))
                    panel_max = pl.row_max(magnitude, tmp_tile=row_max_scratch)
                    row_amax = pl.maximum(row_amax, pl.reshape(panel_max, [1, VEC_M_TILE]))
                maximum = pl.reshape(row_amax, [VEC_M_TILE, 1])
                factor = pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30)
                denominator = pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0)
                inverse = pl.recip(denominator)
                pl.store(pl.set_validshape(factor, valid, 1), [scratch_row, 0], scale)
                for inter in pl.range(0, MOE_INTER, PREFILL_ACT_TILE):
                    panel = pl.tile.slice(cached, [VEC_M_TILE, PREFILL_ACT_TILE], [0, inter])
                    codes = _checkpoint_codes(pl.tile.cast(panel, pl.FP32), denominator, inverse)
                    pl.store(pl.set_validshape(codes, valid, PREFILL_ACT_TILE), [scratch_row, inter], payload)
    return ready


@pl.jit.inline(auto_scope=False)
def _down_nz(
    payload: pl.Tensor,
    scale: pl.Tensor,
    weight: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    plan: pl.Tensor,
    output: pl.Tensor,
    activated: pl.Scalar[pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    max_groups = local_experts * GROUPS_PER_EXPERT
    panels = D // GROUP_DOWN_N_TILE
    workers = pl.min(max_groups * panels, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_grouped_down", deps=[activated],
                 optimizations=[pl.cross_core_slot(slot_num=1)]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [max_groups, 0]), pl.INDEX)
        for panel in pl.range(0, panels):
            col = panel * GROUP_DOWN_N_TILE
            first_group = (worker + workers - (panel * groups) % workers) % workers
            for group in pl.range(first_group, groups, workers):
                expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
                live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
                row = group * GROUP_ROW_TILE
                seed = pl.tile.create([GROUP_ROW_TILE, GROUP_DOWN_N_TILE], dtype=pl.INT32,
                                      target_memory=pl.MemorySpace.Acc, compact=True)
                acc = pl.set_validshape(seed, live, GROUP_DOWN_N_TILE)
                for k in pl.pipeline(0, MOE_INTER, GROUP_DOWN_K_TILE, stage=2):
                    x = pl.load(payload, [row, k], [GROUP_ROW_TILE, GROUP_DOWN_K_TILE], valid_shape=[live, GROUP_DOWN_K_TILE])
                    w_pack = pl.load(weight, [pl.max(0, expert), k, pl.max(0, col)], [1, GROUP_DOWN_K_TILE, GROUP_DOWN_N_TILE],
                                     target_memory=pl.MemorySpace.Mat)
                    w = pl.tile.reshape(w_pack, [GROUP_DOWN_K_TILE, GROUP_DOWN_N_TILE])
                    acc = pl.matmul_acc(acc, x, w, init_cond=(k == 0))
                x_scale = pl.load(scale, [row, 0], [GROUP_ROW_TILE, 1], valid_shape=[live, 1])
                w_scale = pl.load(routed_w2_scale, [expert, col], [1, GROUP_DOWN_N_TILE])
                value = pl.row_expand_mul(pl.cast(acc, pl.FP32), x_scale)
                value = pl.col_expand_mul(value, w_scale)
                bf16 = pl.cast(value, pl.BF16, mode="rint")
                output = pl.store(pl.set_validshape(bf16, live, GROUP_DOWN_N_TILE), [row, col], output)
    return ready


@pl.jit.inline(auto_scope=False)
def _down_nd(
    payload: pl.Tensor,
    scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    plan: pl.Tensor,
    output: pl.Tensor,
    activated: pl.Scalar[pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    max_groups = local_experts * GROUPS_PER_EXPERT
    weight = pl.reshape(routed_w2, [local_experts * D, MOE_INTER])
    panels = D // GROUP_DOWN_N_TILE
    workers = pl.min(max_groups * panels, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="routed_grouped_down", deps=[activated],
                 optimizations=[pl.cross_core_slot(slot_num=1)]) as ready:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [max_groups, 0]), pl.INDEX)
        for index in pl.range(worker, groups * panels, workers):
            group = index // panels
            col = index % panels * GROUP_DOWN_N_TILE
            expert = pl.cast(pl.read(plan, [group, 0]), pl.INDEX)
            live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
            row = group * GROUP_ROW_TILE
            seed = pl.tile.create([GROUP_ROW_TILE, GROUP_DOWN_N_TILE], dtype=pl.INT32,
                                  target_memory=pl.MemorySpace.Acc, compact=True)
            acc = pl.set_validshape(seed, live, GROUP_DOWN_N_TILE)
            for k in pl.pipeline(0, MOE_INTER, GROUP_DOWN_K_TILE, stage=2):
                x = pl.load(payload, [row, k], [GROUP_ROW_TILE, GROUP_DOWN_K_TILE], valid_shape=[live, GROUP_DOWN_K_TILE])
                w = pl.load(weight, [expert * D + col, k], [GROUP_DOWN_N_TILE, GROUP_DOWN_K_TILE], target_memory=pl.MemorySpace.Mat)
                acc = pl.matmul_acc(acc, x, pl.tile.transpose_view(w), init_cond=(k == 0))
            x_scale = pl.load(scale, [row, 0], [GROUP_ROW_TILE, 1], valid_shape=[live, 1])
            w_scale = pl.load(routed_w2_scale, [expert, col], [1, GROUP_DOWN_N_TILE])
            value = pl.row_expand_mul(pl.cast(acc, pl.FP32), x_scale)
            value = pl.col_expand_mul(value, w_scale)
            bf16 = pl.cast(value, pl.BF16, mode="rint")
            output = pl.store(pl.set_validshape(bf16, live, GROUP_DOWN_N_TILE), [row, col], output)
    return ready


_down = _down_nz if PACKED_ROUTED_WEIGHTS else _down_nd

@pl.jit.inline(auto_scope=False)
def grouped_decode_experts(
    recv_x: pl.Tensor,
    source_scale: pl.Tensor,
    route_weight: pl.Tensor,
    recv_count: pl.Tensor,
    w1: pl.Tensor,
    s1: pl.Tensor,
    w3: pl.Tensor,
    s3: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    recv_route: pl.Tensor,
    routed_output: pld.DistributedTensor,
    input_ready: pl.Scalar[pl.TASK_ID],
    routes_per_source: pl.constexpr,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
):
    """Compute all live local experts in four stages, then return their rows."""
    max_groups = local_experts * GROUPS_PER_EXPERT
    plan = pl.create_tensor([max_groups + 1, 3], dtype=pl.INT32, manual_dep=True)
    w13 = pl.create_tensor([max_groups * GROUP_ROW_TILE, 2 * MOE_INTER], dtype=pl.INT32, manual_dep=True)
    payload = pl.create_tensor([max_groups * GROUP_ROW_TILE, MOE_INTER], dtype=pl.INT8, manual_dep=True)
    scale = pl.create_tensor([max_groups * GROUP_ROW_TILE, 1], dtype=pl.FP32, manual_dep=True)
    output = pl.create_tensor([max_groups * GROUP_ROW_TILE, D], dtype=pl.BF16, manual_dep=True)
    planned = _plan_decode_groups(recv_count, plan, input_ready, local_experts=local_experts)
    projected = _gate_up(recv_x, w1, w3, plan, w13, planned, local_experts=local_experts)
    activated = _group_activation(
        source_scale, route_weight, s1, s3, plan, w13, payload, scale, projected, local_experts=local_experts,
    )
    down = _down(payload, scale, w2, s2, plan, output, activated, local_experts=local_experts)
    workers = pl.min(max_groups, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="routed_grouped_return", deps=[down]) as returned:
        worker = pl.tile.get_block_idx()
        groups = pl.cast(pl.read(plan, [max_groups, 0]), pl.INDEX)
        for group in pl.range(worker, groups, workers):
            start = pl.cast(pl.read(plan, [group, 1]), pl.INDEX)
            live = pl.cast(pl.read(plan, [group, 2]), pl.INDEX)
            for row in pl.range(live):
                address = pl.cast(pl.read(recv_route, [0, start + row]), pl.INDEX)
                pld.tensor.put(
                    dst=routed_output, peer=address // routes_per_source, src=output,
                    dst_offsets=[address % routes_per_source, 0],
                    src_offsets=[group * GROUP_ROW_TILE + row, 0], shape=[1, D],
                )
    return returned


def golden_expert_routed(source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2):
    """Evaluate weighted routed SwiGLU with exact integer dot products."""
    source = source.long()
    factor = source_scale.float().reshape(-1, 1)
    gate = ((source @ w1.t().long()).float() * factor * scale1).bfloat16().float()
    up = ((source @ w3.t().long()).float() * factor * scale3).bfloat16().float()
    hidden = F.silu(gate.clamp(max=SWIGLU_LIMIT)) * up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    hidden = (hidden * route_weights.float().reshape(-1, 1)).bfloat16()
    return golden_dynamic_int8(hidden, w2.t(), scale2)


def golden_l2_expert_routed(tensors, *, matrices=None):
    """Compute valid routed expert rows and preserve inactive rows."""
    count = int(tensors["counts"][0])
    weights = tensors if matrices is None else matrices
    projected = golden_expert_routed(
        tensors["source"][:count], tensors["source_scale"][:count], tensors["route_weights"][:, :count],
        weights["w1"], weights["scale1"], weights["w3"], weights["scale3"], weights["w2"], weights["scale2"],
    )
    tensors["output"][:count].copy_(projected)


VALIDATION_ROWS = PREFILL_WIDE_GATE_MIN_ROWS
VALIDATION_NZ_ROWS = PREFILL_NZ_WIDE_GATE_MIN_ROWS


@pl.jit
def l2_expert_routed(
    source: pl.Tensor[[VALIDATION_ROWS, D], pl.INT8],
    source_scale: pl.Tensor[[VALIDATION_ROWS, 1], pl.FP32],
    route_weights: pl.Tensor[[1, VALIDATION_ROWS], pl.FP32],
    w1: pl.Tensor[[MOE_INTER, D], pl.INT8],
    scale1: pl.Tensor[[1, MOE_INTER], pl.FP32],
    w3: pl.Tensor[[MOE_INTER, D], pl.INT8],
    scale3: pl.Tensor[[1, MOE_INTER], pl.FP32],
    w2: pl.Tensor[[D, MOE_INTER], pl.INT8],
    scale2: pl.Tensor[[1, D], pl.FP32],
    counts: pl.Tensor[[1], pl.INT32],
    prefill: pl.Scalar[pl.INT32],
    output: pl.InOut[pl.Tensor[[VALIDATION_ROWS, D], pl.BF16]],
):
    count = pl.read(counts, [0])
    if prefill != 0:
        _expert_routed_nd(
            source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
            output, count, True,
        )
    else:
        _expert_routed_nd(
            source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
            output, count, False,
        )
    return output


@pl.jit
def l2_expert_routed_nz(
    source: pl.Tensor[[VALIDATION_NZ_ROWS, D], pl.INT8],
    source_scale: pl.Tensor[[VALIDATION_NZ_ROWS, 1], pl.FP32],
    route_weights: pl.Tensor[[1, VALIDATION_NZ_ROWS], pl.FP32],
    w1: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    scale1: pl.Tensor[[1, MOE_INTER], pl.FP32],
    w3: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    scale3: pl.Tensor[[1, MOE_INTER], pl.FP32],
    w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    scale2: pl.Tensor[[1, D], pl.FP32],
    counts: pl.Tensor[[1], pl.INT32],
    output: pl.InOut[pl.Tensor[[VALIDATION_NZ_ROWS, D], pl.BF16]],
):
    _expert_routed_nz(
        source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
        output, pl.read(counts, [0]), True,
    )
    return output


VALIDATION_I4_CAP = 2048
W4_UP_ROWS = (MOE_INTER // 16) * (D // 64) * 2 + (MOE_INTER // 64)
W4_DOWN_ROWS = (D // 16) * (MOE_INTER // 64) * 2 + (D // 64)


def golden_l2_expert_routed_i4_grouped(tensors, *, matrices):
    """Evaluate all 24 grouped W4A8 experts across non-compact slices and preserve inactive rows."""
    counts = tensors["recv_expert_count"]
    routes = tensors["recv_route"][0]
    for e in range(N_LOCAL_EXPERTS):
        cnt = int(counts[e, 0])
        if cnt <= 0:
            continue
        off = int(counts[e, 1])
        projected = golden_expert_routed(
            tensors["recv_x"][off : off + cnt],
            tensors["recv_mx_scale"][0, off : off + cnt],
            tensors["recv_weights"][:, off : off + cnt],
            matrices["w1"][e],
            tensors["scale1"][e : e + 1],
            matrices["w3"][e],
            tensors["scale3"][e : e + 1],
            matrices["w2"][e],
            tensors["scale2"][e : e + 1],
        )
        dst_rows = routes[off : off + cnt].long()
        tensors["output"][dst_rows] = projected


if ROUTED_WEIGHT_DTYPE == "I4" or (__name__ == "__main__" and "--sim" not in sys.argv):
    @pl.jit(auto_scope=False)
    def l2_expert_routed_i4_grouped(
        recv_x: pl.Tensor[[VALIDATION_I4_CAP, D], pl.INT8],
        recv_mx_scale: pl.Tensor[[1, VALIDATION_I4_CAP], pl.FP32],
        recv_weights: pl.Tensor[[1, VALIDATION_I4_CAP], pl.FP32],
        recv_expert_count: pl.Tensor[[N_LOCAL_EXPERTS, 2], pl.INT32],
        recv_route: pl.Tensor[[1, VALIDATION_I4_CAP], pl.INT32],
        w1: pl.Tensor[[N_LOCAL_EXPERTS, W4_UP_ROWS, 256], pl.INT8, pl.ND],
        scale1: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
        w3: pl.Tensor[[N_LOCAL_EXPERTS, W4_UP_ROWS, 256], pl.INT8, pl.ND],
        scale3: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
        w2: pl.Tensor[[N_LOCAL_EXPERTS, W4_DOWN_ROWS, 256], pl.INT8, pl.ND],
        scale2: pl.Tensor[[N_LOCAL_EXPERTS, D], pl.FP32],
        output: pl.InOut[pl.Tensor[[VALIDATION_I4_CAP, D], pl.BF16]],
    ):
        ready = pl.system.task_dummy(deps=[])
        total_blocks = pl.const(0, pl.INDEX)
        for expert in pl.range(N_LOCAL_EXPERTS):
            c = pl.cast(pl.read(recv_expert_count, [expert, 0]), pl.INDEX)
            total_blocks = total_blocks + (c + 15) // 16
        if total_blocks > 0:
            scales = pl.reshape(recv_mx_scale, [VALIDATION_I4_CAP, 1])
            batch_blocks = GROUPED_I4_ROW_TILE // 16
            num_batches = (total_blocks + batch_blocks - 1) // batch_blocks
            batch_plans = pl.create_tensor([num_batches, N_LOCAL_EXPERTS, 2], dtype=pl.INT32)
            planned = _plan_w4a8_grouped_batches(
                recv_expert_count, batch_plans, num_batches, ready, local_experts=N_LOCAL_EXPERTS,
            )
            step_done = pl.array.create(1, pl.TASK_ID)
            step_done[0] = planned
            for b in pl.range(num_batches):
                with pl.scope():
                    b_blk0 = b * batch_blocks
                    b_blk1 = pl.min((b + 1) * batch_blocks, total_blocks)
                    b_padded = (b_blk1 - b_blk0) * 16
                    b_slice = pl.slice(batch_plans, [1, N_LOCAL_EXPERTS, 2], [b, 0, 0])
                    b_count = pl.reshape(b_slice, [N_LOCAL_EXPERTS, 2])
                    output_batch = pl.create_tensor([b_padded, D], dtype=pl.BF16)
                    dq_done = _w4a8_grouped_batch_compute(
                        recv_x, scales, recv_weights, b_count, b_padded,
                        w1, scale1, w3, scale3, w2, scale2, output_batch, step_done[0],
                    )
                    step_done[0] = _w4a8_grouped_batch_local_store(
                        output_batch, b_count, b_padded, recv_route, output, dq_done,
                        local_experts=N_LOCAL_EXPERTS,
                    )
        return output


if __name__ == "__main__":
    import math
    from functools import partial
    from gemm import golden_activation_int8
    from golden import ScalarSpec, TensorSpec, ratio_allclose, run
    from quant import pack_projection_int4_zn, pack_projection_int8_nz

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--num-tokens", type=int, choices=range(1, VALIDATION_ROWS + 1))
    parser.add_argument("--i4", action="store_true", help="run only the 24-expert grouped W4A8 check")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.sim and args.i4:
        parser.error("W4A8 grouped extern kernels require hardware execution (omit --sim)")
    gen = torch.Generator().manual_seed(41)
    hidden = torch.randn(VALIDATION_NZ_ROWS, D, generator=gen).bfloat16()
    hidden[0].zero_()
    source = golden_activation_int8(hidden)
    factor = (hidden.float().abs().amax(-1) / 127).clamp_min(1e-30).reshape(VALIDATION_NZ_ROWS, 1)
    reports = []

    if not args.i4:
        matrices = {}
        for number, width, columns in ((1, D, MOE_INTER), (3, D, MOE_INTER), (2, MOE_INTER, D)):
            weight = torch.randint(-127, 128, (columns, width), dtype=torch.int8, generator=gen)
            scale = torch.full((1, columns), 0.02 / 127)
            matrices[f"w{number}"], matrices[f"scale{number}"] = weight, scale
        cases = [("decode", args.num_tokens or 17), ("prefill", args.num_tokens or 17)]
        if args.num_tokens is None:
            cases.extend((
                ("prefill", PREFILL_FUSED_MAX_ROWS + 1),
                ("prefill", PREFILL_WIDE_GATE_MIN_ROWS),
                ("prefill-nz", PREFILL_FUSED_MAX_ROWS + 17),
                ("prefill-nz", PREFILL_NZ_WIDE_GATE_MIN_ROWS),
            ))
        for phase, count in cases:
            capacity = VALIDATION_NZ_ROWS if phase == "prefill-nz" else VALIDATION_ROWS
            route_weights = torch.zeros(1, capacity)
            route_weights[0, :count] = torch.linspace(0, 1.5, count)
            if count == 1:
                route_weights[0, 0] = 1.0
                source[0].fill_(1)
                factor[0] = 0.01
            values = dict(
                source=source[:capacity], source_scale=factor[:capacity], route_weights=route_weights, **matrices,
            )
            if phase == "prefill-nz":
                for name in ("w1", "w3", "w2"):
                    logical = matrices[name].t()
                    values[name] = pack_projection_int8_nz(logical).reshape(logical.shape)
            values["counts"] = torch.tensor([count], dtype=torch.int32)
            inputs = [TensorSpec(name, list(value.shape), value.dtype, init_value=value) for name, value in values.items()]
            specs = [
                *inputs,
                *([] if phase == "prefill-nz" else [ScalarSpec("prefill", torch.int32, int(phase == "prefill"))]),
                TensorSpec("output", [capacity, D], torch.bfloat16, init_value=-1.0),
            ]
            target_fn = l2_expert_routed_nz if phase == "prefill-nz" else l2_expert_routed
            print(f"A3_ROUTED_EXPERT phase={phase} i4=False", flush=True)
            result = run(
                fn=target_fn,
                specs=specs,
                golden_fn=partial(golden_l2_expert_routed, matrices=matrices),
                compare_fn={"output": ratio_allclose(atol=0.003, rtol=0.03, max_error_ratio=0.005)},
                config={"backend_type": args.platform, "execution_mode": args.sim, "device_id": args.device},
                compile_only=args.compile_only,
            )
            reports.append(dict(phase=phase, count=count, passed=result.passed,
                                compile_only=args.compile_only, build=str(result.work_dir)))
            if args.report:
                args.report.write_text(json.dumps(reports, indent=2) + "\n")
            if not result.passed:
                raise SystemExit(result.error or 1)

    if not args.sim:
        # 24-expert mixed counts (0, unaligned, non-compact src_off gaps, and >1024 padded rows
        # so expert 11 straddles two streamed GROUPED_I4_ROW_TILE batches under default 256 MiB ring heap).
        i4_counts = [
            0, 1, 15, 16, 17, 0, 31, 33,
            64, 65, 129, 590, 19, 0, 48, 50,
            7, 257, 0, 12, 81, 3, 115, 102,
        ]
        recv_x = torch.full((VALIDATION_I4_CAP, D), 127, dtype=torch.int8)
        recv_mx_scale = torch.full((1, VALIDATION_I4_CAP), float("nan"), dtype=torch.float32)
        recv_weights = torch.full((1, VALIDATION_I4_CAP), float("nan"), dtype=torch.float32)
        recv_expert_count = torch.zeros((N_LOCAL_EXPERTS, 2), dtype=torch.int32)
        recv_route = torch.full((1, VALIDATION_I4_CAP), -1, dtype=torch.int32)

        total_live = sum(i4_counts)
        perm_dst = torch.randperm(VALIDATION_I4_CAP, generator=gen)[:total_live].to(torch.int32)
        cursor = 5
        dst_cursor = 0
        for e, cnt in enumerate(i4_counts):
            if cnt == 0:
                recv_expert_count[e, 0] = 0
                recv_expert_count[e, 1] = cursor
                continue
            recv_expert_count[e, 0] = cnt
            recv_expert_count[e, 1] = cursor
            recv_x[cursor : cursor + cnt] = source[dst_cursor : dst_cursor + cnt]
            recv_mx_scale[0, cursor : cursor + cnt] = factor[dst_cursor : dst_cursor + cnt, 0]
            recv_weights[0, cursor : cursor + cnt] = torch.linspace(0.05, 1.45, cnt)
            recv_route[0, cursor : cursor + cnt] = perm_dst[dst_cursor : dst_cursor + cnt]
            cursor += cnt + (e % 4) * 3 + 2
            dst_cursor += cnt

        i4_logical = {}
        i4_packed = {}
        i4_scales = {}
        for number, width, columns in ((1, D, MOE_INTER), (3, D, MOE_INTER), (2, MOE_INTER, D)):
            seq = torch.randint(-8, 8, (columns + N_LOCAL_EXPERTS - 1, width), dtype=torch.int16, generator=gen)
            raw_w = seq.to(torch.int8).unfold(0, columns, 1).transpose(1, 2).contiguous()
            packed_w = torch.stack([pack_projection_int4_zn(raw_w[e]) for e in range(N_LOCAL_EXPERTS)], dim=0)
            expert_factors = torch.linspace(0.014, 0.030, N_LOCAL_EXPERTS).unsqueeze(1) / 7.0
            sc = expert_factors.expand(N_LOCAL_EXPERTS, columns).contiguous()
            i4_logical[f"w{number}"] = raw_w
            i4_packed[f"w{number}"] = packed_w
            i4_scales[f"scale{number}"] = sc

        # Exact half-way SwiGLU canary on expert 1: BF16 [15.25, 7.625, 0, ...] -> INT8 [127, 64, 0, ...];
        # Down W4 [1, -2, 0, ...] flips sign (-0.1201 vs +0.1201) if 63.5 rounds to 63 via reciprocal multiply.
        midpoint_src = int(recv_expert_count[1, 1])
        midpoint_dst = int(recv_route[0, midpoint_src])
        silu10 = 10.0 / (1.0 + math.exp(-10.0))
        recv_x[midpoint_src].zero_()
        recv_x[midpoint_src, 0] = 100
        recv_mx_scale[0, midpoint_src] = 1.0
        recv_weights[0, midpoint_src] = 15.25 / (2.0 * silu10)
        i4_logical["w1"][1].zero_()
        i4_logical["w1"][1, :2, 0] = 7
        i4_scales["scale1"][1].fill_(1.0)
        i4_logical["w3"][1].zero_()
        i4_logical["w3"][1, 0, 0] = 2
        i4_logical["w3"][1, 1, 0] = 1
        i4_scales["scale3"][1].fill_(0.01)
        i4_logical["w2"][1].zero_()
        i4_logical["w2"][1, :, 0] = 1
        i4_logical["w2"][1, :, 1] = -2
        i4_scales["scale2"][1].fill_(1.0)
        for name in ("w1", "w3", "w2"):
            i4_packed[name][1] = pack_projection_int4_zn(i4_logical[name][1])

        base_i4_close = ratio_allclose(atol=0.003, rtol=0.03, max_error_ratio=0.005)

        def compare_i4_grouped(actual, expected, **kwargs):
            if not torch.equal(actual[midpoint_dst], expected[midpoint_dst]):
                return False, (
                    f"midpoint canary row {midpoint_dst}: "
                    f"expected {float(expected[midpoint_dst, 0]):.6f}, got {float(actual[midpoint_dst, 0]):.6f}"
                )
            return base_i4_close(actual, expected, **kwargs)

        i4_specs = [
            TensorSpec("recv_x", [VALIDATION_I4_CAP, D], torch.int8, init_value=recv_x),
            TensorSpec("recv_mx_scale", [1, VALIDATION_I4_CAP], torch.float32, init_value=recv_mx_scale),
            TensorSpec("recv_weights", [1, VALIDATION_I4_CAP], torch.float32, init_value=recv_weights),
            TensorSpec("recv_expert_count", [N_LOCAL_EXPERTS, 2], torch.int32, init_value=recv_expert_count),
            TensorSpec("recv_route", [1, VALIDATION_I4_CAP], torch.int32, init_value=recv_route),
            TensorSpec("w1", list(i4_packed["w1"].shape), torch.int8, init_value=i4_packed["w1"]),
            TensorSpec("scale1", [N_LOCAL_EXPERTS, MOE_INTER], torch.float32, init_value=i4_scales["scale1"]),
            TensorSpec("w3", list(i4_packed["w3"].shape), torch.int8, init_value=i4_packed["w3"]),
            TensorSpec("scale3", [N_LOCAL_EXPERTS, MOE_INTER], torch.float32, init_value=i4_scales["scale3"]),
            TensorSpec("w2", list(i4_packed["w2"].shape), torch.int8, init_value=i4_packed["w2"]),
            TensorSpec("scale2", [N_LOCAL_EXPERTS, D], torch.float32, init_value=i4_scales["scale2"]),
            TensorSpec("output", [VALIDATION_I4_CAP, D], torch.bfloat16, init_value=-1.0),
        ]
        print(f"A3_ROUTED_EXPERT phase=grouped-24x-stream i4=True rows={total_live}", flush=True)
        i4_result = run(
            fn=l2_expert_routed_i4_grouped,
            specs=i4_specs,
            golden_fn=partial(golden_l2_expert_routed_i4_grouped, matrices=i4_logical),
            compare_fn={"output": compare_i4_grouped},
            config={"backend_type": args.platform, "execution_mode": False, "device_id": args.device},
            compile_only=args.compile_only,
        )
        reports.append(dict(phase="grouped-24x-stream", count=total_live, passed=i4_result.passed,
                            compile_only=args.compile_only, build=str(i4_result.work_dir)))
        if args.report:
            args.report.write_text(json.dumps(reports, indent=2) + "\n")
        if not i4_result.passed:
            raise SystemExit(i4_result.error or 1)
