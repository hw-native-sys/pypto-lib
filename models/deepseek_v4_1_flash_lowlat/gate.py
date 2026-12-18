# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""DeepSeek-V4.1 A5 MoE router: BF16 input, MX quantization, projection, and top-k weights."""
from __future__ import annotations

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import pypto.language as pl
import torch

from .config import FLASH as M
from .config import DECODE_MAX_TOKENS, HAS_CLUSTER_LEASE, MOE_TOKENS, N_EXPERTS, TP_SIZE
from .moe_placement import EP, EP_REP2, FULL, TP, assign_replicas, device_local_expert_slot


if HAS_CLUSTER_LEASE:
    @pl.jit.inline(auto_scope=False)
    def _pin_task_cluster(task_id: pl.Scalar[pl.TASK_ID], cluster_base: pl.constexpr):
        pl.system.set_task_cluster_pin(task_id, cluster_base)
else:
    @pl.jit.inline(auto_scope=False)
    def _pin_task_cluster(task_id: pl.Scalar[pl.TASK_ID], cluster_base: pl.constexpr):
        pass

# model config
T = MOE_TOKENS
D = M.hidden_size
PAIR_WIDTH_DYN = pl.dynamic("GATE_PAIR_WIDTH")
GATE_SLOTS_DYN = pl.dynamic("GATE_SLOTS")
SCORE_COLUMNS_DYN = pl.dynamic("GATE_SCORE_COLUMNS")

TOPK = M.num_experts_per_tok
ROUTE_SCALE = M.routed_scaling_factor

# tiling
# Route the six decode tokens together. Each row uses eight of 64 lanes.
GATE_T_TILE = DECODE_MAX_TOKENS
GATE_M_TILE = 16
# A 384-expert projection fits in a single wave of 24 cube workers.
GATE_N_TILE = 16
GATE_K_TILE = 1280
T_PAD = ((T + GATE_M_TILE - 1) // GATE_M_TILE) * GATE_M_TILE
QUANT_TILE = 256
QUANT_TASK_TILE = QUANT_TILE
MX_GROUP = 32
MX_SCALE_GROUPS = D // MX_GROUP
QUANT_WORKER_TILE = 64
ROUTE_WORKER_TILE = 64
TOPK_PAD = 8
SORT_PAD = TOPK_PAD * 2


@pl.jit.inline(auto_scope=False)
def _gate_prefixes(
    width: pl.constexpr,
    pairs: pl.Tile[[tile_rows, PAIR_WIDTH_DYN], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    stride: pl.constexpr,
    lists: pl.constexpr,
    tile_rows: pl.constexpr,
):
    """Merge sorted expert lists into one top-k prefix per row."""
    prefixes = pl.create_tile([tile_rows, SORT_PAD], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    for local in pl.unroll(tile_rows):
        first = pl.tile.slice(pairs, [1, SORT_PAD], [local, 0])
        if lists == 1:
            prefix = first
        else:
            second = pl.tile.slice(pairs, [1, SORT_PAD], [local, stride])
            scratch = pl.create_tile([1, SORT_PAD * 3], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            if lists == 2:
                merged = pl.tile.mrgsort(first, second, tmp=scratch)
            else:
                third = pl.tile.slice(pairs, [1, SORT_PAD], [local, 2 * stride])
                merged = pl.tile.mrgsort(first, second, third, tmp=scratch)
            prefix = pl.tile.slice(merged, [1, SORT_PAD], [0, 0])
        prefixes = pl.tile.assemble(prefixes, prefix, [local, 0])
    return prefixes


@pl.jit.inline(auto_scope=False)
def _gate_rank_rows(
    columns: pl.constexpr,
    raw: pl.Tile[[tile_rows, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    gate_bias: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    column: pl.Scalar[pl.INDEX],
    experts: pl.constexpr,
    tile_rows: pl.constexpr,
):
    """Apply router scores and bias, then select each row's strongest experts."""
    valid_columns = pl.min(columns, experts - column)
    bias_rows = pl.tensor.dim(gate_bias, 0)
    if bias_rows == 1:
        bias_row = pl.load(gate_bias, [0, column], [1, columns], valid_shape=[1, valid_columns], target_memory=pl.Mem.Vec)
        bias_row = pl.set_validshape(pl.tile.fillpad(bias_row, pad_value=pl.PadValue.min), 1, columns)
        storage = pl.create_tile([tile_rows, columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        expanded = pl.tile.col_expand(storage, bias_row)
        bias = pl.tile.fillpad(expanded, pad_value=pl.PadValue.min)
    else:
        rows = pl.max(0, pl.min(tile_rows, bias_rows - row))
        token_bias = pl.load(gate_bias, [row, column], [tile_rows, columns], valid_shape=[rows, valid_columns], target_memory=pl.Mem.Vec)
        bias = pl.set_validshape(pl.tile.fillpad(token_bias, pad_value=pl.PadValue.min), tile_rows, columns)
    bias_flat = pl.reshape(bias, [tile_rows * columns])
    raw_flat = pl.reshape(raw, [tile_rows * columns])
    scores = pl.create_tile([tile_rows * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    biased = pl.create_tile([tile_rows * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for segment in pl.hardware_loop(tile_rows * columns // 64):
            logits = pl.reg.load(raw_flat, segment * 64, lanes=64)
            bias_value = pl.reg.load(bias_flat, segment * 64, lanes=64)
            is_positive = pl.reg.compares(logits, 0.0, full, predicate="gt")
            absolute = pl.reg.abs(logits, full)
            half_argument = pl.reg.muls(absolute, -0.5, full)
            half_exp = pl.reg.exp(half_argument, full)
            square = pl.reg.mul(half_exp, half_exp, full)
            t = pl.reg.sub(one, square, full)
            # Evaluate the native Gate polynomial in Horner order.
            polynomial = pl.reg.broadcast(0.000471802573883906, lanes=64, dtype=pl.FP32)
            coefficient = pl.reg.broadcast(-0.0004226923920214176, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(-8.536428504157811e-05, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.002192076062783599, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.000292900949716568, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.004986039828509092, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.011144610121846199, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.03287079185247421, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.11599518358707428, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.8325546383857727, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            negative = pl.reg.mul(half_exp, polynomial, full)
            relu = pl.reg.maximum(logits, zero, full)
            positive_sq = pl.reg.mula(relu, negative, negative, full)
            positive = pl.reg.sqrt(positive_sq, full)
            score = pl.reg.select(is_positive, positive, negative)
            _scores_written = pl.reg.store(scores, segment * 64, score)
            selection = pl.reg.add(score, bias_value, full)
            _biased_written = pl.reg.store(biased, segment * 64, selection)
    biased = pl.reshape(biased, [tile_rows, columns])
    # Generate a single row of expert IDs in 64-lane vectors.
    indices = pl.create_tile([((columns + 63) // 64) * 64], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        mask = pl.reg.active_mask(pl.min(columns, 64), lanes=64)
        for index in pl.hardware_loop((columns + 63) // 64):
            offset = pl.cast(column + index * 64, pl.UINT32)
            values = pl.reg.adds(lane, offset, mask)
            _ids = pl.reg.store(indices, index * 64, values, mask)
    padded_indices = pl.reshape(indices, [1, ((columns + 63) // 64) * 64])
    range_row = pl.tile.slice(padded_indices, [1, columns], [0, 0])
    range_tile = pl.create_tile([tile_rows, columns], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    range_tile = pl.tile.col_expand(range_tile, range_row)
    sorted32 = pl.tile.sort32(biased, range_tile)
    if columns > 32:
        sorted_flat = pl.reshape(sorted32, [1, tile_rows * columns * 2])
        sorted64 = pl.tile.mrgsort(sorted_flat, block_len=64)
        sorted64 = pl.reshape(sorted64, [tile_rows, columns * 2])
        prefixes = _gate_prefixes(columns * 2, sorted64, 256, (columns + 127) // 128, tile_rows)
    else:
        prefixes = _gate_prefixes(columns * 2, sorted32, 256, 1, tile_rows)
    return prefixes, pl.reshape(scores, [tile_rows, columns])


@pl.jit.inline(auto_scope=False)
def _gate_route_tiles(
    columns: pl.constexpr,
    prefixes: pl.Tile[[tile_rows, SORT_PAD], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    scores: pl.Tile[[tile_rows, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    topk: pl.constexpr,
    tile_rows: pl.constexpr,
):
    """Gather unbiased scores for the selected expert IDs and normalize their weights."""
    pairs = pl.reinterpret_view(pl.reshape(prefixes, [tile_rows * SORT_PAD]), pl.INT32)
    score_flat = pl.reshape(scores, [tile_rows * columns])
    index_values = pl.create_tile([1, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    weight_values = pl.create_tile([1, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    index_values = pl.reshape(index_values, [64])
    weight_values = pl.reshape(weight_values, [64])
    with pl.reg_scope():
        full = pl.reg.active_mask(tile_rows * TOPK_PAD, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        token = pl.reg.shift_rights(lane, 3, full)
        low_bits = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
        selected_column = pl.reg.bitwise_and(lane, low_bits, full)
        selected_mask = pl.reg.compares(selected_column, topk, full, predicate="lt")
        pair_offset = pl.reg.muls(token, SORT_PAD, full)
        pair_offset = pl.reg.add(pair_offset, pl.reg.muls(selected_column, 2, full), full)
        pair_offset = pl.reg.adds(pair_offset, 1, full)
        selected = pl.reg.gather(pairs, pair_offset, full)
        _indices_written = pl.reg.store(index_values, 0, selected, full)
        score_offset = pl.reg.muls(token, columns, full)
        score_offset = pl.reg.add(score_offset, pl.reg.interpret_cast(selected, dtype=pl.UINT32), full)
        value = pl.reg.gather(score_flat, score_offset, selected_mask)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        value = pl.reg.select(selected_mask, value, zero)
        sum_value = value
        for distance in pl.unroll(3):
            bit = pl.reg.broadcast(pl.cast(4 >> distance, pl.UINT32), lanes=64, dtype=pl.UINT32)
            shuffle_index = pl.reg.bitwise_xor(lane, bit, full)
            shuffled = pl.reg.gather_lanes(sum_value, shuffle_index)
            sum_value = pl.reg.add(sum_value, shuffled, full)
        positive_sum = pl.reg.compares(sum_value, 0.0, full, predicate="gt")
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        sum_value = pl.reg.select(positive_sum, sum_value, one)
        # Scale the numerator before division to preserve exact uniform weights.
        value = pl.reg.muls(value, ROUTE_SCALE, full)
        value = pl.reg.div(value, sum_value, full)
        _weights_written = pl.reg.store(weight_values, 0, value, full)
    index_storage = pl.reshape(index_values, [1, 64])
    weight_storage = pl.reshape(weight_values, [1, 64])
    index_prefix = pl.tile.slice(index_storage, [1, tile_rows * TOPK_PAD], [0, 0])
    weight_prefix = pl.tile.slice(weight_storage, [1, tile_rows * TOPK_PAD], [0, 0])
    index_rows = pl.reshape(index_prefix, [tile_rows, TOPK_PAD])
    weight_rows = pl.reshape(weight_prefix, [tile_rows, TOPK_PAD])
    return index_rows, weight_rows



@pl.jit.inline(auto_scope=False)
def _zero_route_tail(
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
):
    capacity = pl.tensor.dim(indices, 0)
    if pl.tile.get_block_idx() == 0:
        for start in pl.range(active_tokens, capacity, 32):
            rows = pl.min(32, capacity - start)
            zero = pl.tile.full([32, TOPK_PAD], dtype=pl.INT32, value=0)
            pl.store(pl.set_validshape(zero, rows, topk), [start, 0], indices)
            pl.store(pl.set_validshape(pl.reinterpret_view(zero, pl.FP32), rows, topk), [start, 0], weights)
    return indices, weights


@pl.jit.incore
def _gate_select_routes_block(
    raw_scores: pl.Tensor,
    gate_bias: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    columns: pl.constexpr,
    experts: pl.constexpr,
):
    """Select routes for the rows assigned to this AIV block."""
    worker = pl.tile.get_block_idx()
    blocks = (active_tokens + GATE_T_TILE - 1) // GATE_T_TILE
    for block in pl.range(worker, blocks, pl.tile.get_block_num()):
        row = block * GATE_T_TILE
        valid_rows = pl.min(GATE_T_TILE, active_tokens - row)
        raw_tile = pl.load(raw_scores, [row, 0], [GATE_T_TILE, columns], valid_shape=[valid_rows, experts], target_memory=pl.Mem.Vec)
        raw = pl.set_validshape(pl.tile.fillpad(raw_tile), GATE_T_TILE, columns)
        prefixes, scores = _gate_rank_rows(columns, raw, gate_bias, row, 0, experts, GATE_T_TILE)
        index_rows, weight_rows = _gate_route_tiles(columns, prefixes, scores, topk, GATE_T_TILE)
        pl.store(pl.set_validshape(index_rows, valid_rows, topk), [row, 0], indices)
        pl.store(pl.set_validshape(weight_rows, valid_rows, topk), [row, 0], weights)
    _zero_route_tail(indices, weights, active_tokens, topk)
    return indices, weights


@pl.jit.inline(auto_scope=False)
def _gate_select_routes(
    raw_scores: pl.Tensor,
    gate_bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    columns: pl.constexpr,
    experts: pl.constexpr,
):
    """Apply sqrt-softplus and bias, select routes, and clear the inactive output rows."""
    blocks = (active_tokens + GATE_T_TILE - 1) // GATE_T_TILE
    workers = pl.max(1, pl.min(blocks, ROUTE_WORKER_TILE))
    with pl.spmd(workers, name_hint="gate_select", allow_early_resolve=True):
        indices, weights = _gate_select_routes_block(
            raw_scores, gate_bias, indices, weights, active_tokens, topk, columns, experts,
        )
    return indices, weights


@pl.jit.incore
def _gate_quant_vf(
    x: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
) -> tuple[pl.Tensor, pl.Tensor]:
    """Quantize normalized input into group-32 FP8 and MX_A_ZZ scale bytes."""
    rows = pl.tensor.dim(x, 0)
    width = pl.tensor.dim(x, 1)
    chunks = width // QUANT_TILE
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    iterations = ((rows // GATE_M_TILE) * chunks + workers - 1 - worker) // workers
    for iteration in pl.range(iterations):
        block = worker + iteration * workers
        row = block // chunks * GATE_M_TILE
        column = block % chunks * QUANT_TILE
        source = pl.load(x, [row, column], [GATE_M_TILE, QUANT_TILE], target_memory=pl.Mem.Vec)
        source = pl.reshape(source, [GATE_M_TILE * QUANT_TILE])
        quantized = pl.create_tile([GATE_M_TILE * QUANT_TILE], dtype=pl.INT8, target_memory=pl.Mem.Vec)
        scale_pairs = pl.create_tile([128], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            full = pl.reg.full_mask(lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            first_group = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
            second_group = pl.reg.broadcast(32, lanes=64, dtype=pl.UINT32)
            one_pair = pl.reg.active_mask(1, lanes=128)
            floor = pl.reg.broadcast(1e-4, lanes=64, dtype=pl.FP32)
            lower = pl.reg.broadcast(-448.0, lanes=64, dtype=pl.FP32)
            upper = pl.reg.broadcast(448.0, lanes=64, dtype=pl.FP32)
            bit16 = pl.reg.broadcast(16, lanes=64, dtype=pl.UINT32)
            bit8 = pl.reg.broadcast(8, lanes=64, dtype=pl.UINT32)
            bit4 = pl.reg.broadcast(4, lanes=64, dtype=pl.UINT32)
            bit2 = pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32)
            bit1 = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
            index16 = pl.reg.bitwise_xor(lane, bit16, full)
            index8 = pl.reg.bitwise_xor(lane, bit8, full)
            index4 = pl.reg.bitwise_xor(lane, bit4, full)
            index2 = pl.reg.bitwise_xor(lane, bit2, full)
            index1 = pl.reg.bitwise_xor(lane, bit1, full)
            for local in pl.hardware_loop(GATE_M_TILE):
                for segment in pl.hardware_loop(QUANT_TILE // 64):
                    offset = local * QUANT_TILE + segment * 64
                    raw = pl.reg.load(source, offset, lanes=64)
                    value = pl.reg.convert(raw, dtype=pl.FP32)
                    maximum = pl.reg.abs(value, full)
                    shuffled = pl.reg.gather_lanes(maximum, index16)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    shuffled = pl.reg.gather_lanes(maximum, index8)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    shuffled = pl.reg.gather_lanes(maximum, index4)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    shuffled = pl.reg.gather_lanes(maximum, index2)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    shuffled = pl.reg.gather_lanes(maximum, index1)
                    maximum = pl.reg.maximum(maximum, shuffled, full)
                    maximum = pl.reg.maximum(maximum, floor, full)
                    maximum = pl.reg.muls(maximum, 1.0 / 448.0, full)
                    bits = pl.reg.interpret_cast(maximum, dtype=pl.INT32)
                    exponent = pl.reg.adds(bits, 8388607, full)
                    exponent = pl.reg.shift_rights(exponent, 23, full)
                    divisor_bits = pl.reg.shift_lefts(exponent, 23, full)
                    divisor = pl.reg.interpret_cast(divisor_bits, dtype=pl.FP32)
                    value = pl.reg.div(value, divisor, full)
                    value = pl.reg.maximum(value, lower, full)
                    value = pl.reg.minimum(value, upper, full)
                    value = pl.reg.convert(value, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                    payload_bytes = pl.reg.interpret_cast(value, dtype=pl.INT8)
                    _payload_written = pl.reg.store(quantized, offset, payload_bytes, full)
                    even_code = pl.reg.gather_lanes(exponent, first_group)
                    odd_code = pl.reg.gather_lanes(exponent, second_group)
                    odd_code = pl.reg.shift_lefts(odd_code, 8, full)
                    pair = pl.reg.bitwise_or(even_code, odd_code, full)
                    pair_position = segment * GATE_M_TILE + local
                    pair_halves = pl.reg.interpret_cast(pair, dtype=pl.UINT16)
                    scalar_pair = pl.reg.reduce_max(pair_halves, one_pair)
                    _scale_written = pl.reg.store(scale_pairs, pair_position, scalar_pair)
            # Complete the vector loads and stores at the VF boundary.
            pl.reg.mem_bar("VV_ALL")
        quantized = pl.reshape(quantized, [GATE_M_TILE, QUANT_TILE])
        quantized = pl.reinterpret_view(quantized, pl.FP8E4M3FN)
        pl.store(quantized, [row, column], payload)
        scale_pairs = pl.reshape(scale_pairs, [1, 128])
        scale_prefix = pl.tile.slice(scale_pairs, [1, GATE_M_TILE * (QUANT_TILE // 64)], [0, 0])
        scale_prefix = pl.reinterpret_view(scale_prefix, pl.UINT8)
        packed = pl.reinterpret_view(scale_prefix, pl.FP8E8M0)
        scale_column = row * (width // MX_GROUP) + (column // MX_GROUP) * GATE_M_TILE
        pl.store(packed, [0, scale_column], scales)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return payload, scales


@pl.jit.inline
def quantize_expert_input(
    xg_buf: pl.Tensor[[T_PAD, D], pl.BF16],
    x_norm_mx: pl.Tensor[[T_PAD, D], pl.FP8E4M3FN],
    x_norm_scale: pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0],
):
    with pl.spmd(pl.min((T_PAD // GATE_M_TILE) * (D // QUANT_TASK_TILE), QUANT_WORKER_TILE), name_hint="x_norm_mx_quant"):
        x_norm_mx, x_norm_scale = _gate_quant_vf(xg_buf, x_norm_mx, x_norm_scale)
    return x_norm_mx, x_norm_scale


@pl.jit.inline(auto_scope=False)
def _gate_project_tile(
    x: pl.Tensor,
    gate_w: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    column: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INDEX],
    columns: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Project one row group onto a contiguous expert panel."""
    width = pl.tensor.dim(x, 1)
    valid = pl.min(columns, pl.tensor.dim(gate_w, 0) - column)
    acc = pl.create_tile([GATE_M_TILE, columns], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for k0 in pl.pipeline(0, width, k_tile, stage=2):
        left = pl.load(x, [row, k0], [GATE_M_TILE, k_tile], valid_shape=[active_rows, k_tile], target_memory=pl.Mem.Mat)
        right = pl.load(gate_w, [column, k0], [columns, k_tile], valid_shape=[valid, k_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        right = pl.tile.transpose_view(right)
        acc = pl.tile.matmul_acc(acc, left, right, init_cond=k0 == 0)
    return acc


@pl.jit.inline(auto_scope=False)
def _gate_project(xg_buf: pl.Tensor, gate_w: pl.Tensor, active_tokens: pl.Scalar[pl.INDEX],
                  n_experts: pl.constexpr, n_tile: pl.constexpr):
    """Project the active token rows onto the router experts."""
    row_tiles = (active_tokens + GATE_M_TILE - 1) // GATE_M_TILE
    column_tiles = (n_experts + n_tile - 1) // n_tile
    logits = pl.create_tensor([T_PAD, column_tiles * n_tile], dtype=pl.FP32)
    tasks = row_tiles * column_tiles
    workers = pl.max(1, pl.min(tasks, pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="gate_project", allow_early_resolve=True):
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, tasks, pl.tile.get_block_num()):
            row = block // column_tiles * GATE_M_TILE
            col = block % column_tiles * n_tile
            rows = pl.min(GATE_M_TILE, active_tokens - row)
            acc = _gate_project_tile(xg_buf, gate_w, row, col, rows, n_tile, GATE_K_TILE)
            pl.store(acc, [row, col], logits)
    return logits


@pl.jit.inline(auto_scope=False)
def _gate_project_disjoint_into(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, logits: pl.Tensor,
    n_tile: pl.constexpr, k_tile: pl.constexpr, workers: pl.constexpr,
):
    with pl.spmd(workers, name_hint="gate_project_disjoint", allow_early_resolve=True) as projection:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, 384 // n_tile, workers):
            col = block * n_tile
            acc = _gate_project_tile(xg_buf, gate_w, 0, col, pl.cast(6, pl.INDEX), n_tile, k_tile)
            pl.store(acc, [0, col], logits)
    _pin_task_cluster(projection, 0)
    return logits


@pl.jit.inline
def route_tokens(
    xg_buf: pl.Tensor[[T_PAD, D], pl.BF16],
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Tensor,
    weights: pl.Tensor,
    n_experts: pl.constexpr = N_EXPERTS,
    topk: pl.constexpr = TOPK,
):
    """Project BF16 rows and select routes from biased scores."""
    active_tokens = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), T))
    bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
    logits = _gate_project(xg_buf, gate_w, active_tokens, n_experts, GATE_N_TILE)
    indices, weights = _gate_select_routes(
        logits, bias, indices, weights, active_tokens, topk,
        32 if n_experts <= 32 else ((n_experts + 127) // 128) * 128, n_experts,
    )
    return weights


@pl.jit.inline(auto_scope=False)
def _write_local_routes(
    active: pl.Tile[[1, GATE_SLOTS_DYN], pl.INT32, pl.Mem.Vec],
    coefficients: pl.Tile[[GATE_SLOTS_DYN, T_PAD], pl.FP32, pl.Mem.Vec],
    used: pl.Scalar[pl.INT32],
    active_experts: pl.Tensor, route_weights: pl.Tensor, count: pl.Tensor,
    slots: pl.constexpr, n_experts: pl.constexpr, rank: pl.Scalar[pl.INT32], placement: pl.constexpr,
):
    """Assign owners in compact order and store this rank's local routes."""
    if placement == EP_REP2 or placement == FULL:
        owners = assign_replicas(active, used, slots, placement, TP_SIZE)
        local_experts = pl.tile.full([1, slots], dtype=pl.INT32, value=-1)
        local_weights = pl.tile.full([slots, T_PAD], dtype=pl.FP32, value=0.0)
        local_count = pl.cast(0, pl.INT32)
        for slot in pl.range(used):
            if pl.read(owners, [0, slot]) == rank:
                logical_expert = pl.cast(pl.read(active, [0, slot]), pl.INDEX)
                local_bank = device_local_expert_slot(logical_expert, pl.cast(rank, pl.INDEX), placement, n_experts, TP_SIZE)
                pl.write(local_experts, [0, local_count], pl.cast(local_bank, pl.INT32))
                weights = pl.tile.slice(coefficients, [1, T_PAD], [slot, 0])
                local_weights = pl.tile.assemble(local_weights, weights, [pl.cast(local_count, pl.INDEX), 0])
                local_count = local_count + pl.cast(1, pl.INT32)
        pl.store(local_experts, [0, 0], active_experts)
        pl.store(local_weights, [0, 0], route_weights)
        pl.write(count, [0], local_count)
    else:
        pl.store(active, [0, 0], active_experts)
        pl.store(coefficients, [0, 0], route_weights)
        pl.write(count, [0], used)


@pl.jit.inline(auto_scope=False)
def _assign_ep_rep2_packed(
    pairs: pl.Tile[[64], pl.INT32, pl.Mem.Vec],
    used: pl.Scalar[pl.INT32],
):
    """Assign first-occurrence experts with eight independent six-bit load fields."""
    loads = pl.cast(0, pl.INT64)
    unit = pl.cast(1, pl.INT64)
    mask = pl.cast(63, pl.INT64)
    for slot in pl.range(used):
        pair = pl.read(pairs, [slot])
        primary = pair & 7
        alternate = (pair >> 3) & 7
        primary_load = (loads >> pl.cast(6 * primary, pl.INT64)) & mask
        alternate_load = (loads >> pl.cast(6 * alternate, pl.INT64)) & mask
        if alternate_load < primary_load or (alternate_load == primary_load and alternate < primary):
            owner, other = alternate, primary
        else:
            owner, other = primary, alternate
        loads = loads + (unit << pl.cast(6 * owner, pl.INT64))
        pl.write(pairs, [slot], pl.cast((pair & -64) | owner | (other << 3), pl.INT32))

    # With at most 36 routes and two distinct owners per expert, the greedy
    # load cannot exceed 18. A balancing move cannot raise that maximum.
    # Bit 5 is a borrow guard in each six-bit field.
    field_unit = pl.cast(0x41041041041, pl.INT64)
    field_guard = field_unit << 5
    floor_load = pl.cast(used >> 3, pl.INT64) * field_unit
    ceil_load = floor_load + field_unit
    moved = pl.cast(True, pl.BOOL)
    for sweep in pl.range(2):
        meets_floor = (loads | field_guard) - floor_load
        meets_ceil = (ceil_load | field_guard) - loads
        in_band = (meets_floor & meets_ceil & field_guard) == field_guard
        if moved and not in_band:
            moved = pl.cast(False, pl.BOOL)
            for slot in pl.range(used):
                pair = pl.read(pairs, [slot])
                owner = pair & 7
                other = (pair >> 3) & 7
                owner_shift = pl.cast(6 * owner, pl.INT64)
                other_shift = pl.cast(6 * other, pl.INT64)
                if ((loads >> owner_shift) & mask) > ((loads >> other_shift) & mask) + unit:
                    loads = loads - (unit << owner_shift) + (unit << other_shift)
                    pl.write(pairs, [slot], pl.cast((pair & -64) | other | (owner << 3), pl.INT32))
                    moved = pl.cast(True, pl.BOOL)
    return pairs


@pl.jit.inline(auto_scope=False)
def _compact_ep_rep2_rows(
    published: pl.Tile[[6, 16], pl.INT32, pl.Mem.Vec],
    active_experts: pl.Tensor, route_weights: pl.Tensor, count: pl.Tensor,
    slots: pl.constexpr, rank: pl.Scalar[pl.INT32],
):
    id_words = pl.reshape(published, [GATE_T_TILE * TOPK_PAD * 2])
    first_by_id = pl.create_tile([384], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    pairs = pl.create_tile([64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    inverse = pl.create_tile([64], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    counts = pl.create_tile([64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        row = pl.reg.shift_rights(lane, 3, full)
        seven = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
        column = pl.reg.bitwise_and(lane, seven, full)
        candidates = pl.reg.mask_and(
            pl.reg.compares(row, GATE_T_TILE, full, predicate="lt"),
            pl.reg.compares(column, TOPK, full, predicate="lt"),
        )
        offset = pl.reg.add(pl.reg.muls(row, 16, full), column, full)
        ids = pl.reg.interpret_cast(pl.reg.gather(id_words, offset, candidates), dtype=pl.UINT32)
        # A single row never writes an expert twice. Earlier rows overwrite later ones.
        for prior in pl.unroll(GATE_T_TILE):
            present = pl.reg.compares(row, pl.cast(GATE_T_TILE - 1 - prior, pl.UINT32), candidates, predicate="eq")
            _first = pl.reg.scatter(first_by_id, ids, lane, present)
            pl.reg.mem_bar("VST_VST")
        pl.reg.mem_bar("VST_VLD")
        first = pl.reg.gather(first_by_id, ids, candidates)
        unique = pl.reg.compare(first, lane, candidates, predicate="eq")
        prefix = pl.reg.mask_prefix_sum(unique)
        dense = pl.reg.interpret_cast(prefix, dtype=pl.UINT32)
        inv = pl.reg.gather_lanes(dense, first)
        _inverse = pl.reg.store(inverse, 0, inv, full)
        primary = pl.reg.bitwise_and(ids, seven, full)
        bank = pl.reg.shift_rights(ids, 3, full)
        # For banks 0..47, (37*bank)>>8 equals bank//7.
        mod7 = pl.reg.sub(bank, pl.reg.muls(pl.reg.shift_rights(pl.reg.muls(bank, 37, full), 8, full), 7, full), full)
        replica = pl.reg.bitwise_and(pl.reg.adds(pl.reg.add(primary, mod7, full), 1, full), seven, full)
        packed = pl.reg.bitwise_or(primary, pl.reg.shift_lefts(replica, 3, full), full)
        packed = pl.reg.bitwise_or(packed, pl.reg.shift_lefts(bank, 6, full), full)
        packed = pl.reg.bitwise_or(packed, pl.reg.shift_lefts(primary, 12, full), full)
        _pairs = pl.reg.scatter(pairs, dense, pl.reg.interpret_cast(packed, dtype=pl.INT32), unique)
        _count = pl.reg.store(counts, 0, prefix, full)
    used = pl.read(counts, [63])
    pairs = _assign_ep_rep2_packed(pairs, used)
    local_ids = pl.tile.full([64], dtype=pl.INT32, value=-1)
    local_weights = pl.reshape(pl.tile.full([slots, T_PAD], dtype=pl.FP32, value=0.0), [slots * T_PAD])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        unique = pl.reg.active_mask(pl.cast(used, pl.INDEX), lanes=64)
        packed = pl.reg.load(pairs, 0, lanes=64)
        peer = pl.reg.broadcast(rank, lanes=64, dtype=pl.INT32)
        seven = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
        owners = pl.reg.bitwise_and(packed, seven, full)
        here = pl.reg.compare(owners, peer, unique, predicate="eq")
        prefix = pl.reg.mask_prefix_sum(here)
        local = pl.reg.interpret_cast(prefix, dtype=pl.UINT32)
        bank = pl.reg.bitwise_and(pl.reg.shift_rights(packed, 6, full),
                                  pl.reg.broadcast(63, lanes=64, dtype=pl.INT32), full)
        primary = pl.reg.shift_rights(packed, 12, full)
        replica = pl.reg.compare(primary, peer, here, predicate="ne")
        bank = pl.reg.select(replica, pl.reg.adds(bank, 48, full), bank)
        _ids = pl.reg.scatter(local_ids, local, bank, here)
        row = pl.reg.shift_rights(lane, 3, full)
        column = pl.reg.bitwise_and(lane, pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32), full)
        live = pl.reg.mask_and(pl.reg.compares(row, GATE_T_TILE, full, predicate="lt"),
                               pl.reg.compares(column, TOPK, full, predicate="lt"))
        inv = pl.reg.load(inverse, 0, lanes=64)
        owner = pl.reg.gather_lanes(owners, inv)
        local_rows = pl.reg.compare(owner, peer, live, predicate="eq")
        source = pl.reg.adds(pl.reg.add(pl.reg.muls(row, 16, full), column, full), TOPK_PAD, full)
        weights = pl.reg.interpret_cast(pl.reg.gather(id_words, source, local_rows), dtype=pl.FP32)
        local_slot = pl.reg.gather_lanes(local, inv)
        dest = pl.reg.add(pl.reg.muls(local_slot, T_PAD, full), row, full)
        _weights = pl.reg.scatter(local_weights, dest, weights, local_rows)
        _count = pl.reg.store(counts, 0, prefix, full)
    local_bank_ids = pl.tile.slice(pl.reshape(local_ids, [1, 64]), [1, slots], [0, 0])
    pl.store(local_bank_ids, [0, 0], active_experts)
    pl.store(pl.reshape(local_weights, [slots, T_PAD]), [0, 0], route_weights)
    pl.system.barrier(pipe=pl.PipeType.MTE3)
    pl.system.fence()
    pl.write(count, [0], pl.read(counts, [63]))


@pl.jit.inline(auto_scope=False)
def _gate_top6_row(
    raw: pl.Tile[[1, 384], pl.FP32, pl.Mem.Vec],
    bias: pl.Tile[[1, 384], pl.FP32, pl.Mem.Vec],
):
    """Select six experts in score/ID order and return one 64-byte publication row."""
    logit_words = pl.reshape(raw, [384])
    bias_words = pl.reshape(bias, [384])
    scores = pl.create_tile([384], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    pairs = pl.create_tile([128], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        words = pl.reg.active_mask(8, lanes=64)
        valid = pl.reg.active_mask(TOPK, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        neg_inf = pl.reg.interpret_cast(pl.reg.broadcast(-8388608, lanes=64, dtype=pl.INT32), dtype=pl.FP32)
        ids = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
        index0 = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
        biased0 = neg_inf
        index1 = pl.reg.index_gen(64, lanes=64, dtype=pl.INT32)
        biased1 = neg_inf
        index2 = pl.reg.index_gen(128, lanes=64, dtype=pl.INT32)
        biased2 = neg_inf
        index3 = pl.reg.index_gen(192, lanes=64, dtype=pl.INT32)
        biased3 = neg_inf
        index4 = pl.reg.index_gen(256, lanes=64, dtype=pl.INT32)
        biased4 = neg_inf
        index5 = pl.reg.index_gen(320, lanes=64, dtype=pl.INT32)
        biased5 = neg_inf
        for chunk in pl.unroll(6):
            part = chunk * 64
            logits = pl.reg.load(logit_words, part, lanes=64)
            is_positive = pl.reg.compares(logits, 0.0, full, predicate="gt")
            absolute = pl.reg.abs(logits, full)
            half_argument = pl.reg.muls(absolute, -0.5, full)
            half_exp = pl.reg.exp(half_argument, full)
            square = pl.reg.mul(half_exp, half_exp, full)
            t = pl.reg.sub(one, square, full)
            # Evaluate the native Gate polynomial in Horner order.
            polynomial = pl.reg.broadcast(0.000471802573883906, lanes=64, dtype=pl.FP32)
            coefficient = pl.reg.broadcast(-0.0004226923920214176, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(-8.536428504157811e-05, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.002192076062783599, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.000292900949716568, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.004986039828509092, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.011144610121846199, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.03287079185247421, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.11599518358707428, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            coefficient = pl.reg.broadcast(0.8325546383857727, lanes=64, dtype=pl.FP32)
            polynomial = pl.reg.mula(coefficient, polynomial, t, full)
            negative = pl.reg.mul(half_exp, polynomial, full)
            relu = pl.reg.maximum(logits, zero, full)
            positive_sq = pl.reg.mula(relu, negative, negative, full)
            positive = pl.reg.sqrt(positive_sq, full)
            score = pl.reg.select(is_positive, positive, negative)
            _unbiased = pl.reg.store(scores, part, score)
            biased = pl.reg.add(score, pl.reg.load(bias_words, part, lanes=64), full)
            if chunk == 0:
                biased0 = biased
            if chunk == 1:
                biased1 = biased
            if chunk == 2:
                biased2 = biased
            if chunk == 3:
                biased3 = biased
            if chunk == 4:
                biased4 = biased
            if chunk == 5:
                biased5 = biased
        for pick in pl.unroll(TOPK):
            best = biased0
            best_ids = index0
            higher = pl.reg.compare(biased1, best, full, predicate="gt")
            best = pl.reg.select(higher, biased1, best)
            best_ids = pl.reg.select(higher, index1, best_ids)
            higher = pl.reg.compare(biased2, best, full, predicate="gt")
            best = pl.reg.select(higher, biased2, best)
            best_ids = pl.reg.select(higher, index2, best_ids)
            higher = pl.reg.compare(biased3, best, full, predicate="gt")
            best = pl.reg.select(higher, biased3, best)
            best_ids = pl.reg.select(higher, index3, best_ids)
            higher = pl.reg.compare(biased4, best, full, predicate="gt")
            best = pl.reg.select(higher, biased4, best)
            best_ids = pl.reg.select(higher, index4, best_ids)
            higher = pl.reg.compare(biased5, best, full, predicate="gt")
            best = pl.reg.select(higher, biased5, best)
            best_ids = pl.reg.select(higher, index5, best_ids)
            peak = pl.reg.broadcast(pl.reg.reduce_max(best, full), lanes=64, dtype=pl.FP32)
            ties = pl.reg.compare(best, peak, full, predicate="eq")
            winner = pl.reg.reduce_min(pl.reg.select(ties, best_ids, 2147483647), full)
            winner_id = pl.reg.broadcast(winner, lanes=64, dtype=pl.INT32)
            insert = pl.reg.compares(lane, pl.cast(pick, pl.UINT32), full, predicate="eq")
            ids = pl.reg.select(insert, winner_id, ids)
            chosen0 = pl.reg.compare(index0, winner_id, full, predicate="eq")
            biased0 = pl.reg.select(chosen0, neg_inf, biased0)
            chosen1 = pl.reg.compare(index1, winner_id, full, predicate="eq")
            biased1 = pl.reg.select(chosen1, neg_inf, biased1)
            chosen2 = pl.reg.compare(index2, winner_id, full, predicate="eq")
            biased2 = pl.reg.select(chosen2, neg_inf, biased2)
            chosen3 = pl.reg.compare(index3, winner_id, full, predicate="eq")
            biased3 = pl.reg.select(chosen3, neg_inf, biased3)
            chosen4 = pl.reg.compare(index4, winner_id, full, predicate="eq")
            biased4 = pl.reg.select(chosen4, neg_inf, biased4)
            chosen5 = pl.reg.compare(index5, winner_id, full, predicate="eq")
            biased5 = pl.reg.select(chosen5, neg_inf, biased5)
        pl.reg.mem_bar("VST_VLD")
        value = pl.reg.gather(scores, pl.reg.interpret_cast(ids, dtype=pl.UINT32), valid)
        value = pl.reg.select(valid, value, zero)
        total = value
        for distance in pl.unroll(3):
            bit = pl.reg.broadcast(pl.cast(4 >> distance, pl.UINT32), lanes=64, dtype=pl.UINT32)
            index = pl.reg.bitwise_xor(lane, bit, full)
            total = pl.reg.add(total, pl.reg.gather_lanes(total, index), full)
        total = pl.reg.select(pl.reg.compares(total, 0.0, full, predicate="gt"), total, one)
        weights = pl.reg.div(pl.reg.muls(value, ROUTE_SCALE, full), total, full)
        _ids = pl.reg.store(pairs, 0, ids, words)
        _weights = pl.reg.store(pairs, TOPK_PAD, pl.reg.interpret_cast(weights, dtype=pl.INT32), words)
    return pl.tile.slice(pl.reshape(pairs, [1, 128]), [1, 16], [0, 0])


@pl.jit.inline(auto_scope=False)
def _gate_top6_sorted_row(
    raw: pl.Tile[[1, 384], pl.FP32, pl.Mem.Vec], bias: pl.Tensor, n_experts: pl.constexpr = 384,
):
    prefix, scores = _gate_rank_rows(384, raw, bias, 0, 0, n_experts, 1)
    interleaved = pl.reshape(prefix, [SORT_PAD])
    guard = pl.create_tile([64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        active = pl.reg.active_mask(TOPK, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        offsets = pl.reg.muls(lane, 2, active)
        first = pl.reg.gather(interleaved, offsets, active)
        second = pl.reg.gather(interleaved, pl.reg.adds(offsets, 2, active), active)
        strict = pl.reg.compare(first, second, active, predicate="gt")
        failure = pl.reg.select(strict, pl.reg.broadcast(0, lanes=64, dtype=pl.INT32),
                                pl.reg.broadcast(1, lanes=64, dtype=pl.INT32))
        _guard = pl.reg.store(guard, 0, pl.reg.reduce_max(failure, active))
    if pl.read(guard, [0]) == 0:
        id_pairs = pl.reinterpret_view(interleaved, pl.INT32)
        unbiased = pl.reshape(scores, [384])
        storage = pl.create_tile([128], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            full = pl.reg.full_mask(lanes=64)
            words = pl.reg.active_mask(TOPK_PAD, lanes=64)
            live = pl.reg.active_mask(TOPK, lanes=64)
            selected_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            selected_offsets = pl.reg.adds(pl.reg.muls(selected_lane, 2, live), 1, live)
            ids = pl.reg.gather(id_pairs, selected_offsets, live)
            ids = pl.reg.select(live, ids, pl.reg.broadcast(0, lanes=64, dtype=pl.INT32))
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            value = pl.reg.gather(unbiased, pl.reg.interpret_cast(ids, dtype=pl.UINT32), live)
            value = pl.reg.select(live, value, zero)
            total = value
            for distance in pl.unroll(3):
                bit = pl.reg.broadcast(pl.cast(4 >> distance, pl.UINT32), lanes=64, dtype=pl.UINT32)
                shuffled = pl.reg.gather_lanes(total, pl.reg.bitwise_xor(selected_lane, bit, full))
                total = pl.reg.add(total, shuffled, full)
            total = pl.reg.select(pl.reg.compares(total, 0.0, full, predicate="gt"), total, one)
            weights = pl.reg.div(pl.reg.muls(value, ROUTE_SCALE, full), total, full)
            _ids = pl.reg.store(storage, 0, ids, words)
            _weights = pl.reg.store(storage, TOPK_PAD, pl.reg.interpret_cast(weights, dtype=pl.INT32), words)
        pairs = pl.tile.slice(pl.reshape(storage, [1, 128]), [1, 16], [0, 0])
    else:
        bias_row = pl.load(bias, [0, 0], [1, 384], valid_shape=[1, n_experts], target_memory=pl.Mem.Vec)
        bias_full = pl.set_validshape(pl.tile.fillpad(bias_row), 1, 384)
        pairs = _gate_top6_row(raw, bias_full)
    return pairs


@pl.jit.incore(level=pl.Level.AIC)
def _gate_paired_cube(
    x: pl.Tensor, weights: pl.Tensor, logits: pl.Out[pl.Tensor],
):
    column = pl.tile.get_block_idx() * 32
    acc = _gate_project_tile(x, weights, 0, column, pl.cast(GATE_T_TILE, pl.INDEX), 32, 512)
    pl.store(acc, [0, column], logits)
    pl.system.barrier(pipe=pl.PipeType.FIX)
    pl.system.fence()
    pl.system.set_intra_block(4, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
    return logits


@pl.jit.inline(auto_scope=False)
def _gate_credit(workspace: pl.Tensor):
    credit = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
    pl.write(credit, [0, 0], pl.cast(1, pl.INT32))
    pl.store(credit, [0, 0], workspace, atomic=pl.AtomicType.Add)
    pl.system.barrier(pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _wait_gate_credits(workspace: pl.Tensor, expected: pl.constexpr):
    observed = pl.read(workspace, [0, 0], cache=pl.CachePolicy.DCACHE_BYPASS)
    for (credits,) in pl.while_(init_values=(observed,)):
        pl.cond(credits < expected)
        _last = pl.yield_(pl.read(workspace, [0, 0], cache=pl.CachePolicy.DCACHE_BYPASS))
    pl.system.fence()


@pl.jit.incore(level=pl.Level.AIV)
def _gate_paired_vector(
    logits: pl.Tensor, bias: pl.Tensor, workspace: pl.InOut[pl.Tensor], rows: pl.InOut[pl.Tensor],
    audited_logits: pl.Out[pl.Tensor], ids: pl.Out[pl.Tensor], coeff: pl.Out[pl.Tensor], count: pl.Out[pl.Tensor],
    slots: pl.constexpr, n_experts: pl.constexpr, rank: pl.Scalar[pl.INT32], audit: pl.constexpr,
):
    worker = pl.tile.get_block_idx()
    # Each paired AIV confirms that its own Cube has drained its Fixpipe
    # publication. Every local signal is consumed before this AIV can exit.
    pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
    _gate_credit(workspace)
    if worker < GATE_T_TILE:
        _wait_gate_credits(workspace, 12)
        raw = pl.load(logits, [worker, 0], [1, 384], target_memory=pl.Mem.Vec,
                      cache=pl.CachePolicy.NOT_ALLOC_DROP)
        if audit:
            pl.store(raw, [worker, 0], audited_logits)
        bias_row = pl.load(bias, [0, 0], [1, 384], valid_shape=[1, n_experts], target_memory=pl.Mem.Vec)
        bias_full = pl.set_validshape(pl.tile.fillpad(bias_row), 1, 384)
        pairs = _gate_top6_row(raw, bias_full)
        if worker != 0:
            pl.store(pairs, [worker, 0], rows)
            pl.system.barrier(pipe=pl.PipeType.MTE3)
            pl.system.fence()
            _gate_credit(workspace)
        else:
            _wait_gate_credits(workspace, 12 + GATE_T_TILE - 1)
            followers = pl.load(rows, [1, 0], [5, 16], cache=pl.CachePolicy.NOT_ALLOC_DROP)
            storage = pl.create_tile([6, 16], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            first = pl.tile.assemble(storage, pairs, [0, 0])
            published = pl.tile.assemble(first, followers, [1, 0])
            _compact_ep_rep2_rows(published, ids, coeff, count, slots, rank)
    return workspace, rows, audited_logits, ids, coeff, count


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _gate_paired_group(
    x: pl.Tensor, weights: pl.Tensor, bias: pl.Tensor,
    workspace: pl.InOut[pl.Tensor], rows: pl.InOut[pl.Tensor], logits: pl.Out[pl.Tensor], audited_logits: pl.Out[pl.Tensor],
    ids: pl.Out[pl.Tensor], coeff: pl.Out[pl.Tensor], count: pl.Out[pl.Tensor],
    slots: pl.constexpr, n_experts: pl.constexpr, rank: pl.Scalar[pl.INT32], audit: pl.constexpr,
):
    logits = _gate_paired_cube(x, weights, logits)
    workspace, rows, audited_logits, ids, coeff, count = _gate_paired_vector(
        logits, bias, workspace, rows, audited_logits, ids, coeff, count, slots, n_experts, rank, audit)
    return workspace, rows, logits, audited_logits, ids, coeff, count


@pl.jit.inline(auto_scope=False)
def gate_project_compact_paired_into(
    x: pl.Tensor, weights: pl.Tensor, bias: pl.Tensor, audited_logits: pl.Tensor, workspace: pl.Tensor,
    ids: pl.Tensor, coeff: pl.Tensor, count: pl.Tensor,
    slots: pl.constexpr, n_experts: pl.constexpr, rank: pl.Scalar[pl.INT32], audit: pl.constexpr,
):
    logits = pl.create_tensor([T_PAD, 384], dtype=pl.FP32)
    rows = pl.create_tensor([GATE_T_TILE, 16], dtype=pl.INT32)
    correction = pl.reshape(bias, [1, n_experts])
    with pl.spmd(12, name_hint="gate_project_compact_paired", sync_start=True) as paired:
        _gate_paired_group(x, weights, correction, workspace, rows, logits, audited_logits, ids, coeff, count,
                           slots, n_experts, rank, audit)
    _pin_task_cluster(paired, 0)
    return count


@pl.jit.inline(auto_scope=False)
def select_compact_resident(
    logits: pl.Tensor, gate_bias: pl.Tensor,
    active_experts: pl.Tensor, route_weights: pl.Tensor, count: pl.Tensor, workspace: pl.Tensor,
    slots: pl.constexpr, n_experts: pl.constexpr, rank: pl.Scalar[pl.INT32],
):
    """Select and route six rows within one ordered AIV launch."""
    rows = pl.create_tensor([GATE_T_TILE, TOPK_PAD * 2], dtype=pl.INT32)
    return select_compact_resident_into(
        logits, gate_bias, active_experts, route_weights, count, workspace, rows, slots, n_experts, rank, audit_rows=False,
    )


@pl.jit.inline(auto_scope=False)
def select_compact_resident_into(
    logits: pl.Tensor, gate_bias: pl.Tensor, active_experts: pl.Tensor, route_weights: pl.Tensor,
    count: pl.Tensor, workspace: pl.Tensor, rows: pl.Tensor,
    slots: pl.constexpr, n_experts: pl.constexpr, rank: pl.Scalar[pl.INT32],
    audit_rows: pl.constexpr = True,
):
    bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
    with pl.spmd(GATE_T_TILE, name_hint="gate_select_compact_resident", sync_start=True):
        worker = pl.tile.get_block_idx()
        # The inliner type-checks this guarded target path in the draft graph too.
        # The block runs only for 384 experts. Keep its physical tile width fixed.
        raw = pl.load(logits, [worker, 0], [1, 384], valid_shape=[1, n_experts])
        bias_row = pl.load(bias, [0, 0], [1, 384], valid_shape=[1, n_experts])
        raw_full = pl.set_validshape(pl.tile.fillpad(raw), 1, 384)
        bias_full = pl.set_validshape(pl.tile.fillpad(bias_row), 1, 384)
        pairs = _gate_top6_row(raw_full, bias_full)
        if worker != 0:
            pl.store(pairs, [worker, 0], rows)
            pl.system.barrier(pipe=pl.PipeType.MTE3)
            pl.system.fence()
            credit = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
            pl.write(credit, [0, 0], pl.cast(1, pl.INT32))
            pl.store(credit, [0, 0], workspace, atomic=pl.AtomicType.Add)
            pl.system.barrier(pipe=pl.PipeType.MTE3)
        else:
            if audit_rows:
                pl.store(pairs, [0, 0], rows)
            # The preceding norm (or the audit initializer) zeros this task's
            # exclusive line before every invocation, so the generation is one.
            observed = pl.read(workspace, [0, 0], cache=pl.CachePolicy.DCACHE_BYPASS)
            for (credits,) in pl.while_(init_values=(observed,)):
                pl.cond(credits < GATE_T_TILE - 1)
                _last_credit = pl.yield_(pl.read(workspace, [0, 0], cache=pl.CachePolicy.DCACHE_BYPASS))
            pl.system.fence()
            followers = pl.load(rows, [1, 0], [5, 16])
            published = pl.create_tile([6, 16], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            published = pl.tile.assemble(published, pairs, [0, 0])
            published = pl.tile.assemble(published, followers, [1, 0])
            _compact_ep_rep2_rows(published, active_experts, route_weights, count, slots, rank)
    return count


@pl.jit.inline(auto_scope=False)
def select_compact_sorted_into(
    logits: pl.Tensor, gate_bias: pl.Tensor, active_experts: pl.Tensor, route_weights: pl.Tensor,
    count: pl.Tensor, workspace: pl.Tensor, rows: pl.Tensor,
    slots: pl.constexpr, n_experts: pl.constexpr, rank: pl.Scalar[pl.INT32],
    audit_rows: pl.constexpr = True,
):
    bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
    with pl.spmd(GATE_T_TILE, name_hint="gate_select_compact_resident", sync_start=True):
        worker = pl.tile.get_block_idx()
        # The inliner type-checks this guarded target path in the draft graph too.
        # The block runs only for 384 experts. Keep its physical tile width fixed.
        raw = pl.load(logits, [worker, 0], [1, 384], valid_shape=[1, n_experts])
        raw_full = pl.set_validshape(pl.tile.fillpad(raw), 1, 384)
        pairs = _gate_top6_sorted_row(raw_full, bias, n_experts)
        if worker != 0:
            pl.store(pairs, [worker, 0], rows)
            pl.system.barrier(pipe=pl.PipeType.MTE3)
            pl.system.fence()
            credit = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
            pl.write(credit, [0, 0], pl.cast(1, pl.INT32))
            pl.store(credit, [0, 0], workspace, atomic=pl.AtomicType.Add)
            pl.system.barrier(pipe=pl.PipeType.MTE3)
        else:
            if audit_rows:
                pl.store(pairs, [0, 0], rows)
            # The preceding norm (or the audit initializer) zeros this task's
            # exclusive line before every invocation, so the generation is one.
            observed = pl.read(workspace, [0, 0], cache=pl.CachePolicy.DCACHE_BYPASS)
            for (credits,) in pl.while_(init_values=(observed,)):
                pl.cond(credits < GATE_T_TILE - 1)
                _last_credit = pl.yield_(pl.read(workspace, [0, 0], cache=pl.CachePolicy.DCACHE_BYPASS))
            pl.system.fence()
            followers = pl.load(rows, [1, 0], [5, 16])
            published = pl.create_tile([6, 16], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            published = pl.tile.assemble(published, pairs, [0, 0])
            published = pl.tile.assemble(published, followers, [1, 0])
            _compact_ep_rep2_rows(published, active_experts, route_weights, count, slots, rank)
    return count


@pl.jit.inline(auto_scope=False)
def select_compact(
    logits: pl.Tensor, gate_bias: pl.Tensor, active_tokens: pl.Scalar[pl.INDEX],
    active_experts: pl.Tensor, route_weights: pl.Tensor, count: pl.Tensor,
    slots: pl.constexpr, n_experts: pl.constexpr, topk: pl.constexpr, columns: pl.constexpr,
    rank: pl.Scalar[pl.INT32], placement: pl.constexpr,
):
    bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="gate_select_compact", allow_early_resolve=True):
        active = pl.tile.full([1, slots], dtype=pl.INT32, value=-1)
        slot_map = pl.tile.full([1, (n_experts + 7) // 8 * 8], dtype=pl.INT32, value=-1)
        coefficients = pl.tile.full([slots, T_PAD], dtype=pl.FP32, value=0.0)
        used = pl.cast(0, pl.INT32)
        for start in pl.range(0, active_tokens, GATE_T_TILE):
            rows = pl.min(GATE_T_TILE, active_tokens - start)
            raw_tile = pl.load(logits, [start, 0], [GATE_T_TILE, columns], valid_shape=[rows, n_experts])
            raw = pl.set_validshape(pl.tile.fillpad(raw_tile), GATE_T_TILE, columns)
            prefixes, scores = _gate_rank_rows(columns, raw, bias, start, 0, n_experts, GATE_T_TILE)
            selected_ids, selected_weights = _gate_route_tiles(columns, prefixes, scores, topk, GATE_T_TILE)
            for local in pl.range(rows):
                for route in pl.unroll(topk):
                    expert = pl.read(selected_ids, [local, route])
                    if placement != EP or expert % TP_SIZE == rank:
                        if placement == EP:
                            bank = expert // TP_SIZE
                        else:
                            bank = expert
                        slot = pl.read(slot_map, [0, expert])
                        if slot < 0:
                            slot = used
                            pl.write(slot_map, [0, expert], slot)
                            pl.write(active, [0, slot], pl.cast(bank, pl.INT32))
                            used = used + pl.cast(1, pl.INT32)
                        coefficient = pl.read(selected_weights, [local, route])
                        pl.write(coefficients, [slot, start + local], coefficient)
        _write_local_routes(active, coefficients, used, active_experts, route_weights, count,
                            slots, n_experts, rank, placement)
    return count


@pl.jit.inline(auto_scope=False)
def select_compact_draft(
    logits: pl.Tensor, gate_bias: pl.Tensor,
    active_experts: pl.Tensor, route_weights: pl.Tensor, count: pl.Tensor, workspace: pl.Tensor,
    slots: pl.constexpr, rank: pl.Scalar[pl.INT32],
):
    bias = pl.reshape(gate_bias, [1, pl.tensor.dim(gate_bias, 0)])
    ids = pl.create_tensor([5, 8], dtype=pl.INT32)
    weights = pl.create_tensor([5, 8], dtype=pl.FP32)
    with pl.spmd(6, name_hint="gate_select_compact_draft", sync_start=True):
        worker = pl.tile.get_block_idx()
        if worker < 5:
            raw = pl.load(logits, [worker, 0], [1, 128], valid_shape=[1, pl.min(128, pl.tensor.dim(logits, 1))])
            raw = pl.set_validshape(pl.tile.fillpad(raw), 1, 128)
            prefixes, scores = _gate_rank_rows(128, raw, bias, worker, 0, 128, 1)
            row_ids, row_weights = _gate_route_tiles(128, prefixes, scores, 3, 1)
            pl.store(row_ids, [worker, 0], ids)
            pl.store(row_weights, [worker, 0], weights)
            pl.system.barrier(pipe=pl.PipeType.MTE3)
            pl.system.fence()
            credit = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
            pl.write(credit, [0, 0], pl.cast(1, pl.INT32))
            pl.store(credit, [0, 0], workspace, atomic=pl.AtomicType.Add)
            pl.system.barrier(pipe=pl.PipeType.MTE3)
        else:
            observed = pl.read(workspace, [0, 0], cache=pl.CachePolicy.DCACHE_BYPASS)
            for (credits,) in pl.while_(init_values=(observed,)):
                pl.cond(credits < 5)
                _last_credit = pl.yield_(pl.read(workspace, [0, 0], cache=pl.CachePolicy.DCACHE_BYPASS))
            pl.system.fence()
            selected_ids = pl.load(ids, [0, 0], [5, 8])
            selected_weights = pl.load(weights, [0, 0], [5, 8])
            active = pl.tile.full([1, slots], dtype=pl.INT32, value=-1)
            slot_map = pl.tile.full([1, 128], dtype=pl.INT32, value=-1)
            coefficients = pl.tile.full([slots, T_PAD], dtype=pl.FP32, value=0.0)
            used = pl.cast(0, pl.INT32)
            for local in pl.range(5):
                for route in pl.unroll(3):
                    expert = pl.read(selected_ids, [local, route])
                    slot = pl.read(slot_map, [0, expert])
                    if slot < 0:
                        slot = used
                        pl.write(slot_map, [0, expert], slot)
                        pl.write(active, [0, slot], expert)
                        used = used + pl.cast(1, pl.INT32)
                    pl.write(coefficients, [slot, local], pl.read(selected_weights, [local, route]))
            _write_local_routes(
                active, coefficients, used, active_experts, route_weights, count, slots, 128, rank, FULL,
            )
    return count


@pl.jit.inline
def gate(
    xg_buf: pl.Tensor[[T_PAD, D], pl.BF16],
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    x_norm_mx: pl.Tensor[[T_PAD, D], pl.FP8E4M3FN],
    x_norm_scale: pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0],
    indices: pl.Tensor,
    weights: pl.Tensor,
    n_experts: pl.constexpr = N_EXPERTS,
    topk: pl.constexpr = TOPK,
):
    quantize_expert_input(xg_buf, x_norm_mx, x_norm_scale)
    return route_tokens(xg_buf, gate_w, gate_bias, num_tokens, indices, weights, n_experts=n_experts, topk=topk)


@pl.jit
def gate_select_test(
    target_logits: pl.Tensor[[6, 384], pl.FP32],
    target_bias: pl.Tensor[[6, 384], pl.FP32],
    draft_logits: pl.Tensor[[4, 128], pl.FP32],
    draft_bias: pl.Tensor[[4, 128], pl.FP32],
    active_experts: pl.Out[pl.Tensor[[1, 40], pl.INT32]],
    coefficients: pl.Out[pl.Tensor[[40, T_PAD], pl.FP32]],
    count: pl.Out[pl.Tensor[[1], pl.INT32]],
    target_ids: pl.Out[pl.Tensor[[6, 6], pl.INT32]],
    target_weights: pl.Out[pl.Tensor[[6, 6], pl.FP32]],
    draft_ids: pl.Out[pl.Tensor[[4, 3], pl.INT32]],
    draft_weights: pl.Out[pl.Tensor[[4, 3], pl.FP32]],
):
    target_ids, target_weights = _gate_select_routes(target_logits, target_bias, target_ids, target_weights, 6, 6, 384, 384)
    draft_ids, draft_weights = _gate_select_routes(draft_logits, draft_bias, draft_ids, draft_weights, 4, 3, 128, 128)
    count = select_compact(
        target_logits, pl.reshape(target_bias, [6 * 384]), 6, active_experts, coefficients, count, 40, 384, 6, 384, 0, TP,
    )
    return active_experts, coefficients, count, target_ids, target_weights, draft_ids, draft_weights


def sqrt_softplus_reference(logits):
    wide = logits.double()
    softplus = wide.clamp(min=0) + torch.log1p(torch.exp(-wide.abs()))
    return softplus.sqrt().float()


def reference_routes(logits, bias, topk):
    scores = sqrt_softplus_reference(logits)
    indices = (scores + bias).argsort(dim=-1, descending=True, stable=True)[:, :topk]
    selected = scores.gather(1, indices)
    total = selected.sum(-1, keepdim=True)
    denominator = torch.where(total > 0, total, 1.0)
    return indices, (selected * ROUTE_SCALE) / denominator


def gate_test_inputs():
    generator = torch.Generator().manual_seed(71)
    boundary = torch.tensor([-16.5, -16.25, -15.5, -15, -14.5, -14, -13.5])
    inputs = {}
    for prefix, experts, topk in (("target", 384, 6), ("draft", 128, 3)):
        logits = torch.randn(6 if prefix == "target" else 4, experts, generator=generator)
        bias = torch.zeros_like(logits)
        logits[0].fill_(-120)
        logits[1].fill_(-240)
        logits[2].fill_(-22)
        logits[2, :topk + 1] = boundary[:topk + 1]
        bias[2, 0] = 1e-5
        inputs[f"{prefix}_logits"] = logits
        inputs[f"{prefix}_bias"] = bias
    # Revisit experts in a different order and mix in new IDs from all three sort panels.
    target = inputs["target_logits"]
    target[4:].fill_(-12.0)
    target[4, [382, 1, 129, 37, 256, 96]] = torch.arange(7.0, 1.0, -1.0)
    target[5, [129, 382, 257, 2, 36, 98]] = torch.arange(7.0, 1.0, -1.0)
    return inputs


def golden_gate_select(tensors):
    for prefix, topk in (("target", 6), ("draft", 3)):
        indices, weights = reference_routes(tensors[f"{prefix}_logits"], tensors[f"{prefix}_bias"], topk)
        tensors[f"{prefix}_ids"].copy_(indices)
        tensors[f"{prefix}_weights"].copy_(weights)
    indices, weights = tensors["target_ids"], tensors["target_weights"]
    slots = {}
    tensors["active_experts"].fill_(-1)
    tensors["coefficients"].zero_()
    for token, routes in enumerate(indices.tolist()):
        for route, expert in enumerate(routes):
            slot = slots.setdefault(expert, len(slots))
            tensors["active_experts"][0, slot] = expert
            tensors["coefficients"][slot, token] = weights[token, route]
    tensors["count"].fill_(len(slots))


if __name__ == "__main__":
    import argparse

    from golden import run

    from .validation import operator_specs

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    result = run(
        fn=gate_select_test,
        specs=operator_specs(gate_select_test, gate_test_inputs()),
        golden_fn=golden_gate_select,
        config=dict(backend_type="a5", execution_mode=False, device_id=args.device),
        rtol=1e-5, atol=0,
        compile_only=args.compile_only, runtime_dir=args.runtime_dir,
        return_tensors=not args.compile_only,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if not args.compile_only:
        for prefix, weight in (("target", 0.25), ("draft", 0.5)):
            actual = result.tensors[f"{prefix}_weights"][:2]
            expected = actual.new_tensor([[weight], [0.0]]).expand_as(actual)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
