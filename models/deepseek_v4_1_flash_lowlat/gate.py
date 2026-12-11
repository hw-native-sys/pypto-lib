# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1 A5 MoE router: BF16 input, MX quantization, projection, and top-k weights."""

import pypto.language as pl

from .config import FLASH as M
from .config import MOE_TOKENS, N_EXPERTS

# model config
T = MOE_TOKENS
D = M.hidden_size
PAIR_WIDTH_DYN = pl.dynamic("GATE_PAIR_WIDTH")
SCORE_COLUMNS_DYN = pl.dynamic("GATE_SCORE_COLUMNS")

TOPK = M.num_experts_per_tok
ROUTE_SCALE = M.routed_scaling_factor

# tiling
GATE_T_TILE = 4
GATE_M_TILE = 16
GATE_N_TILE = 32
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
    pairs: pl.Tile[[GATE_T_TILE, PAIR_WIDTH_DYN], pl.FP32, pl.Mem.Vec],
    stride: pl.constexpr,
    lists: pl.constexpr,
):
    """Merge sorted expert lists into one top-k prefix per row."""
    prefixes = pl.create_tile([GATE_T_TILE, SORT_PAD], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    for local in pl.unroll(GATE_T_TILE):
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
    raw: pl.Tile[[GATE_T_TILE, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    gate_bias: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    column: pl.Scalar[pl.INDEX],
    experts: pl.constexpr,
):
    """Apply router scores and bias, then select each row's strongest experts."""
    valid_columns = pl.min(columns, experts - column)
    bias_rows = pl.tensor.dim(gate_bias, 0)
    if bias_rows == 1:
        bias_row = pl.load(gate_bias, [0, column], [1, columns], valid_shape=[1, valid_columns], target_memory=pl.Mem.Vec)
        bias_row = pl.set_validshape(pl.tile.fillpad(bias_row, pad_value=pl.PadValue.min), 1, columns)
        storage = pl.create_tile([GATE_T_TILE, columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        expanded = pl.tile.col_expand(storage, bias_row)
        bias = pl.tile.fillpad(expanded, pad_value=pl.PadValue.min)
    else:
        rows = pl.max(0, pl.min(GATE_T_TILE, bias_rows - row))
        token_bias = pl.load(gate_bias, [row, column], [GATE_T_TILE, columns], valid_shape=[rows, valid_columns], target_memory=pl.Mem.Vec)
        bias = pl.set_validshape(pl.tile.fillpad(token_bias, pad_value=pl.PadValue.min), GATE_T_TILE, columns)
    bias_flat = pl.reshape(bias, [GATE_T_TILE * columns])
    raw_flat = pl.reshape(raw, [GATE_T_TILE * columns])
    scores = pl.create_tile([GATE_T_TILE * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    biased = pl.create_tile([GATE_T_TILE * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for segment in pl.hardware_loop(GATE_T_TILE * columns // 64):
            logits = pl.reg.load(raw_flat, segment * 64, lanes=64)
            bias_value = pl.reg.load(bias_flat, segment * 64, lanes=64)
            relu = pl.reg.maximum(logits, zero, full)
            absolute = pl.reg.abs(logits, full)
            tail = pl.reg.muls(absolute, -1.0, full)
            tail = pl.reg.exp(tail, full)
            tail = pl.reg.adds(tail, 1.0, full)
            tail = pl.reg.log(tail, full)
            tail = pl.reg.add(relu, tail, full)
            mask = pl.reg.muls(logits, -1.0, full)
            mask = pl.reg.adds(mask, -10.0, full)
            mask = pl.reg.maximum(mask, zero, full)
            mask = pl.reg.minimum(mask, one, full)
            floor = pl.reg.minimum(logits, zero, full)
            floor = pl.reg.exp(floor, full)
            floor = pl.reg.mul(mask, floor, full)
            score = pl.reg.maximum(tail, floor, full)
            score = pl.reg.sqrt(score, full)
            _scores_written = pl.reg.store(scores, segment * 64, score)
            selection = pl.reg.add(score, bias_value, full)
            _biased_written = pl.reg.store(biased, segment * 64, selection)
    biased = pl.reshape(biased, [GATE_T_TILE, columns])
    range_row = pl.tile.arange(pl.cast(column, pl.UINT32), [1, columns], dtype=pl.UINT32)
    range_tile = pl.create_tile([GATE_T_TILE, columns], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    range_tile = pl.tile.col_expand(range_tile, range_row)
    sorted32 = pl.tile.sort32(biased, range_tile)
    if columns > 32:
        sorted_flat = pl.reshape(sorted32, [1, GATE_T_TILE * columns * 2])
        sorted64 = pl.tile.mrgsort(sorted_flat, block_len=64)
        sorted64 = pl.reshape(sorted64, [GATE_T_TILE, columns * 2])
        prefixes = _gate_prefixes(columns * 2, sorted64, 256, (columns + 127) // 128)
    else:
        prefixes = _gate_prefixes(columns * 2, sorted32, 256, 1)
    return prefixes, pl.reshape(scores, [GATE_T_TILE, columns])


@pl.jit.inline(auto_scope=False)
def _gate_route_tiles(
    columns: pl.constexpr,
    prefixes: pl.Tile[[GATE_T_TILE, SORT_PAD], pl.FP32, pl.Mem.Vec],
    scores: pl.Tile[[GATE_T_TILE, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    topk: pl.constexpr,
):
    """Gather unbiased scores for the selected expert IDs and normalize their weights."""
    pairs = pl.reinterpret_view(pl.reshape(prefixes, [GATE_T_TILE * SORT_PAD]), pl.INT32)
    score_flat = pl.reshape(scores, [GATE_T_TILE * columns])
    index_values = pl.create_tile([1, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    weight_values = pl.create_tile([1, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    index_values = pl.reshape(index_values, [64])
    weight_values = pl.reshape(weight_values, [64])
    with pl.reg_scope():
        full = pl.reg.active_mask(GATE_T_TILE * TOPK_PAD, lanes=64)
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
        value = pl.reg.div(value, sum_value, full)
        value = pl.reg.muls(value, ROUTE_SCALE, full)
        _weights_written = pl.reg.store(weight_values, 0, value, full)
    index_storage = pl.reshape(index_values, [1, 64])
    weight_storage = pl.reshape(weight_values, [1, 64])
    index_prefix = pl.tile.slice(index_storage, [1, GATE_T_TILE * TOPK_PAD], [0, 0])
    weight_prefix = pl.tile.slice(weight_storage, [1, GATE_T_TILE * TOPK_PAD], [0, 0])
    index_rows = pl.reshape(index_prefix, [GATE_T_TILE, TOPK_PAD])
    weight_rows = pl.reshape(weight_prefix, [GATE_T_TILE, TOPK_PAD])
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
        prefixes, scores = _gate_rank_rows(columns, raw, gate_bias, row, 0, experts)
        index_rows, weight_rows = _gate_route_tiles(columns, prefixes, scores, topk)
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
            acc = _gate_project_tile(xg_buf, gate_w, row, col, rows, n_tile, 1024)
            pl.store(acc, [row, col], logits)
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
    # Use 16 expert columns when all projection tiles fit in one A5 wave.
    logits = _gate_project(
        xg_buf, gate_w, active_tokens, n_experts,
        16 if (T_PAD // GATE_M_TILE) * ((n_experts + 15) // 16) <= 32 else GATE_N_TILE,
    )
    indices, weights = _gate_select_routes(
        logits, bias, indices, weights, active_tokens, topk,
        32 if n_experts <= 32 else ((n_experts + 127) // 128) * 128, n_experts,
    )
    return weights


@pl.jit.inline(auto_scope=False)
def route_and_compact(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, gate_bias: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    active_experts: pl.Tensor, route_weights: pl.Tensor, count: pl.Tensor, slots: pl.constexpr,
    n_experts: pl.constexpr = N_EXPERTS, topk: pl.constexpr = TOPK,
):
    active_tokens = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), T))
    bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
    # Project 32 expert columns per tile.
    logits = _gate_project(xg_buf, gate_w, active_tokens, n_experts, GATE_N_TILE)
    return _select_compact(
        logits, bias, active_tokens, active_experts, route_weights, count, slots, n_experts, topk,
        32 if n_experts <= 32 else ((n_experts + 127) // 128) * 128,
    )


@pl.jit.inline(auto_scope=False)
def _select_compact(
    logits: pl.Tensor, bias: pl.Tensor, active_tokens: pl.Scalar[pl.INDEX],
    active_experts: pl.Tensor, route_weights: pl.Tensor, count: pl.Tensor,
    slots: pl.constexpr, n_experts: pl.constexpr, topk: pl.constexpr, columns: pl.constexpr,
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="gate_select_compact", allow_early_resolve=True):
        active = pl.tile.full([1, slots], dtype=pl.INT32, value=-1)
        slot_map = pl.tile.full([1, (n_experts + 7) // 8 * 8], dtype=pl.INT32, value=-1)
        coefficients = pl.tile.full([slots, T_PAD], dtype=pl.FP32, value=0.0)
        used = pl.cast(0, pl.INT32)
        for start in pl.range(0, active_tokens, GATE_T_TILE):
            rows = pl.min(GATE_T_TILE, active_tokens - start)
            raw_tile = pl.load(logits, [start, 0], [GATE_T_TILE, columns], valid_shape=[rows, n_experts])
            raw = pl.set_validshape(pl.tile.fillpad(raw_tile), GATE_T_TILE, columns)
            prefixes, scores = _gate_rank_rows(columns, raw, bias, start, 0, n_experts)
            selected_ids, selected_weights = _gate_route_tiles(columns, prefixes, scores, topk)
            for local in pl.range(rows):
                for route in pl.range(topk):
                    expert = pl.read(selected_ids, [local, route])
                    slot = pl.read(slot_map, [0, expert])
                    if slot < 0:
                        slot = used
                        pl.write(slot_map, [0, expert], slot)
                        pl.write(active, [0, slot], expert)
                        used = used + pl.cast(1, pl.INT32)
                    coefficient = pl.read(selected_weights, [local, route])
                    pl.write(coefficients, [slot, start + local], coefficient)
        pl.store(active, [0, 0], active_experts)
        pl.store(coefficients, [0, 0], route_weights)
        pl.write(count, [0], used)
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
