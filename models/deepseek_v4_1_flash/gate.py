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

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pypto.language as pl
import torch
import torch.nn.functional as F

from config import FLASH as M

from config import DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK, MOE_TOKENS, EP_SIZE, N_LOCAL_EXPERTS


# model config
T = MOE_TOKENS
D = M.hidden_size
BIAS_DYN = pl.dynamic("GATE_BIAS_DYN")
ROUTE_ROWS_DYN = pl.dynamic("GATE_ROUTE_ROWS")
PAIR_WIDTH_DYN = pl.dynamic("GATE_PAIR_WIDTH")
SCORE_COLUMNS_DYN = pl.dynamic("GATE_SCORE_COLUMNS")
N_EXPERTS = EP_SIZE * N_LOCAL_EXPERTS
TOPK = M.num_experts_per_tok
ROUTE_SCALE = M.routed_scaling_factor

# tiling
GATE_BIAS_ROW_TILE = 32
GATE_T_TILE = 4
GATE_M_TILE = 16
GATE_PREFILL_SHORT_ROWS = 512
GATE_PREFILL_SHORT_M_TILE = 16
GATE_PREFILL_NARROW_K_TILE = 512
GATE_PREFILL_WIDE_K_TILE = 256
GATE_PREFILL_FUSED_CLUSTER_LIMIT_ROWS = 8192
GATE_PREFILL_FUSED_CLUSTER_LIMIT = 26
GATE_DIRECT_WIDE_M_TILE = 96
GATE_DIRECT_MAX_M_TILE = 128
GATE_PREFILL_SPLITK_CLUSTERS = 32
GATE_SPLITK_EXPERTS = 384
GATE_PREFILL_NATIVE = D == 5120 and N_EXPERTS == 384 and ROUTE_SCALE == 1.5
GATE_SPLITK_REPLAY_M_TILE = 96
GATE_SPLITK_REPLAY_128_M_TILE = 128
GATE_SPLITK_REPLAY_MAX_M_TILE = 144
GATE_SPLITK_REPLAY_N_TILE = 96
GATE_SPLITK_M_TILE = 256
GATE_SPLITK_MID_M_TILE = 128
GATE_SPLITK_N_TILE = 192
GATE_SPLITK_K_TILE = 128
GATE_SPLITK_MAD_K_TILE = GATE_SPLITK_K_TILE // 2
GATE_SPLITK_T_TILE = 8
GATE_SPLITK_BARRIER = 10
GATE_SPLITK_READY = 4
GATE_SPLITK_CREDIT = 5
GATE_SPLITK_AIV1 = 16
GATE_SPLITK_SHORT_ROWS = 1024
GATE_SPLITK_SHORT_SLICES = 8
GATE_SPLITK_LARGE_SLICES = 2
GATE_SPLITK_MID_K_CHUNKS = D // GATE_SPLITK_SHORT_SLICES // GATE_SPLITK_K_TILE
GATE_PARTIAL_TOKEN_MAJOR = 0
GATE_PARTIAL_STRIDED = 1
T_PAD = ((T + GATE_M_TILE - 1) // GATE_M_TILE) * GATE_M_TILE
QUANT_TILE = 256
QUANT_TASK_TILE = QUANT_TILE
assert D % QUANT_TASK_TILE == 0
MX_GROUP = 32
MX_SCALE_GROUPS = D // MX_GROUP
QUANT_WORKER_TILE = 24 if T > 80 else 64
TOPK_PAD = 8
SORT_PAD = TOPK_PAD * 2


MEGA_GATE_SOURCE = Path(__file__).parent / "kernels" / "mega_gate.cpp"
_CANN_GATE = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
MEGA_GATE_INCLUDES = tuple(dict.fromkeys(
    path.resolve()
    for base in (_CANN_GATE / "compiler", _CANN_GATE, _CANN_GATE / (os.uname().machine + "-linux"))
    for relative in ("asc", "asc/include", "asc/include/basic_api", "include")
    for path in (MEGA_GATE_SOURCE.parent, base / relative)
    if path.is_dir()
))


def _pick_mega_gate_config(capacity: int, n_experts: int, hidden: int = D, cores: int = 32):
    """Select (block_m, block_n, block_k, k_splits) for single-wave Split-K router projection."""
    m_pad = max(16, ((capacity + 15) // 16) * 16)
    n_pad = max(16, ((n_experts + 15) // 16) * 16)
    best = None
    for k_splits in (1, 2, 4, 8):
        if hidden % k_splits != 0:
            continue
        shape_k = hidden // k_splits
        if shape_k % 64 != 0:
            continue
        block_k = 256
        for block_m in (16, 32, 48, 64, 80, 96, 128):
            if block_m > m_pad and block_m > 16:
                continue
            for block_n in (16, 32, 48, 64, 80, 96, 128, 192):
                if block_n > min(192, n_pad) and block_n > 16:
                    continue
                m_blocks = (capacity + block_m - 1) // block_m
                n_blocks = (n_experts + block_n - 1) // block_n
                tasks = m_blocks * n_blocks * k_splits
                waves = (tasks + cores - 1) // cores
                eff_m = min(block_m, m_pad)
                eff_n = min(block_n, n_pad)
                mac_cycles = ((eff_m + 15) // 16) * ((eff_n + 15) // 16) * (shape_k // 16)
                dma_cycles = (
                    (eff_m * shape_k * 2) / 256.0
                    + (eff_n * shape_k * 2) / 128.0
                    + ((shape_k + block_k - 1) // block_k) * 16.0
                )
                fix_cycles = (eff_m * eff_n * 4) / 64.0 + 30.0
                aic_cycles = waves * (max(mac_cycles, dma_cycles) + fix_cycles)
                scratch_cycles = (2.0 * capacity * n_pad * k_splits * 4) / (cores * 128.0)
                rows_per_aiv = (capacity + 2 * cores - 1) // (2 * cores)
                vec_chunks = (n_experts + 63) // 64
                aiv_cycles = rows_per_aiv * (k_splits * vec_chunks * 6.0 + 45.0 * vec_chunks)
                key = (aic_cycles + scratch_cycles + aiv_cycles, waves, k_splits, -block_m, -block_n)
                if best is None or key < best[0]:
                    best = (key, (block_m, block_n, block_k, k_splits))
    return best[1]


def _mega_gate_scratch_elems(capacity: int, n_experts: int) -> int:
    """Size the FP32 Split-K partial buffer for _mega_gate."""
    _, _, _, k_splits = _pick_mega_gate_config(capacity, n_experts, D)
    stride = ((n_experts + 15) // 16) * 16
    return capacity * k_splits * stride


@pl.jit.extern(
    core_type="mixed", aic_source=MEGA_GATE_SOURCE, aiv_source=MEGA_GATE_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MEGA_GATE_INCLUDES,
)
def _mega_gate(
    x: pl.Tensor,
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    scratch: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    block_m: pl.Scalar[pl.INT32],
    block_n: pl.Scalar[pl.INT32],
    k_splits: pl.Scalar[pl.INT32],
    clear_tail: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def _launch_mega_gate(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    block_m: pl.constexpr,
    block_n: pl.constexpr,
    k_splits: pl.constexpr,
    scratch_elems: pl.constexpr,
    clear_tail: pl.constexpr,
):
    scratch = pl.create_tensor([scratch_elems], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mega_gate"):
        _mega_gate(
            xg_buf, gate_w, bias, scratch, indices, weights,
            num_tokens, pl.cast(block_m, pl.INT32), pl.cast(block_n, pl.INT32),
            pl.cast(k_splits, pl.INT32), pl.cast(clear_tail, pl.INT32),
        )
    return weights


@pl.jit.inline
def gather_routing_bias(
    source: pl.Tensor,
    row_ids: pl.Tensor,
    output: pl.Tensor,
    ready: pl.Scalar[pl.TASK_ID],
    n_experts: pl.constexpr,
    refresh_row_ids: pl.constexpr = False,
):
    """Gather token routing biases or copy one broadcast expert vector."""
    source_rows = pl.tensor.dim(source, 0) // n_experts
    output_rows = pl.tensor.dim(output, 0) // n_experts
    source_matrix = pl.reshape(source, [source_rows, n_experts])
    output_matrix = pl.reshape(output, [output_rows, n_experts])
    if n_experts % 32 == 0 and n_experts <= 512:
        tasks = (output_rows + GATE_BIAS_ROW_TILE - 1) // GATE_BIAS_ROW_TILE
        for task in pl.spmd(tasks, name_hint="gate_bias_gather", deps=[ready]):
            begin = task * GATE_BIAS_ROW_TILE
            end = pl.min(begin + GATE_BIAS_ROW_TILE, output_rows)
            if source_rows == 1:
                broadcast_value = pl.load(source_matrix, [0, 0], [1, n_experts], target_memory=pl.Mem.Vec)
                for row in pl.range(begin, end):
                    pl.store(broadcast_value, [row, 0], output_matrix)
            else:
                if refresh_row_ids:
                    pl.system.cacheinvalid()
                zero_row = pl.tile.full([1, n_experts], dtype=pl.FP32, value=0.0)
                for row in pl.range(begin, end):
                    source_row = pl.cast(0, pl.INT32)
                    if source_rows > 1:
                        source_row = pl.read(row_ids, [row])
                    if source_row >= 0 and source_row < source_rows:
                        gathered_value = pl.load(source_matrix, [source_row, 0], [1, n_experts], target_memory=pl.Mem.Vec)
                        pl.store(gathered_value, [row, 0], output_matrix)
                    else:
                        pl.store(zero_row, [row, 0], output_matrix)
    else:
        for row in pl.spmd(output_rows, name_hint="gate_bias_gather", deps=[ready]):
            source_row = pl.cast(0, pl.INT32)
            if source_rows > 1:
                if refresh_row_ids:
                    pl.system.cacheinvalid()
                source_row = pl.read(row_ids, [row])
            for column in pl.range(0, n_experts, 32):
                valid_columns = pl.min(32, n_experts - column)
                if source_row >= 0 and source_row < source_rows:
                    value = pl.load(source_matrix, [source_row, column], [1, 32], valid_shape=[1, valid_columns])
                    pl.store(value, [row, column], output_matrix)
                else:
                    zero = pl.tile.full([1, 32], dtype=pl.FP32, value=0.0)
                    pl.store(pl.set_validshape(zero, 1, valid_columns), [row, column], output_matrix)
    return output


@pl.jit.inline(auto_scope=False)
def _gate_splitk_prefixes(
    pairs: pl.Tile[[ROUTE_ROWS_DYN, PAIR_WIDTH_DYN], pl.FP32, pl.Mem.Vec],
    stride: pl.constexpr,
    lists: pl.constexpr,
    t_tile: pl.constexpr,
):
    """Merge sorted expert lists into one top-k prefix per row."""
    prefixes = pl.create_tile([t_tile, SORT_PAD], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    for local in pl.unroll(t_tile):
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
def _gate_token_bias(
    gate_bias: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    column: pl.Scalar[pl.INDEX],
    valid_columns: pl.Scalar[pl.INDEX],
    t_tile: pl.constexpr,
    columns: pl.constexpr,
):
    bias_rows = pl.tensor.dim(gate_bias, 0)
    rows = pl.max(0, pl.min(t_tile, bias_rows - row))
    token_bias = pl.load(
        gate_bias, [row, column], [t_tile, columns], valid_shape=[rows, valid_columns], target_memory=pl.Mem.Vec,
    )
    padded = pl.tile.fillpad(token_bias, pad_value=pl.PadValue.min)
    return pl.set_validshape(padded, t_tile, columns)


@pl.jit.inline(auto_scope=False)
def _gate_expert_ids(column: pl.Scalar[pl.INDEX], t_tile: pl.constexpr, columns: pl.constexpr):
    first = pl.cast(column, pl.UINT32)
    ids = pl.tile.arange(first, [1, columns], dtype=pl.UINT32)
    storage = pl.create_tile([t_tile, columns], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    return pl.tile.col_expand(storage, ids)


@pl.jit.inline(auto_scope=False)
def _gate_rank_tile(
    columns: pl.constexpr,
    raw: pl.Tile[[ROUTE_ROWS_DYN, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    bias: pl.Tile[[ROUTE_ROWS_DYN, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    range_tile: pl.Tile[[ROUTE_ROWS_DYN, SCORE_COLUMNS_DYN], pl.UINT32, pl.Mem.Vec],
    t_tile: pl.constexpr,
    k_slices: pl.constexpr,
    partial_layout: pl.constexpr,
    packed_selection: pl.constexpr,
    hoist_broadcast: pl.constexpr,
):
    """Reduce optional partials and select routes from the biased scores."""
    raw_flat = pl.reshape(raw, [t_tile * columns * k_slices])
    scores = pl.create_tile([t_tile * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    biased = pl.create_tile([t_tile * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    # Group token-major loads by token to step through expert segments directly.
    row_groups = 1
    if k_slices > 1:
        if partial_layout == GATE_PARTIAL_TOKEN_MAJOR:
            row_groups = t_tile
    group_segments = t_tile * columns // 64 // row_groups
    if hoist_broadcast:
        bias_flat = pl.reshape(bias, [columns])
        with pl.reg_scope():
            full = pl.reg.full_mask(lanes=64)
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            bias_0 = pl.reg.load(bias_flat, 0, lanes=64)
            bias_1 = pl.reg.load(bias_flat, 64, lanes=64)
            bias_2 = pl.reg.load(bias_flat, 128, lanes=64)
            bias_3 = pl.reg.load(bias_flat, 192, lanes=64)
            bias_4 = pl.reg.load(bias_flat, 256, lanes=64)
            bias_5 = pl.reg.load(bias_flat, 320, lanes=64)
            for token in pl.hardware_loop(t_tile):
                for column_segment in pl.unroll(columns // 64):
                    if column_segment == 0:
                        bias_value = bias_0
                    elif column_segment == 1:
                        bias_value = bias_1
                    elif column_segment == 2:
                        bias_value = bias_2
                    elif column_segment == 3:
                        bias_value = bias_3
                    elif column_segment == 4:
                        bias_value = bias_4
                    else:
                        bias_value = bias_5
                    segment = token * (columns // 64) + column_segment
                    offset = segment * 64
                    logits = pl.reg.load(raw_flat, offset, lanes=64)
                    for k_slice in pl.unroll(1, k_slices):
                        part = pl.reg.load(raw_flat, offset + k_slice * t_tile * columns, lanes=64)
                        logits = pl.reg.add(logits, part, full)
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
    else:
        bias_flat = pl.reshape(bias, [t_tile * columns])
        with pl.reg_scope():
            full = pl.reg.full_mask(lanes=64)
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            for token in pl.hardware_loop(row_groups):
                for column_segment in pl.hardware_loop(group_segments):
                    segment = token * group_segments + column_segment
                    if k_slices == 1:
                        logits = pl.reg.load(raw_flat, segment * 64, lanes=64)
                    else:
                        if partial_layout == GATE_PARTIAL_TOKEN_MAJOR:
                            offset = token * columns * k_slices + column_segment * 64
                            stride = columns
                        else:
                            offset = segment * 64
                            stride = t_tile * columns
                        logits = pl.reg.load(raw_flat, offset, lanes=64)
                        for k_slice in pl.unroll(1, k_slices):
                            part = pl.reg.load(raw_flat, offset + k_slice * stride, lanes=64)
                            logits = pl.reg.add(logits, part, full)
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
    biased = pl.reshape(biased, [t_tile, columns])
    if k_slices == 2:
        # Keep the 32-expert runs and issue their sorts as one vector repeat.
        one_row = pl.reshape(biased, [1, t_tile * columns])
        one_range = pl.reshape(range_tile, [1, t_tile * columns])
        sorted_flat = pl.tile.sort32(one_row, one_range)
        sorted32 = pl.reshape(sorted_flat, [t_tile, columns * 2])
    else:
        sorted32 = pl.tile.sort32(biased, range_tile)
    if packed_selection:
        prefixes = sorted32
    elif columns > 32:
        sorted_flat = pl.reshape(sorted32, [1, t_tile * columns * 2])
        sorted64 = pl.tile.mrgsort(sorted_flat, block_len=64)
        sorted64 = pl.reshape(sorted64, [t_tile, columns * 2])
        prefixes = _gate_splitk_prefixes(sorted64, 256, (columns + 127) // 128, t_tile)
    else:
        prefixes = _gate_splitk_prefixes(sorted32, 256, 1, t_tile)
    return prefixes, pl.reshape(scores, [t_tile, columns])


@pl.jit.inline(auto_scope=False)
def _gate_store_routes(
    columns: pl.constexpr,
    prefixes: pl.Tile[[ROUTE_ROWS_DYN, PAIR_WIDTH_DYN], pl.FP32, pl.Mem.Vec],
    scores: pl.Tile[[ROUTE_ROWS_DYN, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    indices: pl.Tensor,
    weights: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    t_tile: pl.constexpr,
    packed_selection: pl.constexpr,
    prefetch_run_head: pl.constexpr,
):
    """Gather unbiased scores for the selected expert IDs and normalize their weights."""
    if packed_selection:
        pairs = pl.reshape(prefixes, [t_tile * columns * 2])
    else:
        pairs = pl.reshape(prefixes, [t_tile * SORT_PAD])
    pair_ids = pl.reinterpret_view(pairs, pl.INT32)
    score_flat = pl.reshape(scores, [t_tile * columns])
    index_values = pl.create_tile([1, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    weight_values = pl.create_tile([1, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    index_values = pl.reshape(index_values, [64])
    weight_values = pl.reshape(weight_values, [64])
    with pl.reg_scope():
        full = pl.reg.active_mask(t_tile * TOPK_PAD, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        token = pl.reg.shift_rights(lane, 3, full)
        low_bits = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
        selected_column = pl.reg.bitwise_and(lane, low_bits, full)
        selected_mask = pl.reg.compares(selected_column, topk, full, predicate="lt")
        if packed_selection:
            runs_per_half = GATE_SPLITK_EXPERTS // 64
            live = pl.reg.compares(selected_column, pl.cast(runs_per_half, pl.UINT32), full, predicate="lt")
            token_base = pl.reg.muls(token, pl.cast(GATE_SPLITK_EXPERTS * 2, pl.UINT32), live)
            run_offset = pl.reg.muls(selected_column, 64, live)
            first = pl.reg.add(token_base, run_offset, live)
            second = pl.reg.adds(first, pl.cast(GATE_SPLITK_EXPERTS, pl.UINT32), live)
            score0 = pl.reg.gather(pairs, first, live)
            score1 = pl.reg.gather(pairs, second, live)
            if prefetch_run_head:
                queued0 = pl.reg.gather(pairs, pl.reg.adds(first, 2, live), live)
                queued1 = pl.reg.gather(pairs, pl.reg.adds(second, 2, live), live)
            selected = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
            for rank in pl.unroll(topk):
                high = pl.reg.compare(score1, score0, live, predicate="gt")
                current_score = pl.reg.select(high, score1, score0)
                current_head = pl.reg.select(high, second, first)
                max_group = pl.reg.reduce_max(current_score, live, group_size=TOPK_PAD)
                maximum = pl.reg.group_broadcast(max_group, lanes=64)
                tied = pl.reg.compare(current_score, maximum, live, predicate="eq")
                # Physical run order breaks equal-score ties.
                choice_group = pl.reg.reduce_min(current_head, tied, group_size=TOPK_PAD)
                choice = pl.reg.group_broadcast(choice_group, lanes=64)
                slot = pl.reg.compares(selected_column, pl.cast(rank, pl.UINT32), full, predicate="eq")
                expert = pl.reg.gather(pair_ids, pl.reg.adds(choice, 1, full), slot)
                selected = pl.reg.select(slot, expert, selected)
                if rank + 1 < topk:
                    winning = pl.reg.compare(current_head, choice, live, predicate="eq")
                    next_head = pl.reg.adds(choice, 2, winning)
                    if prefetch_run_head:
                        update_high = pl.reg.mask_and(winning, high)
                        update_low = pl.reg.mask_and(winning, pl.reg.mask_not(high))
                        first = pl.reg.select(update_low, next_head, first)
                        second = pl.reg.select(update_high, next_head, second)
                        score0 = pl.reg.select(update_low, queued0, score0)
                        score1 = pl.reg.select(update_high, queued1, score1)
                        if rank + 2 < topk:
                            future_head = pl.reg.adds(choice, 4, winning)
                            future_score = pl.reg.gather(pairs, future_head, winning)
                            queued0 = pl.reg.select(update_low, future_score, queued0)
                            queued1 = pl.reg.select(update_high, future_score, queued1)
                    else:
                        next_score = pl.reg.gather(pairs, next_head, winning)
                        update_high = pl.reg.mask_and(winning, high)
                        update_low = pl.reg.mask_and(winning, pl.reg.mask_not(high))
                        first = pl.reg.select(update_low, next_head, first)
                        score0 = pl.reg.select(update_low, next_score, score0)
                        second = pl.reg.select(update_high, next_head, second)
                        score1 = pl.reg.select(update_high, next_score, score1)
        else:
            pair_offset = pl.reg.muls(token, SORT_PAD, full)
            pair_offset = pl.reg.add(pair_offset, pl.reg.muls(selected_column, 2, full), full)
            pair_offset = pl.reg.adds(pair_offset, 1, full)
            selected = pl.reg.gather(pair_ids, pair_offset, full)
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
    index_prefix = pl.tile.slice(index_storage, [1, t_tile * TOPK_PAD], [0, 0])
    weight_prefix = pl.tile.slice(weight_storage, [1, t_tile * TOPK_PAD], [0, 0])
    index_rows = pl.reshape(index_prefix, [t_tile, TOPK_PAD])
    weight_rows = pl.reshape(weight_prefix, [t_tile, TOPK_PAD])
    pl.store(pl.set_validshape(index_rows, valid_rows, topk), [row, 0], indices)
    pl.store(pl.set_validshape(weight_rows, valid_rows, topk), [row, 0], weights)
    return indices, weights


@pl.jit.incore
def _zero_route_tail(
    indices: pl.InOut[pl.Tensor],
    weights: pl.InOut[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
):
    capacity = pl.tensor.dim(indices, 0)
    for start in pl.range(active_tokens, capacity, 32):
        rows = pl.min(32, capacity - start)
        zero = pl.tile.full([32, TOPK_PAD], dtype=pl.INT32, value=0)
        zero_indices = pl.set_validshape(zero, rows, topk)
        zero_weights = pl.reinterpret_view(zero, pl.FP32)
        zero_weights = pl.set_validshape(zero_weights, rows, topk)
        pl.store(zero_indices, [start, 0], indices)
        pl.store(zero_weights, [start, 0], weights)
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




def golden_gate_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sqrt-softplus routing, with bias affecting selection only."""
    scores = F.softplus(F.linear(x.float(), weight.to(torch.bfloat16).float()) / M.gate_temperature).sqrt()
    bias = correction_bias.float().reshape(-1, weight.shape[0])[:x.shape[0]]
    indices = (scores + bias).topk(M.num_experts_per_tok, dim=-1).indices
    weights = scores.gather(-1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * M.routed_scaling_factor, indices.to(torch.int32)


def prepare_routing_bias(text_bias, vision_bias, image_mask, capacity):
    """Flatten per-layer token biases in encoder input order, padding with text bias."""
    if text_bias.ndim not in (1, 2) or text_bias.shape != vision_bias.shape:
        raise ValueError("text and vision biases must have matching [experts] or [layers, experts] shapes")
    if text_bias.dtype != torch.float32 or vision_bias.dtype != torch.float32:
        raise ValueError("routing biases must have FP32 dtype")
    if text_bias.device.type != "cpu" or vision_bias.device.type != "cpu":
        raise ValueError("routing bias preparation requires CPU weights")
    mask = torch.as_tensor(image_mask, device="cpu")
    if mask.ndim != 1 or mask.dtype != torch.bool:
        raise ValueError("image_mask must be a one-dimensional boolean sequence")
    if type(capacity) is not int or capacity < max(1, mask.numel()):
        raise ValueError("capacity must be a positive integer covering the image mask")
    padded_mask = torch.zeros(capacity, dtype=torch.bool)
    padded_mask[:mask.numel()] = mask
    text = text_bias.reshape(-1, 1, text_bias.shape[-1])
    vision = vision_bias.reshape_as(text)
    return torch.where(padded_mask[None, :, None], vision, text).flatten().contiguous()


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
    k_start: pl.Scalar[pl.INDEX],
    k_width: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    valid_columns: pl.Scalar[pl.INDEX],
    columns: pl.constexpr,
    k_tile: pl.constexpr,
    m_tile: pl.constexpr,
    dynamic_rows: pl.constexpr,
    full_expert_panel: pl.constexpr,
):
    """Accumulate a contiguous K slice for one token and expert tile."""
    if dynamic_rows:
        acc = pl.create_tile([m_tile, columns], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
    else:
        acc = pl.create_tile([m_tile, columns], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for offset in pl.pipeline(0, k_width, k_tile, stage=2):
        k0 = k_start + offset
        if dynamic_rows:
            left = pl.load(x, [row, k0], [m_tile, k_tile], valid_shape=[valid_rows, k_tile], target_memory=pl.Mem.Mat)
        else:
            left = pl.load(x, [row, k0], [m_tile, k_tile], target_memory=pl.Mem.Mat)
        right = pl.load(
            gate_w, [column, k0], [columns, k_tile], valid_shape=[valid_columns, k_tile],
            target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_LAST_VICTIM,
        )
        if full_expert_panel:
            right = pl.set_validshape(right, columns, k_tile)
        right = pl.tile.transpose_view(right)
        acc = pl.tile.matmul_acc(acc, left, right, init_cond=offset == 0)
    return acc


def _prefill_large_gate_m_tile(capacity: int) -> int:
    if capacity >= 4096 and capacity % 64 == 0:
        return 64
    if capacity % 32 == 0:
        return 32
    return GATE_M_TILE


def _prefill_replay_gate_m_tile(capacity: int, topk: int) -> int:
    if GATE_PREFILL_NATIVE and capacity <= GATE_SPLITK_REPLAY_M_TILE and topk == 6:
        return GATE_M_TILE
    padded_replay = (GATE_PREFILL_SHORT_ROWS + GATE_SPLITK_REPLAY_M_TILE - 1) // GATE_SPLITK_REPLAY_M_TILE
    padded_replay *= GATE_SPLITK_REPLAY_M_TILE
    if capacity < padded_replay and capacity % GATE_SPLITK_REPLAY_M_TILE != 0:
        upper = min(capacity, GATE_SPLITK_REPLAY_MAX_M_TILE)
        return next(tile for tile in range(upper, GATE_M_TILE - 1, -GATE_M_TILE) if capacity % tile == 0)
    return GATE_SPLITK_REPLAY_M_TILE


@pl.jit.inline(auto_scope=False)
def _gate_mid_load_pair(
    tokens: pl.Tensor,
    weights: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    column: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    k: pl.Scalar[pl.INDEX],
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
):
    left = pl.load(
        tokens, [row, k], [m_tile, k_tile], valid_shape=[rows, k_tile], target_memory=pl.Mem.Mat,
    )
    right = pl.load(
        weights, [column, k], [n_tile, k_tile],
        target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_LAST_VICTIM,
    )
    left = pl.set_validshape(left, m_tile, k_tile)
    return left, pl.tile.transpose_view(right)


@pl.jit.incore(level=pl.Level.AIC)
def _gate_splitk_project(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_slices: pl.constexpr,
    partial_layout: pl.constexpr,
):
    """Project one token panel, expert panel and K slice per AIC in each wave."""
    pl.func_attr({"split_aiv": True})
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    n_panels = GATE_SPLITK_EXPERTS // n_tile
    workers_per_panel = n_panels * k_slices
    panels_per_wave = workers // workers_per_panel
    k_width = D // k_slices
    weight_rows = pl.min(n_tile, pl.tensor.dim(gate_w, 0))
    plane_rows = pl.tensor.dim(partials, 0)
    if partial_layout != GATE_PARTIAL_TOKEN_MAJOR:
        plane_rows = plane_rows // k_slices
    row_tiles = (active_tokens + m_tile - 1) // m_tile
    waves = (row_tiles + panels_per_wave - 1) // panels_per_wave
    for wave in pl.range(waves):
        block = wave * workers + worker
        if block < row_tiles * workers_per_panel:
            row = block // workers_per_panel * m_tile
            column = block // k_slices % n_panels * n_tile
            k_slice = block % k_slices
            rows = pl.min(m_tile, plane_rows - row)
            if partial_layout == GATE_PARTIAL_STRIDED and k_slices == GATE_SPLITK_SHORT_SLICES:
                acc = pl.create_tile([m_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
                # Stage two operand pairs and issue each pair as two MAD fragments.
                first_k = k_slice * k_width
                left0, right0 = _gate_mid_load_pair(
                    xg_buf, gate_w, row, column, rows, first_k, m_tile, n_tile, GATE_SPLITK_K_TILE,
                )
                left1, right1 = _gate_mid_load_pair(
                    xg_buf, gate_w, row, column, rows, first_k + GATE_SPLITK_K_TILE, m_tile, n_tile, GATE_SPLITK_K_TILE,
                )
                for chunk in pl.unroll(GATE_SPLITK_MID_K_CHUNKS):
                    current_left = pl.set_validshape(left0, rows, GATE_SPLITK_K_TILE)
                    a_low = pl.tile.extract(current_left, 0, 0, [m_tile, GATE_SPLITK_MAD_K_TILE], target_memory=pl.Mem.Left)
                    a_high = pl.tile.extract(
                        current_left, 0, GATE_SPLITK_MAD_K_TILE, [m_tile, GATE_SPLITK_MAD_K_TILE],
                        target_memory=pl.Mem.Left,
                    )
                    b_low = pl.tile.extract(right0, 0, 0, [GATE_SPLITK_MAD_K_TILE, n_tile], target_memory=pl.Mem.Right)
                    b_high = pl.tile.extract(
                        right0, GATE_SPLITK_MAD_K_TILE, 0, [GATE_SPLITK_MAD_K_TILE, n_tile],
                        target_memory=pl.Mem.Right,
                    )
                    left0 = left1
                    right0 = right1
                    if chunk + 2 < GATE_SPLITK_MID_K_CHUNKS:
                        left1, right1 = _gate_mid_load_pair(
                            xg_buf, gate_w, row, column, rows, first_k + (chunk + 2) * GATE_SPLITK_K_TILE,
                            m_tile, n_tile, GATE_SPLITK_K_TILE,
                        )
                    acc = pl.tile.matmul_acc(acc, a_low, b_low, init_cond=chunk == 0)
                    acc = pl.tile.matmul_acc(acc, a_high, b_high)
            else:
                k_start = k_slice * k_width
                acc = _gate_project_tile(
                    xg_buf, gate_w, row, column, k_start, k_width, rows, weight_rows,
                    n_tile, GATE_SPLITK_K_TILE, m_tile, True, False,
                )
            valid = pl.set_validshape(acc, rows, n_tile)
            if partial_layout == GATE_PARTIAL_TOKEN_MAJOR:
                partials = pl.store(valid, [row, k_slice * GATE_SPLITK_EXPERTS + column], partials)
            else:
                partials = pl.store(valid, [k_slice * plane_rows + row, column], partials)
        # Publish all Split-K stores on FIX before any AIV loads the wave.
        pl.system.sync_set(GATE_SPLITK_BARRIER, pipe=pl.PipeType.FIX, ffts_mode=0)
        pl.system.sync_wait(GATE_SPLITK_BARRIER, pipe=pl.PipeType.FIX)
        if wave > 0:
            pl.system.wait_intra_block(GATE_SPLITK_CREDIT, pipe=pl.PipeType.FIX)
            if k_slices != GATE_SPLITK_SHORT_SLICES:
                pl.system.wait_intra_block(GATE_SPLITK_CREDIT + GATE_SPLITK_AIV1, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(GATE_SPLITK_READY, pipe=pl.PipeType.FIX)
        if k_slices != GATE_SPLITK_SHORT_SLICES:
            pl.system.set_intra_block(GATE_SPLITK_READY + GATE_SPLITK_AIV1, pipe=pl.PipeType.FIX)
    return partials


@pl.jit.inline(auto_scope=False)
def _gate_splitk_select_body(
    partials: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_slices: pl.constexpr,
    t_tile: pl.constexpr,
    partial_layout: pl.constexpr,
    row_stages: pl.constexpr,
):
    """Reduce K slice outputs and select routes while AIC projects the next wave."""
    cube_workers = pl.tile.get_block_num()
    if k_slices == GATE_SPLITK_SHORT_SLICES:
        worker = pl.tile.get_block_idx()
        workers = cube_workers
    else:
        worker = pl.tile.get_block_idx() * 2 + pl.tile.get_subblock_idx()
        workers = cube_workers * 2
    panels_per_wave = cube_workers // (GATE_SPLITK_EXPERTS // n_tile * k_slices)
    wave_rows = panels_per_wave * m_tile
    waves = (active_tokens + wave_rows - 1) // wave_rows
    valid_columns = pl.min(GATE_SPLITK_EXPERTS, pl.tensor.dim(bias, 1))
    broadcast_vector = pl.tile.full([1, GATE_SPLITK_EXPERTS], dtype=pl.FP32, value=0.0)
    shared_bias = pl.create_tile([t_tile, GATE_SPLITK_EXPERTS], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if pl.tensor.dim(bias, 0) == 1:
        if k_slices == 2:
            broadcast_vector = pl.load(
                bias, [0, 0], [1, GATE_SPLITK_EXPERTS], target_memory=pl.Mem.Vec,
            )
        else:
            bias_row = pl.load(
                bias, [0, 0], [1, GATE_SPLITK_EXPERTS], valid_shape=[1, valid_columns], target_memory=pl.Mem.Vec,
            )
            shared_bias = pl.tile.col_expand(shared_bias, bias_row)
    padded_broadcast_vector = pl.tile.fillpad(broadcast_vector, pad_value=pl.PadValue.min)
    full_broadcast_vector = pl.set_validshape(padded_broadcast_vector, 1, GATE_SPLITK_EXPERTS)
    ids = _gate_expert_ids(0, t_tile, GATE_SPLITK_EXPERTS)
    # Reinterpret the packed workspace only inside AIV for a strided DMA.
    if partial_layout == GATE_PARTIAL_STRIDED:
        projected_rows = pl.tensor.dim(partials, 0) // k_slices
        read_partials = pl.tensor.view(partials, [k_slices, projected_rows * GATE_SPLITK_EXPERTS])
    else:
        read_partials = partials
    for wave in pl.range(waves):
        pl.system.wait_intra_block(GATE_SPLITK_READY, pipe=pl.PipeType.MTE2)
        first_row = wave * wave_rows
        end_row = pl.min(active_tokens, first_row + wave_rows)
        row_start = first_row + worker * t_tile
        row_end = end_row
        row_stride = workers * t_tile
        if row_stages == 2:
            rows_per_worker = m_tile // ((GATE_SPLITK_EXPERTS // n_tile) * k_slices * 2)
            row_start = first_row + worker * rows_per_worker
            row_end = pl.min(end_row, row_start + rows_per_worker)
            row_stride = t_tile
        for row in pl.pipeline(row_start, row_end, row_stride, stage=row_stages):
            rows = pl.min(t_tile, row_end - row)
            if k_slices == 2:
                raw = pl.load(
                    read_partials, [0, row * GATE_SPLITK_EXPERTS], [k_slices, t_tile * GATE_SPLITK_EXPERTS],
                    target_memory=pl.Mem.Vec,
                )
                if pl.tensor.dim(bias, 0) == 1:
                    prefixes, scores = _gate_rank_tile(
                        GATE_SPLITK_EXPERTS, raw, full_broadcast_vector, ids,
                        t_tile, k_slices, GATE_PARTIAL_STRIDED, True, True,
                    )
                else:
                    row_bias = _gate_token_bias(bias, row, 0, valid_columns, t_tile, GATE_SPLITK_EXPERTS)
                    prefixes, scores = _gate_rank_tile(
                        GATE_SPLITK_EXPERTS, raw, row_bias, ids,
                        t_tile, k_slices, GATE_PARTIAL_STRIDED, True, False,
                    )
            else:
                if pl.tensor.dim(bias, 0) == 1:
                    row_bias = pl.tile.fillpad(shared_bias, pad_value=pl.PadValue.min)
                else:
                    row_bias = _gate_token_bias(bias, row, 0, valid_columns, t_tile, GATE_SPLITK_EXPERTS)
                if partial_layout == GATE_PARTIAL_TOKEN_MAJOR:
                    raw = pl.load(partials, [row, 0], [t_tile, GATE_SPLITK_EXPERTS * k_slices], target_memory=pl.Mem.Vec)
                    prefixes, scores = _gate_rank_tile(
                        GATE_SPLITK_EXPERTS, raw, row_bias, ids,
                        t_tile, k_slices, GATE_PARTIAL_TOKEN_MAJOR, False, False,
                    )
                else:
                    raw = pl.load(
                        read_partials, [0, row * GATE_SPLITK_EXPERTS], [k_slices, t_tile * GATE_SPLITK_EXPERTS],
                        target_memory=pl.Mem.Vec,
                    )
                    prefixes, scores = _gate_rank_tile(
                        GATE_SPLITK_EXPERTS, raw, row_bias, ids,
                        t_tile, k_slices, GATE_PARTIAL_STRIDED, True, False,
                    )
            indices, weights = _gate_store_routes(
                GATE_SPLITK_EXPERTS, prefixes, scores, indices, weights, row, rows, topk, t_tile, partial_layout == GATE_PARTIAL_STRIDED, k_slices == 2,
            )
        # The credit protects reuse of the ready event by the next wave.
        if wave + 1 < waves:
            pl.system.set_intra_block(GATE_SPLITK_CREDIT, pipe=pl.PipeType.MTE3)
    return indices, weights


@pl.jit.incore(level=pl.Level.AIV)
def _gate_splitk_select(
    partials: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_slices: pl.constexpr,
    t_tile: pl.constexpr,
    partial_layout: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE, "dual_aiv_dispatch": True})
    return _gate_splitk_select_body(
        partials, bias, indices, weights, active_tokens, topk, m_tile, n_tile, k_slices, t_tile, partial_layout,
        2 if k_slices == 2 else 1,
    )


@pl.jit.incore(level=pl.Level.AIV)
def _gate_splitk_select_one_aiv(
    partials: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_slices: pl.constexpr,
    t_tile: pl.constexpr,
    partial_layout: pl.constexpr,
):
    pl.func_attr({"split": pl.SplitMode.NONE})
    return _gate_splitk_select_body(
        partials, bias, indices, weights, active_tokens, topk, m_tile, n_tile, k_slices, t_tile, partial_layout, 1,
    )


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _gate_splitk_group(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_slices: pl.constexpr,
    t_tile: pl.constexpr,
    partial_layout: pl.constexpr,
):
    """Run projection, reduction and route selection in one mixed launch."""
    _gate_splitk_project(xg_buf, gate_w, partials, active_tokens, m_tile, n_tile, k_slices, partial_layout)
    # Keep the second vector lane available for sibling Prefill tasks on short launches.
    if k_slices == GATE_SPLITK_SHORT_SLICES:
        indices, weights = _gate_splitk_select_one_aiv(
            partials, bias, indices, weights, active_tokens, topk, m_tile, n_tile, k_slices, t_tile, partial_layout,
        )
    else:
        indices, weights = _gate_splitk_select(
            partials, bias, indices, weights, active_tokens, topk, m_tile, n_tile, k_slices, t_tile, partial_layout,
        )
    return indices, weights


@pl.jit.inline(auto_scope=False)
def _launch_gate_dsl(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    plane_rows: pl.Scalar[pl.INDEX],
    n_experts: pl.constexpr,
    topk: pl.constexpr,
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    k_slices: pl.constexpr,
    t_tile: pl.constexpr,
    partial_layout: pl.constexpr,
):
    """Launch one fused Gate with local or split K accumulation."""
    if k_slices == 1:
        row_tiles = (plane_rows + m_tile - 1) // m_tile
        vector_groups = pl.max(1, pl.system.available_aiv_count() // 2)
        groups = pl.min(pl.system.available_cluster_count(), vector_groups)
        workers = pl.max(1, pl.min(row_tiles, groups))
        if active_tokens >= GATE_PREFILL_FUSED_CLUSTER_LIMIT_ROWS:
            workers = pl.min(workers, GATE_PREFILL_FUSED_CLUSTER_LIMIT)
        with pl.spmd(workers, name_hint="gate_project_select_wide"):
            worker = pl.tile.get_block_idx()
            for block in pl.range(worker, row_tiles, pl.tile.get_block_num()):
                start = block * m_tile
                k_width = pl.tensor.dim(xg_buf, 1)
                valid_rows = pl.min(m_tile, pl.tensor.dim(xg_buf, 0) - start)
                valid_columns = pl.min(n_tile, pl.tensor.dim(gate_w, 0))
                acc = _gate_project_tile(
                    xg_buf, gate_w, start, 0, 0, k_width, valid_rows, valid_columns,
                    n_tile, k_tile, m_tile, m_tile != GATE_M_TILE, n_experts < 16,
                )
                full_acc = pl.set_validshape(acc, m_tile, n_tile)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    raw = pl.aiv_shard(full_acc)
                    lane_start = start + lane * (m_tile // 2)
                    live_rows = pl.max(0, pl.min(m_tile // 2, active_tokens - lane_start))
                    ids = _gate_expert_ids(0, t_tile, n_tile)
                    for offset in pl.range(0, live_rows, t_tile):
                        row = lane_start + offset
                        rows = pl.min(t_tile, live_rows - offset)
                        raw_rows = pl.tile.slice(raw, [t_tile, n_tile], [offset, 0])
                        contiguous_rows = pl.tile.move(raw_rows, target_memory=pl.Mem.Vec)
                        if n_tile != n_experts:
                            valid = pl.set_validshape(contiguous_rows, t_tile, n_experts)
                            contiguous_rows = pl.set_validshape(pl.tile.fillpad(valid), t_tile, n_tile)
                        if pl.tensor.dim(bias, 0) == 1:
                            bias_row = pl.load(
                                bias, [0, 0], [1, n_tile], valid_shape=[1, n_experts],
                                target_memory=pl.Mem.Vec,
                            )
                            bias_row = pl.set_validshape(pl.tile.fillpad(bias_row, pad_value=pl.PadValue.min), 1, n_tile)
                            storage = pl.create_tile([t_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                            tile_bias = pl.tile.fillpad(pl.tile.col_expand(storage, bias_row), pad_value=pl.PadValue.min)
                        else:
                            tile_bias = _gate_token_bias(bias, row, 0, n_experts, t_tile, n_tile)
                        prefixes, scores = _gate_rank_tile(
                            n_tile, contiguous_rows, tile_bias, ids, t_tile,
                            k_slices, partial_layout, False, False,
                        )
                        _gate_store_routes(n_tile, prefixes, scores, indices, weights, row, rows, topk,
                                           t_tile, False, False)
    else:
        if partial_layout == GATE_PARTIAL_TOKEN_MAJOR:
            partial_rows = plane_rows
            partial_columns = n_experts * k_slices
        else:
            partial_rows = k_slices * plane_rows
            partial_columns = n_experts
        partials = pl.create_tensor([partial_rows, partial_columns], dtype=pl.FP32)
        with pl.spmd(GATE_PREFILL_SPLITK_CLUSTERS, sync_start=True, name_hint="gate_project_select_splitk"):
            indices, weights = _gate_splitk_group(
                xg_buf, gate_w, bias, partials, indices, weights, active_tokens, topk,
                m_tile, n_tile, k_slices, t_tile, partial_layout,
            )
    return weights


def _prefill_gate_external(
    *, mode: str, experts: int = GATE_SPLITK_EXPERTS, topk: int = 6,
    replay_m_tile: int = GATE_SPLITK_REPLAY_M_TILE,
):
    """Bind the Cube and vector entries of one native Gate variant."""
    kernels = Path(__file__).resolve().parent / "kernels"
    text = f'#define PREFILL_GATE_MODE {mode}\n'
    if experts != GATE_SPLITK_EXPERTS:
        text += f'#define FUSED_GATE_REPLAY_EXPERTS {experts}\n'
        text += f'#define FUSED_GATE_TOPK {topk}\n'
    if replay_m_tile != GATE_SPLITK_REPLAY_M_TILE:
        text += f'#define FUSED_GATE_REPLAY_M_TILE {replay_m_tile}\n'
    text += '#include "prefill_gate.cpp"\n'
    digest = hashlib.sha256(text.encode())
    for name in ("prefill_gate.cpp", "prefill_gate_route_math.hpp"):
        digest.update((kernels / name).read_bytes())

    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    directory = cache / "pypto-lib" / "prefill-gate" / digest.hexdigest()
    source = directory / "entry.cpp"
    if not source.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temporary:
            temporary.write(text)
        Path(temporary.name).replace(source)
    return pl.jit.extern(
        core_type="mixed", aic_source=source, aiv_source=source,
        dual_aiv_dispatch=mode in ("Large", "Direct"), include_dirs=(kernels,),
    )


@_prefill_gate_external(mode="Replay")
def _gate_prefill_replay_native(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Replay", replay_m_tile=GATE_SPLITK_REPLAY_128_M_TILE)
def _gate_prefill_replay_128_native(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Replay", experts=DSPARK_N_ROUTED_EXPERTS, topk=DSPARK_NUM_EXPERTS_PER_TOK)
def _gate_draft_replay_native(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Replay", experts=DSPARK_N_ROUTED_EXPERTS, topk=TOPK)
def _gate_narrow_replay_native(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@pl.jit.inline(auto_scope=False)
def _gate_narrow_replay(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    n_experts: pl.constexpr,
    topk: pl.constexpr,
):
    """Project one Replay wave for the 128-expert router."""
    compact_rows = (active_tokens + GATE_M_TILE - 1) // GATE_M_TILE * GATE_M_TILE
    rows = pl.min(pl.tensor.dim(xg_buf, 0), compact_rows)
    partials = pl.create_tensor([rows, n_experts * GATE_SPLITK_SHORT_SLICES], dtype=pl.FP32)
    with pl.spmd(GATE_PREFILL_SPLITK_CLUSTERS, sync_start=True, name_hint="gate_project_select_splitk"):
        if topk == DSPARK_NUM_EXPERTS_PER_TOK:
            _gate_draft_replay_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
        else:
            _gate_narrow_replay_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)


@pl.jit.inline(auto_scope=False)
def _gate_prefill_replay(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    capacity: pl.constexpr,
    m_tile: pl.constexpr,
):
    """Pack all K slice outputs for each replay token into one row."""
    row_tiles = (active_tokens + m_tile - 1) // m_tile
    plane_rows = pl.min(pl.tensor.dim(xg_buf, 0), row_tiles * m_tile)
    native_replay = (
        capacity <= GATE_SPLITK_REPLAY_M_TILE
        or capacity == GATE_SPLITK_REPLAY_128_M_TILE
        or m_tile == GATE_SPLITK_REPLAY_M_TILE
    )
    if GATE_PREFILL_NATIVE and topk == 6 and native_replay:
        if capacity == GATE_SPLITK_REPLAY_128_M_TILE:
            compact_rows = (active_tokens + GATE_M_TILE - 1) // GATE_M_TILE * GATE_M_TILE
            plane_rows = pl.min(plane_rows, compact_rows)
        partials = pl.create_tensor([plane_rows, GATE_SPLITK_EXPERTS * GATE_SPLITK_SHORT_SLICES], dtype=pl.FP32)
        with pl.spmd(GATE_PREFILL_SPLITK_CLUSTERS, sync_start=True, name_hint="gate_project_select_splitk"):
            if capacity == GATE_SPLITK_REPLAY_128_M_TILE:
                _gate_prefill_replay_128_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
            else:
                _gate_prefill_replay_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
    else:
        _launch_gate_dsl(
            xg_buf, gate_w, bias, indices, weights, active_tokens, plane_rows,
            GATE_SPLITK_EXPERTS, topk, m_tile, GATE_SPLITK_REPLAY_N_TILE, GATE_SPLITK_K_TILE,
            GATE_SPLITK_SHORT_SLICES, 3 if m_tile % 3 == 0 else 4, GATE_PARTIAL_TOKEN_MAJOR,
        )
    return weights


@_prefill_gate_external(mode="Mid")
def _gate_prefill_mid_native(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Large")
def _gate_prefill_large_native(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Direct")
def _gate_direct_384_native(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX], tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Direct", experts=DSPARK_N_ROUTED_EXPERTS, topk=TOPK)
def _gate_direct_128_native(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX], tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Direct", experts=DSPARK_N_ROUTED_EXPERTS, topk=DSPARK_NUM_EXPERTS_PER_TOK)
def _gate_direct_draft_native(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX], tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Direct", experts=32, topk=TOPK)
def _gate_direct_32_native(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX], tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Direct", experts=96, topk=TOPK)
def _gate_direct_96_native(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX], tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Direct", experts=32, topk=DSPARK_NUM_EXPERTS_PER_TOK)
def _gate_direct_draft_32_native(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX], tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@_prefill_gate_external(mode="Direct", experts=96, topk=DSPARK_NUM_EXPERTS_PER_TOK)
def _gate_direct_draft_96_native(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INDEX], tile_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return weights


@pl.jit.inline(auto_scope=False)
def _gate_prefill_strided(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    k_slices: pl.constexpr,
    m_tile: pl.constexpr,
    short_capacity: pl.constexpr,
):
    """Allocate the active Split-K partials for a mixed launch."""
    row_tiles = (active_tokens + m_tile - 1) // m_tile
    plane_rows = pl.min(pl.tensor.dim(xg_buf, 0), row_tiles * m_tile)
    if k_slices == GATE_SPLITK_SHORT_SLICES:
        plane_rows = short_capacity
    native_mid = GATE_PREFILL_NATIVE and topk == 6 and k_slices == GATE_SPLITK_SHORT_SLICES
    native_large = GATE_PREFILL_NATIVE and topk == 6 and k_slices == GATE_SPLITK_LARGE_SLICES
    # Keep the DSL two-slice schedule for shared bias.
    if native_mid or (native_large and pl.tensor.dim(bias, 0) > 1):
        if k_slices == GATE_SPLITK_SHORT_SLICES:
            plane_rows = (plane_rows + GATE_SPLITK_T_TILE - 1) // GATE_SPLITK_T_TILE * GATE_SPLITK_T_TILE
        partials = pl.create_tensor([k_slices * plane_rows, GATE_SPLITK_EXPERTS], dtype=pl.FP32)
        with pl.spmd(GATE_PREFILL_SPLITK_CLUSTERS, sync_start=True, name_hint="gate_project_select_splitk"):
            if k_slices == GATE_SPLITK_SHORT_SLICES:
                _gate_prefill_mid_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
            else:
                _gate_prefill_large_native(xg_buf, gate_w, bias, partials, indices, weights, active_tokens)
    else:
        _launch_gate_dsl(
            xg_buf, gate_w, bias, indices, weights, active_tokens, plane_rows,
            GATE_SPLITK_EXPERTS, topk, m_tile, GATE_SPLITK_N_TILE, GATE_SPLITK_K_TILE,
            k_slices, GATE_SPLITK_T_TILE, GATE_PARTIAL_STRIDED,
        )
    return weights


@pl.jit.inline(auto_scope=False)
def _launch_gate_direct(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    n_experts: pl.constexpr,
    topk: pl.constexpr,
    m_tile: pl.Scalar[pl.INDEX],
    groups: pl.Scalar[pl.INDEX],
):
    row_tiles = (active_tokens + m_tile - 1) // m_tile
    workers = pl.max(1, pl.min(row_tiles, groups))
    with pl.spmd(workers, name_hint="gate_project_select_direct"):
        if n_experts == GATE_SPLITK_EXPERTS:
            _gate_direct_384_native(xg_buf, gate_w, bias, indices, weights, active_tokens, m_tile)
        elif n_experts == 32:
            if topk == DSPARK_NUM_EXPERTS_PER_TOK:
                _gate_direct_draft_32_native(xg_buf, gate_w, bias, indices, weights, active_tokens, m_tile)
            else:
                _gate_direct_32_native(xg_buf, gate_w, bias, indices, weights, active_tokens, m_tile)
        elif n_experts == 96:
            if topk == DSPARK_NUM_EXPERTS_PER_TOK:
                _gate_direct_draft_96_native(xg_buf, gate_w, bias, indices, weights, active_tokens, m_tile)
            else:
                _gate_direct_96_native(xg_buf, gate_w, bias, indices, weights, active_tokens, m_tile)
        elif topk == DSPARK_NUM_EXPERTS_PER_TOK:
            _gate_direct_draft_native(xg_buf, gate_w, bias, indices, weights, active_tokens, m_tile)
        else:
            _gate_direct_128_native(xg_buf, gate_w, bias, indices, weights, active_tokens, m_tile)


@pl.jit.inline(auto_scope=False)
def _gate_prefill_direct(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    active_tokens: pl.Scalar[pl.INDEX],
    n_experts: pl.constexpr,
    topk: pl.constexpr,
    capacity: pl.constexpr,
):
    use_native = D == 5120 and ROUTE_SCALE == 1.5 and (
        (n_experts == GATE_SPLITK_EXPERTS and topk == 6)
        or (
            (n_experts == 32 or n_experts == 96 or n_experts == DSPARK_N_ROUTED_EXPERTS)
            and (topk == TOPK or topk == DSPARK_NUM_EXPERTS_PER_TOK)
        )
    )
    if use_native:
        groups = pl.min(pl.system.available_cluster_count(), pl.max(1, pl.system.available_aiv_count() // 2))
        groups = pl.max(1, groups)
        if active_tokens >= GATE_PREFILL_FUSED_CLUSTER_LIMIT_ROWS:
            groups = pl.min(groups, GATE_PREFILL_FUSED_CLUSTER_LIMIT)
        m_tile = pl.cast(GATE_PREFILL_SHORT_M_TILE, pl.INDEX)
        if active_tokens > GATE_PREFILL_SHORT_ROWS:
            if capacity >= 4096 and capacity % 64 == 0:
                m_tile = pl.cast(64, pl.INDEX)
                if n_experts == GATE_SPLITK_EXPERTS:
                    # Choose the smallest row tile that attains the minimum number of passes.
                    rows_base = groups * 64
                    rows_wide = groups * GATE_DIRECT_WIDE_M_TILE
                    rows_max = groups * GATE_DIRECT_MAX_M_TILE
                    passes_base = (active_tokens + rows_base - 1) // rows_base
                    passes_wide = (active_tokens + rows_wide - 1) // rows_wide
                    passes_max = (active_tokens + rows_max - 1) // rows_max
                    if passes_max < passes_wide:
                        m_tile = pl.cast(GATE_DIRECT_MAX_M_TILE, pl.INDEX)
                    elif passes_wide < passes_base:
                        m_tile = pl.cast(GATE_DIRECT_WIDE_M_TILE, pl.INDEX)
            elif capacity % 32 == 0:
                m_tile = pl.cast(32, pl.INDEX)
        if (n_experts == 32 or n_experts == 96) and groups < GATE_PREFILL_SPLITK_CLUSTERS:
            # Keep the active rows in a single pass when a wider tile fits.
            if groups * 48 < active_tokens and active_tokens <= groups * 64:
                m_tile = pl.cast(64, pl.INDEX)
            elif groups * 32 < active_tokens and active_tokens <= groups * 48:
                m_tile = pl.cast(48, pl.INDEX)
            elif groups * GATE_PREFILL_SHORT_M_TILE < active_tokens and active_tokens <= groups * 32:
                m_tile = pl.cast(32, pl.INDEX)
        _launch_gate_direct(xg_buf, gate_w, bias, indices, weights, active_tokens, n_experts, topk, m_tile, groups)
    elif active_tokens > GATE_PREFILL_SHORT_ROWS:
        _launch_gate_dsl(
            xg_buf, gate_w, bias, indices, weights, active_tokens, active_tokens,
            n_experts, topk, _prefill_large_gate_m_tile(capacity),
            32 if n_experts <= 32 else (n_experts + 127) // 128 * 128,
            GATE_PREFILL_NARROW_K_TILE if n_experts <= 128 else GATE_PREFILL_WIDE_K_TILE,
            1, GATE_T_TILE, GATE_PARTIAL_TOKEN_MAJOR,
        )
    else:
        _launch_gate_dsl(
            xg_buf, gate_w, bias, indices, weights, active_tokens, active_tokens,
            n_experts, topk, GATE_PREFILL_SHORT_M_TILE,
            32 if n_experts <= 32 else (n_experts + 127) // 128 * 128,
            GATE_PREFILL_NARROW_K_TILE if n_experts <= 128 else GATE_PREFILL_WIDE_K_TILE,
            1, GATE_T_TILE, GATE_PARTIAL_TOKEN_MAJOR,
        )


@pl.jit.inline
def _route_fused_tokens_general(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Tensor,
    weights: pl.Tensor,
    n_experts: pl.constexpr,
    topk: pl.constexpr,
    capacity: pl.constexpr,
):
    """Select routes for other expert counts in one mixed task."""
    active_tokens = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), capacity))
    bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
    if active_tokens > 0:
        if (
            D == 5120 and n_experts == DSPARK_N_ROUTED_EXPERTS
            and (topk == DSPARK_NUM_EXPERTS_PER_TOK or topk == TOPK)
            and capacity <= GATE_SPLITK_REPLAY_M_TILE
            and pl.system.available_cluster_count() == GATE_PREFILL_SPLITK_CLUSTERS
        ):
            _gate_narrow_replay(xg_buf, gate_w, bias, indices, weights, active_tokens, n_experts, topk)
        else:
            _gate_prefill_direct(xg_buf, gate_w, bias, indices, weights, active_tokens, n_experts, topk, capacity)
    return weights


@pl.jit.inline
def route_fused_tokens(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Tensor,
    weights: pl.Tensor,
    n_experts: pl.constexpr,
    topk: pl.constexpr,
    capacity: pl.constexpr,
):
    """Select 384-expert routes in a fused Cube and AIV task."""
    active_tokens = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), capacity))
    bias_rows = pl.tensor.dim(gate_bias, 0) // n_experts
    bias = pl.reshape(gate_bias, [bias_rows, n_experts])
    if active_tokens > 0:
        if pl.system.available_cluster_count() != GATE_PREFILL_SPLITK_CLUSTERS:
            _gate_prefill_direct(xg_buf, gate_w, bias, indices, weights, active_tokens, n_experts, topk, capacity)
        elif active_tokens <= GATE_PREFILL_SHORT_ROWS:
            _gate_prefill_replay(
                xg_buf, gate_w, bias, indices, weights, active_tokens, topk, capacity,
                _prefill_replay_gate_m_tile(capacity, topk),
            )
        elif active_tokens <= GATE_SPLITK_SHORT_ROWS:
            _gate_prefill_strided(
                xg_buf, gate_w, bias, indices, weights, active_tokens, topk, GATE_SPLITK_SHORT_SLICES,
                GATE_SPLITK_MID_M_TILE,
                capacity if capacity < GATE_SPLITK_SHORT_ROWS else GATE_SPLITK_SHORT_ROWS,
            )
        else:
            _gate_prefill_strided(
                xg_buf, gate_w, bias, indices, weights, active_tokens, topk, GATE_SPLITK_LARGE_SLICES,
                GATE_SPLITK_M_TILE, GATE_SPLITK_SHORT_ROWS,
            )
    return weights


@pl.jit.inline
def _complete_routes(
    indices: pl.Tensor,
    weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    topk: pl.constexpr,
    capacity: pl.constexpr,
):
    active_tokens = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), capacity))
    if active_tokens < capacity:
        with pl.spmd(1, name_hint="gate_clear_route_tail"):
            indices, weights = _zero_route_tail(indices, weights, active_tokens, topk)
    return weights


def _make_decode_router(fused_route):
    @pl.jit.inline
    def route_decode(
        xg_buf: pl.Tensor,
        gate_w: pl.Tensor,
        gate_bias: pl.Tensor,
        num_tokens: pl.Scalar[pl.INT32],
        indices: pl.Tensor,
        weights: pl.Tensor,
        n_experts: pl.constexpr,
        topk: pl.constexpr,
        capacity: pl.constexpr,
    ):
        if capacity <= 512 and n_experts <= 384 and topk <= 16:
            bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
            _launch_mega_gate(
                xg_buf, gate_w, bias, indices, weights, num_tokens,
                _pick_mega_gate_config(capacity, n_experts)[0], _pick_mega_gate_config(capacity, n_experts)[1],
                _pick_mega_gate_config(capacity, n_experts)[3], _mega_gate_scratch_elems(capacity, n_experts), 1,
            )
        else:
            fused_route(xg_buf, gate_w, gate_bias, num_tokens, indices, weights, n_experts, topk, capacity)
            _complete_routes(indices, weights, num_tokens, topk, capacity)
        return weights

    return route_decode


_decode_route_384 = _make_decode_router(route_fused_tokens)
_decode_route_general = _make_decode_router(_route_fused_tokens_general)


def make_fused_router(n_experts, *, decode=False):
    """Bind a shared fused router and the Decode tail policy."""
    if n_experts == GATE_SPLITK_EXPERTS:
        return _decode_route_384 if decode else route_fused_tokens
    return _decode_route_general if decode else _route_fused_tokens_general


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
    """Quantize and route when the expert width comes from the split caller."""
    quantize_expert_input(xg_buf, x_norm_mx, x_norm_scale)
    return _decode_route_general(xg_buf, gate_w, gate_bias, num_tokens, indices, weights, n_experts, topk, T)


def make_quantized_gate(n_experts):
    """Bind a fixed-width router for callers that also need quantized inputs."""
    route = make_fused_router(n_experts)

    @pl.jit.inline
    def quantized_gate(
        x: pl.Tensor[[T_PAD, D], pl.BF16],
        gate_w: pl.Tensor,
        gate_bias: pl.Tensor,
        num_tokens: pl.Scalar[pl.INT32],
        payload: pl.Tensor[[T_PAD, D], pl.FP8E4M3FN],
        scales: pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0],
        indices: pl.Tensor,
        weights: pl.Tensor,
        topk: pl.constexpr = TOPK,
    ):
        quantize_expert_input(x, payload, scales)
        route(x, gate_w, gate_bias, num_tokens, indices, weights, n_experts, topk, T)
        return _complete_routes(indices, weights, num_tokens, topk, T)

    return quantized_gate


def _gate_validation_entry(experts):
    """Specialize the standalone validator for a model router width."""
    quantized_gate = make_quantized_gate(experts)

    @pl.jit
    def l2_gate(
        x_normed: pl.Tensor[[T_PAD, D], pl.BF16],
        gate_w: pl.Tensor[[experts, D], pl.BF16],
        gate_bias: pl.Tensor[[BIAS_DYN], pl.FP32],
        num_tokens: pl.Scalar[pl.INT32],
        x_norm_mx: pl.Out[pl.Tensor[[T_PAD, D], pl.FP8E4M3FN]],
        x_norm_scale: pl.Out[pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0]],
        indices: pl.Out[pl.Tensor[[T, TOPK], pl.INT32]],
        weights: pl.Out[pl.Tensor[[T, TOPK], pl.FP32]],
    ):
        gate_bias.bind_dynamic(0, BIAS_DYN)
        quantized_gate(
            x_normed, gate_w, gate_bias,
            num_tokens,
            x_norm_mx, x_norm_scale, indices, weights, topk=TOPK,
        )
        return x_norm_mx, x_norm_scale, indices, weights

    return l2_gate


l2_gate = _gate_validation_entry(N_EXPERTS)


_PREFILL_VALIDATION_CAPACITY = 4112
_PREFILL_VALIDATION_EXPERTS = M.n_routed_experts
_validate_prefill_routes = make_fused_router(_PREFILL_VALIDATION_EXPERTS)


@pl.jit
def _prefill_route_validation(
    x_normed: pl.Tensor[[_PREFILL_VALIDATION_CAPACITY, D], pl.BF16],
    gate_w: pl.Tensor[[_PREFILL_VALIDATION_EXPERTS, D], pl.BF16],
    gate_bias: pl.Tensor[[_PREFILL_VALIDATION_CAPACITY * _PREFILL_VALIDATION_EXPERTS], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.InOut[pl.Tensor[[_PREFILL_VALIDATION_CAPACITY, TOPK], pl.INT32]],
    weights: pl.InOut[pl.Tensor[[_PREFILL_VALIDATION_CAPACITY, TOPK], pl.FP32]],
):
    _validate_prefill_routes(
        x_normed, gate_w, gate_bias, num_tokens, indices, weights,
        _PREFILL_VALIDATION_EXPERTS, TOPK, _PREFILL_VALIDATION_CAPACITY,
    )
    return indices, weights


def _golden_gate_scores(tensors, num_tokens):
    """Recompute the host router scores from the immutable gate inputs."""
    import torch

    x_norm = tensors["x_normed"][:num_tokens].cpu().to(torch.bfloat16).float()

    gate_w = tensors["gate_w"].cpu().to(torch.bfloat16).float()
    gate_bias = tensors["gate_bias"].cpu().float()
    logits = x_norm @ gate_w.T
    softplus = logits.clamp(min=0) + torch.log1p(torch.exp(-logits.abs()))
    scores = softplus.sqrt()
    biased = scores + gate_bias.reshape(-1, gate_w.shape[0])[:num_tokens]
    return x_norm, scores, biased


def _golden_gate_routes(scores, biased):
    indices = torch.argsort(-biased, dim=-1, stable=True)[:, :TOPK]
    topk_vals = torch.gather(scores, dim=-1, index=indices)
    weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True)) * ROUTE_SCALE
    return indices.to(torch.int32), weights


def golden_gate_normalized_core(tensors):
    """Reference routing from normalized BF16 input with a zero inactive tail."""
    from quant import quantize_mxfp8_upward_e8m0, pack_mx_a_scale

    num_tokens = max(0, min(T, int(tensors.get("num_tokens", T))))
    x_norm, scores, biased = _golden_gate_scores(tensors, num_tokens)
    x_norm_padded = torch.zeros(T_PAD, D, dtype=torch.float32)
    x_norm_padded[:num_tokens] = x_norm
    x_norm_mx, codes = quantize_mxfp8_upward_e8m0(x_norm_padded)
    x_norm_scale = pack_mx_a_scale(codes)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None:
        x_norm_scale = x_norm_scale.contiguous().view(e8m0)

    tensors["x_norm_mx"].copy_(x_norm_mx)
    tensors["x_norm_scale"].copy_(x_norm_scale.reshape(1, -1))
    tensors["indices"].zero_()
    tensors["weights"].zero_()
    indices, weights = _golden_gate_routes(scores, biased)
    tensors["indices"][:num_tokens] = indices
    tensors["weights"][:num_tokens] = weights


def _golden_prefill_routes(tensors):
    num_tokens = int(tensors["num_tokens"])
    _, scores, biased = _golden_gate_scores(tensors, num_tokens)
    indices, weights = _golden_gate_routes(scores, biased)
    tensors["indices"][:num_tokens] = indices
    tensors["weights"][:num_tokens] = weights


def _prefill_route_specs(num_tokens):
    from golden import ScalarSpec, TensorSpec

    capacity = _PREFILL_VALIDATION_CAPACITY
    experts = _PREFILL_VALIDATION_EXPERTS

    def token_bias():
        routes = torch.arange(capacity * TOPK).reshape(capacity, TOPK) % experts
        scores = (10.0 + 4.0 * torch.arange(TOPK)).expand(capacity, TOPK)
        return torch.full((capacity, experts), -10.0).scatter_(1, routes, scores).flatten()

    return [
        TensorSpec("x_normed", [capacity, D], torch.bfloat16, init_value=torch.randn),
        TensorSpec("gate_w", [experts, D], torch.bfloat16, init_value=lambda: torch.randn(experts, D) / D ** 0.5),
        TensorSpec("gate_bias", [capacity * experts], torch.float32, init_value=token_bias),
        ScalarSpec("num_tokens", torch.int32, num_tokens, compile_runtime=True),
        TensorSpec("indices", [capacity, TOPK], torch.int32, init_value=-1),
        TensorSpec("weights", [capacity, TOPK], torch.float32, init_value=-1.0),
    ]


def build_tensor_specs(num_tokens=T, *, token_bias=False, experts=N_EXPERTS):
    import torch
    from golden import ScalarSpec, TensorSpec

    def init_x_normed():
        from rmsnorm import golden_rms_norm

        value = golden_rms_norm(torch.randn(T_PAD, D).to(torch.bfloat16), torch.ones(D))
        value[max(0, min(T, num_tokens)):] = 0
        return value

    def init_gate_w():
        return torch.randn(experts, D) / D ** 0.5

    def init_gate_bias():
        if not token_bias:
            return torch.randn(experts) * 0.1
        bias = torch.full((T_PAD, experts), -10.0)
        for row in range(T_PAD):
            selected = (torch.arange(TOPK) + row * TOPK) % experts
            bias[row, selected] = 10.0
        return bias.flatten()

    # PyTorch CPU has incomplete float8 support for zeros/fill; initialise through
    # a uint8 carrier and view it as FP8 so the harness does not fail before NPU
    # compilation.
    def init_fp8(shape):
        return torch.zeros(shape, dtype=torch.uint8).view(torch.float8_e4m3fn)

    def init_e8m0(shape):
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is None:
            return torch.zeros(shape, dtype=torch.uint8)
        return torch.zeros(shape, dtype=torch.uint8).view(e8m0)

    return [
        TensorSpec("x_normed", [T_PAD, D], torch.bfloat16, init_value=init_x_normed),
        TensorSpec("gate_w", [experts, D], torch.bfloat16, init_value=init_gate_w),
        TensorSpec("gate_bias", [T_PAD * experts if token_bias else experts], torch.float32, init_value=init_gate_bias),
        ScalarSpec("num_tokens", torch.int32, num_tokens, compile_runtime=True),
        TensorSpec("x_norm_mx", [T_PAD, D], torch.float8_e4m3fn, init_value=lambda: init_fp8((T_PAD, D))),
        TensorSpec("x_norm_scale", [1, T_PAD * MX_SCALE_GROUPS], getattr(torch, "float8_e8m0fnu", torch.uint8), init_value=lambda: init_e8m0((1, T_PAD * MX_SCALE_GROUPS))),
        TensorSpec("indices", [T, TOPK], torch.int32),
        TensorSpec("weights", [T, TOPK], torch.float32),
    ]


def gate_indices_compare(
    num_tokens,
    *,
    score_atol=1e-4,
    score_rtol=2e-5,
    max_show=10,
):
    """Validate router ids against bounded score routes.

    ``topk_pair_compare`` cannot stand in for this: it adjudicates an index
    swap by checking whether the paired *weights* field stays locally
    monotonic, but selection is driven by the biased score
    (``scores + gate_bias``), not by the unbiased ``weights`` the device
    reports. Only the host-recomputed biased score tells us whether a swapped
    pair is a genuine tie at the top-k cutoff.
    """
    import torch

    def cmp(
        actual,
        expected,
        *,
        actual_outputs,
        expected_outputs,
        inputs,
        rtol,
        atol,
    ):
        del actual_outputs, expected_outputs, rtol, atol
        actual = actual.cpu()
        expected = expected.cpu()
        if actual.shape != expected.shape:
            return False, (
                f"    index shape mismatch: {tuple(actual.shape)} vs "
                f"{tuple(expected.shape)}"
            )

        active_tokens = max(0, min(actual.shape[0], int(num_tokens)))
        if not torch.equal(actual[active_tokens:], expected[active_tokens:]):
            return False, "    inactive index tail differs from the reference"

        actual = actual[:active_tokens].to(torch.int64)
        expected = expected[:active_tokens].to(torch.int64)
        if actual.numel() == 0:
            return True, ""

        experts = inputs["gate_w"].shape[0]
        invalid = (actual < 0) | (actual >= experts)
        if invalid.any().item():
            bad = invalid.nonzero(as_tuple=False)
            lines = [
                f"    score route contains {bad.shape[0]} out-of-range id(s); "
                f"valid range is [0, {experts})"
            ]
            for row, pos in bad[:max_show].tolist():
                lines.append(f"      [{row},{pos}] actual={int(actual[row, pos])}")
            return False, "\n".join(lines)

        sorted_ids = torch.sort(actual, dim=-1).values
        duplicate = sorted_ids[:, 1:] == sorted_ids[:, :-1]
        if duplicate.any().item():
            rows = duplicate.any(dim=-1).nonzero(as_tuple=False).flatten()
            lines = [f"    score route contains duplicate ids in {rows.numel()} row(s)"]
            for row in rows[:max_show].tolist():
                lines.append(f"      row {row}: ids={actual[row].tolist()}")
            return False, "\n".join(lines)

        _, scores, biased = _golden_gate_scores(inputs, active_tokens)
        if not torch.isfinite(biased).all().item():
            return False, "    CPU router reference contains NaN or Inf"

        score_error = score_atol + score_rtol * scores.abs()
        actual_biased = torch.gather(biased, dim=-1, index=actual)
        actual_error = torch.gather(score_error, dim=-1, index=actual)
        selected_mask = torch.zeros_like(biased, dtype=torch.bool)
        selected_mask.scatter_(dim=-1, index=actual, value=True)
        omitted_lower = (biased - score_error).masked_fill(
            selected_mask,
            float("-inf"),
        )
        best_omitted_lower, best_omitted_id = omitted_lower.max(dim=-1, keepdim=True)
        selected_upper = actual_biased + actual_error
        selected_floor_upper, selected_floor_pos = selected_upper.min(
            dim=-1,
            keepdim=True,
        )
        omitted_better = best_omitted_lower > selected_floor_upper

        # Top-k denotes an expert set, not an order: device sort may differ from
        # CPU stable sort on near-equal scores, but combine pairs (expert_id,
        # weight), so an identical set must not be reported as a mismatch.
        actual_set = torch.sort(actual, dim=-1).values
        expected_set = torch.sort(expected, dim=-1).values
        set_mismatch = actual_set != expected_set
        if not omitted_better.any().item() and not set_mismatch.any().item():
            return True, ""

        lines = [
            "    score route exceeds the calibrated FP32 top-k ambiguity band "
            f"(score_atol={score_atol:g}, score_rtol={score_rtol:g})"
        ]
        bad_rows = omitted_better.nonzero(as_tuple=False)[:max_show, 0].tolist()
        set_rows = set_mismatch.any(dim=-1).nonzero(as_tuple=False)[:max_show, 0].tolist()
        diagnostic_rows = sorted(set(bad_rows + set_rows))
        cpu_topk = torch.argsort(-biased, dim=-1, stable=True)[:, :TOPK]
        for row in diagnostic_rows[:max_show]:
            actual_ids = actual[row].tolist()
            cpu_ids = cpu_topk[row].tolist()
            actual_scores = [float(biased[row, i]) for i in actual_ids]
            cpu_scores = [float(biased[row, i]) for i in cpu_ids]
            lines.append(
                f"      diagnostic row {row}: device_ids={actual_ids} "
                f"device_scores={[round(v, 7) for v in actual_scores]} "
                f"cpu_ids={cpu_ids} cpu_scores={[round(v, 7) for v in cpu_scores]}"
            )
        for row in bad_rows:
            omitted_id = int(best_omitted_id[row, 0])
            selected_pos = int(selected_floor_pos[row, 0])
            selected_id = int(actual[row, selected_pos])
            regret = float(biased[row, omitted_id] - biased[row, selected_id])
            budget = float(score_error[row, omitted_id] + actual_error[row, selected_pos])
            lines.append(
                f"      row {row}: omitted id={omitted_id} beats selected "
                f"id={selected_id}; raw_regret={regret:.8g} budget={budget:.8g}"
            )
        shown = len(bad_rows)
        remaining = max_show - shown
        if remaining:
            for row in set_rows[:remaining]:
                lines.append(
                    f"      row {row} selected expert set differs: "
                    f"device={actual[row].tolist()} cpu={expected[row].tolist()}"
                )
        return False, "\n".join(lines)

    cmp.__name__ = (
        f"gate_indices_compare(score_atol={score_atol},score_rtol={score_rtol})"
    )
    return cmp


def mxfp8_activation_value_compare(actual, expected, *, actual_outputs, expected_outputs, **kwargs):
    """Compare MXFP8 activations by dequantised value, not by non-unique bytes.

    quant_mx may scale the payload and the E8M0 scale by the same power of two
    while keeping the dequantised value identical, so the V4.1 gate cannot reuse
    the V4 dual-bitwise comparison.
    """
    import torch

    from quant import decode_e8m0, unpack_mx_a_scale

    def decode(outputs, payload_name):
        payload = outputs[payload_name].cpu().float()
        scale_bytes = outputs["x_norm_scale"].cpu().contiguous().view(torch.uint8)
        scale = unpack_mx_a_scale(scale_bytes.reshape(T_PAD, MX_SCALE_GROUPS))
        scale = decode_e8m0(scale).repeat_interleave(MX_GROUP, dim=-1)
        return payload * scale

    actual_value = decode(actual_outputs, "x_norm_mx")
    expected_value = decode(expected_outputs, "x_norm_mx")
    from golden import ratio_allclose

    check = ratio_allclose(atol=2e-3, rtol=2e-3, max_error_ratio=0.0, max_show=8)
    return check(
        actual_value, expected_value, actual_outputs=actual_outputs, expected_outputs=expected_outputs, **kwargs,
    )


def _prefill_weights_compare(actual, expected, *, inputs, rtol, atol, **kwargs):
    num_tokens = int(inputs["num_tokens"])
    if not torch.equal(actual[num_tokens:], expected[num_tokens:]):
        return False, "    inactive weight tail differs from the reference"
    if not torch.allclose(actual[:num_tokens], expected[:num_tokens], rtol=rtol, atol=atol):
        max_error = (actual[:num_tokens] - expected[:num_tokens]).abs().max().item()
        return False, f"    active route weights differ, max absolute error={max_error:g}"
    return True, ""


if __name__ == "__main__":
    import argparse
    import torch
    from golden.runner import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--num-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--token-bias", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data", type=str, default=None)
    args = parser.parse_args()
    if args.execution_mode:
        parser.error("Gate RegScope kernels require A5 device execution; simulation is unsupported")
    if args.num_tokens is None and (args.runtime_dir or args.save_data or args.golden_data):
        parser.error("--num-tokens is required when saving or replaying a case")
    run_config = dict(
        dump_passes=args.dump_passes,
        backend_type=args.backend_type,
        execution_mode=args.execution_mode,
        device_id=args.device,
        enable_chip_swimlane=args.enable_chip_swimlane,
    )
    counts = [args.num_tokens] if args.num_tokens is not None else [0, 1, T - 1, T]
    if args.compile_only:
        counts = [T if args.num_tokens is None else args.num_tokens]
    cases = [(n, N_EXPERTS, args.token_bias) for n in counts]
    if args.num_tokens is None and not args.compile_only and (N_EXPERTS != 96 or not args.token_bias):
        cases.append((min(72, T), 96, True))
    for active_count, experts, token_bias in cases:
        torch.manual_seed(args.seed)
        print(f"Gate validation: num_tokens={active_count}, experts={experts}", flush=True)

        result = run(
            a5_default_runtime="host_build_graph",
            fn=l2_gate if experts == N_EXPERTS else _gate_validation_entry(experts),
            specs=build_tensor_specs(num_tokens=active_count, token_bias=token_bias, experts=experts),
            golden_fn=golden_gate_normalized_core,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
            golden_data=args.golden_data,
            config=run_config,
            rtol=1e-3,
            atol=1e-3,
            compare_fn={
                # payload/scale may use a different but equivalent E8M0 representation, so
                # compare dequantised values.
                "x_norm_mx": mxfp8_activation_value_compare,
                # The scale is already covered by the combined payload/scale comparator and
                # must not be compared bitwise on its own.
                "x_norm_scale": mxfp8_activation_value_compare,
                "indices": gate_indices_compare(active_count),
            },
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)

    if args.num_tokens is None:
        prefill_counts = [280] if args.compile_only else [280, 512, 513, 4095, 4096, 4097]
        prefill_runtime_dir = None
        for active_count in prefill_counts:
            torch.manual_seed(args.seed)
            print(
                f"Prefill Gate validation: num_tokens={active_count}, "
                f"capacity={_PREFILL_VALIDATION_CAPACITY}, experts={_PREFILL_VALIDATION_EXPERTS}",
                flush=True,
            )
            result = run(
                a5_default_runtime="host_build_graph",
                fn=_prefill_route_validation,
                specs=_prefill_route_specs(active_count),
                golden_fn=_golden_prefill_routes,
                compile_only=args.compile_only,
                runtime_dir=prefill_runtime_dir,
                config=run_config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn={"indices": gate_indices_compare(active_count), "weights": _prefill_weights_compare},
            )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(1)
            prefill_runtime_dir = str(result.work_dir)
