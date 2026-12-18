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


import pypto.language as pl
import torch
import torch.nn.functional as F

from config import (
    DECODE_MAX_TOKENS, DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK,
    EP_SIZE, FLASH as M, MOE_TOKENS, N_LOCAL_EXPERTS, PREFILL_MAX_TOKENS,
)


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
GATE_SHORT_ROWS = 512
# Cover the configured Decode extent and the documented 64-request, four-query case.
GATE_DECODE_ROWS = (max(DECODE_MAX_TOKENS, 64 * 4) + GATE_M_TILE - 1) // GATE_M_TILE * GATE_M_TILE
GATE_SPLITK_CLUSTERS = 32
GATE_SPLITK_EXPERTS = 384
GATE_SUPPORTED = D == 5120 and ROUTE_SCALE == 1.5
GATE_PAIRED_ROWS = 5120
GATE_PIPELINED_ROWS = 8192
GATE_SPLITK_REPLAY_M_TILE = 96
GATE_SPLITK_SHORT_ROWS = 1024
TOPK_PAD = 8
SORT_PAD = TOPK_PAD * 2
GATE_EPLB_K_TILE = 128
GATE_PAD_SCORE = float("-inf")


MEGA_GATE_MAX_SPLITS = 8


def eplb_k_splits(experts: int, topk: int, capacity: int) -> int:
    """Use the split projection for aligned target and draft expert panels."""
    if capacity % 16:
        return 1
    if (topk == 6 and experts in (48, 96, 192, 384)) or (topk == 3 and experts == 128):
        return MEGA_GATE_MAX_SPLITS
    return 1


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
    if n_experts % 32 == 0:
        tasks = (output_rows + GATE_BIAS_ROW_TILE - 1) // GATE_BIAS_ROW_TILE
        workers = pl.min(tasks, pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="gate_bias_gather", deps=[ready]):
            if refresh_row_ids:
                if source_rows > 1:
                    pl.system.cacheinvalid()
            for task in pl.range(worker, tasks, workers):
                begin = task * GATE_BIAS_ROW_TILE
                end = pl.min(begin + GATE_BIAS_ROW_TILE, output_rows)
                if source_rows == 1:
                    shared_bias = pl.load(source_matrix, [0, 0], [1, n_experts], target_memory=pl.Mem.Vec)
                    for row in pl.range(begin, end):
                        pl.store(shared_bias, [row, 0], output_matrix)
                else:
                    row_zero = pl.tile.full([1, n_experts], dtype=pl.FP32, value=0.0)
                    for row in pl.range(begin, end):
                        source_row = pl.cast(0, pl.INT32)
                        if source_rows > 1:
                            source_row = pl.read(row_ids, [row])
                        if source_row >= 0 and source_row < source_rows:
                            token_bias = pl.load(source_matrix, [source_row, 0], [1, n_experts], target_memory=pl.Mem.Vec)
                            pl.store(token_bias, [row, 0], output_matrix)
                        else:
                            pl.store(row_zero, [row, 0], output_matrix)
    else:
        workers = pl.min(output_rows, pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="gate_bias_gather", deps=[ready]):
            if refresh_row_ids:
                if source_rows > 1:
                    pl.system.cacheinvalid()
            for row in pl.range(worker, output_rows, workers):
                source_row = pl.cast(0, pl.INT32)
                if source_rows > 1:
                    source_row = pl.read(row_ids, [row])
                for column in pl.range(0, n_experts, 32):
                    valid_columns = pl.min(32, n_experts - column)
                    if source_row >= 0 and source_row < source_rows:
                        bias_panel = pl.load(source_matrix, [source_row, column], [1, 32], valid_shape=[1, valid_columns])
                        pl.store(bias_panel, [row, column], output_matrix)
                    else:
                        panel_zero = pl.tile.full([1, 32], dtype=pl.FP32, value=0.0)
                        pl.store(pl.set_validshape(panel_zero, 1, valid_columns), [row, column], output_matrix)
    return output


@pl.jit.inline(auto_scope=False)
def _gate_route_prefixes(
    pairs: pl.Tile[[ROUTE_ROWS_DYN, PAIR_WIDTH_DYN], pl.FP32, pl.Mem.Vec],
    lists: pl.constexpr,
    batch: pl.constexpr,
):
    """Merge sorted expert lists into one top-k prefix per row."""
    stride = 256
    prefixes = pl.create_tile([batch, SORT_PAD], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    for local in pl.unroll(batch):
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
def _gate_expert_ids(columns: pl.constexpr, batch: pl.constexpr):
    first = pl.cast(0, pl.UINT32)
    ids = pl.tile.arange(first, [1, columns], dtype=pl.UINT32)
    storage = pl.create_tile([batch, columns], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    return pl.tile.col_expand(storage, ids)


@pl.jit.inline(auto_scope=False)
def _gate_write_pairs(
    index_values: pl.Tile[[64], pl.INT32, pl.Mem.Vec], weight_values: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    indices: pl.Tensor, weights: pl.Tensor, row: pl.Scalar[pl.INDEX], valid_rows: pl.Scalar[pl.INDEX],
    topk: pl.constexpr,
    batch: pl.constexpr,
):
    index_storage = pl.reshape(index_values, [1, 64])
    weight_storage = pl.reshape(weight_values, [1, 64])
    index_prefix = pl.tile.slice(index_storage, [1, batch * TOPK_PAD], [0, 0])
    weight_prefix = pl.tile.slice(weight_storage, [1, batch * TOPK_PAD], [0, 0])
    index_rows = pl.reshape(index_prefix, [batch, TOPK_PAD])
    weight_rows = pl.reshape(weight_prefix, [batch, TOPK_PAD])
    pl.store(pl.set_validshape(index_rows, valid_rows, topk), [row, 0], indices)
    pl.store(pl.set_validshape(weight_rows, valid_rows, topk), [row, 0], weights)
    return indices, weights


@pl.jit.inline(auto_scope=False)
def _gate_eplb_bias(
    gate_bias: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    columns: pl.constexpr,
    experts: pl.constexpr,
    batch: pl.constexpr,
):
    """Broadcast shared bias or load token bias, with zero for missing rows."""
    bias_rows = pl.tensor.dim(gate_bias, 0)
    if bias_rows == 1:
        shared = pl.load(gate_bias, [0, 0], [1, columns], valid_shape=[1, experts], target_memory=pl.Mem.Vec)
        shared = pl.tile.fillpad(shared)
        shared = pl.set_validshape(shared, 1, columns)
        storage = pl.create_tile([batch, columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        expanded = pl.tile.col_expand(storage, shared)
        bias = pl.tile.fillpad(expanded)
    elif row < bias_rows:
        rows = pl.min(batch, bias_rows - row)
        token_bias = pl.load(
            gate_bias, [row, 0], [batch, columns], valid_shape=[rows, experts], target_memory=pl.Mem.Vec,
        )
        token_bias = pl.tile.fillpad(token_bias)
        bias = pl.set_validshape(token_bias, batch, columns)
    else:
        empty = pl.tile.full([batch, columns], dtype=pl.FP32, value=0.0)
        bias = pl.tile.fillpad(empty)
    return bias


@pl.jit.inline(auto_scope=False)
def _gate_rank_tile(
    columns: pl.constexpr,
    raw: pl.Tile[[ROUTE_ROWS_DYN, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    bias: pl.Tile[[ROUTE_ROWS_DYN, SCORE_COLUMNS_DYN], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[ROUTE_ROWS_DYN, SCORE_COLUMNS_DYN], pl.UINT32, pl.Mem.Vec],
    experts: pl.constexpr,
    splits: pl.constexpr,
    batch: pl.constexpr, topk: pl.constexpr, shared: pl.constexpr, planar: pl.constexpr, groups: pl.constexpr,
):
    """Apply router scores and bias, then select each row's strongest experts."""
    bias_flat = pl.reshape(bias, [batch * columns])
    raw_flat = pl.reshape(raw, [batch * splits * columns])
    range_tile = pl.reshape(ids, [batch, columns])
    expert_ids = pl.reshape(range_tile, [batch * columns])
    # The pipelined layout keeps its scores live across the next input transfer.
    if planar:
        scores: pl.Tile[[batch * columns], pl.FP32, pl.MemRef("rank_scores"), pl.Mem.Vec] = pl.create_tile([batch * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        biased: pl.Tile[[batch * columns], pl.FP32, pl.MemRef("rank_biased"), pl.Mem.Vec] = pl.create_tile([batch * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    else:
        scores = pl.create_tile([batch * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        biased = pl.create_tile([batch * columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        pad_score = pl.reg.broadcast(GATE_PAD_SCORE, lanes=64, dtype=pl.FP32)
        # Plane-major splits can process the whole batch as one contiguous row.
        for token_idx in pl.hardware_loop(groups):
            for chunk in pl.hardware_loop(batch * columns // groups // 64):
                segment = token_idx * (columns // 64) + chunk
                first = token_idx * (splits * columns) + chunk * 64
                logits = pl.reg.load(raw_flat, first, lanes=64)
                for part in pl.unroll(splits - 1):
                    offset = first + (part + 1) * (batch * columns // groups)
                    partial = pl.reg.load(raw_flat, offset, lanes=64)
                    logits = pl.reg.add(logits, partial, full)
                if shared:
                    bias_value = pl.reg.load(bias_flat, chunk * 64, lanes=64)
                else:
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
                rank_offset = token_idx * columns + chunk * 64
                if not planar and (experts == 384 or experts == 128 or experts <= 64):
                    # Sort monotonically transformed float bits. Zero signs compare equal.
                    selection = pl.reg.select(pl.reg.compares(selection, 0.0, full, predicate="eq"), zero, selection)
                    valid = pl.reg.compare(selection, selection, full, predicate="eq")
                    selection = pl.reg.select(valid, selection, pad_score)
                    if experts <= 64:
                        key_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
                        key_col = pl.reg.adds(key_lane, pl.cast(chunk * 64, pl.INT32), full)
                        keep = pl.reg.compares(key_col, experts, full, predicate="lt")
                        selection = pl.reg.select(keep, selection, pad_score)
                    bits = pl.reg.interpret_cast(selection, dtype=pl.INT32)
                    magnitude = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
                    transformed = pl.reg.bitwise_xor(bits, magnitude, full)
                    key = pl.reg.select(pl.reg.compares(bits, 0, full, predicate="lt"), transformed, bits)
                    selection = pl.reg.interpret_cast(key, dtype=pl.FP32)
                elif experts < columns:
                    expert = pl.reg.load(expert_ids, rank_offset, lanes=64)
                    valid = pl.reg.compares(expert, experts, full, predicate="lt")
                    selection = pl.reg.select(valid, selection, pad_score)
                _biased_written = pl.reg.store(biased, rank_offset, selection)
    if planar:
        # Raw scores and bias are dead. MTE2 can load the next wave while
        # the vector unit ranks this one in separate buffers.
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        data32 = pl.reshape(biased, [1, batch * columns])
        index32 = pl.reshape(ids, [1, batch * columns])
        prefixes = pl.tile.sort32(data32, index32)
    elif experts <= 64:
        narrow_keys = pl.reinterpret_view(biased, pl.INT32)
        narrow_selected = pl.create_tile([batch * 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            narrow_all_lanes = pl.reg.full_mask(lanes=64)
            narrow_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            narrow_missing = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
            narrow_retired = pl.reg.broadcast(-2147483648, lanes=64, dtype=pl.INT32)
            narrow_empty = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
            for narrow_item in pl.hardware_loop(batch):
                narrow_initial = pl.reg.load(narrow_keys, narrow_item * columns, lanes=64)
                for narrow_slot, (narrow_current, narrow_result, narrow_pos) in pl.hardware_loop(topk, init_values=(narrow_initial, narrow_empty, narrow_lane)):
                    narrow_peak = pl.reg.broadcast(pl.reg.reduce_max(narrow_current, narrow_all_lanes), lanes=64, dtype=pl.INT32)
                    match = pl.reg.compare(narrow_current, narrow_peak, narrow_all_lanes, predicate="eq")
                    best_ids = pl.reg.select(match, narrow_lane, narrow_missing)
                    narrow_winner = pl.reg.broadcast(pl.reg.reduce_min(best_ids, narrow_all_lanes), lanes=64, dtype=pl.INT32)
                    narrow_picked = pl.reg.select(pl.reg.compares(narrow_pos, 1, narrow_all_lanes, predicate="eq"), narrow_winner, narrow_result)
                    narrow_next_pos = pl.reg.adds(narrow_pos, -2, narrow_all_lanes)
                    rest = pl.reg.select(pl.reg.compare(narrow_lane, narrow_winner, narrow_all_lanes, predicate="eq"), narrow_retired, narrow_current)
                    _rest, narrow_picks, _narrow_pos = pl.yield_(rest, narrow_picked, narrow_next_pos)
                _narrow_picks = pl.reg.store(narrow_selected, narrow_item * SORT_PAD, narrow_picks, pl.reg.active_mask(SORT_PAD, lanes=64))
        narrow_wide = pl.reinterpret_view(narrow_selected, pl.FP32, shape=[1, batch * 64])
        prefixes = pl.reshape(pl.tile.slice(narrow_wide, [1, batch * SORT_PAD], [0, 0]), [batch, SORT_PAD])
    elif columns == 384 and experts == 384:
        keys = pl.reinterpret_view(biased, pl.INT32)
        selected = pl.create_tile([batch * 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            all_lanes = pl.reg.full_mask(lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            missing = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
            retired = pl.reg.broadcast(-2147483648, lanes=64, dtype=pl.INT32)
            empty = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
            idx0 = pl.reg.adds(lane, 0, all_lanes)
            idx1 = pl.reg.adds(lane, 64, all_lanes)
            idx2 = pl.reg.adds(lane, 128, all_lanes)
            idx3 = pl.reg.adds(lane, 192, all_lanes)
            idx4 = pl.reg.adds(lane, 256, all_lanes)
            idx5 = pl.reg.adds(lane, 320, all_lanes)
            for item in pl.hardware_loop(batch):
                initial0 = pl.reg.load(keys, item * columns + 0 % columns, lanes=64)
                initial1 = pl.reg.load(keys, item * columns + 64 % columns, lanes=64)
                initial2 = pl.reg.load(keys, item * columns + 128 % columns, lanes=64)
                initial3 = pl.reg.load(keys, item * columns + 192 % columns, lanes=64)
                initial4 = pl.reg.load(keys, item * columns + 256 % columns, lanes=64)
                initial5 = pl.reg.load(keys, item * columns + 320 % columns, lanes=64)
                for slot, (v0, v1, v2, v3, v4, v5, result, pos) in pl.hardware_loop(
                    topk, init_values=(initial0, initial1, initial2, initial3, initial4, initial5, empty, lane),
                ):
                    pair0 = pl.reg.maximum(v0, v1, all_lanes)
                    pair1 = pl.reg.maximum(v2, v3, all_lanes)
                    pair2 = pl.reg.maximum(v4, v5, all_lanes)
                    peak = pl.reg.maximum(pl.reg.maximum(pair0, pair1, all_lanes), pair2, all_lanes)
                    best = pl.reg.broadcast(pl.reg.reduce_max(peak, all_lanes), lanes=64, dtype=pl.INT32)
                    c0 = pl.reg.select(pl.reg.compare(v0, best, all_lanes, predicate="eq"), idx0, missing)
                    c1 = pl.reg.select(pl.reg.compare(v1, best, all_lanes, predicate="eq"), idx1, missing)
                    c2 = pl.reg.select(pl.reg.compare(v2, best, all_lanes, predicate="eq"), idx2, missing)
                    c3 = pl.reg.select(pl.reg.compare(v3, best, all_lanes, predicate="eq"), idx3, missing)
                    c4 = pl.reg.select(pl.reg.compare(v4, best, all_lanes, predicate="eq"), idx4, missing)
                    c5 = pl.reg.select(pl.reg.compare(v5, best, all_lanes, predicate="eq"), idx5, missing)
                    first_pair = pl.reg.minimum(c0, c1, all_lanes)
                    mid_pair = pl.reg.minimum(c2, c3, all_lanes)
                    last_pair = pl.reg.minimum(c4, c5, all_lanes)
                    winner = pl.reg.minimum(pl.reg.minimum(first_pair, mid_pair, all_lanes), last_pair, all_lanes)
                    winner = pl.reg.broadcast(pl.reg.reduce_min(winner, all_lanes), lanes=64, dtype=pl.INT32)
                    picked = pl.reg.select(pl.reg.compares(pos, 1, all_lanes, predicate="eq"), winner, result)
                    next_pos = pl.reg.adds(pos, -2, all_lanes)
                    n0 = pl.reg.select(pl.reg.compare(idx0, winner, all_lanes, predicate="eq"), retired, v0)
                    n1 = pl.reg.select(pl.reg.compare(idx1, winner, all_lanes, predicate="eq"), retired, v1)
                    n2 = pl.reg.select(pl.reg.compare(idx2, winner, all_lanes, predicate="eq"), retired, v2)
                    n3 = pl.reg.select(pl.reg.compare(idx3, winner, all_lanes, predicate="eq"), retired, v3)
                    n4 = pl.reg.select(pl.reg.compare(idx4, winner, all_lanes, predicate="eq"), retired, v4)
                    n5 = pl.reg.select(pl.reg.compare(idx5, winner, all_lanes, predicate="eq"), retired, v5)
                    _a, _b, _c, _d, _e, _f, picks, _pos = pl.yield_(n0, n1, n2, n3, n4, n5, picked, next_pos)
                _picks = pl.reg.store(selected, item * SORT_PAD, picks, pl.reg.active_mask(SORT_PAD, lanes=64))
        wide = pl.reinterpret_view(selected, pl.FP32, shape=[1, batch * 64])
        prefixes = pl.reshape(pl.tile.slice(wide, [1, batch * SORT_PAD], [0, 0]), [batch, SORT_PAD])
    elif columns == 128 and experts == 128:
        twinkeys = pl.reinterpret_view(biased, pl.INT32)
        twinselected = pl.create_tile([batch * 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            twinall_lanes = pl.reg.full_mask(lanes=64)
            twinlane = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            twinmissing = pl.reg.broadcast(2147483647, lanes=64, dtype=pl.INT32)
            twinretired = pl.reg.broadcast(-2147483648, lanes=64, dtype=pl.INT32)
            twinempty = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
            twinidx0 = pl.reg.adds(twinlane, 0, twinall_lanes)
            twinidx1 = pl.reg.adds(twinlane, 64, twinall_lanes)
            for twinitem in pl.hardware_loop(batch):
                twininitial0 = pl.reg.load(twinkeys, twinitem * columns + 0 % columns, lanes=64)
                twininitial1 = pl.reg.load(twinkeys, twinitem * columns + 64 % columns, lanes=64)
                for twinslot, (twinv0, twinv1, twinresult, twinpos) in pl.hardware_loop(
                    topk, init_values=(twininitial0, twininitial1, twinempty, twinlane),
                ):
                    twinpair0 = pl.reg.maximum(twinv0, twinv1, twinall_lanes)
                    twinpeak = twinpair0
                    twinbest = pl.reg.broadcast(pl.reg.reduce_max(twinpeak, twinall_lanes), lanes=64, dtype=pl.INT32)
                    twinc0 = pl.reg.select(pl.reg.compare(twinv0, twinbest, twinall_lanes, predicate="eq"), twinidx0, twinmissing)
                    twinc1 = pl.reg.select(pl.reg.compare(twinv1, twinbest, twinall_lanes, predicate="eq"), twinidx1, twinmissing)
                    twinfirst_pair = pl.reg.minimum(twinc0, twinc1, twinall_lanes)
                    twinwinner = twinfirst_pair
                    twinwinner = pl.reg.broadcast(pl.reg.reduce_min(twinwinner, twinall_lanes), lanes=64, dtype=pl.INT32)
                    twinpicked = pl.reg.select(pl.reg.compares(twinpos, 1, twinall_lanes, predicate="eq"), twinwinner, twinresult)
                    twinnext_pos = pl.reg.adds(twinpos, -2, twinall_lanes)
                    twinn0 = pl.reg.select(pl.reg.compare(twinidx0, twinwinner, twinall_lanes, predicate="eq"), twinretired, twinv0)
                    twinn1 = pl.reg.select(pl.reg.compare(twinidx1, twinwinner, twinall_lanes, predicate="eq"), twinretired, twinv1)
                    twin_a, twin_b, twinpicks, twin_pos = pl.yield_(twinn0, twinn1, twinpicked, twinnext_pos)
                twin_picks = pl.reg.store(twinselected, twinitem * SORT_PAD, twinpicks, pl.reg.active_mask(SORT_PAD, lanes=64))
        twinwide = pl.reinterpret_view(twinselected, pl.FP32, shape=[1, batch * 64])
        prefixes = pl.reshape(pl.tile.slice(twinwide, [1, batch * SORT_PAD], [0, 0]), [batch, SORT_PAD])
    else:
        rank_table = pl.reshape(biased, [batch, columns])
        sorted32 = pl.tile.sort32(rank_table, range_tile)
        sorted_flat = pl.reshape(sorted32, [1, batch * columns * 2])
        sorted_runs = pl.tile.mrgsort(sorted_flat, block_len=64)
        ordered = pl.reshape(sorted_runs, [batch, columns * 2])
        prefixes = _gate_route_prefixes(ordered, columns // 128, batch)
    return prefixes, pl.reshape(scores, [batch, columns])


@pl.jit.inline(auto_scope=False)
def _gate_eplb_vector(
    logits: pl.Tensor, gate_bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor,
    indices: pl.Tensor, weights: pl.Tensor,
    active: pl.Scalar[pl.INDEX], start: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    experts: pl.constexpr, capacity: pl.constexpr, columns: pl.constexpr, splits: pl.constexpr,
    batch: pl.constexpr, piped: pl.constexpr, ranked: pl.constexpr,
    rank: pl.Scalar[pl.INT32], peers: pl.constexpr, balanced_slots: pl.constexpr,
    topk: pl.constexpr = TOPK, physical_ids: pl.constexpr = True, shared: pl.constexpr = True,
):
    """Retire idle routes while Cube projects the active normalized rows."""
    block = pl.tile.get_block_idx()
    core_lane = pl.tile.get_subblock_idx()
    worker = block * 2 + core_lane
    workers = pl.tile.get_block_num() * 2
    if physical_ids:
        replicas = pl.tensor.dim(l2p, 1)
        table = pl.tensor.view(l2p, [1, pl.tensor.dim(l2p, 0) * replicas])
        flat_rc = pl.tensor.view(rc, [1, pl.tensor.dim(rc, 0)])
    flat_logits = pl.tensor.view(logits, [capacity * splits, experts])
    if physical_ids:
        offset = pl.cast(start, pl.INDEX)
        tail_first = worker * GATE_T_TILE
        for tail in pl.range(active + tail_first, capacity, workers * GATE_T_TILE):
            rows = pl.min(GATE_T_TILE, capacity - tail)
            zero_i = pl.tile.full([GATE_T_TILE, TOPK_PAD], dtype=pl.INT32, value=0)
            zero_w = pl.tile.full([GATE_T_TILE, TOPK_PAD], dtype=pl.FP32, value=0.0)
            pl.store(pl.set_validshape(zero_i, rows, topk), [tail, 0], indices)
            pl.store(pl.set_validshape(zero_w, rows, topk), [tail, 0], weights)
    first = worker * batch
    if first < active:
        if physical_ids:
            table_tile = pl.load(
                table, [0, offset * replicas], [1, experts * 8],
                valid_shape=[1, experts * replicas], target_memory=pl.Mem.Vec,
            )
            replica_map = pl.reshape(pl.set_validshape(table_tile, 1, experts * 8), [experts * 8])
            count_tile = pl.load(
                flat_rc, [0, offset], [1, columns], valid_shape=[1, experts], target_memory=pl.Mem.Vec,
            )
            counts = pl.reshape(pl.set_validshape(count_tile, 1, columns), [columns])
        if shared:
            shared_bias = pl.load(
                gate_bias, [0, 0], [batch, columns], valid_shape=[1, experts], target_memory=pl.Mem.Vec,
            )
            common_bias = pl.set_validshape(pl.tile.fillpad(shared_bias), batch, columns)
        if (experts == 384 or experts == 128 or experts <= 64):
            ids = pl.create_tile([batch, ranked], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
        else:
            ids = _gate_expert_ids(ranked, batch)
        if piped:
            if splits == 8:
                chunk = 128
            else:
                chunk = 1024
        else:
            chunk = capacity
        for begin in pl.range(0, active, chunk):
            if piped:
                pl.system.wait_intra_block(pl.cast(8 + begin // chunk, pl.INT32), pipe=pl.PipeType.MTE2)
            else:
                pl.system.wait_intra_block(9, pipe=pl.PipeType.MTE2)
            limit = pl.min(begin + chunk, active)
            for row in pl.range(begin + first, limit, workers * batch):
                valid_rows = pl.min(batch, limit - row)
                raw = pl.load(
                    flat_logits, [row * splits, 0], [batch * splits, columns],
                    valid_shape=[valid_rows * splits, experts], target_memory=pl.Mem.Vec,
                )

                if shared:
                    bias = common_bias
                else:
                    bias = _gate_eplb_bias(gate_bias, row, columns, experts, batch)
                if physical_ids and experts <= 64:
                    small_raw = pl.set_validshape(pl.tile.fillpad(raw), batch * splits, columns)
                    prefixes, scores = _gate_rank_tile(columns, small_raw, bias, ids, experts, splits, batch, topk, shared, False, batch)
                else:
                    active_raw = pl.set_validshape(raw, batch * splits, columns)
                    prefixes, scores = _gate_rank_tile(columns, active_raw, bias, ids, experts, splits, batch, topk, shared, False, batch)
                pairs = pl.reshape(prefixes, [batch * SORT_PAD])
                stride = pl.cast(SORT_PAD, pl.UINT32)
                pair_ids = pl.reinterpret_view(pairs, pl.INT32)
                score_flat = pl.reshape(scores, [batch * columns])
                physical = pl.create_tile([64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                values = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                if physical_ids:
                    base_seed = pl.cast(seed % 840 + row, pl.INT32)
                    replica_width = pl.cast(replicas, pl.INT32)
                    if balanced_slots:
                        # Wrap the first route of this batch to keep the lane offsets small.
                        period = peers * balanced_slots
                        base = pl.cast(rank, pl.INDEX) * (active * topk + 1) + row * topk
                        cursor = pl.cast(base % period, pl.INT32)
                with pl.reg_scope():
                    full = pl.reg.active_mask(batch * TOPK_PAD, lanes=64)
                    lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    token = pl.reg.shift_rights(lane, 3, full)
                    low_bits = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
                    selected_column = pl.reg.bitwise_and(lane, low_bits, full)
                    selected_mask = pl.reg.compares(selected_column, topk, full, predicate="lt")
                    pair_offset = pl.reg.muls(token, stride, full)
                    pair_offset = pl.reg.add(pair_offset, pl.reg.muls(selected_column, 2, full), full)
                    pair_offset = pl.reg.adds(pair_offset, 1, full)
                    selected = pl.reg.gather(pair_ids, pair_offset, full)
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
                    value = pl.reg.div(value, sum_value, full)
                    value = pl.reg.muls(value, ROUTE_SCALE, full)
                    _weights_written = pl.reg.store(values, 0, value, full)
                    if physical_ids:
                        count = pl.reg.gather(counts, pl.reg.interpret_cast(selected, dtype=pl.UINT32), selected_mask)
                        count = pl.reg.minimums(pl.reg.maximums(count, 1, full), replica_width, full)
                        mult = pl.reg.broadcast(65536, lanes=64, dtype=pl.INT32)
                        for d in pl.unroll(2, 9):
                            match = pl.reg.compares(count, pl.cast(d, pl.INT32), full, predicate="eq")
                            scale = pl.reg.broadcast(pl.cast((65536 + d - 1) // d, pl.INT32), lanes=64, dtype=pl.INT32)
                            mult = pl.reg.select(match, scale, mult)
                        delta = pl.reg.add(token, pl.reg.muls(selected_column, 3, full), full)
                        code = pl.reg.adds(pl.reg.interpret_cast(delta, dtype=pl.INT32), base_seed, full)
                        quotient = pl.reg.shift_rights(pl.reg.mul(code, mult, full), 16, full)
                        replica = pl.reg.sub(code, pl.reg.mul(quotient, count, full), full)
                        pos = pl.reg.add(pl.reg.muls(selected, replica_width, full), replica, full)
                        route = pl.reg.gather(replica_map, pl.reg.interpret_cast(pos, dtype=pl.UINT32), selected_mask)
                        if balanced_slots:
                            # At most 1024 physical slots plus four rows of top-k routes.
                            # The fixed-point quotients below are exact over this range.
                            route_offset = pl.reg.add(pl.reg.muls(token, topk, full), selected_column, full)
                            position = pl.reg.adds(pl.reg.interpret_cast(route_offset, dtype=pl.INT32), cursor, full)
                            local = pl.reg.shift_rights(pl.reg.muls(position, (65535 // peers) + 1, full), 16, full)
                            peer = pl.reg.sub(position, pl.reg.muls(local, peers, full), full)
                            turns = pl.reg.shift_rights(pl.reg.muls(local, (1048575 // balanced_slots) + 1, full), 20, full)
                            slot = pl.reg.sub(local, pl.reg.muls(turns, balanced_slots, full), full)
                            forced = pl.reg.add(pl.reg.muls(peer, balanced_slots, full), slot, full)
                            valid = pl.reg.compares(route, -1, full, predicate="gt")
                            route = pl.reg.select(valid, forced, route)
                    else:
                        route = selected
                    _physical = pl.reg.store(physical, 0, route, full)
                _gate_write_pairs(physical, values, indices, weights, row, valid_rows, topk, batch)
    elif piped:
        if splits == 8:
            chunk = 128
        else:
            chunk = 1024
        for begin in pl.range(0, active, chunk):
            pl.system.wait_intra_block(pl.cast(8 + begin // chunk, pl.INT32), pipe=pl.PipeType.MTE2)
    else:
        pl.system.wait_intra_block(9, pipe=pl.PipeType.MTE2)
    return indices, weights


def _sqrt_softplus_reference(logits):
    """Evaluate the score before rounding to FP32."""
    wide = logits.double()
    softplus = wide.clamp(min=0) + torch.log1p(torch.exp(-wide.abs()))
    return softplus.sqrt().float()


def _normalize_gate_weights(scores):
    """Normalize selected scores, with zero weights for a fully underflowed row."""
    total = scores.sum(dim=-1, keepdim=True)
    denominator = torch.where(total > 0, total, 1.0)
    return scores / denominator * ROUTE_SCALE


def _reference_bias(bias, rows, experts):
    bias = bias.float().reshape(-1, experts)
    if 1 < len(bias) < rows:
        return F.pad(bias, (0, 0, 0, rows - len(bias)))
    return bias[:rows]


def golden_gate_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sqrt-softplus routing, with bias affecting selection only."""
    logits = F.linear(x.float(), weight.to(torch.bfloat16).float()) / M.gate_temperature
    scores = _sqrt_softplus_reference(logits)
    bias = _reference_bias(correction_bias, x.shape[0], weight.shape[0])
    indices = (scores + bias).topk(M.num_experts_per_tok, dim=-1).indices
    weights = _normalize_gate_weights(scores.gather(-1, indices))
    return weights, indices.to(torch.int32)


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


@pl.jit.incore(level=pl.Level.AIC)
def _plain_gate_cube(
    x: pl.Tensor, weight: pl.Tensor, logits: pl.Out[pl.Tensor], active: pl.Scalar[pl.INDEX],
    experts: pl.constexpr, tile_rows: pl.constexpr, gate_splits: pl.constexpr,
    n_tile: pl.constexpr, piped: pl.constexpr, paired: pl.constexpr,
):
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    n_blocks = (experts + n_tile - 1) // n_tile
    k_tile = D // gate_splits
    count = (active + tile_rows - 1) // tile_rows * n_blocks * gate_splits
    if piped and gate_splits == MEGA_GATE_MAX_SPLITS:
        pitch = pl.tensor.dim(logits, 0)
        plane_output = pl.tensor.view(logits, [pitch * gate_splits, experts])
        panel = block % gate_splits
        expert_col = block // gate_splits % n_blocks * n_tile
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
        matrix: pl.Tile[[192, 640], pl.BF16, pl.MemRef("g_weights"), pl.Mem.Mat] = pl.load(
            weight, [expert_col, panel * 640], [192, 640], target_memory=pl.Mem.Mat,
        )
        matrix_transposed = pl.tile.transpose_view(matrix)
        # Start with the short final panel. Every two 128-row Cube
        # panels make one contiguous wave of four rows per vector worker.
        for phase in pl.range(0, active, 128):
            wave = ((active - 1) // 128) * 128 - phase
            idx = wave + block // (gate_splits * n_blocks) * 64
            if idx < active:
                bank = phase // 128 % 2
                acc_slot = phase // 128 % 2
                count_m = pl.min(64, active - idx)
                if count_m <= 16:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank)
                    activation_tip: pl.Tile[[16, 640], pl.BF16, pl.MemRef("g_xtip", slots=2)[bank], pl.Mem.Mat] = pl.load(
                        x, [idx, panel * 640], [16, 640], valid_shape=[count_m, 640], target_memory=pl.Mem.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank)
                    x_ready_tip = pl.set_validshape(activation_tip, 16, 640)
                    acc_tip: pl.Tile[[16, 192], pl.FP32, pl.MemRef("g_acctip", slots=2)[bank], pl.Mem.Acc] = pl.create_tile(
                        [16, 192], dtype=pl.FP32, target_memory=pl.Mem.Acc,
                    )
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank)
                    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot)
                    for pair_tip in pl.range(0, 640, 160):
                        for sub_tip in pl.unroll(2):
                            inner_tip = pair_tip + sub_tip * 80
                            slot_tip = sub_tip % 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot_tip)
                            lhs_tip: pl.Tile[[16, 80], pl.BF16, pl.MemRef("g_atip", slots=2)[slot_tip], pl.Mem.Left] = pl.tile.extract(
                                x_ready_tip, 0, inner_tip, [16, 80], target_memory=pl.Mem.Left,
                            )
                            rhs_tip: pl.Tile[[80, 192], pl.BF16, pl.MemRef("g_b", slots=2)[slot_tip], pl.Mem.Right] = pl.tile.extract(
                                matrix_transposed, inner_tip, 0, [80, 192], target_memory=pl.Mem.Right,
                            )
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, slot_tip)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, slot_tip)
                            acc_tip = pl.tile.matmul_acc(acc_tip, lhs_tip, rhs_tip, init_cond=inner_tip == 0)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot_tip)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot)
                    pl.store(pl.set_validshape(acc_tip, count_m, 192), [idx + panel * pitch, expert_col], plane_output)
                    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot)
                else:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank)
                    activation_bulk: pl.Tile[[64, 640], pl.BF16, pl.MemRef("g_xbulk", slots=2)[bank], pl.Mem.Mat] = pl.load(
                        x, [idx, panel * 640], [64, 640], valid_shape=[count_m, 640], target_memory=pl.Mem.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank)
                    x_ready_bulk = pl.set_validshape(activation_bulk, 64, 640)
                    acc_bulk: pl.Tile[[64, 192], pl.FP32, pl.MemRef("g_accbulk", slots=2)[bank], pl.Mem.Acc] = pl.create_tile(
                        [64, 192], dtype=pl.FP32, target_memory=pl.Mem.Acc,
                    )
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank)
                    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot)
                    for pair_bulk in pl.range(0, 640, 160):
                        for sub_bulk in pl.unroll(2):
                            inner_bulk = pair_bulk + sub_bulk * 80
                            slot_bulk = sub_bulk % 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot_bulk)
                            lhs_bulk: pl.Tile[[64, 80], pl.BF16, pl.MemRef("g_abulk", slots=2)[slot_bulk], pl.Mem.Left] = pl.tile.extract(
                                x_ready_bulk, 0, inner_bulk, [64, 80], target_memory=pl.Mem.Left,
                            )
                            rhs_bulk: pl.Tile[[80, 192], pl.BF16, pl.MemRef("g_b", slots=2)[slot_bulk], pl.Mem.Right] = pl.tile.extract(
                                matrix_transposed, inner_bulk, 0, [80, 192], target_memory=pl.Mem.Right,
                            )
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, slot_bulk)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, slot_bulk)
                            acc_bulk = pl.tile.matmul_acc(acc_bulk, lhs_bulk, rhs_bulk, init_cond=inner_bulk == 0)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot_bulk)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot)
                    pl.store(pl.set_validshape(acc_bulk, count_m, 192), [idx + panel * pitch, expert_col], plane_output)
                    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot)
            # All clusters, including idle tail blocks, publish both lanes.
            if wave % 256 == 0:
                pl.system.sync_set(9, pipe=pl.PipeType.FIX, ffts_mode=0, core_type=pl.KernelType.AIC)
                pl.system.sync_wait(9, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
                pl.system.set_intra_block(pl.cast(8 + (active - 1) // 256 - wave // 256, pl.INT32), pipe=pl.PipeType.FIX)
                pl.system.set_intra_block(pl.cast(24 + (active - 1) // 256 - wave // 256, pl.INT32), pipe=pl.PipeType.FIX)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
    elif gate_splits == MEGA_GATE_MAX_SPLITS:
        # A complete set of K and expert partitions fits on the 32 clusters.
        # Each cluster keeps its weights in L1 while advancing through rows.
        split = block % gate_splits
        column = block // gate_splits % n_blocks * n_tile
        width = pl.min(n_tile, experts - column)
        resident: pl.Tile[[n_tile, 640], pl.BF16, pl.Mem.Mat] = pl.load(
            weight, [column, split * k_tile], [n_tile, 640], valid_shape=[width, 640],
            target_memory=pl.Mem.Mat,
        )
        w = pl.tile.transpose_view(pl.set_validshape(resident, n_tile, k_tile))
        # Stride by complete sets of N tiles so that an odd final block
        # reuses the resident weights for each M tile.
        stride = blocks // (n_blocks * gate_splits) * (n_blocks * gate_splits)
        if block < stride:
            for task in pl.range(block, count, stride):
                row = task // (n_blocks * gate_splits) * tile_rows
                live = pl.min(tile_rows, active - row)
                acc = pl.create_tile([tile_rows, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                data = pl.load(
                    x, [row, split * k_tile], [tile_rows, 640],
                    valid_shape=[live, 640], target_memory=pl.Mem.Mat,
                )
                a = pl.set_validshape(data, tile_rows, 640)
                for k in pl.pipeline(0, 640, 128, stage=2):
                    left = pl.tile.extract(a, 0, k, [tile_rows, 128], target_memory=pl.Mem.Left)
                    right = pl.tile.extract(w, k, 0, [128, n_tile], target_memory=pl.Mem.Right)
                    acc = pl.tile.matmul_acc(acc, left, right, init_cond=k == 0)
                pl.store(pl.set_validshape(acc, live, width), [row, split * experts + column], logits)
    elif piped:
        long_pitch = pl.tensor.dim(logits, 0)
        long_output = pl.tensor.view(logits, [long_pitch * gate_splits, experts])
        split = block % 2
        column = block // 2 % 2 * n_tile
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        # A pair of 1024-row vector waves can share a 256-row Cube panel.
        for wave in pl.range(0, active, 8 * tile_rows):
            row = wave + block // 4 * tile_rows
            if row < active:
                valid = pl.min(tile_rows, active - row)
                acc: pl.Tile[[tile_rows, 192], pl.FP32, pl.MemRef("long_acc"), pl.Mem.Acc] = pl.create_tile(
                    [tile_rows, 192], dtype=pl.FP32, target_memory=pl.Mem.Acc,
                )
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
                for depth in pl.range(0, 2560, 128):
                    pos = split * 2560 + depth
                    bank = depth // 128 % 4
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank)
                    input_bank: pl.Tile[[tile_rows, 128], pl.BF16, pl.MemRef("long_x", slots=4)[bank], pl.Mem.Mat] = pl.load(
                        x, [row, pos], [tile_rows, 128], valid_shape=[valid, 128], target_memory=pl.Mem.Mat,
                    )
                    feature = pl.set_validshape(input_bank, tile_rows, 128)
                    weight_bank: pl.Tile[[192, 128], pl.BF16, pl.MemRef("long_w", slots=4)[bank], pl.Mem.Mat] = pl.load(
                        weight, [column, pos], [192, 128], target_memory=pl.Mem.Mat,
                    )
                    wt = pl.tile.transpose_view(weight_bank)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank)
                    for part in pl.unroll(2):
                        unit = part % 2
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, unit)
                        left: pl.Tile[[tile_rows, 64], pl.BF16, pl.MemRef("long_a", slots=2)[unit], pl.Mem.Left] = pl.tile.extract(
                            feature, 0, part * 64, [tile_rows, 64], target_memory=pl.Mem.Left,
                        )
                        right: pl.Tile[[64, 192], pl.BF16, pl.MemRef("long_b", slots=2)[unit], pl.Mem.Right] = pl.tile.extract(
                            wt, part * 64, 0, [64, 192], target_memory=pl.Mem.Right,
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, unit)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, unit)
                        acc = pl.tile.matmul_acc(acc, left, right, init_cond=depth + part == 0)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, unit)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                pl.store(pl.set_validshape(acc, valid, 192), [row + split * long_pitch, column], long_output)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
            pl.system.sync_set(9, pipe=pl.PipeType.FIX, ffts_mode=0, core_type=pl.KernelType.AIC)
            pl.system.sync_wait(9, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
            pl.system.set_intra_block(pl.cast(8 + wave // 1024, pl.INT32), pipe=pl.PipeType.FIX)
            pl.system.set_intra_block(pl.cast(24 + wave // 1024, pl.INT32), pipe=pl.PipeType.FIX)
            if paired and wave + 1024 < active:
                pl.system.set_intra_block(pl.cast(9 + wave // 1024, pl.INT32), pipe=pl.PipeType.FIX)
                pl.system.set_intra_block(pl.cast(25 + wave // 1024, pl.INT32), pipe=pl.PipeType.FIX)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    else:
        for task in pl.range(block, count, blocks):
            split = task % gate_splits
            row = task // (n_blocks * gate_splits) * tile_rows
            column = task // gate_splits % n_blocks * n_tile
            live = pl.min(tile_rows, active - row)
            width = pl.min(n_tile, experts - column)
            acc = pl.create_tile([tile_rows, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for k in pl.pipeline(0, k_tile, GATE_EPLB_K_TILE, stage=3):
                offset = split * k_tile + k
                w = pl.load(
                    weight, [column, offset], [n_tile, GATE_EPLB_K_TILE],
                    valid_shape=[width, GATE_EPLB_K_TILE], target_memory=pl.Mem.Mat,
                )
                a = pl.load(
                    x, [row, offset], [tile_rows, GATE_EPLB_K_TILE],
                    valid_shape=[live, GATE_EPLB_K_TILE], target_memory=pl.Mem.Mat,
                )
                # Make the accumulator pitch independent of the last M/N
                # tail. Only the bounded store publishes its live rectangle.
                b = pl.tile.transpose_view(pl.set_validshape(w, n_tile, GATE_EPLB_K_TILE))
                a = pl.set_validshape(a, tile_rows, GATE_EPLB_K_TILE)
                left = pl.tile.extract(a, 0, 0, [tile_rows, GATE_EPLB_K_TILE], target_memory=pl.Mem.Left)
                right = pl.tile.extract(b, 0, 0, [GATE_EPLB_K_TILE, n_tile], target_memory=pl.Mem.Right)
                acc = pl.tile.matmul_acc(acc, left, right, init_cond=k == 0)
            pl.store(pl.set_validshape(acc, live, width), [row, split * experts + column], logits)
    if not piped:
        pl.system.sync_set(9, pipe=pl.PipeType.FIX, ffts_mode=0, core_type=pl.KernelType.AIC)
        pl.system.sync_wait(9, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(9, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(25, pipe=pl.PipeType.FIX)
    return logits


@pl.jit.incore(level=pl.Level.AIV)
def _large_gate_vector(
    logits: pl.Tensor, gate_bias: pl.Tensor, indices: pl.InOut[pl.Tensor], weights: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    experts: pl.constexpr, capacity: pl.constexpr, columns: pl.constexpr, batch: pl.constexpr, topk: pl.constexpr, shared: pl.constexpr,
    splits: pl.constexpr, wave: pl.constexpr,
):
    pl.func_attr({"defer_tensor_addresses": True, "split_aiv": True, "split": pl.SplitMode.NONE})
    worker = pl.tile.get_block_idx() * 2 + pl.tile.get_subblock_idx()
    planes = pl.tensor.view(logits, [splits, capacity * experts])
    first = worker * batch
    if shared:
        shared_bias = pl.load(gate_bias, [0, 0], [1, columns], valid_shape=[1, experts], target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
        one_row = pl.set_validshape(pl.tile.fillpad(shared_bias), 1, columns)
        tmp_bias = pl.create_tile([batch, columns], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        common_bias = pl.tile.col_expand(tmp_bias, one_row)
    ids = _gate_expert_ids(columns, batch)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    for phase in pl.range(0, active, wave):
        if splits == 8:
            begin = ((active - 1) // wave) * wave - phase
        else:
            begin = phase
        pl.system.wait_intra_block(pl.cast(8 + phase // wave, pl.INT32), pipe=pl.PipeType.MTE2)
        row = begin + first
        if row < active:
            valid_rows = pl.min(batch, active - row)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            if not shared:
                available = pl.tensor.dim(gate_bias, 0)
                if row < available:
                    bias_rows = pl.min(batch, available - row)
                    token_bias: pl.Tile[[batch, columns], pl.FP32, pl.MemRef("rank_bias"), pl.Mem.Vec] = pl.load(
                        gate_bias, [row, 0], [batch, columns], valid_shape=[bias_rows, experts], target_memory=pl.Mem.Vec,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
                    bias = pl.set_validshape(pl.tile.fillpad(token_bias), batch, columns)
                else:
                    zeros = pl.tile.full([batch, columns], dtype=pl.FP32, value=0.0)
                    bias = pl.tile.fillpad(zeros)
            else:
                bias = common_bias
            slab: pl.Tile[[splits, batch * columns], pl.FP32, pl.MemRef("rank_raw"), pl.Mem.Vec] = pl.load(
                planes, [0, row * experts], [splits, batch * columns],
                valid_shape=[splits, valid_rows * experts], target_memory=pl.Mem.Vec,
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            raw = pl.reshape(pl.set_validshape(slab, splits, batch * columns), [batch * splits, columns])
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            prefixes, scores = _gate_rank_tile(columns, raw, bias, ids, experts, splits, batch, topk, False, True, 1)
            pairs = pl.reshape(prefixes, [batch * columns * 2])
            pair_ids = pl.reinterpret_view(pairs, pl.INT32)
            score_flat = pl.reshape(scores, [batch * columns])
            physical: pl.Tile[[((batch + 7) // 8) * 64], pl.INT32, pl.MemRef("rank_physical"), pl.Mem.Vec] = pl.create_tile([((batch + 7) // 8) * 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            values: pl.Tile[[((batch + 7) // 8) * 64], pl.FP32, pl.MemRef("rank_values"), pl.Mem.Vec] = pl.create_tile([((batch + 7) // 8) * 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            with pl.reg_scope():
                for part in pl.unroll((batch + 7) // 8):
                    full = pl.reg.active_mask(batch * TOPK_PAD // ((batch + 7) // 8), lanes=64)
                    lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    local_row = pl.reg.shift_rights(lane, 3, full)
                    token = pl.reg.adds(local_row, pl.cast(part * 8, pl.UINT32), full)
                    low_bits = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
                    selected_column = pl.reg.bitwise_and(lane, low_bits, full)
                    selected_mask = pl.reg.compares(selected_column, topk, full, predicate="lt")
                    # The twelve sorted runs are represented by two heads per lane.
                    active_runs = pl.reg.compares(selected_column, 6, full, predicate="lt")
                    base32 = pl.reg.muls(token, 768, active_runs)
                    block32 = pl.reg.muls(selected_column, 64, active_runs)
                    start0 = pl.reg.add(base32, block32, active_runs)
                    start1 = pl.reg.adds(start0, 384, active_runs)
                    sc0 = pl.reg.gather(pairs, start0, active_runs)
                    sc1 = pl.reg.gather(pairs, start1, active_runs)
                    choices = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
                    columns32 = selected_column
                    for place in pl.unroll(topk):
                        second = pl.reg.compare(sc1, sc0, active_runs, predicate="gt")
                        candidate = pl.reg.select(second, sc1, sc0)
                        head = pl.reg.select(second, start1, start0)
                        peak32 = pl.reg.reduce_max(candidate, active_runs, group_size=8)
                        top32 = pl.reg.group_broadcast(peak32, lanes=64)
                        ties32 = pl.reg.compare(candidate, top32, active_runs, predicate="eq")
                        first32 = pl.reg.reduce_min(head, ties32, group_size=8)
                        winner32 = pl.reg.group_broadcast(first32, lanes=64)
                        slot32 = pl.reg.compares(columns32, 0, full, predicate="eq")
                        choices = pl.reg.select(slot32, winner32, choices)
                        columns32 = pl.reg.sub(columns32, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
                        low32 = pl.reg.compare(start0, winner32, active_runs, predicate="eq")
                        high32 = pl.reg.compare(start1, winner32, active_runs, predicate="eq")
                        next32 = pl.reg.adds(winner32, 2, active_runs)
                        nextval = pl.reg.gather(pairs, next32, active_runs)
                        start0 = pl.reg.select(low32, next32, start0)
                        start1 = pl.reg.select(high32, next32, start1)
                        sc0 = pl.reg.select(low32, nextval, sc0)
                        sc1 = pl.reg.select(high32, nextval, sc1)
                    id32 = pl.reg.adds(choices, 1, selected_mask)
                    selected = pl.reg.gather(pair_ids, id32, selected_mask)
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
                    value = pl.reg.div(value, sum_value, full)
                    value = pl.reg.muls(value, ROUTE_SCALE, full)
                    _weights_written = pl.reg.store(values, part * 64, value, full)
                    _physical = pl.reg.store(physical, part * 64, selected, full)
            index_rows = pl.reshape(physical, [((batch + 7) // 8) * 8, TOPK_PAD])
            weight_rows = pl.reshape(values, [((batch + 7) // 8) * 8, TOPK_PAD])
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.store(pl.set_validshape(index_rows, valid_rows, topk), [row, 0], indices)
            pl.store(pl.set_validshape(weight_rows, valid_rows, topk), [row, 0], weights)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    return indices, weights


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _large_gate_group(
    x: pl.Tensor, gate_w: pl.Tensor, gate_bias: pl.Tensor,
    logits: pl.InOut[pl.Tensor], indices: pl.InOut[pl.Tensor], weights: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX], experts: pl.constexpr, capacity: pl.constexpr,
    topk: pl.constexpr, shared: pl.constexpr, paired: pl.constexpr, batch: pl.constexpr,
    splits: pl.constexpr,
):
    logits = _plain_gate_cube(
        x, gate_w, logits, active, experts, 64 if splits == 8 else 256 if paired else 128,
        # PyPTO type-checks both arms of the runtime row dispatch.
        # Select the fixed 192-column loads only at the full expert width.
        splits, 192 if experts == 384 else 96, experts == 384, paired,
    )
    indices, weights = _large_gate_vector(
        logits, gate_bias, indices, weights, active, experts, capacity,
        (experts + 127) // 128 * 128, batch, topk, shared, splits, 64 * batch if splits == 8 else 1024,
    )
    return logits, indices, weights


@pl.jit.inline(auto_scope=False)
def _large_route(
    x: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor, indices: pl.Tensor, weights: pl.Tensor,
    active: pl.Scalar[pl.INDEX], experts: pl.constexpr, capacity: pl.constexpr,
    topk: pl.constexpr, shared: pl.constexpr, paired: pl.constexpr, batch: pl.constexpr,
    splits: pl.constexpr,
):
    logits = pl.create_tensor([capacity, experts * splits], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="gate_routes"):
        _large_gate_group(
            x, gate_w, bias, logits, indices, weights, active, experts, capacity, topk, shared, paired, batch, splits,
        )


@pl.jit.incore(level=pl.Level.AIV)
def _plain_gate_vector(
    logits: pl.Tensor, gate_bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor, indices: pl.InOut[pl.Tensor], weights: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX], start: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    experts: pl.constexpr, capacity: pl.constexpr, columns: pl.constexpr, splits: pl.constexpr,
    batch: pl.constexpr, piped: pl.constexpr, rank: pl.Scalar[pl.INT32], peers: pl.constexpr,
    balanced_slots: pl.constexpr, topk: pl.constexpr, physical_ids: pl.constexpr, shared: pl.constexpr,
):
    pl.func_attr({"defer_tensor_addresses": True, "split_aiv": True, "split": pl.SplitMode.NONE})
    indices, weights = _gate_eplb_vector(
        logits, gate_bias, l2p, rc, indices, weights, active, start, seed, experts, capacity, columns,
        splits, batch, piped, columns, rank, peers, balanced_slots, topk, physical_ids, shared,
    )
    return indices, weights


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _plain_gate_group(
    x: pl.Tensor, gate_w: pl.Tensor, gate_bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor,
    logits: pl.InOut[pl.Tensor], indices: pl.InOut[pl.Tensor], weights: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INDEX], start: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    experts: pl.constexpr, capacity: pl.constexpr, splits: pl.constexpr, tile_rows: pl.constexpr,
    rank: pl.Scalar[pl.INT32], peers: pl.constexpr, balanced_slots: pl.constexpr,
    topk: pl.constexpr, physical_ids: pl.constexpr, shared: pl.constexpr,
):
    logits = _plain_gate_cube(
        x, gate_w, logits, active, experts, tile_rows, splits,
        48 if experts <= 48 else 64 if experts == 128 and tile_rows > 64 else 32 if experts == 128 else 96,
        False, False,
    )
    indices, weights = _plain_gate_vector(
        logits, gate_bias, l2p, rc, indices, weights, active, start, seed, experts, capacity,
        64 if experts <= 64 else (experts + 127) // 128 * 128, splits,
        4 if experts <= 64 or (experts == 128 and tile_rows > 64) else 1 if tile_rows <= 32 else 2,
        False, rank, peers, balanced_slots, topk, physical_ids, shared,
    )
    return logits, indices, weights


@pl.jit.inline(auto_scope=False)
def _route(
    x: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor, l2p: pl.Tensor, counts: pl.Tensor,
    indices: pl.Tensor, weights: pl.Tensor, active: pl.Scalar[pl.INDEX], start: pl.Scalar[pl.INT32],
    seed: pl.Scalar[pl.INT32], experts: pl.constexpr, capacity: pl.constexpr, rank: pl.Scalar[pl.INT32],
    peers: pl.constexpr, balanced_slots: pl.constexpr, topk: pl.constexpr,
    physical_ids: pl.constexpr, shared: pl.constexpr, splits: pl.constexpr, tile_rows: pl.constexpr,
):
    logits = pl.create_tensor([capacity, experts * splits], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="gate_routes"):
        _plain_gate_group(
            x, gate_w, bias, l2p, counts, logits, indices, weights, active, start, seed, experts, capacity,
            splits, tile_rows, rank, peers, balanced_slots, topk, physical_ids, shared,
        )


@pl.jit.inline(auto_scope=False)
def mega_gate(
    xg_buf: pl.Tensor, gate_w: pl.Tensor, gate_bias: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Tensor, weights: pl.Tensor, n_experts: pl.constexpr, topk: pl.constexpr,
    capacity: pl.constexpr, fused_prefill: pl.constexpr,
):
    """Route active rows. Both decode and prefill select a schedule by live row count."""
    bias = pl.reshape(gate_bias, [pl.tensor.dim(gate_bias, 0) // n_experts, n_experts])
    limit = pl.min(capacity, pl.tensor.dim(xg_buf, 0))
    active = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), limit))
    pl.static_assert(GATE_SUPPORTED, "V4.1 Gate requires hidden size 5120 and route scale 1.5")
    pl.static_assert(0 < n_experts and n_experts <= GATE_SPLITK_EXPERTS, "Gate supports 1 to 384 experts")
    pl.static_assert(0 < topk and topk <= TOPK_PAD and topk <= n_experts, "Invalid Gate top-k")
    if active > 0:
        # Each wave uses a distinct intra-block event. The two-split
        # schedule has room for eight waves of 1024 active rows.
        if (
            n_experts == GATE_SPLITK_EXPERTS and pl.system.available_cluster_count() == GATE_SPLITK_CLUSTERS
            and active > GATE_SPLITK_SHORT_ROWS and active <= GATE_PIPELINED_ROWS
        ):
            if active > GATE_PAIRED_ROWS and pl.tensor.dim(bias, 0) == 1:
                _large_route(
                    xg_buf, gate_w, bias, indices, weights, active, n_experts, capacity, topk, True, True, 16, 2,
                )
            elif active > GATE_PAIRED_ROWS:
                _large_route(
                    xg_buf, gate_w, bias, indices, weights, active, n_experts, capacity, topk, False, True, 16, 2,
                )
            elif pl.tensor.dim(bias, 0) == 1:
                _large_route(
                    xg_buf, gate_w, bias, indices, weights, active, n_experts, capacity, topk, True, False, 16, 2,
                )
            else:
                _large_route(
                    xg_buf, gate_w, bias, indices, weights, active, n_experts, capacity, topk, False, False, 16, 2,
                )
        elif pl.system.available_cluster_count() != GATE_SPLITK_CLUSTERS or active > GATE_SPLITK_SHORT_ROWS:
            _route(xg_buf, gate_w, bias, bias, bias, indices, weights, active, 0, 0,
                   n_experts, capacity, 0, 1, 0, topk, False, False, 2, 128)
        elif n_experts == GATE_SPLITK_EXPERTS and (active > 64 or pl.tensor.dim(bias, 0) != 1):
            if pl.tensor.dim(bias, 0) == 1:
                _large_route(
                    xg_buf, gate_w, bias, indices, weights, active, n_experts, capacity, topk, True, False, 4, 8,
                )
            else:
                _large_route(
                    xg_buf, gate_w, bias, indices, weights, active, n_experts, capacity, topk, False, False, 4, 8,
                )
        elif pl.tensor.dim(bias, 0) == 1 and n_experts == 48 and active <= 256:
            _route(xg_buf, gate_w, bias, bias, bias, indices, weights, active, 0, 0,
                   n_experts, capacity, 0, 1, 0, topk, False, True, 8, 64)
        elif pl.tensor.dim(bias, 0) == 1 and n_experts == 128 and active <= 64:
            _route(xg_buf, gate_w, bias, bias, bias, indices, weights, active, 0, 0,
                   n_experts, capacity, 0, 1, 0, topk, False, True, 8, 64)
        elif pl.tensor.dim(bias, 0) == 1 and n_experts == 128 and active <= 192:
            _route(xg_buf, gate_w, bias, bias, bias, indices, weights, active, 0, 0,
                   n_experts, capacity, 0, 1, 0, topk, False, True, 8, 96)
        elif pl.tensor.dim(bias, 0) == 1 and active <= 64:
            _route(xg_buf, gate_w, bias, bias, bias, indices, weights, active, 0, 0,
                   n_experts, capacity, 0, 1, 0, topk, False, True, 8, 16 if n_experts <= 48 else 64)
        else:
            _route(xg_buf, gate_w, bias, bias, bias, indices, weights, active, 0, 0,
                   n_experts, capacity, 0, 1, 0, topk, False, False, 8, 64 if n_experts <= 48 else 128)
    return weights


@pl.jit.inline(auto_scope=False)
def mega_gate_eplb(
    x: pl.Tensor, gate_w: pl.Tensor, bias: pl.Tensor, l2p: pl.Tensor, replica_count: pl.Tensor,
    indices: pl.Tensor, weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32], table_start: pl.Scalar[pl.INT32], replica_seed: pl.Scalar[pl.INT32],
    n_experts: pl.constexpr, capacity: pl.constexpr,
    rank: pl.Scalar[pl.INT32], peers: pl.constexpr, balanced_slots: pl.constexpr, topk: pl.constexpr,
):
    active = pl.min(capacity, pl.max(0, pl.cast(num_tokens, pl.INDEX)))
    pl.static_assert(0 < n_experts and n_experts <= GATE_SPLITK_EXPERTS, "Gate supports 1 to 384 experts")
    pl.static_assert(0 < topk and topk <= TOPK_PAD and topk <= n_experts, "Invalid Gate top-k")
    if pl.system.available_cluster_count() == GATE_SPLITK_CLUSTERS and pl.tensor.dim(bias, 0) == 1:
        _route(x, gate_w, bias, l2p, replica_count, indices, weights, active, table_start, replica_seed,
               n_experts, capacity, rank, peers, balanced_slots, topk, True, True,
               eplb_k_splits(n_experts, topk, capacity), 16 if n_experts <= 48 else 64)
    else:
        _route(x, gate_w, bias, l2p, replica_count, indices, weights, active, table_start, replica_seed,
               n_experts, capacity, rank, peers, balanced_slots, topk, True, False, 1, 64)
    return weights


# Standalone Gate validation
T_PAD = ((T + GATE_M_TILE - 1) // GATE_M_TILE) * GATE_M_TILE
QUANT_TILE = 256
QUANT_TASK_TILE = QUANT_TILE
assert D % QUANT_TASK_TILE == 0
MX_GROUP = 32
MX_SCALE_GROUPS = D // MX_GROUP
QUANT_WORKER_TILE = 24 if T > 80 else 64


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
    # Keep the quantization view static when the router binds its row dimension.
    quant_input = pl.reshape(xg_buf, [T_PAD, D])
    with pl.spmd(pl.min((T_PAD // GATE_M_TILE) * (D // QUANT_TASK_TILE), QUANT_WORKER_TILE), name_hint="x_norm_mx_quant"):
        x_norm_mx, x_norm_scale = _gate_quant_vf(quant_input, x_norm_mx, x_norm_scale)
    return x_norm_mx, x_norm_scale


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
    return mega_gate(xg_buf, gate_w, gate_bias, num_tokens, indices, weights, n_experts, topk, T, False)


@pl.jit
def l2_gate(
    x_normed: pl.Tensor[[T_PAD, D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.BF16],
    gate_bias: pl.Tensor[[BIAS_DYN], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    x_norm_mx: pl.Out[pl.Tensor[[T_PAD, D], pl.FP8E4M3FN]],
    x_norm_scale: pl.Out[pl.Tensor[[1, T_PAD * MX_SCALE_GROUPS], pl.FP8E8M0]],
    indices: pl.Out[pl.Tensor[[T, TOPK], pl.INT32]],
    weights: pl.Out[pl.Tensor[[T, TOPK], pl.FP32]],
):
    gate_bias.bind_dynamic(0, BIAS_DYN)
    gate(
        x_normed, gate_w, gate_bias,
        num_tokens,
        x_norm_mx, x_norm_scale, indices, weights, n_experts=N_EXPERTS, topk=TOPK,
    )
    return x_norm_mx, x_norm_scale, indices, weights


_PREFILL_GENERAL_CAPACITY = PREFILL_MAX_TOKENS + GATE_M_TILE
_PREFILL_VALIDATION_EXPERTS = M.n_routed_experts
_DECODE_VALIDATION_CAPACITY = 192


def _make_route_validation(capacity, experts, topk, *, fused_prefill, output_width=None):
    width = topk if output_width is None else output_width

    @pl.jit
    def route_validation(
        x_normed: pl.Tensor[[capacity, D], pl.BF16],
        gate_w: pl.Tensor[[experts, D], pl.BF16],
        gate_bias: pl.Tensor[[BIAS_DYN], pl.FP32],
        num_tokens: pl.Scalar[pl.INT32],
        indices: pl.InOut[pl.Tensor[[capacity, width], pl.INT32]],
        weights: pl.InOut[pl.Tensor[[capacity, width], pl.FP32]],
    ):
        gate_bias.bind_dynamic(0, BIAS_DYN)
        mega_gate(
            x_normed, gate_w, gate_bias, num_tokens, indices, weights,
            experts, topk, capacity, fused_prefill,
        )
        return indices, weights

    return route_validation


def _golden_gate_scores(tensors, num_tokens):
    """Recompute the host router scores from the immutable gate inputs."""
    import torch

    x_norm = tensors["x_normed"][:num_tokens].cpu().to(torch.bfloat16).float()

    gate_w = tensors["gate_w"].cpu().to(torch.bfloat16).float()
    gate_bias = tensors["gate_bias"].cpu().float()
    logits = x_norm @ gate_w.T
    scores = _sqrt_softplus_reference(logits)
    biased = scores + _reference_bias(gate_bias, num_tokens, gate_w.shape[0])
    return x_norm, scores, biased


def _golden_gate_routes(scores, biased, topk):
    indices = torch.argsort(-biased, dim=-1, stable=True)[:, :topk]
    topk_vals = torch.gather(scores, dim=-1, index=indices)
    weights = _normalize_gate_weights(topk_vals)
    return indices.to(torch.int32), weights


def golden_gate_normalized_core(tensors):
    """Reference routing from normalized BF16 input for active rows."""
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
    indices, weights = _golden_gate_routes(scores, biased, tensors["indices"].shape[-1])
    tensors["indices"][:num_tokens] = indices
    tensors["weights"][:num_tokens] = weights


def _golden_active_routes(tensors, *, topk=None):
    num_tokens = int(tensors["num_tokens"])
    if topk is None:
        topk = tensors["indices"].shape[-1]
    _, scores, biased = _golden_gate_scores(tensors, num_tokens)
    indices, weights = _golden_gate_routes(scores, biased, topk)
    tensors["indices"][:num_tokens, :topk] = indices
    tensors["weights"][:num_tokens, :topk] = weights


def _route_specs(
    num_tokens, capacity, experts, topk, *, token_bias, score_extremes=False, short_bias=False, output_width=None,
):
    from golden import ScalarSpec, TensorSpec

    width = topk if output_width is None else output_width
    bias_rows = capacity if token_bias else 1
    if short_bias:
        bias_rows = num_tokens // 2 + 1

    def activation():
        if score_extremes:
            value = torch.zeros(capacity, D, dtype=torch.bfloat16)
            value[0, :4096] = 1
            value[1, 4096:4098] = 1
            value[2, 4098] = 1
            value[3, 4099] = 1
            return value
        return torch.randn(capacity, D)

    def gate_weights():
        if score_extremes:
            logits = torch.full((experts,), -22.0)
            logits[:7] = torch.tensor([-16.5, -16.25, -15.5, -15, -14.5, -14, -13.5])
            value = torch.zeros(experts, D, dtype=torch.bfloat16)
            value[:, :4096] = logits[:, None] / 4096
            value[:, 4096] = -22
            value[1:3, 4096] = -6
            value[1, 4097] = -2.0 ** -18
            value[3:8, 4096] = torch.arange(-1, -6, -1)
            value[:, 4098] = -120
            value[:, 4099] = -240
            return value
        return torch.randn(experts, D) / D ** 0.5

    def routing_bias():
        if score_extremes:
            bias = torch.zeros(bias_rows, experts)
            bias[:, 0] = 1e-5
            return bias.flatten()
        if token_bias:
            routes = torch.arange(bias_rows * topk).reshape(bias_rows, topk) % experts
        else:
            routes = torch.arange(topk).reshape(1, topk) * (experts // topk)
        # Keep every real score negative when the native expert panel has padding.
        base = 10.0 if experts % 64 == 0 else -32.0
        scores = (base + 4.0 * torch.arange(topk)).expand(bias_rows, topk)
        return torch.full((bias_rows, experts), base - 20.0).scatter_(1, routes, scores).flatten()

    return [
        TensorSpec("x_normed", [capacity, D], torch.bfloat16, init_value=activation),
        TensorSpec("gate_w", [experts, D], torch.bfloat16, init_value=gate_weights),
        TensorSpec("gate_bias", [bias_rows * experts], torch.float32, init_value=routing_bias),
        ScalarSpec("num_tokens", torch.int32, num_tokens, compile_runtime=True),
        TensorSpec("indices", [capacity, width], torch.int32, init_value=-1),
        TensorSpec("weights", [capacity, width], torch.float32, init_value=-1.0),
    ]


# The equivalent EP64 draft has two logical experts per rank and one extra slot.
_EPLB_VALIDATION_CAPACITY = 192
_EPLB_VALIDATION_EXPERTS = DSPARK_N_ROUTED_EXPERTS // 8
_EPLB_VALIDATION_SEED = (1 << 31) - 1 - 1024


@pl.jit
def _eplb_gate_validation(
    x_normed: pl.Tensor[[_EPLB_VALIDATION_CAPACITY, D], pl.BF16],
    gate_w: pl.Tensor[[_EPLB_VALIDATION_EXPERTS, D], pl.BF16],
    gate_bias: pl.Tensor[[_EPLB_VALIDATION_EXPERTS], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    l2p: pl.Tensor[[2 * _EPLB_VALIDATION_EXPERTS, 8], pl.INT32],
    replica_count: pl.Tensor[[2 * _EPLB_VALIDATION_EXPERTS], pl.INT32],
    balanced_slots: pl.Scalar[pl.INT32],
    indices: pl.InOut[pl.Tensor[[_EPLB_VALIDATION_CAPACITY, DSPARK_NUM_EXPERTS_PER_TOK], pl.INT32]],
    weights: pl.InOut[pl.Tensor[[_EPLB_VALIDATION_CAPACITY, DSPARK_NUM_EXPERTS_PER_TOK], pl.FP32]],
):
    """Use the second bank and a seed beyond the range of exact FP32 integers."""
    bias = pl.reshape(gate_bias, [1, _EPLB_VALIDATION_EXPERTS])
    table_start = pl.cast(_EPLB_VALIDATION_EXPERTS, pl.INT32)
    seed = pl.cast(_EPLB_VALIDATION_SEED, pl.INT32)
    if balanced_slots > 0:
        mega_gate_eplb(
            x_normed, gate_w, bias, l2p, replica_count, indices, weights,
            num_tokens, table_start, seed, _EPLB_VALIDATION_EXPERTS, _EPLB_VALIDATION_CAPACITY,
            7, 8, _EPLB_VALIDATION_EXPERTS // 8 + 1, DSPARK_NUM_EXPERTS_PER_TOK,
        )
    else:
        mega_gate_eplb(
            x_normed, gate_w, bias, l2p, replica_count, indices, weights,
            num_tokens, table_start, seed, _EPLB_VALIDATION_EXPERTS, _EPLB_VALIDATION_CAPACITY,
            7, 8, 0, DSPARK_NUM_EXPERTS_PER_TOK,
        )
    return indices, weights


def _golden_eplb_gate(tensors):
    tensors["indices"].zero_()
    tensors["weights"].zero_()
    _golden_active_routes(tensors)
    active = int(tensors["num_tokens"])
    logical = tensors["indices"][:active].long() + _EPLB_VALIDATION_EXPERTS
    seed = torch.arange(active)[:, None] + 3 * torch.arange(DSPARK_NUM_EXPERTS_PER_TOK) + _EPLB_VALIDATION_SEED
    replica = seed % tensors["replica_count"][logical]
    physical = tensors["l2p"][logical, replica]
    slots = int(tensors["balanced_slots"])
    if slots:
        routes = active * DSPARK_NUM_EXPERTS_PER_TOK
        offset = torch.arange(routes).reshape_as(logical) + 7 * (routes + 1)
        physical = torch.where(physical >= 0, offset % 8 * slots + offset // 8 % slots, physical)
    tensors["indices"][:active] = physical


def _eplb_gate_specs(num_tokens, balanced):
    from golden import ScalarSpec, TensorSpec

    experts = _EPLB_VALIDATION_EXPERTS
    slots = experts // 8 + 1
    logical = torch.arange(experts, dtype=torch.int32)
    mapping = torch.full((experts, 8), -1, dtype=torch.int32)
    mapping[:, 0] = logical % 8 * slots + logical // 8
    # The shared bias selects experts 0, 5 and 10. Spread the eight spare
    # slots over the first two so the modulo uses divisors 7, 3 and 1.
    mapping[0, 1:7] = torch.arange(1, 7) * slots + slots - 1
    mapping[5, 1:3] = torch.tensor([0, 7]) * slots + slots - 1
    counts = torch.ones(experts, dtype=torch.int32)
    counts[0], counts[5] = 7, 3
    if balanced:
        # A missing replica must retain its sentinel even with forced routing.
        mapping[5, 2] = -1
    specs = _route_specs(
        num_tokens, _EPLB_VALIDATION_CAPACITY, experts, DSPARK_NUM_EXPERTS_PER_TOK, token_bias=False,
    )
    return [
        *specs[:-2],
        TensorSpec("l2p", [2 * experts, 8], torch.int32, init_value=torch.cat((torch.full_like(mapping, -1), mapping))),
        TensorSpec("replica_count", [2 * experts], torch.int32, init_value=torch.cat((torch.ones_like(counts), counts))),
        ScalarSpec("balanced_slots", torch.int32, slots if balanced else 0, compile_runtime=True),
        *specs[-2:],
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
    *,
    exact=False,
    exact_rows=None,
    check_inactive=False,
    score_atol=1e-4,
    score_rtol=2e-5,
    max_show=10,
):
    """Compare active expert IDs exactly or with a top-k score tolerance.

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
        if actual.shape != expected.shape:
            return False, (
                f"    index shape mismatch: {tuple(actual.shape)} vs "
                f"{tuple(expected.shape)}"
            )

        active_tokens = max(0, min(actual.shape[0], int(inputs["num_tokens"])))
        if check_inactive and not torch.equal(actual[active_tokens:], expected[active_tokens:]):
            return False, "    inactive expert IDs differ from the initial output"
        if exact and exact_rows is not None:
            active_tokens = min(active_tokens, exact_rows)
        actual = actual[:active_tokens].cpu()
        expected = expected[:active_tokens].cpu()
        if exact:
            return torch.equal(actual, expected), "    active expert IDs differ from the reference"
        if actual.numel() == 0:
            return True, ""

        actual = actual.to(torch.int64)
        expected = expected.to(torch.int64)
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
        cpu_topk = torch.argsort(-biased, dim=-1, stable=True)[:, :actual.shape[1]]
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

    cmp.__name__ = f"gate_indices_compare(exact={exact},score_atol={score_atol},score_rtol={score_rtol})"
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


def _route_weights_compare(actual, expected, *, inputs, check_inactive=False, topk=None, **kwargs):
    from golden import ratio_allclose

    active_tokens = max(0, min(actual.shape[0], int(inputs["num_tokens"])))
    if check_inactive and not torch.equal(actual[active_tokens:], expected[active_tokens:]):
        return False, "    inactive route weights differ from the initial output"
    if topk is not None and not torch.equal(actual[:, topk:], expected[:, topk:]):
        return False, "    spare route weights differ from the initial output"
    compare = ratio_allclose(max_error_ratio=0.0, valid_rows=active_tokens)
    return compare(actual, expected, inputs=inputs, **kwargs)


if __name__ == "__main__":
    import argparse
    from functools import partial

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
    for active_count in counts:
        torch.manual_seed(args.seed)
        print(f"Gate validation: num_tokens={active_count}, experts={N_EXPERTS}", flush=True)

        result = run(
            a5_default_runtime="host_build_graph",
            fn=l2_gate,
            specs=build_tensor_specs(num_tokens=active_count, token_bias=args.token_bias),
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
                "indices": gate_indices_compare(),
                "weights": _route_weights_compare,
            },
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)

    if args.num_tokens is None:
        inout_weights_compare = partial(_route_weights_compare, check_inactive=True)
        decode_capacity = _DECODE_VALIDATION_CAPACITY
        # Experts, TopK, active rows, per-token bias, extreme scores, optional (capacity, output width).
        decode_cases = [
            (_PREFILL_VALIDATION_EXPERTS, TOPK, decode_capacity - 1, True, False),
            (DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK, 17, False, False),
            (96, TOPK, min(72, T), True, False),
            (160, TOPK, 41, False, False),
            (70, 4, 17, True, False),
            (70, 4, 17, True, False, 32, TOPK_PAD),
            (16, DSPARK_NUM_EXPERTS_PER_TOK, decode_capacity, False, False),
        ]
        if not args.compile_only:
            decode_cases.extend([
                (DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK, GATE_SPLITK_REPLAY_M_TILE + 1, False, False),
                (48, TOPK, 32, False, False),
                (48, TOPK, GATE_SPLITK_REPLAY_M_TILE, False, False),
                (48, TOPK, GATE_SPLITK_REPLAY_M_TILE + 1, False, False),
                (48, TOPK, decode_capacity - 1, False, False),
                (16, DSPARK_NUM_EXPERTS_PER_TOK, 4, False, True),
                (32, DSPARK_NUM_EXPERTS_PER_TOK, 17, True, False),
                (64, DSPARK_NUM_EXPERTS_PER_TOK, decode_capacity - 1, False, False),
                (_PREFILL_VALIDATION_EXPERTS, TOPK, 4, False, True),
                (_PREFILL_VALIDATION_EXPERTS, TOPK, 4, True, True),
                (70, TOPK_PAD, 19, False, False),
            ])
        decode_runtimes = {}
        for experts, topk, active_count, token_bias, score_extremes, *layout in decode_cases:
            capacity, width = layout or (decode_capacity, topk)
            torch.manual_seed(args.seed)
            bias_mode = "per-token" if token_bias else "shared"
            # Expert scores can tie at the cutoff in the final two active rows of the extremes case.
            index_compare = gate_indices_compare(
                exact=score_extremes or not token_bias or width > topk,
                exact_rows=2 if score_extremes else None, check_inactive=True,
            )
            print(
                f"Decode Gate validation: num_tokens={active_count}, capacity={capacity}, "
                f"experts={experts}, topk={topk}, output_width={width}, bias={bias_mode}, score_extremes={score_extremes}",
                flush=True,
            )
            runtime_key = (capacity, experts, topk, width)
            result = run(
                a5_default_runtime="host_build_graph",
                fn=_make_route_validation(capacity, experts, topk, fused_prefill=False, output_width=width),
                specs=_route_specs(
                    active_count, capacity, experts, topk, token_bias=token_bias,
                    score_extremes=score_extremes, output_width=width,
                ),
                golden_fn=partial(_golden_active_routes, topk=topk),
                compile_only=args.compile_only,
                runtime_dir=decode_runtimes.get(runtime_key),
                config=run_config,
                rtol=1e-3,
                atol=0.0 if score_extremes else 1e-3,
                compare_fn={
                    "indices": index_compare,
                    "weights": partial(inout_weights_compare, topk=topk),
                },
            )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(1)
            decode_runtimes[runtime_key] = str(result.work_dir)

        eplb_runtime = None
        for balanced in ([False] if args.compile_only else [False, True]):
            torch.manual_seed(args.seed)
            result = run(
                a5_default_runtime="host_build_graph",
                fn=_eplb_gate_validation,
                specs=_eplb_gate_specs(_EPLB_VALIDATION_CAPACITY - 1, balanced),
                golden_fn=_golden_eplb_gate,
                compile_only=args.compile_only,
                runtime_dir=eplb_runtime,
                config=run_config,
                rtol=1e-3,
                atol=1e-3,
            )
            if not result.passed:
                raise SystemExit(result.error or 1)
            eplb_runtime = str(result.work_dir)

        prefill_counts = [280] if args.compile_only else [280, 512, 513, PREFILL_MAX_TOKENS - 1, PREFILL_MAX_TOKENS]
        prefill_cases = [(PREFILL_MAX_TOKENS, active, "per-token") for active in prefill_counts]
        if not args.compile_only:
            prefill_cases.append((PREFILL_MAX_TOKENS, GATE_SPLITK_SHORT_ROWS + 1, "shared"))
            # Two full Large128 waves and one extra row exercise both accumulator slots and the tail.
            prefill_cases.extend((4096, active, "shared") for active in (2048, 2049))
            prefill_cases.append((_PREFILL_GENERAL_CAPACITY, PREFILL_MAX_TOKENS + 1, "per-token"))
            # Replay, Mid and Large each encounter partial and missing bias tiles.
            for active in (280, GATE_SHORT_ROWS + 1, GATE_SPLITK_SHORT_ROWS + 1):
                prefill_cases.append((PREFILL_MAX_TOKENS, active, "short"))
        prefill_runtimes = {}
        for capacity, active_count, bias_mode in prefill_cases:
            torch.manual_seed(args.seed)
            token_bias = bias_mode != "shared"
            print(
                f"Prefill Gate validation: num_tokens={active_count}, "
                f"capacity={capacity}, experts={_PREFILL_VALIDATION_EXPERTS}, bias={bias_mode}",
                flush=True,
            )
            result = run(
                a5_default_runtime="host_build_graph",
                fn=_make_route_validation(capacity, _PREFILL_VALIDATION_EXPERTS, TOPK, fused_prefill=True),
                specs=_route_specs(
                    active_count, capacity, _PREFILL_VALIDATION_EXPERTS, TOPK,
                    token_bias=token_bias, short_bias=bias_mode == "short",
                ),
                golden_fn=_golden_active_routes,
                compile_only=args.compile_only,
                runtime_dir=prefill_runtimes.get(capacity),
                config=run_config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn={
                    "indices": gate_indices_compare(exact=not token_bias, check_inactive=True),
                    "weights": inout_weights_compare,
                },
            )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(1)
            prefill_runtimes[capacity] = str(result.work_dir)
