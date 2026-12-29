# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""V4.1 Hyper-Connections, fused MegaMHC normalization and MXFP8 activations."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import pypto.language as pl
import torch
import torch.nn.functional as F

from config import BLOCK_SIZE, DECODE_BATCH, DSPARK_QUERY_WIDTH, FLASH as M, MOE_TOKENS, T_DYN, WINDOW_CACHE_BYTES
from gate import GATE_K_TILE, MEGA_GATE_MAX_SPLITS, TOPK_PAD, _BALANCED, _REPLICA, gate_route_rows
from qkv_proj_rope import (
    NATIVE_WEIGHT_BYTES, QKV_WIDTH, Q_LORA, QUERY_WIDTH, WINDOW_HEAD_DIM, WINDOW_ROW_TILE,
)
from rmsnorm import _rms_norm_rows, golden_rms_norm
from kernel_source import materialize_kernel_source


# Dynamic shape variables.
lane_rows = pl.dynamic("lane_rows")
RESIDUAL_TILE_ELEMENTS = pl.dynamic("RESIDUAL_TILE_ELEMENTS")
PRIOR_TILE_ELEMENTS = pl.dynamic("PRIOR_TILE_ELEMENTS")
INPUT_TILE_ELEMENTS = pl.dynamic("INPUT_TILE_ELEMENTS")
NZ_TILE_ELEMENTS = pl.dynamic("NZ_TILE_ELEMENTS")
PANEL_ROWS = pl.dynamic("PANEL_ROWS")
SUM_ELEMENTS = pl.dynamic("SUM_ELEMENTS")
MIX_ELEMENTS = pl.dynamic("MIX_ELEMENTS")
SCALE_ELEMENTS = pl.dynamic("SCALE_ELEMENTS")

# model config
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
HC_DIM_INV = 1.0 / HC_DIM
HC_SINKHORN_ITER = M.hc_sinkhorn_iters
HC_EPS = M.hc_eps
NORM_EPS = M.rms_norm_eps
HC_MX_SCALE_GROUPS = D // 32

# tiling
MIX_PAD = 32
PRE_NORM_T_TILE = 4
PRE_NORM_STORE_T_TILE = 2
PADDING_ROW_TILE = 8

LANES = 64
PROJECTION_SPLITS = 16
PROJECTION_K_TILE = 256
PROJECTION_L0_K_TILE = 64

EMBEDDING_NORM_ROW_TILE = 16
EMBEDDING_NORM_MIN_ROWS = 64 * EMBEDDING_NORM_ROW_TILE
EMBEDDING_NORM_SCALE_TILE = 192  # 160 scale bytes per row padded to three 64-lane registers.
CHUNKED_PROJECTION_M_TILE = 128
CHUNKED_PROJECTION_STAGES = HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE
CHUNKED_PROJECTION_ROWS = 4096
CHUNKED_PROJECTION_TILES_PER_CORE = CHUNKED_PROJECTION_ROWS // (2 * CHUNKED_PROJECTION_M_TILE)
CHUNKED_PROJECTION_L1_SLOTS = 3
CHUNKED_PROJECTION_LANE_ROWS = CHUNKED_PROJECTION_M_TILE // 2


# Fused MegaMHC tiling.
ROW_TILE = 16
HC_PAD = 8
POST_NZ_PITCH = ROW_TILE + 1
MHC_PROJECT_SPLITS = 8

# In the full 128-token case, standalone HC assigns Norm and Sinkhorn to
# different lanes. Fused Gate must publish normalized values before routing.
# Project releases the second post panel before writing the residual to GM.
# SYNC selects automatic (0), Gate (1), shared HC (2), eight-split Project (3) or 256-row Project Post (4).

NORM_ROW_TILE = 8
PREFILL_NORM_ROWS = 4
PREFILL_BANDS = ROW_TILE // PREFILL_NORM_ROWS
NORM_HIDDEN_TILE = 1024
HIDDEN_PARTS = D // NORM_HIDDEN_TILE

# A vector lane loads one 320-column panel per route. Two lanes feed a 32-row Cube tile.
QUAD_HIDDEN_TILE = 320
QUAD_K_TILE = QUAD_HIDDEN_TILE // 2
SMALL_K_SPLITS = D // QUAD_HIDDEN_TILE
SLAB_STATS = 2 * ROW_TILE
FULL_STATS = (D // QUAD_HIDDEN_TILE) * SLAB_STATS

# Up to 64 tokens a cluster handles one panel. At 72 tokens it handles a pair.
SMALL_DECODE_TOKENS = 32
MEDIUM_DECODE_TOKENS = 64
DECODE_TOKENS = 72
DECODE_CLUSTERS = 32
FIXED_HC_ROW_LIMIT = 512
DRAFT_MHC_ROWS = DECODE_BATCH * DSPARK_QUERY_WIDTH
DECODE_GROUPS = DECODE_CLUSTERS // MHC_PROJECT_SPLITS
DECODE_LANE_ROWS = 2 * ((DECODE_TOKENS + 4 * DECODE_GROUPS - 1) // (4 * DECODE_GROUPS))
DECODE_PARTIAL_ROWS = DECODE_GROUPS * 2 * ROW_TILE
WAVE_ALIGNMENT = DECODE_PARTIAL_ROWS // 2
WAVE_NORM_WORKERS = DECODE_CLUSTERS
WAVE_NORM_HIDDEN_TILE = D // 4

# Four K splits cover 256 tokens in one wave. Six rows per worker leave enough workers for Sinkhorn.
WIDE_DECODE_SPLITS = 4
WIDE_DECODE_TOKENS = DECODE_CLUSTERS // WIDE_DECODE_SPLITS * (2 * ROW_TILE)
WIDE_NORM_ROWS = 6
WIDE_NORM_WORKERS = (WIDE_DECODE_TOKENS + WIDE_NORM_ROWS - 1) // WIDE_NORM_ROWS

PREFILL_MIN_WINDOW_ROWS = 2048
PREFILL_PROJECT_SPLITS = 2
PREFILL_FULL_WAVE_TOKENS = DECODE_CLUSTERS * (2 * ROW_TILE)
PREFILL_WAVE_TOKENS = PREFILL_FULL_WAVE_TOKENS // PREFILL_PROJECT_SPLITS
PREFILL_SPLIT_LIMIT = 2 * PREFILL_FULL_WAVE_TOKENS // 3
PREFILL_MIX_ROWS = ROW_TILE
PREFILL_SPLIT_STRIDE = PREFILL_MIX_ROWS * MIX_PAD
PREFILL_NORM_WORKERS = 48

STATS_TOKEN_STRIDE = (DECODE_TOKENS + 15) // 16 * 16
# Each K split stores its padded projection first, then one RMS and one HC square sum per token.

@pl.jit.inline(auto_scope=False)
def _hc_sinkhorn_tile(
    inverse: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    partials: pl.Tensor, scale_flat: pl.Tensor, bias_flat: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, comb_flat: pl.Tensor,
    start: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    token_rows: pl.Scalar[pl.INDEX], partial_start: pl.Scalar[pl.INDEX],
    lane_rows: pl.Scalar[pl.INDEX], PAIRWISE_COLUMNS: pl.constexpr,
    SPLITS: pl.constexpr, COMPLETE: pl.constexpr, origin: pl.Scalar[pl.INDEX], SYNC: pl.constexpr,
):
    """Reduce the projection splits and normalize up to four token mixing matrices."""
    partial_rows = pl.tensor.dim(partials, 0) // SPLITS
    by_split = pl.tensor.view(partials, [SPLITS, partial_rows * MIX_PAD])
    bias = pl.load(bias_flat, [0, 0], [1, 32], valid_shape=[1, MIX_HC], target_memory=pl.Mem.Vec)
    bias = pl.reshape(bias, [32])
    scales = pl.reshape(pl.load(scale_flat, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.Mem.Vec), [8])
    pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    if SYNC == 3:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    if COMPLETE:
        second = start + 2 - origin
        second_start = second // lane_rows * ROW_TILE + second % lane_rows
        if SYNC == 1 or SYNC == 2:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
        values0 = pl.load(by_split, [0, partial_start * MIX_PAD], [SPLITS, 2 * MIX_PAD], target_memory=pl.Mem.Vec)
        values1 = pl.load(by_split, [0, second_start * MIX_PAD], [SPLITS, 2 * MIX_PAD], target_memory=pl.Mem.Vec)
        source0 = pl.reshape(values0, [SPLITS * 2 * MIX_PAD])
        source1 = pl.reshape(values1, [SPLITS * 2 * MIX_PAD])
    else:
        values0 = pl.load(by_split, [0, partial_start * MIX_PAD], [SPLITS, 2 * MIX_PAD],
                         valid_shape=[SPLITS, pl.min(rows, 2) * MIX_PAD], target_memory=pl.Mem.Vec)
        values0 = pl.tile.fillpad_inplace(values0, pad_value=pl.PadValue.zero)
        values0 = pl.set_validshape(values0, SPLITS, 2 * MIX_PAD)
        source0 = pl.reshape(values0, [SPLITS * 2 * MIX_PAD])
        # The second token pair can begin in the next padded projection panel.
        second = pl.min(start + 2, token_rows - 1) - origin
        second_start = second // lane_rows * ROW_TILE + second % lane_rows
        values1 = pl.load(by_split, [0, second_start * MIX_PAD], [SPLITS, 2 * MIX_PAD],
                         valid_shape=[SPLITS, pl.max(0, rows - 2) * MIX_PAD], target_memory=pl.Mem.Vec)
        values1 = pl.tile.fillpad_inplace(values1, pad_value=pl.PadValue.zero)
        values1 = pl.set_validshape(values1, SPLITS, 2 * MIX_PAD)
        source1 = pl.reshape(values1, [SPLITS * 2 * MIX_PAD])
    pre = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    post = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    comb = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if SYNC != 0:
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        # The sixteen-way path pairs the low and high halves before reducing each four-token band.
        if SPLITS == SMALL_K_SPLITS:
            q0 = pl.reg.add(pl.reg.load(source0, 0, lanes=64), pl.reg.load(source0, 512, lanes=64), full)
            q1 = pl.reg.add(pl.reg.load(source0, 64, lanes=64), pl.reg.load(source0, 576, lanes=64), full)
            q2 = pl.reg.add(pl.reg.load(source0, 128, lanes=64), pl.reg.load(source0, 640, lanes=64), full)
            q3 = pl.reg.add(pl.reg.load(source0, 192, lanes=64), pl.reg.load(source0, 704, lanes=64), full)
            q4 = pl.reg.add(pl.reg.load(source0, 256, lanes=64), pl.reg.load(source0, 768, lanes=64), full)
            q5 = pl.reg.add(pl.reg.load(source0, 320, lanes=64), pl.reg.load(source0, 832, lanes=64), full)
            q6 = pl.reg.add(pl.reg.load(source0, 384, lanes=64), pl.reg.load(source0, 896, lanes=64), full)
            q7 = pl.reg.add(pl.reg.load(source0, 448, lanes=64), pl.reg.load(source0, 960, lanes=64), full)
            q0 = pl.reg.add(q0, q4, full)
            q1 = pl.reg.add(q1, q5, full)
            q2 = pl.reg.add(q2, q6, full)
            q3 = pl.reg.add(q3, q7, full)
            sums0 = pl.reg.add(pl.reg.add(pl.reg.add(q0, q1, full), q2, full), q3, full)
        else:
            p0 = pl.reg.add(pl.reg.load(source0, 0, lanes=64), pl.reg.load(source0, 256, lanes=64), full)
            p1 = pl.reg.add(pl.reg.load(source0, 64, lanes=64), pl.reg.load(source0, 320, lanes=64), full)
            p2 = pl.reg.add(pl.reg.load(source0, 128, lanes=64), pl.reg.load(source0, 384, lanes=64), full)
            p3 = pl.reg.add(pl.reg.load(source0, 192, lanes=64), pl.reg.load(source0, 448, lanes=64), full)
            sums0 = pl.reg.add(pl.reg.add(pl.reg.add(p0, p1, full), p2, full), p3, full)
        if SPLITS == SMALL_K_SPLITS:
            q0 = pl.reg.add(pl.reg.load(source1, 0, lanes=64), pl.reg.load(source1, 512, lanes=64), full)
            q1 = pl.reg.add(pl.reg.load(source1, 64, lanes=64), pl.reg.load(source1, 576, lanes=64), full)
            q2 = pl.reg.add(pl.reg.load(source1, 128, lanes=64), pl.reg.load(source1, 640, lanes=64), full)
            q3 = pl.reg.add(pl.reg.load(source1, 192, lanes=64), pl.reg.load(source1, 704, lanes=64), full)
            q4 = pl.reg.add(pl.reg.load(source1, 256, lanes=64), pl.reg.load(source1, 768, lanes=64), full)
            q5 = pl.reg.add(pl.reg.load(source1, 320, lanes=64), pl.reg.load(source1, 832, lanes=64), full)
            q6 = pl.reg.add(pl.reg.load(source1, 384, lanes=64), pl.reg.load(source1, 896, lanes=64), full)
            q7 = pl.reg.add(pl.reg.load(source1, 448, lanes=64), pl.reg.load(source1, 960, lanes=64), full)
            q0 = pl.reg.add(q0, q4, full)
            q1 = pl.reg.add(q1, q5, full)
            q2 = pl.reg.add(q2, q6, full)
            q3 = pl.reg.add(q3, q7, full)
            sums1 = pl.reg.add(pl.reg.add(pl.reg.add(q0, q1, full), q2, full), q3, full)
        else:
            p0 = pl.reg.add(pl.reg.load(source1, 0, lanes=64), pl.reg.load(source1, 256, lanes=64), full)
            p1 = pl.reg.add(pl.reg.load(source1, 64, lanes=64), pl.reg.load(source1, 320, lanes=64), full)
            p2 = pl.reg.add(pl.reg.load(source1, 128, lanes=64), pl.reg.load(source1, 384, lanes=64), full)
            p3 = pl.reg.add(pl.reg.load(source1, 192, lanes=64), pl.reg.load(source1, 448, lanes=64), full)
            sums1 = pl.reg.add(pl.reg.add(pl.reg.add(p0, p1, full), p2, full), p3, full)
        idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        four = pl.reg.active_mask(rows * 4, lanes=64)
        sixteen = pl.reg.active_mask(rows * 16, lanes=64)
        col = pl.reg.bitwise_and(idx, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), full)
        token = pl.reg.shift_rights(idx, 2, full)
        src = pl.reg.add(pl.reg.shift_lefts(token, 5, full), col, full)
        inv = pl.reg.gather(inverse, token, four)
        weight0 = pl.reg.broadcast(pl.reg.load(scales, 0, lanes=1), lanes=64, dtype=pl.FP32)
        weight1 = pl.reg.broadcast(pl.reg.load(scales, 1, lanes=1), lanes=64, dtype=pl.FP32)
        weight2 = pl.reg.broadcast(pl.reg.load(scales, 2, lanes=1), lanes=64, dtype=pl.FP32)
        lo = pl.reg.bitwise_and(src, pl.reg.broadcast(63, lanes=64, dtype=pl.UINT32), full)
        low_tokens = pl.reg.active_mask(8, lanes=64)
        p = pl.reg.select(low_tokens, pl.reg.gather_lanes(sums0, lo), pl.reg.gather_lanes(sums1, lo))
        hi = pl.reg.adds(lo, 4, full)
        q = pl.reg.select(low_tokens, pl.reg.gather_lanes(sums0, hi), pl.reg.gather_lanes(sums1, hi))
        p = pl.reg.mul(p, inv, four)
        q = pl.reg.mul(q, inv, four)
        p = pl.reg.add(pl.reg.mul(p, weight0, four), pl.reg.gather(bias, col, four), four)
        q = pl.reg.add(pl.reg.mul(q, weight1, four), pl.reg.gather(bias, pl.reg.adds(col, 4, full), four), four)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        p = pl.reg.adds(pl.reg.exp(pl.reg.muls(p, -1.0, four), four), 1.0, four)
        q = pl.reg.adds(pl.reg.exp(pl.reg.muls(q, -1.0, four), four), 1.0, four)
        _p = pl.reg.store(pre, 0, pl.reg.adds(pl.reg.div(one, p, four), HC_EPS, four), four)
        _q = pl.reg.store(post, 0, pl.reg.muls(pl.reg.div(one, q, four), 2.0, four), four)
        token16 = pl.reg.shift_rights(idx, 4, full)
        cell = pl.reg.bitwise_and(idx, pl.reg.broadcast(15, lanes=64, dtype=pl.UINT32), full)
        bias_index = pl.reg.adds(cell, 8, full)
        source_index = pl.reg.add(pl.reg.shift_lefts(token16, 5, full), bias_index, full)
        src16 = pl.reg.bitwise_and(source_index, pl.reg.broadcast(63, lanes=64, dtype=pl.UINT32), full)
        low_matrices = pl.reg.active_mask(32, lanes=64)
        matrix = pl.reg.select(low_matrices, pl.reg.gather_lanes(sums0, src16), pl.reg.gather_lanes(sums1, src16))
        matrix = pl.reg.mul(matrix, pl.reg.gather(inverse, token16, sixteen), sixteen)
        matrix = pl.reg.add(pl.reg.mul(matrix, weight2, sixteen), pl.reg.gather(bias, bias_index, sixteen), sixteen)
        perm1 = pl.reg.bitwise_xor(idx, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
        perm2 = pl.reg.bitwise_xor(idx, pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32), full)
        if PAIRWISE_COLUMNS:
            swap4 = pl.reg.bitwise_xor(idx, pl.reg.broadcast(4, lanes=64, dtype=pl.UINT32), full)
            swap8 = pl.reg.bitwise_xor(idx, pl.reg.broadcast(8, lanes=64, dtype=pl.UINT32), full)
        else:
            row0 = pl.reg.add(pl.reg.shift_lefts(token16, 4, full), col, full)
            row1 = pl.reg.adds(row0, 4, full)
            row2 = pl.reg.adds(row0, 8, full)
            row3 = pl.reg.adds(row0, 12, full)
        pair = pl.reg.maximum(matrix, pl.reg.gather_lanes(matrix, perm1), full)
        largest = pl.reg.maximum(pair, pl.reg.gather_lanes(pair, perm2), full)
        matrix = pl.reg.exp(pl.reg.sub(matrix, largest, sixteen), sixteen)
        pair = pl.reg.add(matrix, pl.reg.gather_lanes(matrix, perm1), full)
        row_sum = pl.reg.add(pair, pl.reg.gather_lanes(pair, perm2), full)
        matrix = pl.reg.adds(pl.reg.div(matrix, row_sum, sixteen), HC_EPS, sixteen)
        if PAIRWISE_COLUMNS:
            total = pl.reg.add(matrix, pl.reg.gather_lanes(matrix, swap4), sixteen)
            total = pl.reg.add(total, pl.reg.gather_lanes(total, swap8), sixteen)
        else:
            total = pl.reg.add(pl.reg.gather_lanes(matrix, row0), pl.reg.gather_lanes(matrix, row1), sixteen)
            total = pl.reg.add(total, pl.reg.gather_lanes(matrix, row2), sixteen)
            total = pl.reg.add(total, pl.reg.gather_lanes(matrix, row3), sixteen)
        matrix = pl.reg.div(matrix, pl.reg.adds(total, HC_EPS, sixteen), sixteen)
        for iteration in pl.hardware_loop(HC_SINKHORN_ITER - 1):
            pair = pl.reg.add(matrix, pl.reg.gather_lanes(matrix, perm1), full)
            row_sum = pl.reg.add(pair, pl.reg.gather_lanes(pair, perm2), full)
            matrix = pl.reg.div(matrix, pl.reg.adds(row_sum, HC_EPS, sixteen), sixteen)
            if PAIRWISE_COLUMNS:
                total = pl.reg.add(matrix, pl.reg.gather_lanes(matrix, swap4), sixteen)
                total = pl.reg.add(total, pl.reg.gather_lanes(total, swap8), sixteen)
            else:
                total = pl.reg.add(pl.reg.gather_lanes(matrix, row0), pl.reg.gather_lanes(matrix, row1), sixteen)
                total = pl.reg.add(total, pl.reg.gather_lanes(matrix, row2), sixteen)
                total = pl.reg.add(total, pl.reg.gather_lanes(matrix, row3), sixteen)
            matrix = pl.reg.div(matrix, pl.reg.adds(total, HC_EPS, sixteen), sixteen)
        _c = pl.reg.store(comb, 0, matrix, sixteen)
    pre_flat = pl.tensor.view(pre_mix, [1, token_rows * HC_MULT])
    post_flat = pl.tensor.view(post_mix, [1, token_rows * HC_MULT])
    if SYNC == 3:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
    elif SYNC != 0:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.store(pl.set_validshape(pl.reshape(pre, [1, 64]), 1, rows * HC_MULT), [0, start * HC_MULT], pre_flat)
    pl.store(pl.set_validshape(pl.reshape(post, [1, 64]), 1, rows * HC_MULT), [0, start * HC_MULT], post_flat)
    pl.store(pl.set_validshape(pl.reshape(comb, [4, 16]), rows, 16), [start, 0], comb_flat)


@pl.jit.inline(auto_scope=False)
def _quantize_groups(
    y: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    quant: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.INT8, pl.Mem.Vec],
    sf: pl.Tile[[SCALE_ELEMENTS], pl.UINT16, pl.Mem.Vec], sf_start: pl.Scalar[pl.INDEX],
    TILE_ROWS: pl.constexpr, TILE_HIDDEN: pl.constexpr, ROW_MAJOR: pl.constexpr,
    STORE_SCALES: pl.constexpr, GROUPS: pl.constexpr, ROWS_PER_BATCH: pl.constexpr,
    STRIPED: pl.constexpr, VFS: pl.constexpr, SCALE_LANES: pl.constexpr,
):
    """Find BF16 maxima, compute a batch of power-of-two scales and quantize the same values."""
    y = pl.reshape(y, [TILE_ROWS * TILE_HIDDEN])
    quant = pl.reshape(quant, [TILE_ROWS * TILE_HIDDEN])
    if STRIPED:
        words = pl.reinterpret_view(quant, pl.UINT16, shape=[TILE_ROWS * TILE_HIDDEN // 2])
    else:
        words = pl.reinterpret_view(quant, pl.UINT32, shape=[TILE_ROWS * TILE_HIDDEN // 4])
    if ROW_MAJOR:
        if STORE_SCALES:
            sf = pl.reshape(sf, [TILE_ROWS * ((TILE_HIDDEN + 1023) // 1024 * 16)])
        else:
            sf = pl.reshape(sf, [ROW_TILE * (D // 64)])
    else:
        sf = pl.reshape(sf, [TILE_HIDDEN // 64 * 16])
    # Each block of 32 values has its own scale. Reuse the maxima buffer for the inverse scales.
    peaks = pl.create_tile([(TILE_ROWS * TILE_HIDDEN // 32 + 15) // 16 * 16], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    # Separate the stages for 16 x 1280 attention tiles. The smaller bands and
    # full-width Prefill tiles share one VF without crossing the launch boundary.
    for stage in pl.unroll(VFS):
        with pl.reg_scope(auto_sync=False):
            if stage == 0:
                pl.reg.mem_bar("VST_VLD")
                full = pl.reg.full_mask(lanes=256)
                abs_mask = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
                for chunk in pl.hardware_loop(TILE_ROWS * TILE_HIDDEN // 256):
                    values = pl.reg.load(y, chunk * 256, lanes=256)
                    bits = pl.reg.interpret_cast(values, dtype=pl.UINT16)
                    maximum = pl.reg.reduce_max(pl.reg.bitwise_and(bits, abs_mask, full), full, group_size=32)
                    _peak = pl.reg.store(peaks, chunk * 8, maximum)
            if VFS == 1 or stage == 1:
                pl.reg.mem_bar("VST_VLD")
                # Pack each pair of exponent bytes in a supported 64- or 4-lane register.
                groups = pl.reg.active_mask(GROUPS, lanes=SCALE_LANES)
                if GROUPS < SCALE_LANES:
                    positions = pl.reg.index_gen(0, lanes=SCALE_LANES, dtype=pl.UINT16)
                    if not ROW_MAJOR and not STRIPED and ROWS_PER_BATCH > 1:
                        row_ids = pl.reg.shift_rights(positions, 4, groups)
                        positions = pl.reg.add(positions, pl.reg.muls(row_ids, TILE_HIDDEN // 32 - 16, groups), groups)
                # The standalone HC format rounds the exponent up above an E4M3 mantissa of 1.75.
                exp_bias = pl.reg.broadcast(993, lanes=SCALE_LANES, dtype=pl.UINT16)
                exp_mask = pl.reg.broadcast(32640, lanes=SCALE_LANES, dtype=pl.UINT16)
                inv_bias = pl.reg.broadcast(32512, lanes=SCALE_LANES, dtype=pl.UINT16)
                if not ROW_MAJOR:
                    pairs = pl.reg.active_mask(GROUPS // 2, lanes=SCALE_LANES // 2)
                    idx = pl.reg.index_gen(0, lanes=SCALE_LANES // 2, dtype=pl.UINT16)
                    if ROWS_PER_BATCH > 1 and TILE_HIDDEN != 1280 and TILE_HIDDEN != 640:
                        # Scatter [row, pair] into [pair, token] with a 16-token pitch.
                        # A 512, 1024 or 2048 column row contributes 8, 16 or 32 pairs.
                        pair_mask = pl.reg.broadcast(GROUPS // (2 * ROWS_PER_BATCH) - 1, lanes=SCALE_LANES // 2, dtype=pl.UINT16)
                        low = pl.reg.bitwise_and(idx, pair_mask, pairs)
                        if TILE_HIDDEN == 2048:
                            row_number = pl.reg.shift_rights(idx, 5, pairs)
                        elif TILE_HIDDEN == 1024:
                            row_number = pl.reg.shift_rights(idx, 4, pairs)
                        else:
                            row_number = pl.reg.shift_rights(idx, 3, pairs)
                        idx = pl.reg.add(pl.reg.shift_lefts(low, 4, pairs), row_number, pairs)
                    else:
                        idx = pl.reg.shift_lefts(idx, 4, pairs)
                for row in pl.hardware_loop(TILE_ROWS // ROWS_PER_BATCH):
                    for band in pl.hardware_loop(ROWS_PER_BATCH * TILE_HIDDEN // (32 * GROUPS)):
                        if ROW_MAJOR or ((TILE_HIDDEN == 1280 or TILE_HIDDEN == 640) and ROWS_PER_BATCH == 16):
                            at = row * (ROWS_PER_BATCH * TILE_HIDDEN // 32) + band * GROUPS
                        else:
                            at = row * (ROWS_PER_BATCH * TILE_HIDDEN // 32) + band * (GROUPS // ROWS_PER_BATCH)
                        if GROUPS < SCALE_LANES:
                            maxima = pl.reg.gather(peaks, positions, groups, base_offset=at)
                        else:
                            maxima = pl.reg.load(peaks, at, lanes=SCALE_LANES)
                        # BF16 bits 0x3861 are the first that yield the scale for the 1e-4 floor.
                        bounded = pl.reg.maximums(maxima, 14433, groups)
                        shared = pl.reg.bitwise_and(pl.reg.sub(bounded, exp_bias, groups), exp_mask, groups)
                        inv = pl.reg.sub(inv_bias, shared, groups)
                        if GROUPS < SCALE_LANES:
                            _inverse = pl.reg.scatter(peaks, positions, inv, groups, base_offset=at)
                        else:
                            _inverse = pl.reg.store(peaks, at, inv)
                        code = pl.reg.shift_rights(shared, 7, groups)
                        packed = pl.reg.interpret_cast(pl.reg.convert(code, dtype=pl.UINT8, saturate=False), dtype=pl.UINT16)
                        if ROW_MAJOR:
                            pair_offset = (sf_start + row * ROWS_PER_BATCH) * ((TILE_HIDDEN + 1023) // 1024 * 16) + band * (GROUPS // 2)
                            store_pairs = pl.reg.active_mask(GROUPS // 2, lanes=SCALE_LANES // 2)
                            _codes = pl.reg.store(sf, pair_offset, packed, store_pairs)
                        elif (TILE_HIDDEN == 1280 or TILE_HIDDEN == 640) and ROWS_PER_BATCH == 16:
                            linear = pl.reg.index_gen(pl.cast(band * (GROUPS // 2), pl.UINT16), lanes=SCALE_LANES // 2, dtype=pl.UINT16)
                            if TILE_HIDDEN == 640:
                                token = pl.reg.shift_rights(pl.reg.muls(linear, 205, pairs), 11, pairs)
                            else:
                                token = pl.reg.shift_rights(pl.reg.muls(linear, 205, pairs), 12, pairs)
                            dst = pl.reg.sub(pl.reg.shift_lefts(linear, 4, pairs), pl.reg.muls(token, TILE_HIDDEN // 4 - 1, pairs), pairs)
                            _codes = pl.reg.scatter(sf, dst, packed, pairs, base_offset=sf_start)
                        else:
                            pair_offset = band * (GROUPS // ROWS_PER_BATCH // 2) * ROW_TILE + sf_start + row * ROWS_PER_BATCH
                            _codes = pl.reg.scatter(sf, idx, packed, pairs, base_offset=pair_offset)
            if stage == VFS - 1:
                pl.reg.mem_bar("VST_VLD")
                if STRIPED:
                    for nz_row in pl.hardware_loop(TILE_ROWS):
                        for nz_panel in pl.hardware_loop(TILE_HIDDEN // 128):
                            nz_chunk = nz_row * (TILE_HIDDEN // 128) + nz_panel
                            compact_norm = pl.reg.load(y, nz_chunk * 128, lanes=128)
                            compact_inv_bits = pl.reg.load(peaks, nz_chunk * 4, lanes=4)
                            compact_reciprocal = pl.reg.interpret_cast(pl.reg.group_broadcast(compact_inv_bits, lanes=128), dtype=pl.BF16)
                            compact_scaled = pl.reg.convert(pl.reg.mul(compact_norm, compact_reciprocal), dtype=pl.FP32)
                            compact_fp8 = pl.reg.convert(compact_scaled, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                            compact_off = nz_panel * TILE_ROWS * 64 + nz_row * 16
                            _nz_out = pl.reg.store(words, compact_off, pl.reg.interpret_cast(compact_fp8, dtype=pl.UINT16), block_stride=TILE_ROWS)
                else:
                    for pack_chunk in pl.hardware_loop(TILE_ROWS * TILE_HIDDEN // 256):
                        norm = pl.reg.load(y, pack_chunk * 256, lanes=256)
                        inv_bits = pl.reg.load(peaks, pack_chunk * 8, lanes=8)
                        reciprocal = pl.reg.interpret_cast(pl.reg.group_broadcast(inv_bits, lanes=256), dtype=pl.BF16)
                        scaled = pl.reg.convert(pl.reg.mul(norm, reciprocal), dtype=pl.FP32)
                        fp8 = pl.reg.convert(scaled, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                        _payload = pl.reg.store(words, pack_chunk * 64, pl.reg.interpret_cast(fp8, dtype=pl.UINT32))


@pl.jit.inline(auto_scope=False)
def _norm_hidden_tile(
    y: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    values: pl.Tile[[INPUT_TILE_ELEMENTS], pl.FP32, pl.Mem.Vec],
    gain: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    TILE_ROWS: pl.constexpr, TILE_HIDDEN: pl.constexpr,
    SPLITS: pl.constexpr, INV_ROWS: pl.constexpr, inv_start: pl.Scalar[pl.INDEX],
    BATCH_ROWS: pl.constexpr, GATE_RMS: pl.constexpr,
):
    """Apply the inverse RMS norm and gain to BF16 activations in place."""
    y = pl.reshape(y, [TILE_ROWS * TILE_HIDDEN])
    if SPLITS == 1:
        inverse = pl.reshape(values, [64])
    else:
        inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        values = pl.reshape(values, [SPLITS * INV_ROWS])
    gain = pl.reshape(gain, [TILE_HIDDEN])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        if SPLITS != 1:
            for band in pl.unroll(INV_ROWS // 8):
                inv_mask = pl.reg.full_mask(lanes=8)
                total = pl.reg.load(values, band * 8, lanes=8)
                for part in pl.unroll(SPLITS - 1):
                    total = pl.reg.add(total, pl.reg.load(values, (part + 1) * INV_ROWS + band * 8, lanes=8), inv_mask)
                mean = pl.reg.adds(pl.reg.muls(total, 1.0 / D, inv_mask), NORM_EPS, inv_mask)
                one = pl.reg.broadcast(1.0, lanes=8, dtype=pl.FP32)
                if GATE_RMS:
                    rms_inv = pl.reg.div(one, pl.reg.sqrt(mean, inv_mask), inv_mask)
                else:
                    rms_inv = pl.reg.sqrt(pl.reg.div(one, mean, inv_mask), inv_mask)
                _inv = pl.reg.store(inverse, band * 8, rms_inv, inv_mask)
            pl.reg.mem_bar("VST_VLD")
        mask = pl.reg.full_mask(lanes=64)
        if GATE_RMS and TILE_ROWS % 2 == 0:
            for batch in pl.hardware_loop(TILE_ROWS // 2):
                inv0 = pl.reg.broadcast(pl.reg.load(inverse, inv_start + batch * 2 + 0, lanes=1), lanes=64, dtype=pl.FP32)
                inv1 = pl.reg.broadcast(pl.reg.load(inverse, inv_start + batch * 2 + 1, lanes=1), lanes=64, dtype=pl.FP32)
                for chunk in pl.hardware_loop(TILE_HIDDEN // 64):
                    g = pl.reg.convert(pl.reg.load(gain, chunk * 64, lanes=64), dtype=pl.FP32)
                    for part in pl.unroll(2):
                        row = batch * 2 + part
                        if part == 0:
                            scalar = inv0
                        else:
                            scalar = inv1
                        element = row * TILE_HIDDEN + chunk * 64
                        v = pl.reg.convert(pl.reg.load(y, element, lanes=64), dtype=pl.FP32)
                        v = pl.reg.mul(pl.reg.mul(v, scalar, mask), g, mask)
                        rounded = pl.reg.convert(v, dtype=pl.BF16, rounding="R", saturate=False)
                        _norm = pl.reg.store(y, element, rounded)
        else:
            # Full-width prefill shares a gain vector across four interleaved
            # rows. Split projections use adjacent rows in pairs.
            for batch in pl.hardware_loop(TILE_ROWS // BATCH_ROWS):
                for chunk in pl.hardware_loop(TILE_HIDDEN // 64):
                    g = pl.reg.convert(pl.reg.load(gain, chunk * 64, lanes=64), dtype=pl.FP32)
                    for part in pl.unroll(BATCH_ROWS):
                        if SPLITS == 1:
                            row = batch + part * (TILE_ROWS // BATCH_ROWS)
                        else:
                            row = batch * BATCH_ROWS + part
                        scalar = pl.reg.broadcast(pl.reg.load(inverse, inv_start + row, lanes=1), lanes=64, dtype=pl.FP32)
                        element = row * TILE_HIDDEN + chunk * 64
                        v = pl.reg.convert(pl.reg.load(y, element, lanes=64), dtype=pl.FP32)
                        v = pl.reg.mul(pl.reg.mul(v, scalar, mask), g, mask)
                        rounded = pl.reg.convert(v, dtype=pl.BF16, rounding="R", saturate=False)
                        _norm = pl.reg.store(y, element, rounded)
    return y


@pl.jit.inline(auto_scope=False)
def _projection_ready():
    """Signal the paired Cube after every cluster has published the projection input."""
    pl.system.set_intra_block(12, pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _store_norm_tile(
    y: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    quant: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.INT8, pl.Mem.Vec],
    sf: pl.Tile[[SCALE_ELEMENTS], pl.UINT16, pl.Mem.Vec], sf_start: pl.Scalar[pl.INDEX],
    normalized: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor,
    first: pl.Scalar[pl.INDEX],
    depth: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX],
    TILE_ROWS: pl.constexpr, TILE_HIDDEN: pl.constexpr, ROW_MAJOR: pl.constexpr,
    STORE_SCALES: pl.constexpr, EARLY: pl.constexpr, SYNC: pl.constexpr, BATCH_SCALES: pl.constexpr,
):
    """Quantize normalized activations and emit the payload and its exponents."""
    y = pl.reshape(y, [TILE_ROWS * TILE_HIDDEN])
    # Gate reads BF16. QKV reads MXFP8. Release the Cube as soon
    # as its input is present, overlapping the remaining output stores.
    if EARLY and ROW_MAJOR:
        if SYNC == 2:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
        if SYNC == 1:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
        if SYNC == 1 and TILE_ROWS == 4 and TILE_HIDDEN == D:
            pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
        pl.store(pl.set_validshape(pl.reshape(y, [TILE_ROWS, TILE_HIDDEN]), active, TILE_HIDDEN), [first, depth], normalized)
        _projection_ready()
    # Each exponent covers 32 values. Whole 1024-column bands have no row padding,
    # so row-major scales can be batched across rows. Column-major scales scatter by token.
    if ROW_MAJOR and TILE_HIDDEN % 1024 == 0:
        # Process 128 scales at a time when possible, masking half the lanes for shorter tiles.
        if (TILE_ROWS * TILE_HIDDEN) % 4096 == 0:
            _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 128, TILE_ROWS, False, 1, 128)
        else:
            _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 64, TILE_ROWS, False, 1, 128)
    elif not STORE_SCALES:
        # Full-width attention reuses the scale tile across a whole 16-row wave.
        # Gather 16 maxima from each of four rows at a time.
        _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 64, 4, False, 1, 128)
    elif TILE_HIDDEN == 1280 and TILE_ROWS == 16:
        _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 128, 16, False, 3, 128)
    elif not ROW_MAJOR and (
        (TILE_ROWS == ROW_TILE and TILE_HIDDEN == 512) or (TILE_ROWS == NORM_ROW_TILE and TILE_HIDDEN == NORM_HIDDEN_TILE)
    ):
        # Each half of a short Decode tile holds 128 consecutive maxima.
        _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 128, TILE_ROWS // 2, False, 1, 128)
    elif BATCH_SCALES and TILE_HIDDEN == 2048:
        # Batch adjacent rows to process 128 consecutive maxima with one vector load.
        _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 128, 2, False, 1, 128)
    elif BATCH_SCALES and TILE_HIDDEN == 1024:
        _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 128, 4, False, 1, 128)
    elif TILE_HIDDEN % 1024 == 0:
        _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 32, 1, False, 1, 128)
    else:
        _quantize_groups(y, quant, sf, sf_start, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, STORE_SCALES, 8, 1, False, 1, 8)
    if SYNC == 2:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        if not EARLY or not ROW_MAJOR:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
    quant = pl.reshape(quant, [TILE_ROWS * TILE_HIDDEN])
    if not EARLY:
        pl.store(pl.set_validshape(pl.reshape(y, [TILE_ROWS, TILE_HIDDEN]), active, TILE_HIDDEN), [first, depth], normalized)
    if SYNC == 2:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
    if ROW_MAJOR:
        payload_rows = pl.tensor.view(payload, [active * D], offsets=[first * D])
        payload_view = pl.tensor.view(payload_rows, [active, D])
        payload_bytes = pl.reinterpret_view(quant, pl.UINT8, shape=[TILE_ROWS, TILE_HIDDEN])
        if SYNC == 1:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        pl.store(pl.set_validshape(payload_bytes, active, TILE_HIDDEN), [0, depth], payload_view)
        if SYNC == 1:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 2)
        if STORE_SCALES:
            scale_rows = pl.tensor.view(scales, [active * HC_MX_SCALE_GROUPS], offsets=[first * HC_MX_SCALE_GROUPS])
            scales_view = pl.tensor.view(scale_rows, [active, HC_MX_SCALE_GROUPS])
            linear_sf = pl.reshape(sf, [TILE_ROWS * ((TILE_HIDDEN + 1023) // 1024 * 16)])
            scale_bytes = pl.reinterpret_view(linear_sf, pl.UINT8, shape=[TILE_ROWS, (TILE_HIDDEN + 1023) // 1024 * 32])
            scale_band = pl.tile.slice(scale_bytes, [TILE_ROWS, (TILE_HIDDEN + 1023) // 1024 * 32], [0, 0], valid_shape=[active, TILE_HIDDEN // 32])
            pl.store(scale_band, [0, depth // 32], scales_view)
    else:
        fp8_tile = pl.reinterpret_view(quant, pl.FP8E4M3FN, shape=[TILE_ROWS, TILE_HIDDEN])
        pl.store(pl.set_validshape(fp8_tile, active, TILE_HIDDEN), [first, depth], payload)
        if STORE_SCALES:
            flat = pl.reshape(sf, [TILE_HIDDEN // 64 * 16])
            scale_tile = pl.reinterpret_view(flat, pl.INT16, shape=[TILE_HIDDEN // 64, 16])
            pl.store(pl.set_validshape(scale_tile, TILE_HIDDEN // 64, active), [depth // 64, first], scales)
    if EARLY and not ROW_MAJOR:
        _projection_ready()


@pl.jit.inline(auto_scope=False)
def _mix_post_slab(
    prior: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    values: pl.Tile[[INPUT_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    post: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    comb: pl.Tile[[ROW_TILE * 16], pl.FP32, pl.Mem.Vec],
    routes: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    vf_rows: pl.Scalar[pl.INDEX], OUTPUT_ROWS: pl.constexpr, ROUTE: pl.constexpr, WRITE_NZ: pl.constexpr,
):
    """Mix two routes with direct NZ stores, or four BF16 routes for PreApply."""
    prior = pl.reshape(prior, [OUTPUT_ROWS * QUAD_HIDDEN_TILE])
    values = pl.reshape(values, [OUTPUT_ROWS * HC_MULT * QUAD_HIDDEN_TILE])
    routes = pl.reshape(routes, [OUTPUT_ROWS * HC_MULT * QUAD_HIDDEN_TILE])
    if WRITE_NZ:
        words: pl.Tile[[ROW_TILE, 2 * QUAD_HIDDEN_TILE * 2], pl.BF16, pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=pl.CompactMode.row_plus_one),
        ] = pl.create_tile([ROW_TILE, 2 * QUAD_HIDDEN_TILE * 2], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    else:
        words = pl.create_tile([16], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(vf_rows):
            x0 = pl.reg.broadcast(pl.reg.load(post, row * HC_PAD + ROUTE, lanes=1), lanes=64, dtype=pl.FP32)
            a0 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + ROUTE, lanes=1), lanes=64, dtype=pl.FP32)
            b0 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + ROUTE + 4, lanes=1), lanes=64, dtype=pl.FP32)
            c0 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + ROUTE + 8, lanes=1), lanes=64, dtype=pl.FP32)
            d0 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + ROUTE + 12, lanes=1), lanes=64, dtype=pl.FP32)
            x1 = pl.reg.broadcast(pl.reg.load(post, row * HC_PAD + ROUTE + 1, lanes=1), lanes=64, dtype=pl.FP32)
            a1 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + ROUTE + 1, lanes=1), lanes=64, dtype=pl.FP32)
            b1 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + ROUTE + 5, lanes=1), lanes=64, dtype=pl.FP32)
            c1 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + ROUTE + 9, lanes=1), lanes=64, dtype=pl.FP32)
            d1 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + ROUTE + 13, lanes=1), lanes=64, dtype=pl.FP32)
            if not WRITE_NZ:
                x2 = pl.reg.broadcast(pl.reg.load(post, row * HC_PAD + 2, lanes=1), lanes=64, dtype=pl.FP32)
                a2 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + 2, lanes=1), lanes=64, dtype=pl.FP32)
                b2 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + 6, lanes=1), lanes=64, dtype=pl.FP32)
                c2 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + 10, lanes=1), lanes=64, dtype=pl.FP32)
                d2 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + 14, lanes=1), lanes=64, dtype=pl.FP32)
                x3 = pl.reg.broadcast(pl.reg.load(post, row * HC_PAD + 3, lanes=1), lanes=64, dtype=pl.FP32)
                a3 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + 3, lanes=1), lanes=64, dtype=pl.FP32)
                b3 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + 7, lanes=1), lanes=64, dtype=pl.FP32)
                c3 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + 11, lanes=1), lanes=64, dtype=pl.FP32)
                d3 = pl.reg.broadcast(pl.reg.load(comb, row * 16 + 15, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(QUAD_HIDDEN_TILE // 64):
                at = row * QUAD_HIDDEN_TILE + chunk * 64
                offset = row * HC_MULT * QUAD_HIDDEN_TILE + chunk * 64
                # Accumulate the four residual streams before adding the previous sublayer.
                # A different FP32 accumulation order can change the BF16 input to the indexer.
                a = pl.reg.convert(pl.reg.load(values, offset, lanes=64), dtype=pl.FP32)
                z0 = pl.reg.mul(a, a0, full)
                z1 = pl.reg.mul(a, a1, full)
                if not WRITE_NZ:
                    z2 = pl.reg.mul(a, a2, full)
                    z3 = pl.reg.mul(a, a3, full)
                b = pl.reg.convert(pl.reg.load(values, offset + 1 * QUAD_HIDDEN_TILE, lanes=64), dtype=pl.FP32)
                z0 = pl.reg.mula(z0, b, b0, full)
                z1 = pl.reg.mula(z1, b, b1, full)
                if not WRITE_NZ:
                    z2 = pl.reg.mula(z2, b, b2, full)
                    z3 = pl.reg.mula(z3, b, b3, full)
                c = pl.reg.convert(pl.reg.load(values, offset + 2 * QUAD_HIDDEN_TILE, lanes=64), dtype=pl.FP32)
                z0 = pl.reg.mula(z0, c, c0, full)
                z1 = pl.reg.mula(z1, c, c1, full)
                if not WRITE_NZ:
                    z2 = pl.reg.mula(z2, c, c2, full)
                    z3 = pl.reg.mula(z3, c, c3, full)
                d = pl.reg.convert(pl.reg.load(values, offset + 3 * QUAD_HIDDEN_TILE, lanes=64), dtype=pl.FP32)
                z0 = pl.reg.mula(z0, d, d0, full)
                z1 = pl.reg.mula(z1, d, d1, full)
                if not WRITE_NZ:
                    z2 = pl.reg.mula(z2, d, d2, full)
                    z3 = pl.reg.mula(z3, d, d3, full)
                x = pl.reg.convert(pl.reg.load(prior, at, lanes=64), dtype=pl.FP32)
                z0 = pl.reg.mula(z0, x, x0, full)
                z1 = pl.reg.mula(z1, x, x1, full)
                if not WRITE_NZ:
                    z2 = pl.reg.mula(z2, x, x2, full)
                    z3 = pl.reg.mula(z3, x, x3, full)
                if WRITE_NZ:
                    bf0 = pl.reg.convert(z0, dtype=pl.BF16, rounding="R", saturate=False)
                    _out0 = pl.reg.store(routes, (row * HC_MULT + ROUTE) * QUAD_HIDDEN_TILE + chunk * 64, bf0)
                    wide0 = pl.reg.convert(bf0, dtype=pl.FP32)
                    nz0 = chunk * 64 * POST_NZ_PITCH + row * 8
                    _nz0 = pl.reg.store(words, nz0 * 2, pl.reg.interpret_cast(wide0, dtype=pl.BF16), block_stride=POST_NZ_PITCH)
                    bf1 = pl.reg.convert(z1, dtype=pl.BF16, rounding="R", saturate=False)
                    _out1 = pl.reg.store(routes, (row * HC_MULT + ROUTE + 1) * QUAD_HIDDEN_TILE + chunk * 64, bf1)
                    wide1 = pl.reg.convert(bf1, dtype=pl.FP32)
                    nz1 = (QUAD_HIDDEN_TILE + chunk * 64) * POST_NZ_PITCH + row * 8
                    _nz1 = pl.reg.store(words, nz1 * 2, pl.reg.interpret_cast(wide1, dtype=pl.BF16), block_stride=POST_NZ_PITCH)
                else:
                    bf0 = pl.reg.convert(z0, dtype=pl.BF16, rounding="R", saturate=False)
                    _out0 = pl.reg.store(routes, (row * HC_MULT) * QUAD_HIDDEN_TILE + chunk * 64, bf0)
                    bf1 = pl.reg.convert(z1, dtype=pl.BF16, rounding="R", saturate=False)
                    _out1 = pl.reg.store(routes, (row * HC_MULT + 1) * QUAD_HIDDEN_TILE + chunk * 64, bf1)
                    bf2 = pl.reg.convert(z2, dtype=pl.BF16, rounding="R", saturate=False)
                    _out2 = pl.reg.store(routes, (row * HC_MULT + 2) * QUAD_HIDDEN_TILE + chunk * 64, bf2)
                    bf3 = pl.reg.convert(z3, dtype=pl.BF16, rounding="R", saturate=False)
                    _out3 = pl.reg.store(routes, (row * HC_MULT + 3) * QUAD_HIDDEN_TILE + chunk * 64, bf3)
    return words


@pl.jit.inline(auto_scope=False)
def _preapply_slab(
    routes: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    activation: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    pre: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    row_sums: pl.Tile[[SUM_ELEMENTS], pl.FP32, pl.Mem.Vec],
    words: pl.Tile[[NZ_TILE_ELEMENTS], pl.FP32, pl.Mem.Vec],
    slab: pl.Scalar[pl.INDEX], vf_rows: pl.Scalar[pl.INDEX], OUTPUT_ROWS: pl.constexpr,
    SPLITS: pl.constexpr, ADD_PREVIOUS: pl.constexpr, BATCH_ROWS: pl.constexpr,
    COLUMNS: pl.constexpr,
):
    """Collapse one hidden slab and accumulate its two square sums for each token."""
    routes = pl.reshape(routes, [OUTPUT_ROWS * HC_MULT * QUAD_HIDDEN_TILE])
    activation = pl.reshape(activation, [OUTPUT_ROWS * COLUMNS])
    if SPLITS == 1:
        row_sums = pl.reshape(row_sums, [FULL_STATS])
    else:
        row_sums = pl.reshape(row_sums, [64])
    if SPLITS <= WIDE_DECODE_SPLITS:
        words = pl.reshape(words, [POST_NZ_PITCH * HC_MULT * QUAD_HIDDEN_TILE])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        # Full-width prefill interleaves two independent reductions. Split K
        # keeps one row per iteration so its final lane can have an odd length.
        for batch in pl.hardware_loop(vf_rows // BATCH_ROWS):
            first = batch * BATCH_ROWS
            # For a single row the compiler folds away the second set of coefficients.
            last = first + BATCH_ROWS - 1
            hc0 = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            rms0 = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            # Keep the loop-carried registers independent across both rows.
            hc1 = hc0
            rms1 = rms0
            a0 = pl.reg.broadcast(pl.reg.load(pre, first * HC_PAD + 0, lanes=1), lanes=64, dtype=pl.FP32)
            a1 = pl.reg.broadcast(pl.reg.load(pre, first * HC_PAD + 1, lanes=1), lanes=64, dtype=pl.FP32)
            a2 = pl.reg.broadcast(pl.reg.load(pre, first * HC_PAD + 2, lanes=1), lanes=64, dtype=pl.FP32)
            a3 = pl.reg.broadcast(pl.reg.load(pre, first * HC_PAD + 3, lanes=1), lanes=64, dtype=pl.FP32)
            b0 = pl.reg.broadcast(pl.reg.load(pre, last * HC_PAD + 0, lanes=1), lanes=64, dtype=pl.FP32)
            b1 = pl.reg.broadcast(pl.reg.load(pre, last * HC_PAD + 1, lanes=1), lanes=64, dtype=pl.FP32)
            b2 = pl.reg.broadcast(pl.reg.load(pre, last * HC_PAD + 2, lanes=1), lanes=64, dtype=pl.FP32)
            b3 = pl.reg.broadcast(pl.reg.load(pre, last * HC_PAD + 3, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(QUAD_HIDDEN_TILE // 64):
                for sub in pl.unroll(BATCH_ROWS):
                    row = first + sub
                    if sub == 0:
                        hc = hc0
                        rms = rms0
                        p0 = a0
                        p1 = a1
                        p2 = a2
                        p3 = a3
                    else:
                        hc = hc1
                        rms = rms1
                        p0 = b0
                        p1 = b1
                        p2 = b2
                        p3 = b3
                    if COLUMNS == QUAD_HIDDEN_TILE:
                        at = row * QUAD_HIDDEN_TILE + chunk * 64
                    else:
                        at = row * COLUMNS + slab * QUAD_HIDDEN_TILE + chunk * 64
                    offset = row * HC_MULT * QUAD_HIDDEN_TILE + chunk * 64
                    w0 = pl.reg.convert(pl.reg.load(routes, offset, lanes=64), dtype=pl.FP32)
                    w1 = pl.reg.convert(pl.reg.load(routes, offset + QUAD_HIDDEN_TILE, lanes=64), dtype=pl.FP32)
                    w2 = pl.reg.convert(pl.reg.load(routes, offset + 2 * QUAD_HIDDEN_TILE, lanes=64), dtype=pl.FP32)
                    w3 = pl.reg.convert(pl.reg.load(routes, offset + 3 * QUAD_HIDDEN_TILE, lanes=64), dtype=pl.FP32)
                    if SPLITS <= WIDE_DECODE_SPLITS:
                        nz0 = (chunk * 64) * POST_NZ_PITCH + row * 8
                        _nz0 = pl.reg.store(words, nz0, w0, full, block_stride=POST_NZ_PITCH)
                        nz1 = (1 * QUAD_HIDDEN_TILE + chunk * 64) * POST_NZ_PITCH + row * 8
                        _nz1 = pl.reg.store(words, nz1, w1, full, block_stride=POST_NZ_PITCH)
                        nz2 = (2 * QUAD_HIDDEN_TILE + chunk * 64) * POST_NZ_PITCH + row * 8
                        _nz2 = pl.reg.store(words, nz2, w2, full, block_stride=POST_NZ_PITCH)
                        nz3 = (3 * QUAD_HIDDEN_TILE + chunk * 64) * POST_NZ_PITCH + row * 8
                        _nz3 = pl.reg.store(words, nz3, w3, full, block_stride=POST_NZ_PITCH)
                    mix = pl.reg.mul(w0, p0, full)
                    mix = pl.reg.mula(mix, w1, p1, full)
                    mix = pl.reg.mula(mix, w2, p2, full)
                    mix = pl.reg.mula(mix, w3, p3, full)
                    hc = pl.reg.mula(hc, w0, w0, full)
                    hc = pl.reg.mula(hc, w1, w1, full)
                    hc = pl.reg.mula(hc, w2, w2, full)
                    hc = pl.reg.mula(hc, w3, w3, full)
                    y = pl.reg.convert(mix, dtype=pl.BF16, rounding="R", saturate=False)
                    wide = pl.reg.convert(y, dtype=pl.FP32)
                    rms = pl.reg.mula(rms, wide, wide, full)
                    _y = pl.reg.store(activation, at, y)
                    if sub == 0:
                        hc0 = hc
                        rms0 = rms
                    else:
                        hc1 = hc
                        rms1 = rms
            for sub in pl.unroll(BATCH_ROWS):
                row = first + sub
                if sub == 0:
                    hc = hc0
                    rms = rms0
                else:
                    hc = hc1
                    rms = rms1
                hc_total = pl.reg.reduce_sum(hc, full, reassoc=True)
                rms_total = pl.reg.reduce_sum(rms, full, reassoc=True)
                if SPLITS == 1:
                    _hc = pl.reg.store(row_sums, slab * SLAB_STATS + ROW_TILE + row, hc_total)
                    _rms = pl.reg.store(row_sums, slab * SLAB_STATS + row, rms_total)
                else:
                    if ADD_PREVIOUS:
                        one_lane = pl.reg.full_mask(lanes=1)
                        hc_total = pl.reg.add(pl.reg.load(row_sums, 32 + row, lanes=1), hc_total, one_lane)
                        rms_total = pl.reg.add(pl.reg.load(row_sums, row, lanes=1), rms_total, one_lane)
                    _hc = pl.reg.store(row_sums, 32 + row, hc_total)
                    _rms = pl.reg.store(row_sums, row, rms_total)


@pl.jit.inline(auto_scope=False)
def _residual_first(
    previous: pl.Tensor, residual: pl.Tensor, first: pl.Scalar[pl.INDEX],
    depth: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX], INPUT_ROWS: pl.constexpr, HIDDEN_TILE: pl.constexpr,
    STREAM: pl.constexpr,
):
    """Load one activation span and its four source routes."""
    rows = pl.tensor.dim(previous, 0)
    residual_rows = pl.tensor.view(residual, [rows * HC_MULT, D])
    if STREAM:
        values = pl.load(residual_rows, [first * HC_MULT, depth], [INPUT_ROWS * HC_MULT, HIDDEN_TILE], valid_shape=[active * HC_MULT, HIDDEN_TILE], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    else:
        values = pl.load(residual_rows, [first * HC_MULT, depth], [INPUT_ROWS * HC_MULT, HIDDEN_TILE], valid_shape=[active * HC_MULT, HIDDEN_TILE], target_memory=pl.Mem.Vec)
    values = pl.set_validshape(values, INPUT_ROWS * HC_MULT, HIDDEN_TILE)
    values = pl.reshape(values, [INPUT_ROWS * HC_MULT * HIDDEN_TILE])
    if STREAM:
        prior = pl.load(previous, [first, depth], [INPUT_ROWS, HIDDEN_TILE], valid_shape=[active, HIDDEN_TILE], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    else:
        prior = pl.load(previous, [first, depth], [INPUT_ROWS, HIDDEN_TILE], valid_shape=[active, HIDDEN_TILE], target_memory=pl.Mem.Vec)
    prior = pl.set_validshape(prior, INPUT_ROWS, HIDDEN_TILE)
    prior = pl.reshape(prior, [INPUT_ROWS * HIDDEN_TILE])
    return prior, values


@pl.jit.inline(auto_scope=False)
def _post_inputs(
    previous: pl.Tensor, residual: pl.Tensor, first: pl.Scalar[pl.INDEX],
    depth: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX], INPUT_ROWS: pl.constexpr, HIDDEN_TILE: pl.constexpr,
    STREAM: pl.constexpr,
):
    """Load one activation span and its four source routes."""
    rows = pl.tensor.dim(previous, 0)
    residual_rows = pl.tensor.view(residual, [rows * HC_MULT, D])
    if STREAM:
        prior = pl.load(previous, [first, depth], [INPUT_ROWS, HIDDEN_TILE], valid_shape=[active, HIDDEN_TILE], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    else:
        prior = pl.load(previous, [first, depth], [INPUT_ROWS, HIDDEN_TILE], valid_shape=[active, HIDDEN_TILE], target_memory=pl.Mem.Vec)
    prior = pl.set_validshape(prior, INPUT_ROWS, HIDDEN_TILE)
    prior = pl.reshape(prior, [INPUT_ROWS * HIDDEN_TILE])
    if STREAM:
        values = pl.load(residual_rows, [first * HC_MULT, depth], [INPUT_ROWS * HC_MULT, HIDDEN_TILE], valid_shape=[active * HC_MULT, HIDDEN_TILE], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    else:
        values = pl.load(residual_rows, [first * HC_MULT, depth], [INPUT_ROWS * HC_MULT, HIDDEN_TILE], valid_shape=[active * HC_MULT, HIDDEN_TILE], target_memory=pl.Mem.Vec)
    values = pl.set_validshape(values, INPUT_ROWS * HC_MULT, HIDDEN_TILE)
    values = pl.reshape(values, [INPUT_ROWS * HC_MULT * HIDDEN_TILE])
    return prior, values


@pl.jit.inline(auto_scope=False)
def _store_post_slab(
    routes: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    next_residual: pl.Tensor, first: pl.Scalar[pl.INDEX], offset: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX], OUTPUT_ROWS: pl.constexpr, SPLITS: pl.constexpr,
):
    """Write active BF16 routes, bypassing cache allocation for streaming prefill."""
    row_capacity = pl.tensor.dim(next_residual, 0)
    residual_rows = pl.tensor.view(next_residual, [row_capacity * HC_MULT, D])
    output = pl.reshape(routes, [OUTPUT_ROWS * HC_MULT, QUAD_HIDDEN_TILE])
    output = pl.set_validshape(output, active * HC_MULT, QUAD_HIDDEN_TILE)
    if SPLITS <= PREFILL_PROJECT_SPLITS:
        pl.store(output, [first * HC_MULT, offset], residual_rows, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
    else:
        pl.store(output, [first * HC_MULT, offset], residual_rows)


@pl.jit.inline(auto_scope=False)
def _publish_slab_pairs(
    panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE * 2], pl.BF16, pl.Mem.Mat],
    prior: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    values: pl.Tile[[INPUT_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    pre_tile: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    post_tile: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    comb_tile: pl.Tile[[ROW_TILE * 16], pl.FP32, pl.Mem.Vec],
    routes: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    row_sums: pl.Tile[[SUM_ELEMENTS], pl.FP32, pl.Mem.Vec],
    next_residual: pl.Tensor, first: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX], slab: pl.Scalar[pl.INDEX],
    offset: pl.Scalar[pl.INDEX], vf_rows: pl.Scalar[pl.INDEX],
    OUTPUT_ROWS: pl.constexpr, SPLITS: pl.constexpr, BATCH_ROWS: pl.constexpr,
    activation: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec], COLUMNS: pl.constexpr, SYNC: pl.constexpr,
):
    """Feed two pairs of routes to Cube while accumulating the token statistics."""
    # Event 4 grants both slots. Events 5 and 6 let Cube consume each pair as it becomes ready.
    # Each slot has a flat view for register stores and a padded NZ view for the transfer to L1.
    packed0 = _mix_post_slab(prior, values, post_tile, comb_tile, routes, vf_rows, OUTPUT_ROWS, 0, True)
    if SYNC != 0:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
    if SYNC != 0:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    if SYNC == 2 and SPLITS == SMALL_K_SPLITS and OUTPUT_ROWS == ROW_TILE and BATCH_ROWS == 1:
        # Keep both NZ tiles live so the second pair can run during the first transfer.
        packed1 = _mix_post_slab(prior, values, post_tile, comb_tile, routes, vf_rows, OUTPUT_ROWS, 2, True)
        panel = pl.assemble(panel, packed0, [lane * ROW_TILE, 0])
        pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
    else:
        panel = pl.assemble(panel, packed0, [lane * ROW_TILE, 0])
        if SYNC != 0:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
        if SYNC != 0:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        packed1 = _mix_post_slab(prior, values, post_tile, comb_tile, routes, vf_rows, OUTPUT_ROWS, 2, True)
    if SYNC != 0:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 1)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 1)
    panel = pl.assemble(panel, packed1, [lane * ROW_TILE, 4 * QUAD_HIDDEN_TILE])
    if SYNC == 3 and slab == 1:
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
    pl.system.set_intra_block(6, pipe=pl.PipeType.MTE3)
    _store_post_slab(routes, next_residual, first, offset, active, OUTPUT_ROWS, SPLITS)
    if SYNC != 0 and SPLITS == MHC_PROJECT_SPLITS:
        if slab == 0:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
        elif SYNC == 1:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
    scratch = pl.create_tile([16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if slab == 0:
        _preapply_slab(routes, activation, pre_tile, row_sums, scratch, slab, vf_rows, OUTPUT_ROWS, SPLITS, False, BATCH_ROWS, COLUMNS)
    else:
        _preapply_slab(routes, activation, pre_tile, row_sums, scratch, slab, vf_rows, OUTPUT_ROWS, SPLITS, True, BATCH_ROWS, COLUMNS)


@pl.jit.inline(auto_scope=False)
def _post_panel(splits: pl.constexpr, waves: pl.constexpr):
    """Match the Cube panel layout for pairwise or full-width stores."""
    if splits > WIDE_DECODE_SPLITS:
        panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE * 2], pl.BF16, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
            [32, HC_MULT * QUAD_HIDDEN_TILE * 2], dtype=pl.BF16, target_memory=pl.Mem.Mat,
        )
    else:
        if waves == 1:
            panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
                [32, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
            )
        else:
            panel: pl.Tile[[64, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
                [64, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
            )
    return panel


@pl.jit.inline(auto_scope=False)
def _post_loaded_slab(
    panel: pl.Tile[[PANEL_ROWS, HC_MULT * QUAD_HIDDEN_TILE * (2 if SPLITS > WIDE_DECODE_SPLITS else 1)], pl.BF16 if SPLITS > WIDE_DECODE_SPLITS else pl.FP32, pl.Mem.Mat],  # noqa: F821 - inline constexpr
    prior: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    values: pl.Tile[[INPUT_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    pre_tile: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    post_tile: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    comb_tile: pl.Tile[[ROW_TILE * 16], pl.FP32, pl.Mem.Vec],
    routes: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    row_sums: pl.Tile[[SUM_ELEMENTS], pl.FP32, pl.Mem.Vec],
    next_residual: pl.Tensor, normalized: pl.Tensor, first: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX], slab: pl.Scalar[pl.INDEX],
    offset: pl.Scalar[pl.INDEX], vf_rows: pl.Scalar[pl.INDEX],
    OUTPUT_ROWS: pl.constexpr, SPLITS: pl.constexpr, slot: pl.Scalar[pl.INDEX],
    SHARED_L1: pl.constexpr, SYNC: pl.constexpr,
):
    """Publish a loaded Post panel to the Cube and accumulate the vector statistics."""
    if SPLITS <= WIDE_DECODE_SPLITS:
        # Only the assigned Post rows need mixing. Keep the full NZ pitch
        # and paired reductions so that the Cube layout stays fixed.
        words: pl.Tile[[POST_NZ_PITCH * HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_nz"), pl.Mem.Vec] = pl.create_tile([POST_NZ_PITCH * HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        _mix_post_slab(prior, values, post_tile, comb_tile, routes, vf_rows, OUTPUT_ROWS, 0, False)
        if SYNC != 0:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        _store_post_slab(routes, next_residual, first, offset, active, OUTPUT_ROWS, SPLITS)
        if SYNC == 4:
            # Release routes after the residual store. Only preapply reuses the L1 staging buffer.
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)

        if SPLITS == 1:
            _preapply_slab(
                routes, prior, pre_tile, row_sums, words, slab, OUTPUT_ROWS, OUTPUT_ROWS, SPLITS, False, 2, QUAD_HIDDEN_TILE,
            )
        elif slab == 0:
            _preapply_slab(
                routes, prior, pre_tile, row_sums, words, slab, vf_rows, OUTPUT_ROWS, SPLITS, False, 1, QUAD_HIDDEN_TILE,
            )
        else:
            _preapply_slab(
                routes, prior, pre_tile, row_sums, words, slab, vf_rows, OUTPUT_ROWS, SPLITS, True, 1, QUAD_HIDDEN_TILE,
            )
        if SPLITS <= PREFILL_PROJECT_SPLITS:
            # Release the previous input slot to MTE2 before waiting for the Cube's L1 buffer.
            produced = pl.set_validshape(pl.reshape(prior, [OUTPUT_ROWS, QUAD_HIDDEN_TILE]), active, QUAD_HIDDEN_TILE)
            pl.store(produced, [first, offset], normalized, cache=pl.CachePolicy.NORMAL_LAST_VICTIM)
        packed: pl.Tile[[ROW_TILE, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_nz"), pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=pl.CompactMode.row_plus_one),
        ] = pl.create_tile([ROW_TILE, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        # Slot 0 uses free/ready flags 4/5 and slot 1 uses 0/1. Passing the
        # slot as a scalar keeps a single NZ staging tile in UB.
        if SYNC != 0:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 1)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 1)
        if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
            pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
        pl.system.wait_intra_block(pl.cast(4 - slot * 4, pl.INT32), pipe=pl.PipeType.MTE3)
        panel = pl.assemble(panel, packed, [(slot * 2 + lane) * ROW_TILE, 0])
        pl.system.set_intra_block(pl.cast(5 - slot * 4, pl.INT32), pipe=pl.PipeType.MTE3)
        if SYNC != 0:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
    else:
        if (SPLITS == SMALL_K_SPLITS and (OUTPUT_ROWS != ROW_TILE or not SHARED_L1 or SYNC == 0)) or (
            SPLITS == MHC_PROJECT_SPLITS and OUTPUT_ROWS == ROW_TILE and active <= ROW_TILE // 2
        ):
            # A runtime loop bound pays off when at most half the lane is occupied.
            _publish_slab_pairs(
                panel,
                prior, values, pre_tile, post_tile, comb_tile, routes, row_sums,
                next_residual, first, active, lane, slab, offset, active, OUTPUT_ROWS, SPLITS, 1, prior, QUAD_HIDDEN_TILE, SYNC,
            )
        else:
            # Keep the fixed trip count on full panels and the 72-token decode path.
            _publish_slab_pairs(
                panel,
                prior, values, pre_tile, post_tile, comb_tile, routes, row_sums,
                next_residual, first, active, lane, slab, offset, OUTPUT_ROWS, OUTPUT_ROWS, SPLITS, 2 if OUTPUT_ROWS == ROW_TILE else 1, prior, QUAD_HIDDEN_TILE, SYNC,
            )
    if SPLITS > PREFILL_PROJECT_SPLITS:
        # On short split-K tasks the L1 handoff takes priority over the activation store.
        if SYNC != 0 and SPLITS >= MHC_PROJECT_SPLITS:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
            if SYNC == 2 and (SPLITS == SMALL_K_SPLITS or slab == 1):
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
            pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
        produced = pl.set_validshape(pl.reshape(prior, [OUTPUT_ROWS, QUAD_HIDDEN_TILE]), active, QUAD_HIDDEN_TILE)
        if SYNC != 0 and SPLITS >= MHC_PROJECT_SPLITS:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
        pl.store(produced, [first, offset], normalized)


@pl.jit.inline(auto_scope=False)
def _post_coefficients(
    pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    first: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX],
):
    """Load one lane's mixing coefficients for the whole hidden dimension."""
    post_tile = pl.load(post, [first, 0], [ROW_TILE, HC_PAD], valid_shape=[active, HC_MULT], target_memory=pl.Mem.Vec)
    post_tile = pl.reshape(pl.set_validshape(post_tile, ROW_TILE, HC_PAD), [ROW_TILE * HC_PAD])
    comb_tile = pl.load(comb, [first, 0], [ROW_TILE, 16], valid_shape=[active, 16], target_memory=pl.Mem.Vec)
    comb_tile = pl.reshape(pl.set_validshape(comb_tile, ROW_TILE, 16), [ROW_TILE * 16])
    pre_tile = pl.load(pre, [first, 0], [ROW_TILE, HC_PAD], valid_shape=[active, HC_MULT], target_memory=pl.Mem.Vec)
    pre_tile = pl.reshape(pl.set_validshape(pre_tile, ROW_TILE, HC_PAD), [ROW_TILE * HC_PAD])
    return pre_tile, post_tile, comb_tile


@pl.jit.inline(auto_scope=False)
def _prefill_inverses(
    row_sums: pl.Tile[[FULL_STATS], pl.FP32, pl.Mem.Vec],
):
    """Reduce the sixteen slab contributions in order and keep both inverse norms in UB."""
    stats = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        for band in pl.unroll(ROW_TILE // 8):
            full = pl.reg.full_mask(lanes=8)
            rms = pl.reg.load(row_sums, band * 8, lanes=8)
            hc = pl.reg.load(row_sums, ROW_TILE + band * 8, lanes=8)
            for part in pl.hardware_loop(D // QUAD_HIDDEN_TILE - 1):
                rms = pl.reg.add(rms, pl.reg.load(row_sums, (part + 1) * SLAB_STATS + band * 8, lanes=8), full)
                hc = pl.reg.add(hc, pl.reg.load(row_sums, (part + 1) * SLAB_STATS + ROW_TILE + band * 8, lanes=8), full)
            one = pl.reg.broadcast(1.0, lanes=8, dtype=pl.FP32)
            hc_var = pl.reg.adds(pl.reg.muls(hc, HC_DIM_INV, full), NORM_EPS, full)
            rms_var = pl.reg.adds(pl.reg.muls(rms, 1.0 / D, full), NORM_EPS, full)
            _inv = pl.reg.store(stats, band * 8, pl.reg.sqrt(pl.reg.div(one, hc_var, full), full))
            _rms = pl.reg.store(stats, ROW_TILE + band * 8, pl.reg.sqrt(pl.reg.div(one, rms_var, full), full))
    return stats


@pl.jit.inline(auto_scope=False)
def _post_slab(
    panel: pl.Tile[[PANEL_ROWS, HC_MULT * QUAD_HIDDEN_TILE * (2 if SPLITS > WIDE_DECODE_SPLITS else 1)], pl.BF16 if SPLITS > WIDE_DECODE_SPLITS else pl.FP32, pl.Mem.Mat],  # noqa: F821 - inline constexpr
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    next_residual: pl.Tensor, normalized: pl.Tensor, partials: pl.Tensor,
    first: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX], split: pl.Scalar[pl.INDEX],
    split_rows: pl.Scalar[pl.INDEX], rms_offset: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX],
    OUTPUT_ROWS: pl.constexpr, SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, SHORT: pl.constexpr, origin: pl.Scalar[pl.INDEX],
    PREFILL_TAIL: pl.constexpr,
    VF_ROWS: pl.constexpr, SYNC: pl.constexpr,
):
    """Compute the four residual routes and publish projection panels, activations and square sums."""
    depth = split * HIDDEN_TILE
    pre_tile, post_tile, comb_tile = _post_coefficients(pre, post, comb, first, active)
    routes = pl.create_tile([OUTPUT_ROWS * HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    if SPLITS == 1:
        row_sums = pl.create_tile([FULL_STATS], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    else:
        row_sums = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if HIDDEN_TILE > QUAD_HIDDEN_TILE:
        # Each wide input slot is free after its previous activation store.
        # Let MTE2 refill the first slot while the other routes are still in use.
        if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 3)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4)
        if SYNC == 4:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
        # Queue two adjacent input panels before running the first vector Post.
        for pair in pl.range(HIDDEN_TILE // (2 * QUAD_HIDDEN_TILE)):
            slab = pair * 2
            offset = depth + slab * QUAD_HIDDEN_TILE
            if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 3)
            prior0, values0 = _post_inputs(previous, residual, first, offset, active, OUTPUT_ROWS, QUAD_HIDDEN_TILE, SPLITS <= PREFILL_PROJECT_SPLITS)
            if SYNC != 0:
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4)
            prior1, values1 = _post_inputs(previous, residual, first, offset + QUAD_HIDDEN_TILE, active, OUTPUT_ROWS, QUAD_HIDDEN_TILE, SPLITS <= PREFILL_PROJECT_SPLITS)
            if SYNC != 0:
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            _post_loaded_slab(
                panel, prior0, values0, pre_tile, post_tile, comb_tile, routes, row_sums,
                next_residual, normalized, first, active, lane, slab, offset, VF_ROWS, OUTPUT_ROWS, SPLITS, 0, PREFILL_TAIL, SYNC,
            )
            if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 3)
            if SYNC != 0:
                if SYNC == 4:
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
                else:
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
            _post_loaded_slab(
                panel, prior1, values1, pre_tile, post_tile, comb_tile, routes, row_sums,
                next_residual, normalized, first, active, lane, slab + 1, offset + QUAD_HIDDEN_TILE,
                VF_ROWS, OUTPUT_ROWS, SPLITS, 0, PREFILL_TAIL, SYNC,
            )
            if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4)
                if SYNC == 4:
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
                else:
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
        if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 3)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4)
        if SYNC == 4:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
    else:
        prior, values = _post_inputs(previous, residual, first, depth, active, OUTPUT_ROWS, QUAD_HIDDEN_TILE, False)
        if SYNC == 2:
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        _post_loaded_slab(
            panel, prior, values, pre_tile, post_tile, comb_tile, routes, row_sums,
            next_residual, normalized, first, active, lane, 0, depth, OUTPUT_ROWS, OUTPUT_ROWS, SPLITS, 0, PREFILL_TAIL, SYNC,
        )
    if SPLITS == 1:
        # A full-width task visits 16 slabs. Add their RMS and HC sums across
        # all tokens in slab order to avoid scalar updates inside the hot loop.
        # Keep both inverse norms in UB. The mixer reads the first 16 entries
        # and the two normalization tiles read the next eight entries each.
        stats = _prefill_inverses(row_sums)
    elif SHORT:
        stats = row_sums
        target = pl.tensor.view(partials, [SPLITS, split_rows * MIX_PAD])
        sums = pl.reshape(row_sums, [2, 32])
        rm = pl.tile.slice(sums, [1, 32], [0, 0], valid_shape=[1, active])
        hc = pl.tile.slice(sums, [1, 32], [1, 0], valid_shape=[1, active])
        pl.store(rm, [split, rms_offset + (first - origin)], target)
        pl.store(hc, [split, hc_offset + (first - origin)], target)
        if SYNC == 2:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
    else:
        stats = row_sums
        # Statistics immediately follow the projection, even when the output buffers have extra capacity.
        projection_rows = rms_offset // MIX_PAD
        target = pl.tensor.view(partials, [SPLITS * (MIX_PAD + 3), projection_rows])
        if SYNC == 1 and SPLITS == MHC_PROJECT_SPLITS:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 1)
        if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
            pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
        outgoing = pl.set_validshape(pl.reshape(row_sums, [2, 32]), 2, active)
        pl.store(outgoing, [split * (MIX_PAD + 3) + MIX_PAD, first], target)
        if SYNC == 2 and SPLITS == MHC_PROJECT_SPLITS:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
    if SYNC != 0 and SPLITS == WIDE_DECODE_SPLITS:
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 5)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 5)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 6)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 6)
    return stats


@pl.jit.inline(auto_scope=False)
def _consume_panel(
    initial: pl.Tile[[32, MIX_PAD], pl.FP32, pl.Mem.Acc],
    panel: pl.Tile[[PANEL_ROWS, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.Mem.Mat],
    w0: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.Mem.Mat],
    w1: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.Mem.Mat],
    w2: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.Mem.Mat],
    w3: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.Mem.Mat],
    slab: pl.Scalar[pl.INDEX], SPLITS: pl.constexpr, slot: pl.Scalar[pl.INDEX],
):
    """Consume one pair of NZ panels with the current projection weights."""
    acc = pl.set_validshape(initial, 32, MIX_HC)
    weight0 = pl.set_validshape(w0, MIX_HC, QUAD_HIDDEN_TILE)
    weight1 = pl.set_validshape(w1, MIX_HC, QUAD_HIDDEN_TILE)
    weight2 = pl.set_validshape(w2, MIX_HC, QUAD_HIDDEN_TILE)
    weight3 = pl.set_validshape(w3, MIX_HC, QUAD_HIDDEN_TILE)
    # Each lane writes 16 rows. The second lane signals at an offset of 16.
    ready = 5 - slot * 4
    pl.system.wait_intra_block(pl.cast(ready, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(pl.cast(ready + 16, pl.INT32), pipe=pl.PipeType.MTE1)

    for route in pl.unroll(HC_MULT):
        if route == 0:
            weight = weight0
        elif route == 1:
            weight = weight1
        elif route == 2:
            if SPLITS > WIDE_DECODE_SPLITS:
                pl.system.wait_intra_block(6, pipe=pl.PipeType.MTE1)
                pl.system.wait_intra_block(22, pipe=pl.PipeType.MTE1)
            weight = weight2
        else:
            weight = weight3
        transposed = pl.tile.transpose_view(weight)
        for inner in pl.pipeline(QUAD_HIDDEN_TILE // QUAD_K_TILE, stage=3):
            k0 = inner * QUAD_K_TILE
            k = route * QUAD_HIDDEN_TILE + k0
            left = pl.tile.extract(panel, slot * 32, k, [32, QUAD_K_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(transposed, k0, 0, [QUAD_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
            init = route == 0 and slab == 0 and inner == 0
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=init, tf32_mode="round_away")
    return acc


@pl.jit.inline(auto_scope=False)
def _project_slab(
    panel: pl.Tile[[PANEL_ROWS, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.Mem.Mat],
    function: pl.Tensor, partials: pl.Tensor, task: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, WAVES: pl.constexpr,
):
    """Reuse each weight slab across up to four independent 32-token projections."""
    first = task // SPLITS * 32
    split = task % SPLITS
    depth = split * HIDDEN_TILE
    acc = pl.tile.create([32, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc)
    acc = pl.set_validshape(acc, 32, MIX_HC)
    if WAVES > 1:
        # Keep one accumulator per wave so the K reduction order is unchanged.
        acc1 = pl.tile.create([32, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc)
        acc1 = pl.set_validshape(acc1, 32, MIX_HC)
    if WAVES == 4:
        acc2 = pl.tile.create([32, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc)
        acc2 = pl.set_validshape(acc2, 32, MIX_HC)
        acc3 = pl.tile.create([32, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc)
        acc3 = pl.set_validshape(acc3, 32, MIX_HC)
    # Two 32-row L1 slots and the four weights occupy 480 KiB. While the
    # Cube reads one slot, both vector lanes can fill the other.
    for slab in pl.range(HIDDEN_TILE // QUAD_HIDDEN_TILE):
        offset = depth + slab * QUAD_HIDDEN_TILE
        pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
        if WAVES > 1:
            pl.system.set_intra_block(0, pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(16, pipe=pl.PipeType.MTE1)

        weight0 = pl.load(function, [0, 0 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
        weight1 = pl.load(function, [0, 1 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
        weight2 = pl.load(function, [0, 2 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
        weight3 = pl.load(function, [0, 3 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)

        # Return each slot to the lanes as soon as MTE1 finishes its reads.
        acc = _consume_panel(acc, panel, weight0, weight1, weight2, weight3, slab, SPLITS, 0)
        if WAVES == 4:
            pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
        if WAVES > 1:
            acc1 = _consume_panel(acc1, panel, weight0, weight1, weight2, weight3, slab, SPLITS, 1)
        if WAVES == 4:
            pl.system.set_intra_block(0, pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(16, pipe=pl.PipeType.MTE1)
            acc2 = _consume_panel(acc2, panel, weight0, weight1, weight2, weight3, slab, SPLITS, 0)
            acc3 = _consume_panel(acc3, panel, weight0, weight1, weight2, weight3, slab, SPLITS, 1)

    partials = pl.store(acc, [split * split_rows + first, 0], partials)
    if WAVES > 1:
        partials = pl.store(acc1, [(task + DECODE_CLUSTERS) * 32, 0], partials)
    if WAVES == 4:
        partials = pl.store(acc2, [(task + 2 * DECODE_CLUSTERS) * 32, 0], partials)
        partials = pl.store(acc3, [(task + 3 * DECODE_CLUSTERS) * 32, 0], partials)
    return partials


@pl.jit.inline(auto_scope=False)
def _mega_mhc_panel_cube_body(
    panel: pl.Tile[[PANEL_ROWS, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.Mem.Mat],
    rows: pl.Scalar[pl.INDEX],
    function: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    MULTI_WAVE: pl.constexpr,
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, WAVES: pl.constexpr,
):
    """Project four residual routes from successive FP32 NZ panels."""
    block = pl.tile.get_block_idx()
    if MULTI_WAVE:
        blocks = pl.tile.get_block_num()
        split_rows = pl.tensor.dim(partials, 0) // SPLITS
        tasks = rows // (2 * ROW_TILE) * SPLITS
        for task in pl.range(block, tasks, blocks * WAVES):
            partials = _project_slab(panel, function, partials, task, split_rows, SPLITS, HIDDEN_TILE, WAVES)
            if SPLITS == 1:
                pl.system.set_intra_block(7, pipe=pl.PipeType.FIX)
                pl.system.set_intra_block(23, pipe=pl.PipeType.FIX)
    else:
        partials = _project_slab(
            panel, function, partials, block, (DECODE_CLUSTERS // SPLITS) * 2 * ROW_TILE + 2 * STATS_TOKEN_STRIDE // MIX_PAD,
            SPLITS, HIDDEN_TILE, WAVES,
        )
    if SPLITS != 1:
        pl.system.set_intra_block(7, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(23, pipe=pl.PipeType.FIX)
    return partials


@pl.jit.incore(level=pl.Level.AIC)
def _mega_mhc_panel_cube(
    rows: pl.Scalar[pl.INDEX],
    function: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    MULTI_WAVE: pl.constexpr,
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, WAVES: pl.constexpr,
):
    if WAVES > 1:
        panel: pl.Tile[[64, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
            [64, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
        )
    else:
        panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
            [32, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
        )
    partials = _mega_mhc_panel_cube_body(
        panel, rows, function, partials, MULTI_WAVE, SPLITS, HIDDEN_TILE, WAVES,
    )
    return partials


@pl.jit.inline(auto_scope=False)
def _stream_inverse(
    partials: pl.Tensor, first: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    offset: pl.Scalar[pl.INDEX], TILE_ROWS: pl.constexpr,
    SPLITS: pl.constexpr, SYNC: pl.constexpr,
):
    """Reduce the K splits to obtain the inverse HC norm for each token."""
    view = pl.tensor.view(partials, [SPLITS, split_rows * MIX_PAD])
    values = pl.load(view, [0, offset + first], [SPLITS, TILE_ROWS], target_memory=pl.Mem.Vec)
    values = pl.reshape(values, [SPLITS * TILE_ROWS])
    inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if SYNC != 0:
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 3)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 3)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        for band in pl.unroll(TILE_ROWS // 8):
            mask = pl.reg.full_mask(lanes=8)
            total = pl.reg.load(values, band * 8, lanes=8)
            for part in pl.unroll(SPLITS - 1):
                total = pl.reg.add(total, pl.reg.load(values, (part + 1) * TILE_ROWS + band * 8, lanes=8), mask)
            mean = pl.reg.adds(pl.reg.muls(total, HC_DIM_INV, mask), NORM_EPS, mask)
            one = pl.reg.broadcast(1.0, lanes=8, dtype=pl.FP32)
            inv = pl.reg.sqrt(pl.reg.div(one, mean, mask), mask)
            _inv = pl.reg.store(inverse, band * 8, inv, mask)
    return inverse


@pl.jit.inline(auto_scope=False)
def _window_rms(y: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec], TILE_ROWS: pl.constexpr):
    # Rebuild the reference reduction tree from the complete activation in UB.
    y = pl.reshape(y, [TILE_ROWS * D])
    packed = pl.reinterpret_view(y, pl.INT32, shape=[TILE_ROWS * D // 2])
    sums = pl.create_tile([TILE_ROWS * 8], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        all_lanes = pl.reg.full_mask(lanes=64)
        groups = pl.reg.full_mask(lanes=8)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        mirror = pl.reg.bitwise_xor(lane, pl.reg.broadcast(4, lanes=64, dtype=pl.UINT32), all_lanes)
        lane_col = pl.reg.bitwise_and(lane, pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32), all_lanes)
        top = pl.reg.shift_lefts(pl.reg.shift_rights(lane, 3, all_lanes), 3, all_lanes)
        pair = pl.reg.add(top, pl.reg.shift_rights(lane_col, 1, all_lanes), all_lanes)
        parity = pl.reg.bitwise_and(lane, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), all_lanes)
        is_even = pl.reg.compares(parity, 0, all_lanes, predicate="eq")
        hi_bits = pl.reg.broadcast(-65536, lanes=64, dtype=pl.INT32)
        lanes0 = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        groups0 = pl.reg.broadcast(0.0, lanes=8, dtype=pl.FP32)
        for token in pl.hardware_loop(TILE_ROWS):
            for tile, (tot,) in pl.hardware_loop(5, init_values=(groups0,)):
                for group, (acc0, acc1) in pl.hardware_loop(4, init_values=(lanes0, lanes0)):
                    r0 = acc0
                    r1 = acc1
                    for sub in pl.unroll(2):
                        stripe = group * 2 + sub
                        word = pl.reg.load(packed, token * (D // 2) + tile * 64 + stripe * 8, lanes=64, block_stride=40)
                        bits0 = pl.reg.shift_lefts(word, 16, all_lanes)
                        bits1 = pl.reg.bitwise_and(word, hi_bits, all_lanes)
                        w0 = pl.reg.interpret_cast(bits0, dtype=pl.FP32)
                        w1 = pl.reg.interpret_cast(bits1, dtype=pl.FP32)
                        r0 = pl.reg.mula(r0, w0, w0, all_lanes)
                        r1 = pl.reg.mula(r1, w1, w1, all_lanes)
                    sum0, sum1 = pl.yield_(r0, r1)
                even_sum = pl.reg.add(sum0, pl.reg.gather_lanes(sum0, mirror), all_lanes)
                odd_sum = pl.reg.add(sum1, pl.reg.gather_lanes(sum1, mirror), all_lanes)
                adjacent = pl.reg.select(is_even, pl.reg.gather_lanes(even_sum, pair), pl.reg.gather_lanes(odd_sum, pair))
                subtotal = pl.reg.reduce_sum(adjacent, all_lanes, reassoc=True, group_size=8)
                new_total = pl.reg.add(tot, subtotal, groups)
                total = pl.yield_(new_total)
            _written = pl.reg.store(sums, token * 8, total, groups)
        pl.reg.mem_bar("VST_VLD")
        valid = pl.reg.active_mask(TILE_ROWS, lanes=64)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        rowidx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        position = pl.reg.muls(rowidx, 8, valid)
        acc = pl.reg.gather(sums, position, valid)
        for part in pl.unroll(1, 8):
            column = pl.reg.gather(sums, position, valid, base_offset=part)
            acc = pl.reg.add(acc, column, valid)
        mean = pl.reg.adds(pl.reg.muls(acc, 1.0 / D, valid), NORM_EPS, valid)
        result = pl.reg.div(one, pl.reg.sqrt(mean, valid), valid)
        _stored = pl.reg.store(inverse, 0, result, valid)
        pl.reg.mem_bar("VST_VLD")
    return inverse
@pl.jit.inline(auto_scope=False)
def _resident_norm(
    normalized: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    tile: pl.Scalar[pl.INDEX], groups: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    rms_offset: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], TILE_ROWS: pl.constexpr, TILE_HIDDEN: pl.constexpr,
    SPLITS: pl.constexpr, ROW_MAJOR: pl.constexpr, CLIP: pl.constexpr,
    WAIT_STATS: pl.constexpr, INV_ROWS: pl.constexpr, EARLY: pl.constexpr, origin: pl.Scalar[pl.INDEX],
    GATE_RMS: pl.constexpr, SYNC: pl.constexpr,
):
    """Normalize and quantize a token tile of one hidden partition."""
    group = tile % groups
    first = group * TILE_ROWS
    depth = tile // groups * TILE_HIDDEN
    if CLIP or (SPLITS == WIDE_DECODE_SPLITS and ROW_MAJOR):
        active = pl.min(TILE_ROWS, rows - first)
    else:
        active = TILE_ROWS
    # Read the weights before waiting for the other K splits to publish their square sums.
    if SYNC == 1 and SPLITS == MHC_PROJECT_SPLITS:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
    gain = pl.load(norm_weight, [depth], [TILE_HIDDEN], target_memory=pl.Mem.Vec)
    if WAIT_STATS:
        pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    if TILE_HIDDEN == D and ROW_MAJOR and EARLY and TILE_ROWS <= 8:
        if SYNC == 1 and SPLITS == MHC_PROJECT_SPLITS:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 1)
        raw = pl.load(normalized, [origin + first, depth], [TILE_ROWS, TILE_HIDDEN],
                      valid_shape=[active, TILE_HIDDEN], target_memory=pl.Mem.Vec)
        loaded_values = pl.reshape(pl.set_validshape(raw, TILE_ROWS, TILE_HIDDEN), [TILE_ROWS * TILE_HIDDEN])
        if SYNC != 0:
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
        exact = _window_rms(loaded_values, TILE_ROWS)
        y = _norm_hidden_tile(loaded_values, exact, gain, TILE_ROWS, TILE_HIDDEN, 1, INV_ROWS, 0, 2, True)
    else:
        view = pl.tensor.view(partials, [SPLITS, split_rows * MIX_PAD])
        # Load whole 32-byte blocks even for six-row tiles. Only active rows are stored.
        values = pl.load(view, [0, rms_offset + first], [SPLITS, INV_ROWS], target_memory=pl.Mem.Vec)
        values = pl.reshape(values, [SPLITS * INV_ROWS])
        raw = pl.load(normalized, [origin + first, depth], [TILE_ROWS, TILE_HIDDEN],
                      valid_shape=[active, TILE_HIDDEN], target_memory=pl.Mem.Vec)
        loaded_values = pl.reshape(pl.set_validshape(raw, TILE_ROWS, TILE_HIDDEN), [TILE_ROWS * TILE_HIDDEN])
        if SYNC == 2:
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
        y = _norm_hidden_tile(
            loaded_values, values, gain, TILE_ROWS, TILE_HIDDEN, SPLITS, INV_ROWS, 0,
            (8 if EARLY and not ROW_MAJOR and TILE_HIDDEN == 1280 and SPLITS == WIDE_DECODE_SPLITS else
             TILE_ROWS // 2 if SPLITS == PREFILL_PROJECT_SPLITS and EARLY and ROW_MAJOR else 2),
            GATE_RMS,
        )
    if SYNC == 2:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
    quant = pl.create_tile([TILE_ROWS * TILE_HIDDEN], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    if ROW_MAJOR:
        sf = pl.create_tile([TILE_ROWS * ((TILE_HIDDEN + 1023) // 1024 * 16)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    else:
        sf = pl.create_tile([TILE_HIDDEN // 64 * 16], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    _store_norm_tile(
        y, quant, sf, 0, normalized, payload, scales, origin + first, depth, active,
        TILE_ROWS, TILE_HIDDEN, ROW_MAJOR, True, EARLY, SYNC,
        EARLY and not ROW_MAJOR and not CLIP and SPLITS == WIDE_DECODE_SPLITS,
    )


@pl.jit.inline(auto_scope=False)
def _mix_weights(scale: pl.Tensor, base: pl.Tensor):
    """Load scales and bias once for the waves that share a projection."""
    bias = pl.load(base, [0, 0], [1, MIX_PAD], valid_shape=[1, MIX_HC], target_memory=pl.Mem.Vec)
    bias = pl.reshape(bias, [MIX_PAD])
    scales = pl.reshape(pl.load(scale, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.Mem.Vec), [8])
    return scales, bias


@pl.jit.inline(auto_scope=False)
def _mix_projection(
    partials: pl.Tensor, projection_row: pl.Scalar[pl.INDEX],
    split_rows: pl.Scalar[pl.INDEX], SPLITS: pl.constexpr, SYNC: pl.constexpr,
):
    """Read the completed projection for one lane and sum K splits in order."""
    source = pl.tensor.view(partials, [SPLITS, split_rows * MIX_PAD])
    tile = pl.load(
        source, [0, projection_row * MIX_PAD], [SPLITS, PREFILL_SPLIT_STRIDE], target_memory=pl.Mem.Vec,
    )
    tile = pl.reshape(tile, [SPLITS * PREFILL_SPLIT_STRIDE])
    if SPLITS == 1:
        sums = tile
    else:
        sums = pl.create_tile([PREFILL_SPLIT_STRIDE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        if SYNC != 0:
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        with pl.reg_scope(auto_sync=False):
            pl.reg.mem_bar("VST_VLD")
            full = pl.reg.full_mask(lanes=64)
            for pair in pl.hardware_loop(PREFILL_SPLIT_STRIDE // 64):
                pos = pair * 64
                if SPLITS == MHC_PROJECT_SPLITS:
                    total = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
                    for part in pl.unroll(MHC_PROJECT_SPLITS // 2):
                        low = pl.reg.load(tile, pos + part * PREFILL_SPLIT_STRIDE, lanes=64)
                        high = pl.reg.load(tile, pos + (part + 4) * PREFILL_SPLIT_STRIDE, lanes=64)
                        pair_sum = pl.reg.add(low, high, full)
                        if part == 0:
                            total = pair_sum
                        else:
                            total = pl.reg.add(total, pair_sum, full)
                else:
                    total = pl.reg.load(tile, pos, lanes=64)
                    for part in pl.unroll(SPLITS - 1):
                        other = pl.reg.load(tile, pos + (part + 1) * PREFILL_SPLIT_STRIDE, lanes=64)
                        total = pl.reg.add(total, other, full)
                _save = pl.reg.store(sums, pos, total)
    return sums


@pl.jit.inline(auto_scope=False)
def _sinkhorn_waves(
    cells: pl.Tile[[1024], pl.FP32, pl.Mem.Vec], next_comb: pl.Tensor, rows: pl.Scalar[pl.INDEX],
    first0: pl.Scalar[pl.INDEX], first1: pl.Scalar[pl.INDEX], first2: pl.Scalar[pl.INDEX], first3: pl.Scalar[pl.INDEX],
):
    """Normalize four waves together while keeping the pairwise reduction order."""
    matrices = pl.create_tile([1024], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        m0 = pl.reg.load(cells, 0, lanes=64)
        m1 = pl.reg.load(cells, 64, lanes=64)
        m2 = pl.reg.load(cells, 128, lanes=64)
        m3 = pl.reg.load(cells, 192, lanes=64)
        m4 = pl.reg.load(cells, 256, lanes=64)
        m5 = pl.reg.load(cells, 320, lanes=64)
        m6 = pl.reg.load(cells, 384, lanes=64)
        m7 = pl.reg.load(cells, 448, lanes=64)
        m8 = pl.reg.load(cells, 512, lanes=64)
        m9 = pl.reg.load(cells, 576, lanes=64)
        m10 = pl.reg.load(cells, 640, lanes=64)
        m11 = pl.reg.load(cells, 704, lanes=64)
        m12 = pl.reg.load(cells, 768, lanes=64)
        m13 = pl.reg.load(cells, 832, lanes=64)
        m14 = pl.reg.load(cells, 896, lanes=64)
        m15 = pl.reg.load(cells, 960, lanes=64)
        for iteration in pl.hardware_loop(HC_SINKHORN_ITER - 1):
            lo0 = pl.reg.add(m0, m1, full)
            hi0 = pl.reg.add(m2, m3, full)
            lo1 = pl.reg.add(m4, m5, full)
            hi1 = pl.reg.add(m6, m7, full)
            lo2 = pl.reg.add(m8, m9, full)
            hi2 = pl.reg.add(m10, m11, full)
            lo3 = pl.reg.add(m12, m13, full)
            hi3 = pl.reg.add(m14, m15, full)
            den0 = pl.reg.adds(pl.reg.add(lo0, hi0, full), HC_EPS, full)
            den1 = pl.reg.adds(pl.reg.add(lo1, hi1, full), HC_EPS, full)
            den2 = pl.reg.adds(pl.reg.add(lo2, hi2, full), HC_EPS, full)
            den3 = pl.reg.adds(pl.reg.add(lo3, hi3, full), HC_EPS, full)
            m0 = pl.reg.div(m0, den0, full)
            m4 = pl.reg.div(m4, den1, full)
            m8 = pl.reg.div(m8, den2, full)
            m12 = pl.reg.div(m12, den3, full)
            m1 = pl.reg.div(m1, den0, full)
            m5 = pl.reg.div(m5, den1, full)
            m9 = pl.reg.div(m9, den2, full)
            m13 = pl.reg.div(m13, den3, full)
            m2 = pl.reg.div(m2, den0, full)
            m6 = pl.reg.div(m6, den1, full)
            m10 = pl.reg.div(m10, den2, full)
            m14 = pl.reg.div(m14, den3, full)
            m3 = pl.reg.div(m3, den0, full)
            m7 = pl.reg.div(m7, den1, full)
            m11 = pl.reg.div(m11, den2, full)
            m15 = pl.reg.div(m15, den3, full)
            lo0 = pl.reg.add(m0, m4, full)
            hi0 = pl.reg.add(m8, m12, full)
            lo1 = pl.reg.add(m1, m5, full)
            hi1 = pl.reg.add(m9, m13, full)
            lo2 = pl.reg.add(m2, m6, full)
            hi2 = pl.reg.add(m10, m14, full)
            lo3 = pl.reg.add(m3, m7, full)
            hi3 = pl.reg.add(m11, m15, full)
            den0 = pl.reg.adds(pl.reg.add(lo0, hi0, full), HC_EPS, full)
            den1 = pl.reg.adds(pl.reg.add(lo1, hi1, full), HC_EPS, full)
            den2 = pl.reg.adds(pl.reg.add(lo2, hi2, full), HC_EPS, full)
            den3 = pl.reg.adds(pl.reg.add(lo3, hi3, full), HC_EPS, full)
            m0 = pl.reg.div(m0, den0, full)
            m1 = pl.reg.div(m1, den1, full)
            m2 = pl.reg.div(m2, den2, full)
            m3 = pl.reg.div(m3, den3, full)
            m4 = pl.reg.div(m4, den0, full)
            m5 = pl.reg.div(m5, den1, full)
            m6 = pl.reg.div(m6, den2, full)
            m7 = pl.reg.div(m7, den3, full)
            m8 = pl.reg.div(m8, den0, full)
            m9 = pl.reg.div(m9, den1, full)
            m10 = pl.reg.div(m10, den2, full)
            m11 = pl.reg.div(m11, den3, full)
            m12 = pl.reg.div(m12, den0, full)
            m13 = pl.reg.div(m13, den1, full)
            m14 = pl.reg.div(m14, den2, full)
            m15 = pl.reg.div(m15, den3, full)
        _out0 = pl.reg.store(matrices, 0, m0, full)
        _out1 = pl.reg.store(matrices, 64, m1, full)
        _out2 = pl.reg.store(matrices, 128, m2, full)
        _out3 = pl.reg.store(matrices, 192, m3, full)
        _out4 = pl.reg.store(matrices, 256, m4, full)
        _out5 = pl.reg.store(matrices, 320, m5, full)
        _out6 = pl.reg.store(matrices, 384, m6, full)
        _out7 = pl.reg.store(matrices, 448, m7, full)
        _out8 = pl.reg.store(matrices, 512, m8, full)
        _out9 = pl.reg.store(matrices, 576, m9, full)
        _out10 = pl.reg.store(matrices, 640, m10, full)
        _out11 = pl.reg.store(matrices, 704, m11, full)
        _out12 = pl.reg.store(matrices, 768, m12, full)
        _out13 = pl.reg.store(matrices, 832, m13, full)
        _out14 = pl.reg.store(matrices, 896, m14, full)
        _out15 = pl.reg.store(matrices, 960, m15, full)
    matrix = pl.tile.transpose(pl.reshape(matrices, [16, 64]), 0, 1)
    rows0 = pl.tile.slice(matrix, [ROW_TILE, 16], [0 * ROW_TILE, 0], valid_shape=[pl.min(ROW_TILE, rows - first0), 16])
    pl.store(rows0, [first0, 0], next_comb)
    rows1 = pl.tile.slice(matrix, [ROW_TILE, 16], [1 * ROW_TILE, 0], valid_shape=[pl.min(ROW_TILE, rows - first1), 16])
    pl.store(rows1, [first1, 0], next_comb)
    rows2 = pl.tile.slice(matrix, [ROW_TILE, 16], [2 * ROW_TILE, 0], valid_shape=[pl.min(ROW_TILE, rows - first2), 16])
    pl.store(rows2, [first2, 0], next_comb)
    rows3 = pl.tile.slice(matrix, [ROW_TILE, 16], [3 * ROW_TILE, 0], valid_shape=[pl.min(ROW_TILE, rows - first3), 16])
    pl.store(rows3, [first3, 0], next_comb)


@pl.jit.inline(auto_scope=False)
def _mix_coefficients_16(
    sums: pl.Tile[[PREFILL_SPLIT_STRIDE], pl.FP32, pl.Mem.Vec],
    scales: pl.Tile[[8], pl.FP32, pl.Mem.Vec], bias: pl.Tile[[MIX_PAD], pl.FP32, pl.Mem.Vec],
    next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    first: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX], inverse: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    scratch: pl.Tile[[MIX_ELEMENTS], pl.FP32, pl.Mem.Vec], WAVES: pl.constexpr, WAVE: pl.constexpr, SYNC: pl.constexpr,
):
    """Compute the next mixing coefficients for the assigned tokens."""
    if WAVES == 4:
        cells = pl.reshape(scratch, [4 * ROW_TILE * HC_MULT * HC_MULT])
    else:
        cells = pl.reshape(scratch, [ROW_TILE * HC_MULT * HC_MULT])
    pre = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    post = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if SYNC != 0:
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        col = pl.reg.bitwise_and(lane, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), full)
        token = pl.reg.shift_rights(lane, 2, full)
        src = pl.reg.add(pl.reg.shift_lefts(token, 5, full), col, full)
        inv = pl.reg.gather(inverse, token, full)
        pre_scale = pl.reg.broadcast(pl.reg.load(scales, 0, lanes=1), lanes=64, dtype=pl.FP32)
        post_scale = pl.reg.broadcast(pl.reg.load(scales, 1, lanes=1), lanes=64, dtype=pl.FP32)
        comb_scale = pl.reg.broadcast(pl.reg.load(scales, 2, lanes=1), lanes=64, dtype=pl.FP32)
        p = pl.reg.mul(pl.reg.gather(sums, src, full), inv, full)
        q = pl.reg.mul(pl.reg.gather(sums, pl.reg.adds(src, 4, full), full), inv, full)
        p = pl.reg.add(pl.reg.mul(p, pre_scale, full), pl.reg.gather(bias, col, full), full)
        q = pl.reg.add(pl.reg.mul(q, post_scale, full), pl.reg.gather(bias, pl.reg.adds(col, 4, full), full), full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        p = pl.reg.adds(pl.reg.exp(pl.reg.muls(p, -1.0, full), full), 1.0, full)
        q = pl.reg.adds(pl.reg.exp(pl.reg.muls(q, -1.0, full), full), 1.0, full)
        _p = pl.reg.store(pre, 0, pl.reg.adds(pl.reg.div(one, p, full), HC_EPS, full), full)
        _q = pl.reg.store(post, 0, pl.reg.muls(pl.reg.div(one, q, full), 2.0, full), full)
        group_token = pl.reg.shift_rights(lane, 4, full)
        cell = pl.reg.bitwise_and(lane, pl.reg.broadcast(15, lanes=64, dtype=pl.UINT32), full)
        bias_idx = pl.reg.adds(cell, 8, full)
        bias_mix = pl.reg.gather(bias, bias_idx, full)
        index = pl.reg.add(pl.reg.shift_lefts(group_token, 5, full), bias_idx, full)
        swap1 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
        swap2 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32), full)
        swap4 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(4, lanes=64, dtype=pl.UINT32), full)
        swap8 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(8, lanes=64, dtype=pl.UINT32), full)
        # Interleave four independent groups of four tokens across the dependent Sinkhorn divides.
        mat0 = pl.reg.gather(sums, index, full)
        mat1 = pl.reg.gather(sums, pl.reg.adds(index, 128, full), full)
        mat2 = pl.reg.gather(sums, pl.reg.adds(index, 256, full), full)
        mat3 = pl.reg.gather(sums, pl.reg.adds(index, 384, full), full)
        inv0 = pl.reg.gather(inverse, group_token, full)
        inv1 = pl.reg.gather(inverse, pl.reg.adds(group_token, 4, full), full)
        inv2 = pl.reg.gather(inverse, pl.reg.adds(group_token, 8, full), full)
        inv3 = pl.reg.gather(inverse, pl.reg.adds(group_token, 12, full), full)
        mat0 = pl.reg.add(pl.reg.mul(pl.reg.mul(mat0, inv0, full), comb_scale, full), bias_mix, full)
        mat1 = pl.reg.add(pl.reg.mul(pl.reg.mul(mat1, inv1, full), comb_scale, full), bias_mix, full)
        mat2 = pl.reg.add(pl.reg.mul(pl.reg.mul(mat2, inv2, full), comb_scale, full), bias_mix, full)
        mat3 = pl.reg.add(pl.reg.mul(pl.reg.mul(mat3, inv3, full), comb_scale, full), bias_mix, full)
        a0 = pl.reg.maximum(mat0, pl.reg.gather_lanes(mat0, swap1), full)
        a1 = pl.reg.maximum(mat1, pl.reg.gather_lanes(mat1, swap1), full)
        a2 = pl.reg.maximum(mat2, pl.reg.gather_lanes(mat2, swap1), full)
        a3 = pl.reg.maximum(mat3, pl.reg.gather_lanes(mat3, swap1), full)
        a0 = pl.reg.maximum(a0, pl.reg.gather_lanes(a0, swap2), full)
        a1 = pl.reg.maximum(a1, pl.reg.gather_lanes(a1, swap2), full)
        a2 = pl.reg.maximum(a2, pl.reg.gather_lanes(a2, swap2), full)
        a3 = pl.reg.maximum(a3, pl.reg.gather_lanes(a3, swap2), full)
        mat0 = pl.reg.exp(pl.reg.sub(mat0, a0, full), full)
        mat1 = pl.reg.exp(pl.reg.sub(mat1, a1, full), full)
        mat2 = pl.reg.exp(pl.reg.sub(mat2, a2, full), full)
        mat3 = pl.reg.exp(pl.reg.sub(mat3, a3, full), full)
        a0 = pl.reg.add(mat0, pl.reg.gather_lanes(mat0, swap1), full)
        a1 = pl.reg.add(mat1, pl.reg.gather_lanes(mat1, swap1), full)
        a2 = pl.reg.add(mat2, pl.reg.gather_lanes(mat2, swap1), full)
        a3 = pl.reg.add(mat3, pl.reg.gather_lanes(mat3, swap1), full)
        a0 = pl.reg.add(a0, pl.reg.gather_lanes(a0, swap2), full)
        a1 = pl.reg.add(a1, pl.reg.gather_lanes(a1, swap2), full)
        a2 = pl.reg.add(a2, pl.reg.gather_lanes(a2, swap2), full)
        a3 = pl.reg.add(a3, pl.reg.gather_lanes(a3, swap2), full)
        mat0 = pl.reg.adds(pl.reg.div(mat0, a0, full), HC_EPS, full)
        mat1 = pl.reg.adds(pl.reg.div(mat1, a1, full), HC_EPS, full)
        mat2 = pl.reg.adds(pl.reg.div(mat2, a2, full), HC_EPS, full)
        mat3 = pl.reg.adds(pl.reg.div(mat3, a3, full), HC_EPS, full)
        a0 = pl.reg.add(mat0, pl.reg.gather_lanes(mat0, swap4), full)
        a1 = pl.reg.add(mat1, pl.reg.gather_lanes(mat1, swap4), full)
        a2 = pl.reg.add(mat2, pl.reg.gather_lanes(mat2, swap4), full)
        a3 = pl.reg.add(mat3, pl.reg.gather_lanes(mat3, swap4), full)
        a0 = pl.reg.add(a0, pl.reg.gather_lanes(a0, swap8), full)
        a1 = pl.reg.add(a1, pl.reg.gather_lanes(a1, swap8), full)
        a2 = pl.reg.add(a2, pl.reg.gather_lanes(a2, swap8), full)
        a3 = pl.reg.add(a3, pl.reg.gather_lanes(a3, swap8), full)
        mat0 = pl.reg.div(mat0, pl.reg.adds(a0, HC_EPS, full), full)
        mat1 = pl.reg.div(mat1, pl.reg.adds(a1, HC_EPS, full), full)
        mat2 = pl.reg.div(mat2, pl.reg.adds(a2, HC_EPS, full), full)
        mat3 = pl.reg.div(mat3, pl.reg.adds(a3, HC_EPS, full), full)
        if WAVES == 4:
            # Scatter the first sweep by matrix element. Each register in the next
            # scope holds the same element for all 64 tokens assigned to this lane.
            dst = pl.reg.add(pl.reg.shift_lefts(cell, 6, full), group_token, full)
            _cell0 = pl.reg.scatter(cells, dst, mat0, full, base_offset=WAVE * ROW_TILE + 0)
            _cell1 = pl.reg.scatter(cells, dst, mat1, full, base_offset=WAVE * ROW_TILE + 4)
            _cell2 = pl.reg.scatter(cells, dst, mat2, full, base_offset=WAVE * ROW_TILE + 8)
            _cell3 = pl.reg.scatter(cells, dst, mat3, full, base_offset=WAVE * ROW_TILE + 12)
        else:
            for iteration in pl.hardware_loop(HC_SINKHORN_ITER - 1):
                for axis in pl.unroll(2):
                    if axis == 0:
                        near = swap1
                        far = swap2
                    else:
                        near = swap4
                        far = swap8
                    a0 = pl.reg.add(mat0, pl.reg.gather_lanes(mat0, near), full)
                    a1 = pl.reg.add(mat1, pl.reg.gather_lanes(mat1, near), full)
                    a2 = pl.reg.add(mat2, pl.reg.gather_lanes(mat2, near), full)
                    a3 = pl.reg.add(mat3, pl.reg.gather_lanes(mat3, near), full)
                    a0 = pl.reg.add(a0, pl.reg.gather_lanes(a0, far), full)
                    a1 = pl.reg.add(a1, pl.reg.gather_lanes(a1, far), full)
                    a2 = pl.reg.add(a2, pl.reg.gather_lanes(a2, far), full)
                    a3 = pl.reg.add(a3, pl.reg.gather_lanes(a3, far), full)
                    mat0 = pl.reg.div(mat0, pl.reg.adds(a0, HC_EPS, full), full)
                    mat1 = pl.reg.div(mat1, pl.reg.adds(a1, HC_EPS, full), full)
                    mat2 = pl.reg.div(mat2, pl.reg.adds(a2, HC_EPS, full), full)
                    mat3 = pl.reg.div(mat3, pl.reg.adds(a3, HC_EPS, full), full)
            _matrix0 = pl.reg.store(cells, 0, mat0, full)
            _matrix1 = pl.reg.store(cells, 64, mat1, full)
            _matrix2 = pl.reg.store(cells, 128, mat2, full)
            _matrix3 = pl.reg.store(cells, 192, mat3, full)
    pre_flat = pl.tensor.view(next_pre, [1, rows * HC_MULT])
    post_flat = pl.tensor.view(next_post, [1, rows * HC_MULT])
    active = pl.min(valid_rows, rows - first)
    pre_tile = pl.set_validshape(pl.reshape(pre, [1, 64]), 1, active * HC_MULT)
    post_tile = pl.set_validshape(pl.reshape(post, [1, 64]), 1, active * HC_MULT)
    if SYNC != 0:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.store(pre_tile, [0, first * HC_MULT], pre_flat)
    pl.store(post_tile, [0, first * HC_MULT], post_flat)
    if WAVES != 4:
        pl.store(pl.set_validshape(pl.reshape(cells, [ROW_TILE, HC_MULT * HC_MULT]), active, 16), [first, 0], next_comb)


@pl.jit.inline(auto_scope=False)
def _post_wave(
    panel: pl.Tile[[PANEL_ROWS, HC_MULT * QUAD_HIDDEN_TILE * (2 if SPLITS > WIDE_DECODE_SPLITS else 1)], pl.BF16 if SPLITS > WIDE_DECODE_SPLITS else pl.FP32, pl.Mem.Mat],  # noqa: F821 - inline constexpr
    rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    next_residual: pl.Tensor, normalized: pl.Tensor, partials: pl.Tensor,
    padded: pl.Scalar[pl.INDEX], block: pl.Scalar[pl.INDEX], blocks: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX], split: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    rms_offset: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX], SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr,
    CLIP: pl.constexpr, SYNC: pl.constexpr,
):
    """Publish residuals, projection panels and norms for a grid-strided sequence of token groups."""
    tasks = padded // (2 * ROW_TILE) * SPLITS
    for task in pl.range(block, tasks, blocks):
        first = (2 * (task // SPLITS) + lane) * ROW_TILE
        if CLIP and first >= rows:
            # An idle lane still owes the Cube one ready signal per panel.
            # Eight-way splits publish the two route pairs separately.
            for slab in pl.range(HIDDEN_TILE // QUAD_HIDDEN_TILE):
                pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
                pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
                if SPLITS > WIDE_DECODE_SPLITS:
                    pl.system.set_intra_block(6, pipe=pl.PipeType.MTE3)
        else:
            if CLIP:
                active = pl.min(ROW_TILE, rows - first)
            else:
                active = ROW_TILE
            _post_slab(
                panel, previous, residual, pre, post, comb, next_residual, normalized, partials,
                first, active, lane, split, split_rows, rms_offset, hc_offset, ROW_TILE, SPLITS, HIDDEN_TILE, False, 0, False, ROW_TILE, SYNC,
            )


@pl.jit.inline(auto_scope=False)
def _mix_full_band(
    partials: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    band: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    split_rows: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX],
    SPLITS: pl.constexpr, SYNC: pl.constexpr,
):
    """Compute the mixing coefficients for one contiguous band of tokens."""
    inv = _stream_inverse(partials, band * PREFILL_MIX_ROWS, split_rows, hc_offset, PREFILL_MIX_ROWS, SPLITS, SYNC)
    if SYNC == 2:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
    sums = _mix_projection(partials, band * PREFILL_MIX_ROWS, split_rows, SPLITS, SYNC)
    if SYNC == 2:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    multipliers, bias = _mix_weights(scale, base)
    cells = pl.create_tile([ROW_TILE * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    _mix_coefficients_16(
        sums, multipliers, bias, next_pre, next_post, next_comb,
        band * PREFILL_MIX_ROWS, rows, PREFILL_MIX_ROWS, inv, cells, 1, 0, SYNC,
    )


@pl.jit.inline(auto_scope=False)
def _wave_epilogue(
    normalized: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    worker: pl.Scalar[pl.INDEX], blocks: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    split_rows: pl.Scalar[pl.INDEX], rms_offset: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX],
    SPLITS: pl.constexpr, ROW_MAJOR: pl.constexpr,
    CLIP: pl.constexpr, EARLY: pl.constexpr,
    WIDE_BAND: pl.constexpr,
    GATE_RMS: pl.constexpr, SYNC: pl.constexpr,
):
    """Schedule normalization and Sinkhorn across the vector lanes."""
    # A clipped final wave can leave partial tiles for both worker groups.
    if CLIP:
        norm_limit = rows + NORM_ROW_TILE - 1
        mix_limit = rows + PREFILL_MIX_ROWS - 1
    else:
        norm_limit = rows
        mix_limit = rows
    if SYNC == 0 and WIDE_BAND == 0 and CLIP and rows > WIDE_DECODE_TOKENS:
        norm_tiles = norm_limit // NORM_ROW_TILE
        mix_tiles = mix_limit // PREFILL_MIX_ROWS
        workers = blocks * 2
        # Give spare lanes to Sinkhorn when each normalizer has one tile.
        # If the two jobs fit in two passes, start mixing at the high end
        # so the first workers can handle a second normalization tile.
        if norm_tiles <= PREFILL_NORM_WORKERS:
            norm_workers = norm_tiles
            first_mixer = norm_workers
        elif norm_tiles + mix_tiles <= workers * 2:
            norm_workers = workers
            first_mixer = workers - mix_tiles
        else:
            norm_workers = PREFILL_NORM_WORKERS
            first_mixer = norm_workers
    else:
        if SPLITS == WIDE_DECODE_SPLITS and ROW_MAJOR:
            norm_workers = WIDE_NORM_WORKERS
        else:
            norm_workers = PREFILL_NORM_WORKERS
        first_mixer = norm_workers
    if worker < norm_workers:
        if CLIP and SPLITS == MHC_PROJECT_SPLITS and rows <= PREFILL_NORM_WORKERS * 4:
            # Each worker covers four whole rows or one quarter of a 16-row block.
            if ROW_MAJOR:
                groups = (rows + 3) // 4
                if worker < groups:
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker, groups,
                        split_rows, rms_offset, rows, 4, D, SPLITS, ROW_MAJOR, True,
                        False, NORM_ROW_TILE, EARLY, 0,
                        GATE_RMS, 0,
                    )
            else:
                groups = (rows + ROW_TILE - 1) // ROW_TILE
                if worker < groups * (D // WAVE_NORM_HIDDEN_TILE):
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker, groups,
                        split_rows, rms_offset, rows, ROW_TILE, WAVE_NORM_HIDDEN_TILE, SPLITS,
                        ROW_MAJOR, True, False, ROW_TILE, EARLY, 0,
                        GATE_RMS, 0,
                    )
        elif SPLITS == WIDE_DECODE_SPLITS or (
            CLIP and SPLITS == MHC_PROJECT_SPLITS and rows <= WIDE_DECODE_TOKENS
        ):
            if ROW_MAJOR:
                if CLIP:
                    groups = (rows + WIDE_NORM_ROWS - 1) // WIDE_NORM_ROWS
                else:
                    groups = WIDE_NORM_WORKERS
                if not CLIP or worker < groups:
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker, groups,
                        split_rows, rms_offset, rows, WIDE_NORM_ROWS, D, SPLITS, ROW_MAJOR, True,
                        False, NORM_ROW_TILE, EARLY, 0,
                        GATE_RMS, SYNC,
                    )
                elif EARLY:
                    _projection_ready()
            elif (WIDE_BAND == 5 or WIDE_BAND == 6) or (
                WIDE_BAND == 0 and (EARLY or SYNC == 2) and CLIP and rows <= 192
            ):
                groups = (rows + ROW_TILE - 1) // ROW_TILE
                if worker < 4 * groups:
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker, groups,
                        split_rows, rms_offset, rows, ROW_TILE, 1280, SPLITS, ROW_MAJOR, CLIP,
                        WIDE_BAND == 5 or WIDE_BAND == 6, ROW_TILE, EARLY, 0,
                        GATE_RMS, SYNC,
                    )
                elif EARLY:
                    if WIDE_BAND == 5 or WIDE_BAND == 6:
                        pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                    _projection_ready()
            else:
                # Two workers handle the first 4,096 columns of a block and one handles the last 1,024.
                if CLIP:
                    groups = (rows + ROW_TILE - 1) // ROW_TILE
                    full_bands = 2 * groups
                else:
                    groups = rows // ROW_TILE
                    full_bands = WAVE_NORM_WORKERS
                if worker < full_bands:
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker, groups,
                        split_rows, rms_offset, rows, ROW_TILE, 2048, SPLITS, ROW_MAJOR, CLIP,
                        False, ROW_TILE, EARLY, 0,
                        GATE_RMS, SYNC,
                    )
                elif not CLIP or worker < 3 * groups:
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker + full_bands,
                        groups, split_rows, rms_offset, rows, ROW_TILE, 1024, SPLITS, ROW_MAJOR, CLIP,
                        False, ROW_TILE, EARLY, 0,
                        GATE_RMS, SYNC,
                    )
                elif EARLY:
                    _projection_ready()
        else:
            if EARLY and worker >= norm_limit // NORM_ROW_TILE:
                _projection_ready()
            for tile in pl.range(worker, norm_limit // NORM_ROW_TILE, norm_workers):
                _resident_norm(
                    normalized, payload, scales, norm_weight, partials, tile, norm_limit // NORM_ROW_TILE,
                    split_rows, rms_offset, rows, NORM_ROW_TILE, D, SPLITS, ROW_MAJOR, CLIP,
                    False, NORM_ROW_TILE, EARLY, 0,
                    GATE_RMS, 0,
                )
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        if SYNC == 0 and WIDE_BAND == 0 and CLIP and first_mixer <= worker:
            band = worker - first_mixer
            inv = _stream_inverse(partials, band * PREFILL_MIX_ROWS, split_rows, hc_offset, PREFILL_MIX_ROWS, SPLITS, 0)
            sums = _mix_projection(partials, band * PREFILL_MIX_ROWS, split_rows, SPLITS, 0)
            multipliers, bias = _mix_weights(scale, base)
            cells = pl.create_tile([ROW_TILE * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            _mix_coefficients_16(
                sums, multipliers, bias, next_pre, next_post, next_comb,
                band * PREFILL_MIX_ROWS, rows, PREFILL_MIX_ROWS, inv, cells, 1, 0, 0,
            )
    else:
        if WIDE_BAND == 5 or WIDE_BAND == 6:
            pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        if EARLY:
            _projection_ready()
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        mix_workers = blocks * 2 - norm_workers
        if CLIP and EARLY and not ROW_MAJOR and SPLITS == WIDE_DECODE_SPLITS:
            band = worker - norm_workers
            out_first = band * rows // 16
            out_count = (band + 1) * rows // 16 - out_first
            inv = _stream_inverse(partials, out_first, split_rows, hc_offset, PREFILL_MIX_ROWS, SPLITS, SYNC)
            if SYNC == 2:
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
            sums = _mix_projection(partials, band * PREFILL_MIX_ROWS, split_rows, SPLITS, SYNC)
            if SYNC == 2:
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
            multipliers, bias = _mix_weights(scale, base)
            cells = pl.create_tile([ROW_TILE * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            _mix_coefficients_16(
                sums, multipliers, bias, next_pre, next_post, next_comb,
                out_first, rows, out_count, inv, cells, 1, 0, SYNC,
            )
        else:
            for band in pl.range(worker - norm_workers, mix_limit // PREFILL_MIX_ROWS, mix_workers):
                _mix_full_band(
                    partials, scale, base, next_pre, next_post, next_comb, band,
                    rows, split_rows, hc_offset, SPLITS, SYNC,
                )


@pl.jit.inline(auto_scope=False)
def _mega_mhc_short_vector_body(
    panel: pl.Tile[[PANEL_ROWS, HC_MULT * QUAD_HIDDEN_TILE * (2 if SPLITS > WIDE_DECODE_SPLITS else 1)], pl.BF16 if SPLITS > WIDE_DECODE_SPLITS else pl.FP32, pl.Mem.Mat],  # noqa: F821 - inline constexpr
    rows: pl.Scalar[pl.INDEX],
    lane_rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, POST_ROWS: pl.constexpr, ROW_MAJOR: pl.constexpr,
    PREFILL_CAPABLE: pl.constexpr, EARLY: pl.constexpr, origin: pl.Scalar[pl.INDEX], SYNC: pl.constexpr,
):
    """Produce four BF16 residuals and their local statistics, then normalize or compute mixing coefficients."""
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    if ROW_MAJOR and not PREFILL_CAPABLE and SPLITS == SMALL_K_SPLITS and POST_ROWS == ROW_TILE:
        # The unmasked MoE and Gate launches here have exactly four lanes of 16 rows.
        rows = MEDIUM_DECODE_TOKENS
        lane_rows = ROW_TILE
        blocks = DECODE_CLUSTERS
    elif not EARLY and not ROW_MAJOR and not PREFILL_CAPABLE and SPLITS == MHC_PROJECT_SPLITS:
        rows = DECODE_TOKENS
        lane_rows = DECODE_LANE_ROWS
        blocks = DECODE_CLUSTERS
    split = block % SPLITS
    split_rows = (DECODE_CLUSTERS // SPLITS) * 2 * ROW_TILE + 2 * STATS_TOKEN_STRIDE // MIX_PAD
    rms_offset = (DECODE_CLUSTERS // SPLITS) * 2 * ROW_TILE * MIX_PAD
    hc_offset = rms_offset + STATS_TOKEN_STRIDE
    if SPLITS == SMALL_K_SPLITS and POST_ROWS == ROW_TILE and PREFILL_CAPABLE and not EARLY:
        # Distribute four-row mixing bands across the four Post lanes.
        lane_rows = (rows + 15) // 16 * 4
    first = (2 * (block // SPLITS) + lane) * lane_rows
    if SPLITS == SMALL_K_SPLITS and not PREFILL_CAPABLE:
        active = POST_ROWS
        lane_rows = POST_ROWS
    else:
        active = pl.min(lane_rows, rows - first)
    if not PREFILL_CAPABLE or first < rows:
        _post_slab(
            panel, previous, residual, pre, post, comb, next_residual, normalized, partials,
            origin + first, active, lane, split, split_rows, rms_offset, hc_offset, POST_ROWS, SPLITS, HIDDEN_TILE,
            True, origin, (PREFILL_CAPABLE and not EARLY) or (EARLY and ROW_MAJOR), POST_ROWS, SYNC,
        )
    else:
        # The short 64-row schedule issues two slabs per K split.
        for idle_panel in pl.unroll(HIDDEN_TILE // QUAD_HIDDEN_TILE):
            pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
            pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
            pl.system.set_intra_block(6, pipe=pl.PipeType.MTE3)
    worker = lane * blocks + block
    pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
    # Publish each Cube's completed projection stores to every mixing lane.
    pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
    pl.system.sync_set(3, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
    if SYNC == 2:
        if not PREFILL_CAPABLE or first < rows:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
    if PREFILL_CAPABLE:
        groups = (rows + NORM_ROW_TILE - 1) // NORM_ROW_TILE
    else:
        groups = rows // NORM_ROW_TILE
    if EARLY and ROW_MAJOR and SPLITS == SMALL_K_SPLITS and POST_ROWS == ROW_TILE and SYNC == 2:
        # The full Gate tile uses all 32 normalization workers, two BF16 rows each.
        if PREFILL_CAPABLE:
            groups = (rows + 3) // 4
        else:
            groups = rows // 2
        norm_workers = groups
    elif not ROW_MAJOR and SPLITS == SMALL_K_SPLITS and POST_ROWS == ROW_TILE and (not PREFILL_CAPABLE or EARLY):
        if PREFILL_CAPABLE:
            groups = (rows + ROW_TILE - 1) // ROW_TILE
        else:
            groups = rows // ROW_TILE
        norm_workers = groups * (D // 512)
    else:
        norm_workers = groups * HIDDEN_PARTS
    if worker < norm_workers:
        if EARLY and ROW_MAJOR and SPLITS == SMALL_K_SPLITS and POST_ROWS == ROW_TILE and SYNC == 2:
            _resident_norm(
                normalized, payload, scales, norm_weight, partials, worker, groups,
                split_rows, rms_offset, rows, 4 if PREFILL_CAPABLE else 2, D, SPLITS, ROW_MAJOR, PREFILL_CAPABLE,
                True, NORM_ROW_TILE, EARLY, origin, True, SYNC,
            )
        elif not ROW_MAJOR and SPLITS == SMALL_K_SPLITS and POST_ROWS == ROW_TILE and (not PREFILL_CAPABLE or EARLY):
            _resident_norm(
                normalized, payload, scales, norm_weight, partials, worker, groups,
                split_rows, rms_offset, rows, 16, 512, SPLITS, ROW_MAJOR, PREFILL_CAPABLE,
                True, ROW_TILE, EARLY, origin,
                EARLY and ROW_MAJOR, SYNC,
            )
        else:
            _resident_norm(
                normalized, payload, scales, norm_weight, partials, worker, groups,
                split_rows, rms_offset, rows, NORM_ROW_TILE, NORM_HIDDEN_TILE, SPLITS, ROW_MAJOR, PREFILL_CAPABLE,
                True, NORM_ROW_TILE, EARLY, origin,
                EARLY and ROW_MAJOR, SYNC,
            )
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    else:
        if EARLY:
            _projection_ready()
        pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        if PREFILL_CAPABLE:
            bands = (rows + 3) // 4
        else:
            bands = rows // 4
        # The short schedules leave at least one worker for each four-token mixing band.
        band = worker - norm_workers
        if band < bands:
            first = band * 4
            inv = _stream_inverse(partials, first, split_rows, hc_offset, NORM_ROW_TILE, SPLITS, SYNC)
            if SYNC == 2:
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
            partial_start = first // lane_rows * ROW_TILE + first % lane_rows
            if PREFILL_CAPABLE:
                count = pl.min(4, rows - first)
            else:
                count = 4
            # The 16-way split always writes padded 32-row projection panels.
            # Each aligned four-token band can read both pairs and mask its stores.
            _hc_sinkhorn_tile(inv, partials, scale, base, next_pre, next_post, next_comb,
                              origin + first, count, origin + rows, partial_start, lane_rows, False, SPLITS, not PREFILL_CAPABLE or SPLITS == SMALL_K_SPLITS or SYNC == 2, origin, SYNC)
        else:
            pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.AIV)
def _mega_mhc_short_vector(
    lane_rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, POST_ROWS: pl.constexpr, ROW_MAJOR: pl.constexpr,
    PREFILL_CAPABLE: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    rows = pl.tensor.dim(previous, 0)
    panel = _post_panel(SPLITS, 1)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_short_vector_body(
        panel, rows, lane_rows, previous, residual, pre, post, comb, scale, base, norm_weight, partials, next_residual,
        next_pre, next_post, next_comb, payload, normalized, scales, SPLITS, HIDDEN_TILE, POST_ROWS,
        ROW_MAJOR, PREFILL_CAPABLE, False, 0, 2 if not PREFILL_CAPABLE and POST_ROWS >= DECODE_LANE_ROWS else 0,
    )
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.inline(auto_scope=False)
def _norm_full_band(
    y: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    values: pl.Tile[[INPUT_TILE_ELEMENTS], pl.FP32, pl.Mem.Vec],
    gain: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    inv_start: pl.Scalar[pl.INDEX],
):
    """Keep four inverse norms in registers. The caller clips the final stores."""
    y = pl.reshape(y, [PREFILL_NORM_ROWS * D])
    inverse = pl.reshape(values, [64])
    gain = pl.reshape(gain, [D])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        mask = pl.reg.full_mask(lanes=64)
        inv0 = pl.reg.broadcast(pl.reg.load(inverse, inv_start, lanes=1), lanes=64, dtype=pl.FP32)
        inv1 = pl.reg.broadcast(pl.reg.load(inverse, inv_start + 1, lanes=1), lanes=64, dtype=pl.FP32)
        inv2 = pl.reg.broadcast(pl.reg.load(inverse, inv_start + 2, lanes=1), lanes=64, dtype=pl.FP32)
        inv3 = pl.reg.broadcast(pl.reg.load(inverse, inv_start + 3, lanes=1), lanes=64, dtype=pl.FP32)
        for chunk in pl.hardware_loop(D // 64):
            g = pl.reg.convert(pl.reg.load(gain, chunk * 64, lanes=64), dtype=pl.FP32)
            pos0 = chunk * 64
            v0 = pl.reg.convert(pl.reg.load(y, pos0, lanes=64), dtype=pl.FP32)
            pos1 = D + chunk * 64
            v1 = pl.reg.convert(pl.reg.load(y, pos1, lanes=64), dtype=pl.FP32)
            pos2 = 2 * D + chunk * 64
            v2 = pl.reg.convert(pl.reg.load(y, pos2, lanes=64), dtype=pl.FP32)
            pos3 = 3 * D + chunk * 64
            v3 = pl.reg.convert(pl.reg.load(y, pos3, lanes=64), dtype=pl.FP32)
            prod0 = pl.reg.mul(v0, inv0, mask)
            prod1 = pl.reg.mul(v1, inv1, mask)
            prod2 = pl.reg.mul(v2, inv2, mask)
            prod3 = pl.reg.mul(v3, inv3, mask)
            val0 = pl.reg.mul(prod0, g, mask)
            val1 = pl.reg.mul(prod1, g, mask)
            val2 = pl.reg.mul(prod2, g, mask)
            val3 = pl.reg.mul(prod3, g, mask)
            w0 = pl.reg.convert(val0, dtype=pl.BF16, rounding="R", saturate=False)
            w1 = pl.reg.convert(val1, dtype=pl.BF16, rounding="R", saturate=False)
            w2 = pl.reg.convert(val2, dtype=pl.BF16, rounding="R", saturate=False)
            w3 = pl.reg.convert(val3, dtype=pl.BF16, rounding="R", saturate=False)
            _out0 = pl.reg.store(y, pos0, w0)
            _out1 = pl.reg.store(y, pos1, w1)
            _out2 = pl.reg.store(y, pos2, w2)
            _out3 = pl.reg.store(y, pos3, w3)
    return y


@pl.jit.inline(auto_scope=False)
def _finish_prefill(
    partials: pl.Tensor, multipliers: pl.Tile[[8], pl.FP32, pl.Mem.Vec],
    bias: pl.Tile[[MIX_PAD], pl.FP32, pl.Mem.Vec],
    next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    normalized: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor,
    gain: pl.Tile[[D], pl.BF16, pl.Mem.Vec], inverses: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX], first: pl.Scalar[pl.INDEX],
    projection_row: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX],
    ROW_MAJOR: pl.constexpr, WAVES: pl.constexpr, WAVE: pl.constexpr, FULL: pl.constexpr,
    cells: pl.Tile[[MIX_ELEMENTS], pl.FP32, pl.Mem.Vec],
):
    """Normalize, quantize and update coefficients for one vector lane."""
    # Each band fills part of a 16-row scale tile. Store it once per wave,
    # in row order for MoE or as packed exponent pairs for attention.
    sf = pl.create_tile([D // 64 * ROW_TILE], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    # The first wave waits for the Cube after normalization. Later waves can
    # start loading their projections immediately and overlap the FP8 stores.
    if WAVE != 0:
        sums = _mix_projection(partials, projection_row, split_rows, 1, 0)
    if FULL or WAVES == 4 or active == ROW_TILE:
        # Process four rows at a time to leave room in UB for the next load.
        # Only the last band on the last wave can have fewer than four rows.
        band = pl.load(normalized, [first, 0], [PREFILL_NORM_ROWS, D], target_memory=pl.Mem.Vec)
        if WAVES == 4 and WAVE == 3:
            lane_rows = active
        else:
            lane_rows = ROW_TILE
        for part in pl.unroll(PREFILL_BANDS):
            offset = part * PREFILL_NORM_ROWS
            out_row = first + offset
            if part + 1 == PREFILL_BANDS:
                band_rows = lane_rows - offset
            else:
                band_rows = PREFILL_NORM_ROWS
            band_y = pl.reshape(band, [PREFILL_NORM_ROWS * D])
            if part + 1 < PREFILL_BANDS:
                if part + 2 == PREFILL_BANDS:
                    next_rows = lane_rows - (offset + PREFILL_NORM_ROWS)
                else:
                    next_rows = PREFILL_NORM_ROWS
                next_band = pl.load(
                    normalized, [out_row + PREFILL_NORM_ROWS, 0], [PREFILL_NORM_ROWS, D],
                    valid_shape=[next_rows, D], target_memory=pl.Mem.Vec,
                )
                band = pl.set_validshape(next_band, PREFILL_NORM_ROWS, D)
            band_y = _norm_full_band(band_y, inverses, gain, ROW_TILE + offset)
            band_q = pl.create_tile([PREFILL_NORM_ROWS * D], dtype=pl.INT8, target_memory=pl.Mem.Vec)
            _store_norm_tile(
                band_y, band_q, sf, offset, normalized, payload, scales, out_row, 0,
                band_rows, PREFILL_NORM_ROWS, D, ROW_MAJOR, False, False, 0, False,
            )
    else:
        for tile in pl.range((active + NORM_ROW_TILE - 1) // NORM_ROW_TILE):
            row = first + tile * NORM_ROW_TILE
            # Use the local count so the compiler can fold the bounds of full waves.
            if WAVES > 1:
                valid = pl.min(NORM_ROW_TILE, active - tile * NORM_ROW_TILE)
            else:
                valid = pl.min(NORM_ROW_TILE, rows - row)
            raw = pl.load(normalized, [row, 0], [NORM_ROW_TILE, D],
                          valid_shape=[valid, D], target_memory=pl.Mem.Vec)
            y = pl.reshape(pl.set_validshape(raw, NORM_ROW_TILE, D), [NORM_ROW_TILE * D])
            y = _norm_hidden_tile(
                y, inverses, gain, NORM_ROW_TILE, D, 1, NORM_ROW_TILE, ROW_TILE + tile * NORM_ROW_TILE, 4, False,
            )
            quant = pl.create_tile([NORM_ROW_TILE * D], dtype=pl.INT8, target_memory=pl.Mem.Vec)
            _store_norm_tile(
                y, quant, sf, tile * NORM_ROW_TILE, normalized, payload, scales, row, 0, valid,
                NORM_ROW_TILE, D, ROW_MAJOR, False, False, 0, False,
            )
    if ROW_MAJOR:
        scale_rows = pl.tensor.view(scales, [active * HC_MX_SCALE_GROUPS], offsets=[first * HC_MX_SCALE_GROUPS])
        view = pl.tensor.view(scale_rows, [active, HC_MX_SCALE_GROUPS])
        codes = pl.reinterpret_view(sf, pl.UINT8, shape=[ROW_TILE, HC_MX_SCALE_GROUPS])
        pl.store(pl.set_validshape(codes, active, HC_MX_SCALE_GROUPS), [0, 0], view)
    else:
        scale_tile = pl.reinterpret_view(sf, pl.INT16, shape=[D // 64, ROW_TILE])
        pl.store(pl.set_validshape(scale_tile, D // 64, active), [0, first], scales)
    if WAVE == 0:
        pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE2)
        sums = _mix_projection(partials, projection_row, split_rows, 1, 0)
    if WAVES == 2 and WAVE == 1:
        valid_rows = active
    else:
        valid_rows = PREFILL_MIX_ROWS
    _mix_coefficients_16(
        sums, multipliers, bias, next_pre, next_post, next_comb,
        first, rows, valid_rows, inverses, cells, WAVES, WAVE, 0,
    )


@pl.jit.inline(auto_scope=False)
def _mega_mhc_wave_vector_body(
    panel: pl.Tile[[PANEL_ROWS, HC_MULT * QUAD_HIDDEN_TILE * (2 if SPLITS > WIDE_DECODE_SPLITS else 1)], pl.BF16 if SPLITS > WIDE_DECODE_SPLITS else pl.FP32, pl.Mem.Mat],  # noqa: F821 - inline constexpr
    rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr, SPLITS: pl.constexpr,
    CLIP: pl.constexpr, WAVES: pl.constexpr, EARLY: pl.constexpr, FULL: pl.constexpr,
    WIDE_BAND: pl.constexpr,
    GATE_RMS: pl.constexpr, SYNC: pl.constexpr,
):
    """Finish full-width tasks locally or share normalization and Sinkhorn after a split-K projection."""
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    split_rows = pl.tensor.dim(partials, 0) // SPLITS
    if WAVES > 1:
        # Visit the same hidden slab in each wave before the Cube changes weights.
        # Keep separate coefficients and square sums in UB for each wave.
        tasks = (rows + 2 * ROW_TILE - 1) // (2 * ROW_TILE)
        for task in pl.range(block, tasks, blocks * WAVES):
            slot0 = (2 * task + lane) * ROW_TILE
            slot1 = (2 * (task + blocks) + lane) * ROW_TILE
            if WAVES == 4:
                slot2 = (2 * (task + 2 * blocks) + lane) * ROW_TILE
                slot3 = (2 * (task + 3 * blocks) + lane) * ROW_TILE
                origin = 2 * (task - block)
                # Complete waves can group pairs of clusters. Keep the last partial
                # band in its original eight-cluster group for the masked stores.
                if FULL:
                    band_width = 2
                else:
                    band_width = 8
                band_base = block // band_width * band_width * WAVES + block % band_width
                first0 = (origin + band_base * 2 + lane) * ROW_TILE
                first1 = first0 + 2 * band_width * ROW_TILE
                first2 = first0 + 4 * band_width * ROW_TILE
                first3 = first0 + 6 * band_width * ROW_TILE
            else:
                first0 = slot0
            if WAVES == 4:
                active1 = ROW_TILE
                if FULL:
                    active3 = ROW_TILE
                else:
                    active3 = pl.min(ROW_TILE, rows - first3)
            else:
                # The second wave uses every lane, even with only 513 rows.
                # Cube still writes 16 projections per lane at slot1.
                owner = 2 * block + lane
                start = (task - block + blocks) * 2 * ROW_TILE
                remaining = pl.min(PREFILL_FULL_WAVE_TOKENS, rows - start)
                first1 = start + owner * remaining // (2 * DECODE_CLUSTERS)
                active1 = start + (owner + 1) * remaining // (2 * DECODE_CLUSTERS) - first1
            if WAVES == 2:
                post_rows1 = active1
            else:
                post_rows1 = ROW_TILE
            pre_tile0, post_tile0, comb_tile0 = _post_coefficients(pre, post, comb, first0, ROW_TILE)
            row_sums0 = pl.create_tile([FULL_STATS], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            pre_tile1, post_tile1, comb_tile1 = _post_coefficients(pre, post, comb, first1, active1)
            row_sums1 = pl.create_tile([FULL_STATS], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            if WAVES == 4:
                pre_tile2, post_tile2, comb_tile2 = _post_coefficients(pre, post, comb, first2, ROW_TILE)
                row_sums2 = pl.create_tile([FULL_STATS], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                pre_tile3, post_tile3, comb_tile3 = _post_coefficients(pre, post, comb, first3, active3)
                row_sums3 = pl.create_tile([FULL_STATS], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            multipliers, bias = _mix_weights(scale, base)
            # Post reads every route before overwriting that input chunk.
            # Reuse the two input buffers as each prefetch completes.
            for slab in pl.range(D // QUAD_HIDDEN_TILE):
                offset = slab * QUAD_HIDDEN_TILE
                prior0, values0 = _residual_first(
                    previous, residual, first0, offset, ROW_TILE, ROW_TILE, QUAD_HIDDEN_TILE, True,
                )
                prior1, values1 = _residual_first(
                    previous, residual, first1, offset, active1, ROW_TILE, QUAD_HIDDEN_TILE, True,
                )
                _post_loaded_slab(
                    panel, prior0, values0, pre_tile0, post_tile0, comb_tile0, values0, row_sums0,
                    next_residual, normalized, first0, ROW_TILE, lane, slab, offset, ROW_TILE, ROW_TILE, 1, 0, True, 0,
                )
                if WAVES == 4:
                    prior2, values2 = _residual_first(
                        previous, residual, first2, offset, ROW_TILE, ROW_TILE, QUAD_HIDDEN_TILE, True,
                    )
                _post_loaded_slab(
                    panel, prior1, values1, pre_tile1, post_tile1, comb_tile1, values1, row_sums1,
                    next_residual, normalized, first1, active1, lane, slab, offset, post_rows1, ROW_TILE, 1, 1, True, 0,
                )
                if WAVES == 4:
                    prior3, values3 = _residual_first(
                        previous, residual, first3, offset, active3, ROW_TILE, QUAD_HIDDEN_TILE, True,
                    )
                    _post_loaded_slab(
                        panel, prior2, values2, pre_tile2, post_tile2, comb_tile2, values2, row_sums2,
                        next_residual, normalized, first2, ROW_TILE, lane, slab, offset, ROW_TILE, ROW_TILE, 1, 0, True, 0,
                    )
                    _post_loaded_slab(
                        panel, prior3, values3, pre_tile3, post_tile3, comb_tile3, values3, row_sums3,
                        next_residual, normalized, first3, active3, lane, slab, offset, ROW_TILE, ROW_TILE, 1, 1, True, 0,
                    )
            # One FIX signal per lane covers all projection stores in this group.
            # Wait for it just before computing the first set of mixing coefficients.
            gain = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
            inverses0 = _prefill_inverses(row_sums0)
            if WAVES == 4:
                cells = pl.create_tile([4 * ROW_TILE * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            else:
                cells = pl.create_tile([ROW_TILE * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            _finish_prefill(
                partials, multipliers, bias, next_pre, next_post, next_comb, normalized, payload, scales,
                gain, inverses0, rows, split_rows, first0, slot0, ROW_TILE, ROW_MAJOR, WAVES, 0, FULL, cells,
            )
            inverses1 = _prefill_inverses(row_sums1)
            _finish_prefill(
                partials, multipliers, bias, next_pre, next_post, next_comb, normalized, payload, scales,
                gain, inverses1, rows, split_rows, first1, slot1, active1, ROW_MAJOR, WAVES, 1, FULL, cells,
            )
            if WAVES == 4:
                inverses2 = _prefill_inverses(row_sums2)
                _finish_prefill(
                    partials, multipliers, bias, next_pre, next_post, next_comb, normalized, payload, scales,
                    gain, inverses2, rows, split_rows, first2, slot2, ROW_TILE, ROW_MAJOR, WAVES, 2, FULL, cells,
                )
                inverses3 = _prefill_inverses(row_sums3)
                _finish_prefill(
                    partials, multipliers, bias, next_pre, next_post, next_comb, normalized, payload, scales,
                    gain, inverses3, rows, split_rows, first3, slot3, active3, ROW_MAJOR, WAVES, 3, FULL, cells,
                )
                _sinkhorn_waves(cells, next_comb, rows, first0, first1, first2, first3)
    elif SPLITS == 1:
        tasks = (rows + 2 * ROW_TILE - 1) // (2 * ROW_TILE)
        padded_rows = tasks * (2 * ROW_TILE)
        rms_offset = padded_rows * MIX_PAD
        hc_offset = rms_offset + padded_rows
        gain = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
        multipliers, bias = _mix_weights(scale, base)
        for task in pl.range(block, tasks, blocks):
            first = (2 * task + lane) * ROW_TILE
            if FULL or first < rows:
                if FULL:
                    active = ROW_TILE
                else:
                    active = pl.min(ROW_TILE, rows - first)
                # The prefix and short suffix must write the same NZ panel at L1 offset zero.
                inverses = _post_slab(
                    panel, previous, residual, pre, post, comb, next_residual, normalized, partials, first, active,
                    lane, 0, split_rows, rms_offset, hc_offset, ROW_TILE, 1, D, False, 0, FULL, ROW_TILE, 0,
                )
                cells = pl.create_tile([ROW_TILE * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                _finish_prefill(
                    partials, multipliers, bias, next_pre, next_post, next_comb, normalized, payload, scales,
                    gain, inverses, rows, split_rows, first, first, active, ROW_MAJOR, WAVES, 0, FULL, cells,
                )
            else:
                # The Cube consumes both panel signals even when the second lane has no output rows.
                for slab in pl.range(D // QUAD_HIDDEN_TILE):
                    pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
                    pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
                pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE2)

    elif EARLY and ROW_MAJOR and SPLITS == PREFILL_PROJECT_SPLITS:
        group = block // SPLITS * 2 + lane
        first = group * rows // DECODE_CLUSTERS
        active = (group + 1) * rows // DECODE_CLUSTERS - first
        rms_offset = FIXED_HC_ROW_LIMIT * MIX_PAD
        hc_offset = rms_offset + FIXED_HC_ROW_LIMIT
        if rows <= 384:
            _post_slab(
                panel, previous, residual, pre, post, comb, next_residual, normalized, partials,
                first, active, lane, block % SPLITS, split_rows, rms_offset, hc_offset,
                ROW_TILE, SPLITS, D // SPLITS, False, 0, False, 12, 0,
            )
        else:
            _post_slab(
                panel, previous, residual, pre, post, comb, next_residual, normalized, partials,
                first, active, lane, block % SPLITS, split_rows, rms_offset, hc_offset,
                ROW_TILE, SPLITS, D // SPLITS, False, 0, False, ROW_TILE, 0,
            )
        worker = lane * blocks + block
        pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
        pl.system.sync_set(3, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        # Active workers prefetch the gain before waiting on event 2.
        # Idle workers must also consume the event and signal their paired Cube.
        if rows <= 384:
            norm_tiles = (rows + WIDE_NORM_ROWS - 1) // WIDE_NORM_ROWS
            if worker < norm_tiles:
                _resident_norm(
                    normalized, payload, scales, norm_weight, partials, worker, norm_tiles,
                    split_rows, rms_offset, rows, WIDE_NORM_ROWS, D, SPLITS, ROW_MAJOR, True,
                    True, NORM_ROW_TILE, EARLY, 0,
                    GATE_RMS, 0,
                )
            else:
                pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                _projection_ready()
        else:
            norm_tiles = (rows + NORM_ROW_TILE - 1) // NORM_ROW_TILE
            if worker < norm_tiles:
                _resident_norm(
                    normalized, payload, scales, norm_weight, partials, worker, norm_tiles,
                    split_rows, rms_offset, rows, NORM_ROW_TILE, D, SPLITS, ROW_MAJOR, True,
                    True, NORM_ROW_TILE, EARLY, 0,
                    GATE_RMS, 0,
                )
            else:
                pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                _projection_ready()
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        if worker >= DECODE_CLUSTERS:
            idx = worker - DECODE_CLUSTERS
            out_start = idx * rows // DECODE_CLUSTERS
            out_count = (idx + 1) * rows // DECODE_CLUSTERS - out_start
            inv = _stream_inverse(partials, out_start, split_rows, hc_offset, ROW_TILE, SPLITS, 0)
            sums = _mix_projection(partials, idx * ROW_TILE, split_rows, SPLITS, 0)
            multipliers, bias = _mix_weights(scale, base)
            cells = pl.create_tile([ROW_TILE * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            _mix_coefficients_16(
                sums, multipliers, bias, next_pre, next_post, next_comb, out_start, rows, out_count, inv, cells, 1, 0, 0,
            )
    else:
        if FULL:
            padded = DECODE_PARTIAL_ROWS
        elif CLIP and EARLY and not ROW_MAJOR and SPLITS == WIDE_DECODE_SPLITS:
            padded = WIDE_DECODE_TOKENS
        elif CLIP:
            padded = (rows + 2 * ROW_TILE - 1) // (2 * ROW_TILE) * (2 * ROW_TILE)
        else:
            padded = rows
        rms_offset = padded * MIX_PAD
        hc_offset = rms_offset + padded
        if FULL or (not CLIP and SPLITS == WIDE_DECODE_SPLITS and SYNC == 2):
            # Each cluster owns one full panel and one K slice.
            first = (2 * (block // SPLITS) + lane) * ROW_TILE
            _post_slab(
                panel, previous, residual, pre, post, comb, next_residual, normalized, partials,
                first, ROW_TILE, lane, block % SPLITS, split_rows, rms_offset, hc_offset,
                ROW_TILE, SPLITS, D // SPLITS, False, 0, False, ROW_TILE,
                4 if EARLY and not ROW_MAJOR and SPLITS == WIDE_DECODE_SPLITS and SYNC == 2 else SYNC,
            )
            worker = lane * DECODE_CLUSTERS + block
        elif CLIP and EARLY and not ROW_MAJOR and SPLITS == WIDE_DECODE_SPLITS:
            group = block // SPLITS * 2 + lane
            first = group * rows // 16
            active = (group + 1) * rows // 16 - first
            _post_slab(
                panel, previous, residual, pre, post, comb, next_residual, normalized, partials,
                first, active, lane, block % SPLITS, split_rows, rms_offset, hc_offset,
                ROW_TILE, SPLITS, D // SPLITS, False, 0, False, 2 * WIDE_BAND if WIDE_BAND <= 6 else ROW_TILE, SYNC,
            )
            worker = lane * blocks + block
        else:
            _post_wave(
                panel, rows, previous, residual, pre, post, comb, next_residual, normalized, partials,
                padded, block, blocks, lane, block % SPLITS, split_rows, rms_offset, hc_offset,
                SPLITS, D // SPLITS, CLIP, SYNC,
            )
            worker = lane * blocks + block
        if SYNC == 1 and SPLITS == MHC_PROJECT_SPLITS:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        if FULL:
            # Lane 1 of every cluster observes its Cube's FIX store before the
            # global mixing barrier. Lane 0 may finish its independent stores first.
            if lane != 0:
                pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
        else:
            pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
        pl.system.sync_set(3, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        if SYNC == 2 and SPLITS == MHC_PROJECT_SPLITS:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
        if not CLIP and EARLY and not ROW_MAJOR and SPLITS == WIDE_DECODE_SPLITS and SYNC == 2:
            # For 256-token Project, distribute four hidden partitions of each 16-row
            # band across all 64 lanes. Publish the MX inputs before running Sinkhorn.
            _resident_norm(
                normalized, payload, scales, norm_weight, partials, worker, WIDE_DECODE_TOKENS // ROW_TILE,
                split_rows, rms_offset, rows, ROW_TILE, D // WIDE_DECODE_SPLITS, SPLITS, ROW_MAJOR, CLIP,
                True, ROW_TILE, EARLY, 0, GATE_RMS, SYNC,
            )
            pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
            first_mixer = DECODE_CLUSTERS * 2 - WIDE_DECODE_TOKENS // PREFILL_MIX_ROWS
            if worker >= first_mixer:
                # Finish the MX stores before reusing this lane's staging area for Sinkhorn.
                pl.system.barrier(pipe=pl.PipeType.ALL)
                band = worker - first_mixer
                _mix_full_band(
                    partials, scale, base, next_pre, next_post, next_comb, band,
                    rows, split_rows, hc_offset, SPLITS, SYNC,
                )
        elif GATE_RMS and ROW_MAJOR and EARLY and CLIP and SPLITS == WIDE_DECODE_SPLITS:
            # The four splits cover a single 256-row wave. Signal the projection
            # after packing each four-row tile, then compute mixing coefficients.
            norm_count = (rows + 3) // 4
            if worker < norm_count:
                _resident_norm(
                    normalized, payload, scales, norm_weight, partials, worker, norm_count,
                    split_rows, rms_offset, rows, 4, D, SPLITS, ROW_MAJOR, True,
                    True, NORM_ROW_TILE, EARLY, 0, GATE_RMS, SYNC,
                )
                if SYNC != 0:
                    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
                    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 2)
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
            else:
                _projection_ready()
                pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
            pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
            if worker >= DECODE_CLUSTERS * 2 - WIDE_DECODE_TOKENS // PREFILL_MIX_ROWS:
                mix_band = worker - (DECODE_CLUSTERS * 2 - WIDE_DECODE_TOKENS // PREFILL_MIX_ROWS)
                if mix_band * PREFILL_MIX_ROWS < rows:
                    inv = _stream_inverse(partials, mix_band * PREFILL_MIX_ROWS, split_rows, hc_offset, PREFILL_MIX_ROWS, SPLITS, SYNC)
                    if SYNC != 0:
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
                    sums = _mix_projection(partials, mix_band * PREFILL_MIX_ROWS, split_rows, SPLITS, SYNC)
                    multipliers, bias = _mix_weights(scale, base)
                    cells = pl.create_tile([ROW_TILE * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    _mix_coefficients_16(
                        sums, multipliers, bias, next_pre, next_post, next_comb,
                        mix_band * PREFILL_MIX_ROWS, rows, PREFILL_MIX_ROWS, inv, cells, 1, 0, SYNC,
                    )
            if SYNC != 0:
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
        elif GATE_RMS and ROW_MAJOR and EARLY and not CLIP and SPLITS == MHC_PROJECT_SPLITS:
            _resident_norm(
                normalized, payload, scales, norm_weight, partials, worker, blocks * 2,
                split_rows, rms_offset, rows, 2, D, SPLITS, ROW_MAJOR, False,
                True, NORM_ROW_TILE, EARLY, 0, GATE_RMS, SYNC,
            )
            if SYNC != 0:
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 2)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
            if worker >= DECODE_CLUSTERS:
                mix_row = (worker - DECODE_CLUSTERS) * 4
                inv = _stream_inverse(partials, mix_row, split_rows, hc_offset, NORM_ROW_TILE, SPLITS, SYNC)
                if SYNC != 0:
                    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
                _hc_sinkhorn_tile(inv, partials, scale, base, next_pre, next_post, next_comb,
                                  mix_row, 4, rows, mix_row, ROW_TILE, True, MHC_PROJECT_SPLITS, True, 0, SYNC)
            else:
                pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        elif SPLITS == MHC_PROJECT_SPLITS and (
            (FULL or (EARLY and not ROW_MAJOR)) or rows == DECODE_PARTIAL_ROWS or (CLIP and rows < DECODE_PARTIAL_ROWS)
        ):
            # A single wave has room for both jobs. Give each mixer up to four tokens
            # and assign the normalization tiles first. Idle lanes still join both barriers.
            if CLIP:
                groups = (rows + ROW_TILE - 1) // ROW_TILE
                if ROW_MAJOR:
                    norm_workers = (rows + 3) // 4
                elif rows <= DECODE_PARTIAL_ROWS - ROW_TILE:
                    norm_workers = groups * HIDDEN_PARTS
                else:
                    norm_workers = groups * (D // WAVE_NORM_HIDDEN_TILE)
            else:
                groups = DECODE_PARTIAL_ROWS // ROW_TILE
                norm_workers = WAVE_NORM_WORKERS
            if worker < norm_workers:
                if ROW_MAJOR:
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker, norm_workers,
                        split_rows, rms_offset, rows, 4, D, SPLITS, ROW_MAJOR, CLIP,
                        True, NORM_ROW_TILE, EARLY, 0,
                        GATE_RMS, SYNC,
                    )
                elif CLIP and rows <= DECODE_PARTIAL_ROWS - ROW_TILE:
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker, groups,
                        split_rows, rms_offset, rows, ROW_TILE, NORM_HIDDEN_TILE, SPLITS,
                        ROW_MAJOR, True, True, ROW_TILE, EARLY, 0,
                        GATE_RMS, SYNC,
                    )
                else:
                    _resident_norm(
                        normalized, payload, scales, norm_weight, partials, worker, groups,
                        split_rows, rms_offset, rows, ROW_TILE, WAVE_NORM_HIDDEN_TILE, SPLITS,
                        ROW_MAJOR, CLIP,
                        True, ROW_TILE, EARLY, 0,
                        GATE_RMS, SYNC,
                    )
                pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
            else:
                if EARLY:
                    _projection_ready()
                pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                first = (worker - norm_workers) * 4
                if CLIP and first >= rows:
                    pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                else:
                    if CLIP:
                        active = pl.min(4, rows - first)
                    else:
                        active = 4
                    inv = _stream_inverse(partials, first, split_rows, hc_offset, NORM_ROW_TILE, SPLITS, SYNC)
                    if SYNC == 2:
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
                    _hc_sinkhorn_tile(inv, partials, scale, base, next_pre, next_post, next_comb,
                                      first, active, rows, first, ROW_TILE, True, MHC_PROJECT_SPLITS, not CLIP, 0, SYNC)
        else:
            if WIDE_BAND != 5 and WIDE_BAND != 6:
                pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
            _wave_epilogue(
                normalized, payload, scales, norm_weight, partials, scale, base, next_pre, next_post, next_comb,
                worker, blocks, rows, split_rows, rms_offset, hc_offset, SPLITS, ROW_MAJOR, CLIP, EARLY, WIDE_BAND,
                GATE_RMS, SYNC,
            )
        if FULL:
            if lane == 0:
                pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.AIV)
def _mega_mhc_wave_vector(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr, SPLITS: pl.constexpr,
    CLIP: pl.constexpr, WAVES: pl.constexpr, FULL: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    if FULL:
        rows = DECODE_PARTIAL_ROWS
    else:
        rows = pl.tensor.dim(previous, 0)
    panel = _post_panel(SPLITS, WAVES)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_wave_vector_body(
        panel, rows, previous, residual, pre, post, comb, scale, base, norm_weight, partials, next_residual, next_pre,
        next_post, next_comb, payload, normalized, scales, ROW_MAJOR, SPLITS, CLIP, WAVES,
        False, FULL, 0,
        False, 2 if FULL or SPLITS == WIDE_DECODE_SPLITS else 0,
    )
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mega_mhc_short_group(
    rows: pl.Scalar[pl.INDEX], lane_rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, POST_ROWS: pl.constexpr, ROW_MAJOR: pl.constexpr,
    PREFILL_CAPABLE: pl.constexpr,
):
    """Assign one short Post and projection task to each cluster."""
    partials = _mega_mhc_panel_cube(rows, function, partials, False, SPLITS, HIDDEN_TILE, 1)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_short_vector(
        lane_rows, previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
        SPLITS, HIDDEN_TILE, POST_ROWS, ROW_MAJOR, PREFILL_CAPABLE,
    )
    return partials, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mega_mhc_wave_group(
    rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr, SPLITS: pl.constexpr, FULL: pl.constexpr,
):
    """Project a sequence of 32-token groups and finish their outputs on the vector lanes."""
    partials = _mega_mhc_panel_cube(rows, function, partials, True, SPLITS, D // SPLITS, 1)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_wave_vector(
        previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, SPLITS, False, 1, FULL,
    )
    return partials, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mega_mhc_prefill_group(
    padded: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.InOut[pl.Tensor], next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    ROW_MAJOR: pl.constexpr, SPLITS: pl.constexpr, WAVES: pl.constexpr,
):
    """Pad the Cube projection and clip vector stores to the active prefill rows."""
    # Only prefill needs the starting column of a suffix. Keep it out of the decode task arguments.
    partials = _mega_mhc_panel_cube(padded, function, partials, True, SPLITS, D // SPLITS, WAVES)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_wave_vector(
        previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
        ROW_MAJOR, SPLITS, True, WAVES, False,
    )
    return partials, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.inline(auto_scope=False)
def _prefill_full_waves(
    previous: pl.Tensor, residual_flat: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    function: pl.Tensor, scale_row: pl.Tensor, base_row: pl.Tensor, norm_weight: pl.Tensor,
    next_flat: pl.Tensor, next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    payload: pl.Tensor, normalized: pl.Tensor, scales: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], clusters: pl.Scalar[pl.INT32],
    padded: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    ROW_MAJOR: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Share a slab of projection weights across full prefill waves."""
    # Pair a full wave with a final wave of 513 to 1,024 rows. Pad the
    # projection workspace only.
    lane_padded_rows = (rows + ROW_TILE - 1) // ROW_TILE * ROW_TILE
    pair_rows = 2 * PREFILL_FULL_WAVE_TOKENS
    remainder = rows % pair_rows
    if remainder > PREFILL_FULL_WAVE_TOKENS + PREFILL_WAVE_TOKENS:
        paired_rows = rows + pair_rows - remainder
    else:
        paired_rows = lane_padded_rows
    prefill_partials = pl.create_tensor([pl.max(split_rows, paired_rows), MIX_PAD], dtype=pl.FP32)
    # A prefetched lane needs at least one row in its final four-row band.
    four_rows = (rows + PREFILL_NORM_ROWS - 1) // PREFILL_NORM_ROWS * PREFILL_NORM_ROWS
    if four_rows % (4 * PREFILL_FULL_WAVE_TOKENS) == 0:
        with pl.spmd(clusters, name_hint="mega_mhc_prefill_four", sync_start=True) as ready:
            _mega_mhc_prefill_group(
                padded,
                previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                prefill_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
                ROW_MAJOR, 1, 4,
            )
    elif paired_rows % pair_rows == 0:
        with pl.spmd(clusters, name_hint="mega_mhc_prefill_two", sync_start=True) as ready:
            _mega_mhc_prefill_group(
                paired_rows,
                previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                prefill_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
                ROW_MAJOR, 1, 2,
            )
    else:
        with pl.spmd(clusters, name_hint="mega_mhc_prefill", sync_start=True) as ready:
            _mega_mhc_prefill_group(
                padded,
                previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                prefill_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
                ROW_MAJOR, 1, 1,
            )
    return ready


@pl.jit.inline(auto_scope=False)
def _launch_short(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_flat: pl.Tensor, next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    payload: pl.Tensor, normalized: pl.Tensor, scales: pl.Tensor,
    SPLITS: pl.constexpr, LANE_ROWS: pl.constexpr, ROW_MAJOR: pl.constexpr, CLIP: pl.constexpr,
    NAME: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Assign one projection panel per cluster, with a fixed statistics stride per split."""
    rows = pl.tensor.dim(previous, 0)
    clusters = pl.system.available_cluster_count()
    if SPLITS == SMALL_K_SPLITS:
        groups = DECODE_CLUSTERS // SMALL_K_SPLITS
    else:
        groups = (rows + 2 * LANE_ROWS - 1) // (2 * LANE_ROWS)
    short_partials = pl.create_tensor(
        [SPLITS * (groups * 2 * ROW_TILE + 2 * STATS_TOKEN_STRIDE // MIX_PAD), MIX_PAD], dtype=pl.FP32,
    )
    with pl.spmd(clusters, name_hint=NAME, sync_start=True) as ready:
        _mega_mhc_short_group(
            rows, LANE_ROWS,
            previous, residual, pre, post, comb, function, scale, base, norm_weight, short_partials,
            next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            SPLITS, D // SPLITS, LANE_ROWS, ROW_MAJOR, CLIP,
        )
    return ready


@pl.jit.inline(auto_scope=False)
def _mega_mhc_impl(
    previous: pl.Tensor, residual: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre_mix: pl.Out[pl.Tensor], next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr,
    PREFILL_CAPABLE: pl.constexpr, split_limit: pl.Scalar[pl.INDEX],
) -> pl.Scalar[pl.TASK_ID]:
    """Select a synchronized MIX task for the active rows and available clusters."""
    rows = pl.tensor.dim(previous, 0)
    clusters = pl.system.available_cluster_count()
    capacity = pl.tensor.dim(residual, 0)
    residual_flat = pl.reshape(residual, [capacity, HC_DIM])
    next_flat = pl.reshape(next_residual, [capacity, HC_DIM])
    pre = pl.reshape(pre_mix, [capacity, HC_MULT])
    post = pl.reshape(post_mix, [capacity, HC_MULT])
    comb = pl.reshape(residual_mix, [capacity, HC_MULT * HC_MULT])
    next_pre = pl.reshape(next_pre_mix, [capacity, HC_MULT])
    next_post = pl.reshape(next_post_mix, [capacity, HC_MULT])
    next_comb = pl.reshape(next_residual_mix, [capacity, HC_MULT * HC_MULT])
    scale_row = pl.reshape(scale, [1, 3])
    base_row = pl.reshape(base, [1, MIX_HC])
    # The 32-cluster schedules share the same two-lane Post and Cube projection.
    if not PREFILL_CAPABLE and rows == SMALL_DECODE_TOKENS // 2 and clusters == DECODE_CLUSTERS:
        ready = _launch_short(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            SMALL_K_SPLITS, ROW_TILE // 4, ROW_MAJOR, False, "mega_mhc_short_4",
        )
    elif rows == SMALL_DECODE_TOKENS and clusters == DECODE_CLUSTERS:
        ready = _launch_short(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            SMALL_K_SPLITS, ROW_TILE // 2, ROW_MAJOR, False, "mega_mhc_short_8",
        )
    elif (
        (rows == MEDIUM_DECODE_TOKENS or (PREFILL_CAPABLE and rows > 0 and rows < MEDIUM_DECODE_TOKENS))
        and clusters == DECODE_CLUSTERS
    ):
        ready = _launch_short(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            SMALL_K_SPLITS, ROW_TILE, ROW_MAJOR, PREFILL_CAPABLE, "mega_mhc_short_16",
        )
    elif (
        rows > 0 and rows < MEDIUM_DECODE_TOKENS
        and clusters == DECODE_CLUSTERS
    ):
        ready = _launch_short(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            SMALL_K_SPLITS, ROW_TILE, ROW_MAJOR, True, "mega_mhc_short_tail",
        )
    elif rows == DECODE_TOKENS and clusters == DECODE_CLUSTERS:
        ready = _launch_short(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            MHC_PROJECT_SPLITS, DECODE_LANE_ROWS, ROW_MAJOR, False, "mega_mhc_single_wave",
        )
    else:
        # Each split holds its projection, two rows of square sums and padding for the final vector load.
        padded = (rows + 2 * ROW_TILE - 1) // (2 * ROW_TILE) * (2 * ROW_TILE)
        split_rows = padded + 3 * padded // MIX_PAD
        # A full-width task owns its tokens. Its grid stride supports any cluster count.
        if clusters != DECODE_CLUSTERS:
            local_partials = pl.create_tensor([split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_local", sync_start=True) as ready:
                _mega_mhc_prefill_group(
                    padded,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    local_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
                    ROW_MAJOR, 1, 1,
                )
        # Keep both inverse norms local when the wave uses the full hidden dimension.
        elif (PREFILL_CAPABLE or not ROW_MAJOR) and rows > split_limit:
            ready = _prefill_full_waves(
                previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
                rows, clusters, padded, split_rows, ROW_MAJOR,
            )
        elif (PREFILL_CAPABLE or not ROW_MAJOR) and 3 * PREFILL_WAVE_TOKENS // 4 < rows and rows <= PREFILL_WAVE_TOKENS:
            # A two-way K split covers 385 to 512 rows in one pass on 32 clusters.
            pair_partials = pl.create_tensor([PREFILL_PROJECT_SPLITS * split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_prefill_pair", sync_start=True) as ready:
                _mega_mhc_prefill_group(
                    padded,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    pair_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
                    ROW_MAJOR, PREFILL_PROJECT_SPLITS, 1,
                )
        elif rows == DECODE_PARTIAL_ROWS:
            full_partials = pl.create_tensor([MHC_PROJECT_SPLITS * split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_full", sync_start=True) as ready:
                _mega_mhc_wave_group(
                    rows,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    full_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, MHC_PROJECT_SPLITS, True,
                )
        elif rows == WIDE_DECODE_TOKENS:
            wide_partials = pl.create_tensor([WIDE_DECODE_SPLITS * split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_wide", sync_start=True) as ready:
                _mega_mhc_wave_group(
                    rows, previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    wide_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
                    ROW_MAJOR, WIDE_DECODE_SPLITS, False,
                )
        elif DECODE_PARTIAL_ROWS < rows and rows < WIDE_DECODE_TOKENS:
            # At most eight 32-row panels use one pass over four K splits.
            # Cube consumes padded rows and vector stores use the live row count.
            tail_partials = pl.create_tensor([WIDE_DECODE_SPLITS * split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_wide_tail", sync_start=True) as ready:
                _mega_mhc_prefill_group(
                    padded,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    tail_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, WIDE_DECODE_SPLITS, 1,
                )
        elif (
            rows < DECODE_PARTIAL_ROWS or rows % WAVE_ALIGNMENT != 0
            or ((PREFILL_CAPABLE or not ROW_MAJOR) and rows % DECODE_PARTIAL_ROWS != 0)
        ):
            clipped_partials = pl.create_tensor([MHC_PROJECT_SPLITS * split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_clipped", sync_start=True) as ready:
                _mega_mhc_prefill_group(
                    padded,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    clipped_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
                    ROW_MAJOR, MHC_PROJECT_SPLITS, 1,
                )
        else:
            wave_partials = pl.create_tensor([MHC_PROJECT_SPLITS * split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_waves", sync_start=True) as ready:
                _mega_mhc_wave_group(
                    rows,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    wave_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, MHC_PROJECT_SPLITS, False,
                )
    return ready


@pl.jit.inline(auto_scope=False)
def _prefill_prefix(rows: pl.Scalar[pl.INDEX]):
    """Keep full waves local when a separate suffix saves enough work."""
    tail = rows % PREFILL_FULL_WAVE_TOKENS
    # A separate launch lets the 1,024-row prefix waves keep both inverse norms local.
    if (
        rows >= PREFILL_FULL_WAVE_TOKENS and tail <= PREFILL_WAVE_TOKENS
        and pl.system.available_cluster_count() == DECODE_CLUSTERS
    ):
        prefix = rows - tail
    else:
        prefix = rows
    return prefix


@pl.jit.incore(level=pl.Level.AIC)
def _prefix_tail_cube(
    prefix: pl.Scalar[pl.INDEX], function: pl.Tensor,
    partials: pl.Out[pl.Tensor], tail_stats: pl.Out[pl.Tensor], WAVES: pl.constexpr,
):
    mini: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
        [32, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
    )
    tail_stats = _mega_mhc_panel_cube_body(
        mini, prefix, function, tail_stats, False, SMALL_K_SPLITS, QUAD_HIDDEN_TILE, 1,
    )
    if WAVES == 1:
        partials = _mega_mhc_panel_cube_body(mini, prefix, function, partials, True, 1, D, 1)
    else:
        panel: pl.Tile[[64, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
            [64, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
        )
        partials = _mega_mhc_panel_cube_body(panel, prefix, function, partials, True, 1, D, WAVES)
    return partials, tail_stats


@pl.jit.incore(level=pl.Level.AIV)
def _prefix_tail_vector(
    prefix: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.Tensor, tail_stats: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr, WAVES: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    tail = pl.tensor.dim(previous, 0) - prefix
    # Both stages use the same Cube allocation. Declare their views here so
    # the compiler can track the handoff from the tail to the full waves.
    tail_panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE * 2], pl.BF16, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
        [32, HC_MULT * QUAD_HIDDEN_TILE * 2], dtype=pl.BF16, target_memory=pl.Mem.Mat,
    )
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_short_vector_body(
        tail_panel, tail, ROW_TILE, previous, residual, pre, post, comb, scale, base, norm_weight, tail_stats,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales, SMALL_K_SPLITS, QUAD_HIDDEN_TILE, ROW_TILE, ROW_MAJOR, True, False, prefix, 0,
    )
    if WAVES == 1:
        panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
            [32, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
        )
    else:
        panel: pl.Tile[[64, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
            [64, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
        )
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_wave_vector_body(
        panel, prefix, previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, 1, True, WAVES, False, True, 0,
        False, 0,
    )
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _prefix_tail_group(
    prefix: pl.Scalar[pl.INDEX], function: pl.Tensor,
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    partials: pl.InOut[pl.Tensor], tail_stats: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr, WAVES: pl.constexpr,
):
    partials, tail_stats = _prefix_tail_cube(prefix, function, partials, tail_stats, WAVES)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _prefix_tail_vector(
        prefix, previous, residual, pre, post, comb,
        scale, base, norm_weight, partials, tail_stats,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, WAVES,
    )
    return partials, tail_stats, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.inline(auto_scope=False)
def _launch_prefill_tail(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor, post_mix: pl.Tensor,
    residual_mix: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor], next_post_mix: pl.Out[pl.Tensor],
    next_residual_mix: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], prefix: pl.Scalar[pl.INDEX], ROW_MAJOR: pl.constexpr, WAVES: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    capacity = pl.tensor.dim(residual, 0)
    inputs_flat = pl.reshape(residual, [capacity, HC_DIM])
    next_flat = pl.reshape(next_residual, [capacity, HC_DIM])
    pre = pl.reshape(pre_mix, [capacity, HC_MULT])
    post = pl.reshape(post_mix, [capacity, HC_MULT])
    comb = pl.reshape(residual_mix, [capacity, HC_MULT * HC_MULT])
    next_pre = pl.reshape(next_pre_mix, [capacity, HC_MULT])
    next_post = pl.reshape(next_post_mix, [capacity, HC_MULT])
    next_comb = pl.reshape(next_residual_mix, [capacity, HC_MULT * HC_MULT])
    scale_row = pl.reshape(scale, [1, 3])
    base_row = pl.reshape(base, [1, MIX_HC])
    prefix_stats = pl.create_tensor([prefix, MIX_PAD], dtype=pl.FP32)
    tail_stats = pl.create_tensor(
        [SMALL_K_SPLITS * (4 * ROW_TILE + 2 * STATS_TOKEN_STRIDE // MIX_PAD), MIX_PAD], dtype=pl.FP32,
    )
    with pl.spmd(DECODE_CLUSTERS, name_hint="mega_mhc_with_tail", sync_start=True) as ready:
        _prefix_tail_group(
            prefix, function, previous, inputs_flat, pre, post, comb,
            scale_row, base_row, norm_weight, prefix_stats, tail_stats,
            next_flat, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, WAVES,
        )
    return ready


@pl.jit.inline(auto_scope=False)
def mega_mhc(
    previous: pl.Tensor, residual: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre_mix: pl.Out[pl.Tensor], next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
) -> pl.Scalar[pl.TASK_ID]:
    """Publish lazy HC state, BF16 normalization and MXFP8 activations, returning the producer task."""
    rows = pl.tensor.dim(previous, 0)
    tail = rows % PREFILL_FULL_WAVE_TOKENS
    prefix = rows - tail
    # A short final band shares its producer task with the complete waves.
    # Consumers can use the returned task ID for the entire output.
    if (
        prefix > 0 and tail > 0 and tail <= MEDIUM_DECODE_TOKENS
        and pl.system.available_cluster_count() == DECODE_CLUSTERS
    ):
        if prefix % (4 * PREFILL_FULL_WAVE_TOKENS) == 0:
            ready = _launch_prefill_tail(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, payload, scales,
                prefix, False, 4,
            )
        else:
            ready = _launch_prefill_tail(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, payload, scales,
                prefix, False, 1,
            )
    else:
        ready = _mega_mhc_impl(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, payload, scales,
            False, False, PREFILL_SPLIT_LIMIT,
        )
    return ready


MHC_SOURCE = Path(__file__).parent / "kernels" / "mhc.cpp"
_CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
MHC_INCLUDES = tuple(dict.fromkeys(
    path.resolve()
    for path in (
        MHC_SOURCE.parent,
        _CANN / "asc",
        _CANN / "asc/include",
        _CANN / "asc/include/basic_api",
        _CANN / "include",
    )
    if path.is_dir()
))


# Standalone HC accepts dynamic lengths up to 8K. The full Prefill entry
# specializes MOE_TOKENS to its aligned local capacity before importing HC.
MHC_REPLAY_SOURCE = materialize_kernel_source(
    f'#define MHC_REPLAY\n#define MHC_REPLAY_ROWS {max(MOE_TOKENS, 8192)}\n#include "mhc.cpp"\n', MHC_SOURCE,
)


@pl.jit.extern(
    core_type="mixed", aic_source=MHC_REPLAY_SOURCE, aiv_source=MHC_REPLAY_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _mega_mhc_replay(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, replay_rows: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], kv_hidden: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], q_hidden: pl.Out[pl.Tensor],
    encoder_active: pl.Scalar[pl.INT32], decoder_active: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.inline(auto_scope=False)
def mega_mhc_replay(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, replay_rows: pl.Tensor,
    encoder_active: pl.Scalar[pl.INT32], decoder_active: pl.Scalar[pl.INT32],
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    q_hidden: pl.Out[pl.Tensor], kv_hidden: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    """Publish all CP1 KV inputs and compact BF16/MXFP8 queries and HC state at layer 20."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mega_mhc_replay"):
        _mega_mhc_replay(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            replay_rows, next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            payload, kv_hidden, workspace, scales, q_hidden, encoder_active, decoder_active,
        )


@pl.jit.inline(auto_scope=False)
def mega_mhc_moe(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], moe_workspace: pl.InOut[pl.Tensor],
    payload_offset: pl.constexpr, scale_offset: pl.constexpr,
):
    """Write row-major MXFP8 directly into the symmetric MegaMoE input window."""
    payload_bytes = moe_workspace[payload_offset:]
    scale_bytes = moe_workspace[scale_offset:]
    if (scale_offset - payload_offset) >= PREFILL_MIN_WINDOW_ROWS * D:
        rows = pl.tensor.dim(previous, 0)
        prefix = _prefill_prefix(rows)
        if (
            prefix > 0 and prefix % (4 * PREFILL_FULL_WAVE_TOKENS) == 0
            and prefix < rows and rows - prefix <= MEDIUM_DECODE_TOKENS
            and pl.system.available_cluster_count() == DECODE_CLUSTERS
        ):
            _launch_prefill_tail(
                previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
                next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, payload_bytes, scale_bytes, prefix, True, 4,
            )
        else:
            # Reuse weights across groups of four waves. Run the remainder
            # separately when the last wave leaves at least one vector lane idle.
            group_rows = 4 * PREFILL_FULL_WAVE_TOKENS
            tail = rows % PREFILL_FULL_WAVE_TOKENS
            if (
                rows > group_rows and PREFILL_WAVE_TOKENS < tail
                and tail <= PREFILL_FULL_WAVE_TOKENS - ROW_TILE
                and pl.system.available_cluster_count() == DECODE_CLUSTERS
            ):
                step = rows // group_rows * group_rows
                # Preserve the original full-width reduction for 513 to 682 remaining rows.
                split_limit = PREFILL_WAVE_TOKENS
            else:
                step = pl.max(1, _prefill_prefix(rows))
                split_limit = PREFILL_SPLIT_LIMIT
            # Give scratch statistics and every output view the same active row count.
            for first in pl.range(0, pl.max(1, rows), step):
                end = pl.min(rows, first + step)
                _mega_mhc_impl(
                    previous[first:end], residual[first:end], pre_mix[first:end], post_mix[first:end],
                    residual_mix[first:end], function, scale, base, norm_weight,
                    next_residual[first:end], next_pre_mix[first:end], next_post_mix[first:end],
                    next_residual_mix[first:end], normalized[first:end],
                    payload_bytes[first * D:], scale_bytes[first * HC_MX_SCALE_GROUPS:], True, True, split_limit,
                )
    else:
        _mega_mhc_impl(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, payload_bytes, scale_bytes,
            True, False, PREFILL_SPLIT_LIMIT,
        )


@pl.jit.inline(auto_scope=False)
def _mhc_decode_vectors(
    rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    next_residual: pl.Tensor, next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    payload: pl.Tensor, normalized: pl.Tensor, scales: pl.Tensor,
    splits: pl.constexpr, lane_rows: pl.constexpr, clip: pl.constexpr, row_major: pl.constexpr,
    ONE_TILE: pl.constexpr,
    WIDE_BAND: pl.constexpr, SYNC: pl.constexpr,
):
    """Publish the activation after both lanes of every producer have finished their stores."""
    if lane_rows > 0:
        panel = _post_panel(splits, 1)
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_short_vector_body(
            panel, rows, lane_rows, previous, residual, pre, post, comb, scale, base, norm_weight, partials,
            next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
            splits if lane_rows > 0 else SMALL_K_SPLITS, D // splits if lane_rows > 0 else QUAD_HIDDEN_TILE,
            lane_rows if lane_rows > 0 else ROW_TILE, row_major, clip, True, 0, SYNC,
        )
    else:
        panel = _post_panel(splits, 1)
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_wave_vector_body(
            panel, rows, previous, residual, pre, post, comb, scale, base, norm_weight, partials,
            next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
            row_major, splits if lane_rows == 0 else MHC_PROJECT_SPLITS, clip, 1, not clip or ONE_TILE or splits == WIDE_DECODE_SPLITS or (row_major and splits == PREFILL_PROJECT_SPLITS),
            not clip and splits == MHC_PROJECT_SPLITS and row_major, WIDE_BAND,
            row_major, SYNC,
        )
    # A clipped, full-height split publishes inside the normalizer only
    # when every lane has at most one tile or explicitly signals that it is idle.
    if clip and not ONE_TILE and (
        (not row_major and splits != WIDE_DECODE_SPLITS)
        or (lane_rows == 0 and splits != WIDE_DECODE_SPLITS and splits != PREFILL_PROJECT_SPLITS)
    ):
        _projection_ready()
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


def _mhc_gate_splits(experts: int, topk: int, capacity: int) -> int:
    """Use the split projection for aligned target and draft expert panels."""
    if capacity % 16:
        return 1
    if (topk == 6 and experts in (48, 96, 192, 384)) or (topk == 3 and experts == 128):
        return MEGA_GATE_MAX_SPLITS
    return 1


@pl.jit.incore(level=pl.Level.AIC)
def _mhc_gate_cube(
    rows: pl.Scalar[pl.INDEX], function: pl.Tensor, x: pl.Tensor, weight: pl.Tensor,
    partials: pl.Out[pl.Tensor], logits: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INDEX], experts: pl.constexpr,
    splits: pl.constexpr, lane_rows: pl.constexpr, tile_rows: pl.constexpr, gate_splits: pl.constexpr,
    n_tile: pl.constexpr, piped: pl.constexpr, gate_k: pl.constexpr, transfer_k: pl.constexpr,
):
    panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
        [32, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
    )
    if splits == PREFILL_PROJECT_SPLITS:
        cube_rows = FIXED_HC_ROW_LIMIT
    else:
        cube_rows = rows
    partials = _mega_mhc_panel_cube_body(panel, cube_rows, function, partials, lane_rows == 0, splits, D // splits, 1)

    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    n_blocks = (experts + n_tile - 1) // n_tile
    k_tile = D // gate_splits
    if piped:
        # Each 128-row wave uses a barrier across all clusters. An empty
        # second half must join it, including when only one row is live.
        count = (active + 127) // 128 * blocks
    else:
        count = (active + tile_rows - 1) // tile_rows * n_blocks * gate_splits
    if gate_splits == MEGA_GATE_MAX_SPLITS:
        # All row waves reuse this weight panel. Fetch it while the vector
        # cores are still computing the normalized input for the projection.
        split = block % gate_splits
        column = block // gate_splits % n_blocks * n_tile
        width = pl.min(n_tile, experts - column)
        resident: pl.Tile[[n_tile, 640], pl.BF16, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.load(
            weight, [column, split * k_tile], [n_tile, 640], valid_shape=[width, 640],
            target_memory=pl.Mem.Mat,
        )
        w = pl.tile.transpose_view(pl.set_validshape(resident, n_tile, k_tile))
        pl.system.wait_intra_block(12, pipe=pl.PipeType.MTE2)
        pl.system.wait_intra_block(28, pipe=pl.PipeType.MTE2)
        pl.system.sync_set(11, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
        pl.system.sync_wait(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
        # Stride by complete sets of N tiles so that an odd final block
        # reuses the resident weights for each M tile.
        stride = blocks // (n_blocks * gate_splits) * (n_blocks * gate_splits)
        if block < stride:
            for task in pl.range(block, count, stride):
                row = task // (n_blocks * gate_splits) * tile_rows
                if row < active:
                    live = pl.min(tile_rows, active - row)
                    acc = pl.create_tile([tile_rows, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    for depth in pl.pipeline(0, 640, transfer_k, stage=2):
                        data = pl.load(
                            x, [row, split * k_tile + depth], [tile_rows, transfer_k],
                            valid_shape=[live, transfer_k], target_memory=pl.Mem.Mat,
                        )
                        a = pl.set_validshape(data, tile_rows, transfer_k)
                        for k in pl.pipeline(0, transfer_k, gate_k, stage=2):
                            left = pl.tile.extract(a, 0, k, [tile_rows, gate_k], target_memory=pl.Mem.Left)
                            right = pl.tile.extract(w, depth + k, 0, [gate_k, n_tile], target_memory=pl.Mem.Right)
                            acc = pl.tile.matmul_acc(acc, left, right, init_cond=depth + k == 0)
                    pl.store(pl.set_validshape(acc, live, width), [row, split * experts + column], logits)
                if piped:
                    pl.system.sync_set(9, pipe=pl.PipeType.FIX, ffts_mode=0, core_type=pl.KernelType.AIC)
                    pl.system.sync_wait(9, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
                    pl.system.set_intra_block(pl.cast(8 + row // 128, pl.INT32), pipe=pl.PipeType.FIX)
                    pl.system.set_intra_block(pl.cast(24 + row // 128, pl.INT32), pipe=pl.PipeType.FIX)
    elif n_tile == 16:
        if block < count:
            tight_split = block % gate_splits
            tight_column = block // gate_splits % n_blocks * n_tile
            tight_width = pl.min(n_tile, experts - tight_column)
            tight_resident: pl.Tile[[n_tile, 5120], pl.BF16, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.load(
                weight, [tight_column, tight_split * k_tile], [n_tile, 5120], valid_shape=[tight_width, 5120],
                target_memory=pl.Mem.Mat,
            )
            tight_w = pl.tile.transpose_view(pl.set_validshape(tight_resident, n_tile, k_tile))
            pl.system.wait_intra_block(12, pipe=pl.PipeType.MTE2)
            pl.system.wait_intra_block(28, pipe=pl.PipeType.MTE2)
            pl.system.sync_set(11, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
            pl.system.sync_wait(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            # Stride by complete sets of N tiles so that an odd final block
            # reuses the tight_resident weights for each M tile.
            tight_stride = blocks // (n_blocks * gate_splits) * (n_blocks * gate_splits)
            if block < tight_stride:
                for tight_task in pl.range(block, count, tight_stride):
                    tight_row = tight_task // (n_blocks * gate_splits) * tile_rows
                    tight_live = pl.min(tile_rows, active - tight_row)
                    tight_acc = pl.create_tile([tile_rows, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    tight_data = pl.load(
                        x, [tight_row, tight_split * k_tile], [tile_rows, 5120],
                        valid_shape=[tight_live, 5120], target_memory=pl.Mem.Mat,
                    )
                    tight_a = pl.set_validshape(tight_data, tile_rows, 5120)
                    for k in pl.pipeline(0, 5120, 640, stage=2):
                        tight_left = pl.tile.extract(tight_a, 0, k, [tile_rows, 640], target_memory=pl.Mem.Left)
                        tight_right = pl.tile.extract(tight_w, k, 0, [640, n_tile], target_memory=pl.Mem.Right)
                        tight_acc = pl.tile.matmul_acc(tight_acc, tight_left, tight_right, init_cond=k == 0)
                    pl.store(pl.set_validshape(tight_acc, tight_live, tight_width), [tight_row, tight_split * experts + tight_column], logits)
        else:
            pl.system.wait_intra_block(12, pipe=pl.PipeType.MTE2)
            pl.system.wait_intra_block(28, pipe=pl.PipeType.MTE2)
            pl.system.sync_set(11, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
            pl.system.sync_wait(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    else:
        pl.system.wait_intra_block(12, pipe=pl.PipeType.MTE2)
        pl.system.wait_intra_block(28, pipe=pl.PipeType.MTE2)
        pl.system.sync_set(11, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
        pl.system.sync_wait(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
        for task in pl.range(block, count, blocks):
            split = task % gate_splits
            row = task // (n_blocks * gate_splits) * tile_rows
            column = task // gate_splits % n_blocks * n_tile
            live = pl.min(tile_rows, active - row)
            width = pl.min(n_tile, experts - column)
            acc = pl.create_tile([tile_rows, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for k in pl.pipeline(0, k_tile, GATE_K_TILE, stage=3):
                offset = split * k_tile + k
                w = pl.load(
                    weight, [column, offset], [n_tile, GATE_K_TILE],
                    valid_shape=[width, GATE_K_TILE], target_memory=pl.Mem.Mat,
                )
                a = pl.load(
                    x, [row, offset], [tile_rows, GATE_K_TILE],
                    valid_shape=[live, GATE_K_TILE], target_memory=pl.Mem.Mat,
                )
                # Make the accumulator pitch independent of the last M/N
                # tail. Only the bounded store publishes its live rectangle.
                b = pl.tile.transpose_view(pl.set_validshape(w, n_tile, GATE_K_TILE))
                a = pl.set_validshape(a, tile_rows, GATE_K_TILE)
                left = pl.tile.extract(a, 0, 0, [tile_rows, GATE_K_TILE], target_memory=pl.Mem.Left)
                right = pl.tile.extract(b, 0, 0, [GATE_K_TILE, n_tile], target_memory=pl.Mem.Right)
                acc = pl.tile.matmul_acc(acc, left, right, init_cond=k == 0)
            pl.store(pl.set_validshape(acc, live, width), [row, split * experts + column], logits)
    if not piped:
        pl.system.sync_set(9, pipe=pl.PipeType.FIX, ffts_mode=0, core_type=pl.KernelType.AIC)
        pl.system.sync_wait(9, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(9, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(25, pipe=pl.PipeType.FIX)
    return partials, logits


@pl.jit.incore(level=pl.Level.AIV)
def _mhc_gate_vector(
    rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    logits: pl.Tensor, bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INDEX], start: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    experts: pl.constexpr, capacity: pl.constexpr, splits: pl.constexpr, lane_rows: pl.constexpr,
    clip: pl.constexpr, gate_splits: pl.constexpr,
    rank: pl.Scalar[pl.INT32], peers: pl.constexpr, balanced_slots: pl.constexpr, topk: pl.constexpr,
    shared_bias: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mhc_decode_vectors(
        rows, previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
        splits, lane_rows, clip, True, False, 0,
        2 if (
            lane_rows > 0 and (experts == 384 or experts == 48)
            and gate_splits == MEGA_GATE_MAX_SPLITS and topk == 6
        ) else 1 if (
            ((splits == MHC_PROJECT_SPLITS and not clip) or (splits == WIDE_DECODE_SPLITS and clip))
            and lane_rows == 0 and (experts == 384 or experts == 48)
            and gate_splits == MEGA_GATE_MAX_SPLITS and topk == 6
        ) else 0,
    )
    if lane_rows > 0 and (experts == 384 or experts == 48) and gate_splits == MEGA_GATE_MAX_SPLITS and topk == 6:
        pl.system.barrier(pipe=pl.PipeType.ALL)
    indices, weights = gate_route_rows(
        logits, bias, l2p, rc, indices, weights, active, start, seed,
        experts, capacity, (experts + 63) // 64 * 64, gate_splits,
        1 if (lane_rows > 0 and lane_rows <= ROW_TILE // 2) or (
            splits == SMALL_K_SPLITS and (experts == 384 or experts == 48)
        ) else 2 if splits == MHC_PROJECT_SPLITS or (
            (splits == WIDE_DECODE_SPLITS or splits == PREFILL_PROJECT_SPLITS) and experts == 384
        ) else 4,
        TOPK_PAD, 3, rank, peers, balanced_slots, topk, _BALANCED if balanced_slots else _REPLICA,
        shared_bias, True, 128 if (splits == WIDE_DECODE_SPLITS or splits == PREFILL_PROJECT_SPLITS)
        and experts == 384 and gate_splits == MEGA_GATE_MAX_SPLITS else 0,
        (lane_rows > 0 or (splits == MHC_PROJECT_SPLITS and not clip) or (splits == WIDE_DECODE_SPLITS and clip))
        and (experts == 384 or experts == 48)
        and gate_splits == MEGA_GATE_MAX_SPLITS and topk == 6,
    )
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales, indices, weights


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mhc_gate_group(
    rows: pl.Scalar[pl.INDEX], previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor,
    post: pl.Tensor, comb: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    norm_weight: pl.Tensor, gate_weight: pl.Tensor, bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor,
    partials: pl.InOut[pl.Tensor], logits: pl.InOut[pl.Tensor], normalized: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INDEX], start: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    experts: pl.constexpr, capacity: pl.constexpr, splits: pl.constexpr, lane_rows: pl.constexpr,
    clip: pl.constexpr, m_tile: pl.constexpr, gate_splits: pl.constexpr,
    rank: pl.Scalar[pl.INT32], peers: pl.constexpr, balanced_slots: pl.constexpr, topk: pl.constexpr,
    shared_bias: pl.constexpr,
):
    partials, logits = _mhc_gate_cube(
        (rows + 2 * ROW_TILE - 1) // (2 * ROW_TILE) * (2 * ROW_TILE), function, normalized, gate_weight, partials, logits, active,
        experts, splits, lane_rows,
        64 if experts == 384 and gate_splits == MEGA_GATE_MAX_SPLITS and (
            splits == WIDE_DECODE_SPLITS or splits == PREFILL_PROJECT_SPLITS
        ) else 16 if gate_splits == 1 and experts <= 48 else (
            16 if m_tile <= 64 else 32 if splits != WIDE_DECODE_SPLITS else 64
        ) if experts <= 48 else 64 if (
            experts == 128 and gate_splits == MEGA_GATE_MAX_SPLITS and splits == MHC_PROJECT_SPLITS and lane_rows == 0
        ) else m_tile,
        gate_splits,
        192 if experts == 384 and gate_splits == MEGA_GATE_MAX_SPLITS and (
            splits == WIDE_DECODE_SPLITS or splits == PREFILL_PROJECT_SPLITS
        ) else 16 if gate_splits == 1 and experts <= 48 else 64 if (
            experts == 128 and gate_splits == MEGA_GATE_MAX_SPLITS and splits == MHC_PROJECT_SPLITS and lane_rows == 0
        ) else 32 if experts == 128 else 96 if experts > 48 else 48 if experts > 16 else 16,
        experts == 384 and gate_splits == MEGA_GATE_MAX_SPLITS and (
            splits == WIDE_DECODE_SPLITS or splits == PREFILL_PROJECT_SPLITS
        ),
        80 if experts == 384 or experts == 48 else 128,
        320 if experts == 48 else 640,
    )
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales, indices, weights = _mhc_gate_vector(
        rows, previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        logits, bias, l2p, rc, next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
        indices, weights, active, start, seed, experts, capacity, splits, lane_rows, clip, gate_splits,
        rank, peers, balanced_slots, topk, shared_bias,
    )
    return partials, logits, normalized, next_residual, next_pre, next_post, next_comb, payload, scales, indices, weights


@pl.jit.inline(auto_scope=False)
def _launch_mhc_gate(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor,
    post: pl.Tensor, comb: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    norm_weight: pl.Tensor, gate_weight: pl.Tensor, bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor,
    next_residual: pl.Tensor, next_pre: pl.Tensor, next_post: pl.Tensor,
    next_comb: pl.Tensor, payload: pl.Tensor, normalized: pl.Tensor, scales: pl.Tensor,
    indices: pl.Tensor, weights: pl.Tensor,
    active: pl.Scalar[pl.INDEX], start: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    experts: pl.constexpr, capacity: pl.constexpr, splits: pl.constexpr, lane_rows: pl.constexpr,
    clip: pl.constexpr, m_tile: pl.constexpr, gate_splits: pl.constexpr,
    rank: pl.Scalar[pl.INT32], peers: pl.constexpr, balanced_slots: pl.constexpr, topk: pl.constexpr,
    shared_bias: pl.constexpr,
):
    clusters = pl.system.available_cluster_count()
    rows = pl.tensor.dim(previous, 0)
    if splits == PREFILL_PROJECT_SPLITS:
        padded = FIXED_HC_ROW_LIMIT
    else:
        padded = (rows + 2 * ROW_TILE - 1) // (2 * ROW_TILE) * (2 * ROW_TILE)
    if lane_rows > 0:
        split_rows = pl.max(padded, (DECODE_CLUSTERS // splits) * 2 * ROW_TILE) + 2 * STATS_TOKEN_STRIDE // MIX_PAD
    else:
        split_rows = padded + 3 * padded // MIX_PAD
    partials = pl.create_tensor([splits * split_rows, MIX_PAD], dtype=pl.FP32)
    logits = pl.create_tensor([capacity, gate_splits * experts], dtype=pl.FP32)
    with pl.spmd(clusters, sync_start=True, name_hint="mhc_gate"):
        _mhc_gate_group(
            rows, previous, residual, pre, post, comb, function, scale, base, norm_weight,
            gate_weight, bias, l2p, rc, partials, logits, normalized,
            next_residual, next_pre, next_post, next_comb, payload, scales,
            indices, weights, active, start, seed, experts, capacity, splits, lane_rows, clip, m_tile, gate_splits,
            rank, peers, balanced_slots, topk, shared_bias,
        )


@pl.jit.inline(auto_scope=False)
def mhc_gate(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], moe_workspace: pl.InOut[pl.Tensor],
    payload_offset: pl.constexpr, scale_offset: pl.constexpr,
    gate_weight: pl.Tensor, bias: pl.Tensor, l2p: pl.Tensor, rc: pl.Tensor,
    indices: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32], table_offset: pl.Scalar[pl.INT32], seed: pl.Scalar[pl.INT32],
    experts: pl.constexpr, capacity: pl.constexpr,
    rank: pl.Scalar[pl.INT32], peers: pl.constexpr, balanced_slots: pl.constexpr, topk: pl.constexpr,
):
    """Publish normalized rows and their physical routes from one synchronized launch."""
    rows = pl.tensor.dim(previous, 0)
    clusters = pl.system.available_cluster_count()
    extent = pl.tensor.dim(residual, 0)
    residual_flat = pl.reshape(residual, [extent, HC_DIM])
    next_flat = pl.reshape(next_residual, [extent, HC_DIM])
    pre = pl.reshape(pre_mix, [extent, HC_MULT])
    post = pl.reshape(post_mix, [extent, HC_MULT])
    comb = pl.reshape(residual_mix, [extent, HC_MULT * HC_MULT])
    next_pre = pl.reshape(next_pre_mix, [extent, HC_MULT])
    next_post = pl.reshape(next_post_mix, [extent, HC_MULT])
    next_comb = pl.reshape(next_residual_mix, [extent, HC_MULT * HC_MULT])
    scale_row = pl.reshape(scale, [1, 3])
    base_row = pl.reshape(base, [1, MIX_HC])
    payload = moe_workspace[payload_offset:]
    scales = moe_workspace[scale_offset:]
    count = pl.min(capacity, pl.min(extent, pl.max(0, pl.cast(active, pl.INDEX))))
    if (
        clusters != DECODE_CLUSTERS or pl.tensor.dim(bias, 0) != 1 or capacity % 16 != 0
        or experts > 384
    ):
        # The general bias loader broadcasts one row or loads each token's own row.
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            1, 0, True, 64, 1, rank, peers, balanced_slots, topk, shared_bias=False,
        )
    elif rows > 0 and rows <= SMALL_DECODE_TOKENS:
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            SMALL_K_SPLITS, ROW_TILE // 2, True, 32, _mhc_gate_splits(experts, topk, capacity), rank, peers, balanced_slots, topk,
            shared_bias=True,
        )
    elif experts == 384 and topk == 6 and rows == MEDIUM_DECODE_TOKENS:
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            SMALL_K_SPLITS, ROW_TILE, False, 64, MEGA_GATE_MAX_SPLITS, rank, peers, balanced_slots, topk,
            shared_bias=True,
        )
    elif rows > SMALL_DECODE_TOKENS and rows <= MEDIUM_DECODE_TOKENS:
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            SMALL_K_SPLITS, ROW_TILE, True, 64, _mhc_gate_splits(experts, topk, capacity), rank, peers, balanced_slots, topk,
            shared_bias=True,
        )
    elif rows == DECODE_TOKENS:
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            MHC_PROJECT_SPLITS, DECODE_LANE_ROWS, False, 96, _mhc_gate_splits(experts, topk, capacity), rank, peers, balanced_slots, topk,
            shared_bias=True,
        )
    elif rows == DECODE_PARTIAL_ROWS:
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            MHC_PROJECT_SPLITS, 0, False, 128, _mhc_gate_splits(experts, topk, capacity), rank, peers, balanced_slots, topk,
            shared_bias=True,
        )
    elif rows > DECODE_PARTIAL_ROWS and rows <= WIDE_DECODE_TOKENS:
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            WIDE_DECODE_SPLITS, 0, True, 128, _mhc_gate_splits(experts, topk, capacity), rank, peers, balanced_slots, topk,
            shared_bias=True,
        )
    elif rows > WIDE_DECODE_TOKENS and rows <= FIXED_HC_ROW_LIMIT:
        # With two K splits each cluster covers at most one 32-row Post panel.
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            PREFILL_PROJECT_SPLITS, 0, True, 128, _mhc_gate_splits(experts, topk, capacity), rank, peers, balanced_slots, topk,
            shared_bias=True,
        )
    else:
        _launch_mhc_gate(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            gate_weight, bias, l2p, rc, next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
            indices, weights, count, table_offset, seed, experts, capacity,
            MHC_PROJECT_SPLITS, 0, True, 64, _mhc_gate_splits(experts, topk, capacity), rank, peers, balanced_slots, topk,
            shared_bias=True,
        )


@pl.jit.inline(auto_scope=False)
def _project_rms(
    raw: pl.Tile[[INPUT_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    gain: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    band: pl.constexpr, width: pl.constexpr,
):
    """Use four independent FP32 sums per row and correct all reciprocal roots together."""
    raw = pl.reshape(raw, [band * width])
    gain = pl.reshape(gain, [width])
    norm = pl.create_tile([band * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    rms = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    # Even and odd BF16 elements become FP32 with their low halfword clear.
    # This preserves the native four-way sum without a temporary FP32 tile.
    pairs = pl.reinterpret_view(raw, pl.UINT32, shape=[band * width // 2])
    with pl.reg_scope():
        high = pl.reg.interpret_cast(pl.reg.broadcast(-65536, lanes=64, dtype=pl.INT32), dtype=pl.UINT32)
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        sums = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        for row in pl.hardware_loop(band):
            for panel, (s0, s1, s2, s3) in pl.hardware_loop(
                width // 256, init_values=(zero, zero, zero, zero),
            ):
                offset = row * (width // 2) + panel * 128
                lo = pl.reg.load(pairs, offset, lanes=64)
                hi = pl.reg.load(pairs, offset + 64, lanes=64)
                q0 = pl.reg.interpret_cast(pl.reg.shift_lefts(lo, 16, full), dtype=pl.FP32)
                q1 = pl.reg.interpret_cast(pl.reg.bitwise_and(lo, high, full), dtype=pl.FP32)
                q2 = pl.reg.interpret_cast(pl.reg.shift_lefts(hi, 16, full), dtype=pl.FP32)
                q3 = pl.reg.interpret_cast(pl.reg.bitwise_and(hi, high, full), dtype=pl.FP32)
                t0, t1, t2, t3 = pl.yield_(
                    pl.reg.mula(s0, q0, q0, full), pl.reg.mula(s1, q1, q1, full),
                    pl.reg.mula(s2, q2, q2, full), pl.reg.mula(s3, q3, q3, full),
                )
            square = pl.reg.add(pl.reg.add(pl.reg.add(t0, t1, full), t2, full), t3, full)
            total = pl.reg.reduce_sum(square, full, reassoc=True)
            row_mask = pl.reg.compares(lane, pl.cast(row, pl.UINT32), full, predicate="eq")
            sums = pl.reg.select(row_mask, pl.reg.broadcast(total, lanes=64, dtype=pl.FP32), sums)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        product = pl.reg.muls(sums, 1.0 / width, full)
        variance = pl.reg.adds(product, 1.0e-6, full)
        virtual_eps = pl.reg.sub(variance, product, full)
        error = pl.reg.sub(product, pl.reg.sub(variance, virtual_eps, full), full)
        error = pl.reg.add(error, pl.reg.adds(pl.reg.muls(virtual_eps, -1.0, full), 1.0e-6, full), full)
        if width == Q_LORA:
            hi = pl.reg.broadcast(1.0 / Q_LORA, lanes=64, dtype=pl.FP32)
            lo = pl.reg.broadcast(-1.1641532182693481e-11, lanes=64, dtype=pl.FP32)
            error = pl.reg.add(error, pl.reg.mula(pl.reg.muls(product, -1.0, full), sums, hi, full), full)
            error = pl.reg.mula(error, sums, lo, full)
        estimate = pl.reg.div(one, pl.reg.sqrt(variance, full), full)
        squared = pl.reg.mul(estimate, estimate, full)
        residual = pl.reg.mula(pl.reg.muls(squared, -1.0, full), estimate, estimate, full)
        negative = pl.reg.muls(variance, -1.0, full)
        negative_tail = pl.reg.muls(error, -1.0, full)
        delta = pl.reg.mula(one, negative, squared, full)
        delta = pl.reg.mula(delta, negative, residual, full)
        delta = pl.reg.mula(delta, negative_tail, squared, full)
        delta = pl.reg.mula(delta, negative_tail, residual, full)
        scale = pl.reg.mula(estimate, pl.reg.muls(estimate, 0.5, full), delta, full)
        if width == Q_LORA:
            scale = pl.reg.muls(scale, 2.0, full)
        _rms = pl.reg.store(rms, 0, scale)
        pl.reg.mem_bar("VST_VLD")
        mask = pl.reg.full_mask(lanes=128)
        for i in pl.hardware_loop(band):
            inv = pl.reg.broadcast(pl.reg.load(rms, i, lanes=1), lanes=128, dtype=pl.FP32)
            for j in pl.hardware_loop(width // 128):
                base = i * width + j * 128
                x = pl.reg.convert(pl.reg.load(raw, base, lanes=128), dtype=pl.FP32)
                w = pl.reg.convert(pl.reg.load(gain, j * 128, lanes=128), dtype=pl.FP32)
                result = pl.reg.mul(pl.reg.mul(x, inv, mask), w, mask)
                rounded = pl.reg.convert(result, dtype=pl.BF16, rounding="R", saturate=False)
                _norm = pl.reg.store(norm, base, rounded)
    return norm


@pl.jit.inline(auto_scope=False)
def _project_quant(
    norm: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    band: pl.constexpr, width: pl.constexpr, pad: pl.constexpr, stride: pl.constexpr, start: pl.constexpr,
):
    """Use the eight MX groups of a vector directly in the matching FP8 conversion."""
    norm = pl.reshape(norm, [band * stride])
    quant = pl.create_tile([band * (width + pad)], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    words = pl.reinterpret_view(quant, pl.UINT32, shape=[band * (width + pad) // 4])
    sf = pl.create_tile([band * ((width + 1023) // 1024 * 16)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    if pad:
        kv_codes = pl.reinterpret_view(quant, pl.UINT16, shape=[band * (width + pad) // 2])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=256)
        groups = pl.reg.full_mask(lanes=8)
        abs_mask = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
        exp_bias = pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16)
        exp_mask = pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16)
        inv_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
        for row in pl.hardware_loop(band):
            for chunk in pl.hardware_loop(width // 256):
                x = pl.reg.load(norm, row * stride + start + chunk * 256, lanes=256)
                bits = pl.reg.interpret_cast(x, dtype=pl.UINT16)
                maxima = pl.reg.reduce_max(pl.reg.bitwise_and(bits, abs_mask, full), full, group_size=32)
                bounded = pl.reg.maximums(maxima, 14433, groups)
                shared = pl.reg.bitwise_and(pl.reg.sub(bounded, exp_bias, groups), exp_mask, groups)
                inv = pl.reg.sub(inv_bias, shared, groups)
                reciprocal = pl.reg.interpret_cast(pl.reg.group_broadcast(inv, lanes=256), dtype=pl.BF16)
                scaled = pl.reg.convert(pl.reg.mul(x, reciprocal), dtype=pl.FP32)
                fp8 = pl.reg.convert(scaled, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                data_offset = row * ((width + pad) // 4) + chunk * 64
                _payload = pl.reg.store(words, data_offset, pl.reg.interpret_cast(fp8, dtype=pl.UINT32))
                code = pl.reg.shift_rights(shared, 7, groups)
                packed = pl.reg.interpret_cast(pl.reg.convert(code, dtype=pl.UINT8, saturate=False), dtype=pl.UINT16)
                if pad:
                    kv_offset = row * ((width + pad) // 2) + width // 2 + chunk * 4
                    _kv_codes = pl.reg.store(kv_codes, kv_offset, packed)
                else:
                    pair_offset = row * ((width + 1023) // 1024 * 16) + chunk * 4
                    _codes = pl.reg.store(sf, pair_offset, packed)
    return quant, sf


@pl.jit.inline(auto_scope=False)
def _publish_kv_band(
    down: pl.Tensor, gamma: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec], rope: pl.Tensor,
    positions: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor, slot_count: pl.Scalar[pl.INDEX],
    block: pl.Scalar[pl.INDEX], first: pl.Scalar[pl.INDEX], live: pl.Scalar[pl.INDEX],
    band: pl.constexpr, ONE_BAND: pl.constexpr, MANUAL: pl.constexpr,
):
    """Apply the window projection only to slots owned by this vector lane."""
    slot = pl.load(slots, [first], [WINDOW_ROW_TILE], valid_shape=[live], target_memory=pl.Mem.Vec)
    pos = pl.load(positions, [first], [WINDOW_ROW_TILE], valid_shape=[live], target_memory=pl.Mem.Vec)
    if MANUAL:
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 0)
    angles = pl.create_tile([band, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if MANUAL:
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 0)
    for i in pl.range(live):
        dest = pl.tile.read(slot, [i])
        if dest >= 0 and dest < slot_count:
            turn = pl.tile.read(pos, [i])
        else:
            turn = pl.cast(0, pl.INT32)
        angles = pl.tile.gather_row(angles, rope, [i, 0], [turn, 0], [1, 64])
    if MANUAL:
        pl.system.set_flag(pl.PipeType.S, pl.PipeType.MTE2, 0)
    table = pl.reshape(angles, [band * 64])
    if ONE_BAND or first == block * band:
        pl.system.wait_intra_block(8, pipe=pl.PipeType.MTE2)
    if MANUAL:
        pl.system.wait_flag(pl.PipeType.S, pl.PipeType.MTE2, 0)
    projected = pl.load(
        down, [first, Q_LORA], [band, WINDOW_HEAD_DIM],
        valid_shape=[live, WINDOW_HEAD_DIM], target_memory=pl.Mem.Vec,
    )
    if MANUAL:
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 7)
    source = pl.set_validshape(projected, band, WINDOW_HEAD_DIM)
    raw = pl.reshape(source, [band * WINDOW_HEAD_DIM])
    if MANUAL:
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 7)
    norm = _project_rms(raw, gamma, band, WINDOW_HEAD_DIM)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        lower = pl.reg.active_mask(32, lanes=64)
        index = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        angle_idx = pl.reg.bitwise_and(index, pl.reg.broadcast(31, lanes=64, dtype=pl.UINT32), full)
        for row in pl.hardware_loop(live):
            offset = row * WINDOW_HEAD_DIM + WINDOW_HEAD_DIM - 64
            value = pl.reg.convert(pl.reg.load(norm, offset, lanes=64), dtype=pl.FP32)
            angle = pl.reg.load(table, row * 64, lanes=64)
            cos = pl.reg.gather_lanes(angle, angle_idx)
            sin = pl.reg.gather_lanes(angle, pl.reg.adds(angle_idx, 32, full))
            even, odd = pl.reg.dintlv(value, value, full)
            real = pl.reg.mula(pl.reg.mul(odd, pl.reg.muls(sin, -1.0, lower), lower), even, cos, lower)
            imag = pl.reg.mula(pl.reg.mul(odd, cos, lower), even, sin, lower)
            rotated, _unused = pl.reg.intlv(real, imag, full)
            _tail = pl.reg.store(norm, offset, pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False))
    quant, _sf = _project_quant(norm, band, WINDOW_HEAD_DIM, 32, WINDOW_HEAD_DIM, 0)
    if MANUAL:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    packed_kv = pl.reinterpret_view(quant, pl.UINT8, shape=[band, WINDOW_HEAD_DIM + 32])
    if MANUAL:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    for j in pl.range(live):
        target = pl.tile.read(slot, [j])
        if target >= 0 and target < slot_count:
            part = pl.tile.slice(packed_kv, [1, WINDOW_HEAD_DIM + 32], [j, 0], valid_shape=[1, WINDOW_CACHE_BYTES])
            if MANUAL:
                pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
            pl.store(part, [target, 0], cache)
    return cache


@pl.jit.inline(auto_scope=False)
def _decode_kv_window(
    down: pl.Tensor, weight: pl.Tensor, rope: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
    cache: pl.Tensor, block: pl.Scalar[pl.INDEX], blocks: pl.Scalar[pl.INDEX], band: pl.constexpr,
    ONE_BAND: pl.constexpr, FULL: pl.constexpr, MANUAL: pl.constexpr,
):
    """Load RoPE rows before the Cube completes QKV and publish each valid window slot."""
    rows = pl.tensor.dim(down, 0)
    slot_count = pl.tensor.dim(cache, 0)
    gamma = pl.load(weight, [0], [WINDOW_HEAD_DIM], target_memory=pl.Mem.Vec)
    if FULL:
        cache = _publish_kv_band(
            down, gamma, rope, positions, slots, cache, slot_count, block, block * band, band, band, ONE_BAND,
            band == 4 or band == 8,
        )
    elif ONE_BAND:
        first = block * band
        if first < rows:
            live = pl.min(band, rows - first)
            cache = _publish_kv_band(
                down, gamma, rope, positions, slots, cache, slot_count, block, first, live, band, ONE_BAND, MANUAL,
            )
        else:
            pl.system.wait_intra_block(8, pipe=pl.PipeType.MTE2)
    else:
        if block * band >= rows:
            pl.system.wait_intra_block(8, pipe=pl.PipeType.MTE2)
        for first in pl.range(block * band, rows, blocks * band):
            live = pl.min(band, rows - first)
            cache = _publish_kv_band(
                down, gamma, rope, positions, slots, cache, slot_count, block, first, live, band, ONE_BAND, False,
            )
    return cache


@pl.jit.inline(auto_scope=False)
def _publish_q_latent(
    down: pl.Tensor, gamma: pl.Tile[[Q_LORA], pl.BF16, pl.Mem.Vec],
    latent: pl.Tensor, latent_sf: pl.Tensor, first: pl.Scalar[pl.INDEX], live: pl.Scalar[pl.INDEX],
    band: pl.constexpr, early: pl.constexpr, MANUAL: pl.constexpr,
):
    """Let Q-B consume the first 256 columns as soon as the payload and its exponents are ready."""
    source = pl.load(down, [first, 0], [band, Q_LORA], valid_shape=[live, Q_LORA], target_memory=pl.Mem.Vec)
    source = pl.set_validshape(source, band, Q_LORA)
    if MANUAL:
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    norm = _project_rms(pl.reshape(source, [band * Q_LORA]), gamma, band, Q_LORA)
    if early:
        quant_head, sf_head = _project_quant(norm, band, 256, 0, Q_LORA, 0)
        fp8_head = pl.reinterpret_view(quant_head, pl.FP8E4M3FN, shape=[band, 256])
        codes_head = pl.reinterpret_view(sf_head, pl.INT16, shape=[band, 16])
        if MANUAL:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.store(pl.set_validshape(fp8_head, live, 256), [first, 0], latent)
        pl.store(pl.set_validshape(codes_head, live, 256 // 64), [first, 0], latent_sf)
        pl.system.set_intra_block(9, pipe=pl.PipeType.MTE3)
        if MANUAL:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        quant_last, sf_last = _project_quant(norm, band, 1024, 0, Q_LORA, 256)
        fp8_last = pl.reinterpret_view(quant_last, pl.FP8E4M3FN, shape=[band, 1024])
        codes_last = pl.reinterpret_view(sf_last, pl.INT16, shape=[band, 16])
        if MANUAL:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 1)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 1)
        pl.store(pl.set_validshape(fp8_last, live, 1024), [first, 256], latent)
        pl.store(pl.set_validshape(codes_last, live, 1024 // 64), [first, 16], latent_sf)
    else:
        quant, sf = _project_quant(norm, band, Q_LORA, 0, Q_LORA, 0)
        fp8 = pl.reinterpret_view(quant, pl.FP8E4M3FN, shape=[band, Q_LORA])
        codes = pl.reinterpret_view(sf, pl.INT16, shape=[band, 32])
        pl.store(pl.set_validshape(fp8, live, Q_LORA), [first, 0], latent)
        pl.store(pl.set_validshape(codes, live, Q_LORA // 64), [first, 0], latent_sf)
    return latent, latent_sf


@pl.jit.inline(auto_scope=False)
def _decode_q_latent(
    down: pl.Tensor, packed: pl.Tensor, latent: pl.Tensor, latent_sf: pl.Tensor,
    block: pl.Scalar[pl.INDEX], blocks: pl.Scalar[pl.INDEX], band: pl.constexpr, early: pl.constexpr,
    FULL: pl.constexpr, MANUAL: pl.constexpr,
):
    """Normalize Q-A and write paired exponents ready for Q-B."""
    rows = pl.tensor.dim(down, 0)
    gamma_bytes = pl.load(packed, [NATIVE_WEIGHT_BYTES - 2 * Q_LORA], [2 * Q_LORA], target_memory=pl.Mem.Vec)
    gamma = pl.reinterpret_view(gamma_bytes, pl.BF16, shape=[Q_LORA])
    pl.system.wait_intra_block(8, pipe=pl.PipeType.MTE2)
    if early and FULL and (band == 4 or band == 8):
        # One full band per cluster for a 128- or 256-row wave.
        latent, latent_sf = _publish_q_latent(
            down, gamma, latent, latent_sf, block * band, band, band, early, True,
        )
    elif early and (band >= 4 or MANUAL):
        first = block * band
        if first < rows:
            live = pl.min(band, rows - first)
            latent, latent_sf = _publish_q_latent(
                down, gamma, latent, latent_sf, first, live, band, early, MANUAL,
            )
        else:
            pl.system.set_intra_block(9, pipe=pl.PipeType.MTE3)
    else:
        if early and block * band >= rows:
            pl.system.set_intra_block(9, pipe=pl.PipeType.MTE3)
        for first in pl.range(block * band, rows, blocks * band):
            live = pl.min(band, rows - first)
            latent, latent_sf = _publish_q_latent(
                down, gamma, latent, latent_sf, first, live, band, early, False,
            )
    return latent, latent_sf


@pl.jit.inline(auto_scope=False)
def _pack_wide_q(raw: pl.Tile[[128, 256], pl.UINT8, pl.Mem.Vec]):
    src = pl.reshape(pl.reinterpret_view(raw, pl.BF16), [128 * 128])
    nz: pl.Tile[[128, 128], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=pl.CompactMode.row_plus_one),
    ] = pl.create_tile([128, 128], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        for line in pl.hardware_loop(128):
            values = pl.reg.load(src, line * 128, lanes=128)
            _nz = pl.reg.store(nz, line * 16, values, block_stride=129)
    return nz


@pl.jit.inline(auto_scope=False)
def _publish_wide_q(
    nz: pl.Tile[[128, 128], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=pl.CompactMode.row_plus_one),
    ],
    lane: pl.Scalar[pl.INDEX], stage: pl.Scalar[pl.INDEX],
):
    ring: pl.Tile[[256, 128], pl.BF16, pl.MemRef("B_q_weight", slots=2)[stage], pl.Mem.Mat] = pl.tile.create(
        [256, 128], pl.BF16, target_memory=pl.Mem.Mat,
    )
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 4 + stage)
    pl.system.wait_intra_block(pl.cast(stage + 2, pl.INT32), pipe=pl.PipeType.MTE3)
    ring = pl.assemble(ring, nz, [lane * 128, 0])
    pl.system.set_intra_block(pl.cast(stage, pl.INT32), pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _feed_q_weight(
    raw: pl.Tile[[PANEL_ROWS, 256], pl.UINT8, pl.Mem.Vec], lane: pl.Scalar[pl.INDEX],
    stage: pl.Scalar[pl.INDEX],
):
    """Convert a local weight stripe and release its L1 stage to the paired Cube."""
    ring: pl.Tile[[256, 320], pl.BF16, pl.MemRef("B_q_weight", slots=2)[stage], pl.Mem.Mat] = pl.tile.create(
        [256, 320], pl.BF16, target_memory=pl.Mem.Mat,
    )
    src = pl.reshape(pl.reinterpret_view(raw, pl.BF16), [256 * 128])
    nz: pl.Tile[[256, 128], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=pl.CompactMode.row_plus_one),
    ] = pl.create_tile([256, 128], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        for line in pl.hardware_loop(256):
            values = pl.reg.load(src, line * 128, lanes=128)
            _nz = pl.reg.store(nz, line * 16, values, block_stride=257)
    pl.system.wait_intra_block(pl.cast(stage + 2, pl.INT32), pipe=pl.PipeType.MTE3)
    if lane == 0:
        ring = pl.assemble(ring, nz, [0, 0])
    else:
        ring = pl.assemble(ring, nz, [0, 128])
    pl.system.set_intra_block(pl.cast(stage, pl.INT32), pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _decode_qkv_vector(
    down: pl.Tensor, packed: pl.Tensor, weight: pl.Tensor, rope: pl.Tensor,
    positions: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor, latent: pl.Tensor, latent_sf: pl.Tensor,
    M_TILE: pl.constexpr, band: pl.constexpr, clip: pl.constexpr,
    FULL: pl.constexpr, CUBE_QB: pl.constexpr,
):
    """Run one Q normalizer and one KV publisher per cluster."""
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    up_start = QKV_WIDTH * (D + D // 32)
    raw_weights = pl.tensor.view(packed, [QUERY_WIDTH * Q_LORA], offsets=[up_start])
    wb = pl.tensor.view(raw_weights, [QUERY_WIDTH, Q_LORA])
    width = 512 - M_TILE // 256 * 256
    half = 256 - M_TILE // 256 * 128
    waves = (QUERY_WIDTH // width - block + blocks - 1) // blocks
    # When the Cube stages Q-B directly both lanes can begin Q-A and KV immediately.
    if CUBE_QB:
        if M_TILE < 128:
            pl.system.barrier(pipe=pl.PipeType.ALL)
        if lane == 0:
            latent, latent_sf = _decode_q_latent(down, packed, latent, latent_sf, block, blocks, band, not clip, FULL, True)
        else:
            cache = _decode_kv_window(down, weight, rope, positions, slots, cache, block, blocks, band, not clip, FULL, True)
        if lane == 0:
            pl.system.set_intra_block(10, pipe=pl.PipeType.MTE3)
    elif M_TILE == 256:
        # Retire the HC stores before reusing UB for the Q-B panels.
        pl.system.barrier(pipe=pl.PipeType.ALL)
        raw_first = pl.load(wb, [block * width + lane * half, 0], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        raw_first_nz = _pack_wide_q(raw_first)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
        _publish_wide_q(raw_first_nz, lane, 0)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4)
        # Prefetch the second weight panel while the two lanes process Q-A and KV.
        raw_second = pl.load(wb, [block * width + lane * 128, 256], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
        # Protect the first NZ panel before the Q/KV loads reuse its UB storage.
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4)
        if lane == 0:
            latent, latent_sf = _decode_q_latent(down, packed, latent, latent_sf, block, blocks, band, not clip or M_TILE == 256, FULL, True)
        else:
            cache = _decode_kv_window(down, weight, rope, positions, slots, cache, block, blocks, band, not clip or M_TILE == 256, FULL, True)
        if lane == 0:
            pl.system.set_intra_block(10, pipe=pl.PipeType.MTE3)
        # The two raw slots may overlap either lane's projection scratch.
        pl.system.barrier(pipe=pl.PipeType.ALL)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        even = pl.load(wb, [block * width + lane * 128, 512], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        raw_second_nz = _pack_wide_q(raw_second)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 5)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 5)
        odd = pl.load(wb, [block * width + lane * 128, 768], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
        _publish_wide_q(raw_second_nz, lane, 1)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        for pair in pl.range(2, 10):
            col0 = (pair * 2 // 5 * DECODE_CLUSTERS + block) * width
            col1 = ((pair * 2 + 1) // 5 * DECODE_CLUSTERS + block) * width
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
            even_nz = _pack_wide_q(even)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
            even = pl.load(wb, [col0 + lane * 128, pair * 2 % 5 * 256], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
            _publish_wide_q(even_nz, lane, 0)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
            odd_nz = _pack_wide_q(odd)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 5)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 5)
            odd = pl.load(wb, [col1 + lane * 128, (pair * 2 + 1) % 5 * 256], [128, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
            _publish_wide_q(odd_nz, lane, 1)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        even_nz = _pack_wide_q(even)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
        _publish_wide_q(even_nz, lane, 0)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        odd_nz = _pack_wide_q(odd)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
        _publish_wide_q(odd_nz, lane, 1)
    else:
        raw_initial = pl.load(wb, [block * width + lane * half, 0], [256, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        _feed_q_weight(raw_initial, lane, 0)
        if not clip:
            raw_one = pl.load(wb, [block * width + lane * half, 256], [256, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        if lane == 0:
            latent, latent_sf = _decode_q_latent(down, packed, latent, latent_sf, block, blocks, band, not clip, FULL, False)
        else:
            cache = _decode_kv_window(down, weight, rope, positions, slots, cache, block, blocks, band, not clip, FULL, False)
        if lane == 0:
            pl.system.set_intra_block(10, pipe=pl.PipeType.MTE3)
        if clip:
            tiles = (pl.tensor.dim(down, 0) + M_TILE - 1) // M_TILE * waves
            for step in pl.range(1, tiles * (Q_LORA // 256)):
                column = (step // (Q_LORA // 256) % waves * blocks + block) * width
                raw_tail = pl.load(wb, [column + lane * half, step % 5 * 256], [256, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                _feed_q_weight(raw_tail, lane, step % 2)
        else:
            # Each lane supplies five K tiles per stripe and two stripes per block.
            # The first two loads overlap the Q-A and KV work above.
            raw_even = pl.load(wb, [block * width + lane * half, 2 * 256], [256, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            _feed_q_weight(raw_one, lane, 1)
            for pair in pl.range(1, 4):
                raw_odd = pl.load(wb, [((pair * 2 + 1) // 5 * DECODE_CLUSTERS + block) * width + lane * half, (pair * 2 + 1) % 5 * 256], [256, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                _feed_q_weight(raw_even, lane, 0)
                raw_even = pl.load(wb, [((pair * 2 + 2) // 5 * DECODE_CLUSTERS + block) * width + lane * half, (pair * 2 + 2) % 5 * 256], [256, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                _feed_q_weight(raw_odd, lane, 1)
            raw_end = pl.load(wb, [(DECODE_CLUSTERS + block) * width + lane * half, 4 * 256], [256, 256], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            _feed_q_weight(raw_even, lane, 0)
            _feed_q_weight(raw_end, lane, 1)
    if not CUBE_QB:
        pl.system.wait_intra_block(2, pipe=pl.PipeType.MTE3)
        pl.system.wait_intra_block(3, pipe=pl.PipeType.MTE3)
    pl.system.set_intra_block(13, pipe=pl.PipeType.MTE3)
    if M_TILE == 256 or CUBE_QB:
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return cache, latent, latent_sf


@pl.jit.incore(level=pl.Level.AIC)
def _mhc_project_cube(
    rows: pl.Scalar[pl.INDEX], function: pl.Tensor, x: pl.Tensor, xs: pl.Tensor,
    packed: pl.Tensor, latent: pl.Tensor, latent_sf: pl.Tensor,
    post_work: pl.Tensor, partials: pl.Out[pl.Tensor], down: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    splits: pl.constexpr, lane_rows: pl.constexpr, M_TILE: pl.constexpr, K_TILE: pl.constexpr, clip: pl.constexpr,
    partial_phase: pl.constexpr, final_phase: pl.constexpr, SWEEPS: pl.constexpr,
    ONE_TILE: pl.constexpr,
    EXACT: pl.constexpr, CUBE_QB: pl.constexpr,
):
    """Project HC, then Q-A and KV, then Q-B in the same Cube task.

    The three phases share named L1 and L0 allocations. Keep their declarations
    in this scope so the same slot has one address throughout the handoff.
    Each vector lane has its own intra-block flags, 16 apart on the Cube side.
    """
    panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
        [32, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat,
    )
    # The four projection weights share their 40 KiB L1 slots with the MX input ring.
    block = pl.tile.get_block_idx()
    if EXACT and M_TILE == 128:
        blocks = DECODE_CLUSTERS
    else:
        blocks = pl.tile.get_block_num()
    split_rows = pl.tensor.dim(partials, 0) // splits
    if (EXACT and M_TILE == 128) or lane_rows > 0:
        tasks = blocks
    else:
        tasks = rows // (2 * ROW_TILE) * splits
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 7)
    wa_bytes = pl.tensor.view(packed, [QKV_WIDTH * D], offsets=[0])
    wa = pl.tensor.view(wa_bytes, [QKV_WIDTH, D])
    if ONE_TILE:
        if block >= tasks and block < QKV_WIDTH // 64:
            idle_weight: pl.Tile[[64, D // 2], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[0], pl.Mem.Mat] = pl.load(
                wa, [block * 64, 0 * (D // 2)], [64, D // 2], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            pl.tile.set_validshape(idle_weight, 64, D // 2)
    for task in pl.range(block, tasks, blocks):
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 7)
        split = task % splits
        first = task // splits * 32
        hc_acc = pl.create_tile([32, MIX_PAD], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        hc_acc = pl.set_validshape(hc_acc, 32, MIX_HC)
        for slab in pl.range(D // splits // QUAD_HIDDEN_TILE):
            offset = split * (D // splits) + slab * QUAD_HIDDEN_TILE
            pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7)
            if M_TILE == 256:
                weight0: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("B_q_weight", slots=2)[0], pl.Mem.Mat] = pl.load(function, [0, 0 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
                weight1: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("B_q_weight", slots=2)[1], pl.Mem.Mat] = pl.load(function, [0, 1 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
                weight2: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("C_q_latent", slots=3)[0], pl.Mem.Mat] = pl.load(function, [0, 2 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
                weight3: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("C_q_latent", slots=3)[1], pl.Mem.Mat] = pl.load(function, [0, 3 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)

            else:
                packed_hc: pl.Tile[[MIX_PAD, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("B_q_weight", slots=2)[1], pl.Mem.Mat] = pl.tile.create(
                    [MIX_PAD, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, target_memory=pl.Mem.Mat,
                )
                for component in pl.unroll(HC_MULT):
                    packed_hc = pl.tile.gather_row(
                        packed_hc, function, [0, component * QUAD_HIDDEN_TILE], [0, component * D + offset],
                        [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE],
                    )
                pl.tile.set_validshape(packed_hc, MIX_HC, HC_MULT * QUAD_HIDDEN_TILE)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 7)
            if M_TILE != 256 and not clip:
                if block < QKV_WIDTH // 64 and slab == D // splits // QUAD_HIDDEN_TILE - 1:
                    early_b: pl.Tile[[64, D // 2], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[0], pl.Mem.Mat] = pl.load(
                        wa, [block * 64, 0 * (D // 2)], [64, D // 2], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    pl.tile.set_validshape(early_b, 64, D // 2)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 7)
            pl.system.wait_intra_block(5, pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(21, pipe=pl.PipeType.MTE1)
            for route in pl.unroll(HC_MULT):
                if route == 2 and splits > WIDE_DECODE_SPLITS:
                    pl.system.wait_intra_block(6, pipe=pl.PipeType.MTE1)
                    pl.system.wait_intra_block(22, pipe=pl.PipeType.MTE1)
                if M_TILE == 256:
                    if route == 0:
                        route_weight = weight0
                    elif route == 1:
                        route_weight = weight1
                    elif route == 2:
                        route_weight = weight2
                    else:
                        route_weight = weight3
                    transposed = pl.tile.transpose_view(pl.set_validshape(route_weight, MIX_HC, QUAD_HIDDEN_TILE))
                    weight_base = 0
                else:
                    transposed = pl.tile.transpose_view(pl.set_validshape(packed_hc, MIX_HC, HC_MULT * QUAD_HIDDEN_TILE))
                    weight_base = route * QUAD_HIDDEN_TILE
                for inner in pl.unroll(2):
                    k0 = inner * QUAD_K_TILE
                    left_panel = panel
                    hk = route * QUAD_HIDDEN_TILE + k0
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                    left: pl.Tile[[32, QUAD_K_TILE], pl.FP32, pl.MemRef("mx_l0_a", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(
                        left_panel, 0, hk, [32, QUAD_K_TILE], target_memory=pl.Mem.Left,
                    )
                    right: pl.Tile[[QUAD_K_TILE, MIX_PAD], pl.FP32, pl.MemRef("mx_l0_b", slots=2)[inner], pl.Mem.Right] = pl.tile.extract(
                        transposed, weight_base + k0, 0, [QUAD_K_TILE, MIX_PAD], target_memory=pl.Mem.Right,
                    )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, inner)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, inner)
                    first_mad = route == 0 and slab == 0 and inner == 0
                    hc_acc = pl.tile.matmul_acc(hc_acc, left, right, init_cond=first_mad, tf32_mode="round_away")
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 7)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 7)
        partials = pl.store(hc_acc, [split * split_rows + first, 0], partials)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 7)
        if splits == 1:
            pl.system.set_intra_block(7, pipe=pl.PipeType.FIX)
            pl.system.set_intra_block(23, pipe=pl.PipeType.FIX)
    if splits != 1:
        pl.system.set_intra_block(7, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(23, pipe=pl.PipeType.FIX)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 7)
    # The last MTE1 read of Post releases its L1 panel to the two MX projections.
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    if EXACT and M_TILE == 128:
        tokens = M_TILE
    else:
        tokens = pl.tensor.dim(down, 0)
    # Load the row-contiguous MX codes as a transposed scale matrix.
    latent_pairs = pl.tensor.view(latent_sf, [32, pl.tensor.dim(latent_sf, 0)], layout=pl.DN)
    up_start = QKV_WIDTH * (D + D // 32)
    sa_bytes = pl.tensor.view(packed, [QKV_WIDTH * (D // 32)], offsets=[QKV_WIDTH * D])
    wa_sf = pl.tensor.view(sa_bytes, [D // 64, 2 * QKV_WIDTH])
    sb_bytes = pl.tensor.view(packed, [QUERY_WIDTH * (Q_LORA // 32)], offsets=[up_start + QUERY_WIDTH * Q_LORA])
    wb_sf = pl.tensor.view(sb_bytes, [Q_LORA // 64, 2 * QUERY_WIDTH])
    if M_TILE == 256:
        # Two 128-row panels cover Q-A and KV. Each core owns 112 columns.
        if clip:
            first = block // (QKV_WIDTH // 112) * ((tokens + 31) // 32 * 16)
        else:
            first = block // (QKV_WIDTH // 112) * 128
        column = block % (QKV_WIDTH // 112) * 112
        if clip:
            live_down = pl.min((tokens + 31) // 32 * 16, tokens - first)
        else:
            live_down = 128
        if clip:
            acc: pl.Tile[[128, 112], pl.FP32, pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([128, 112], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            acc = pl.set_validshape(acc, pl.min(live_down, 128), 112)
        else:
            acc = pl.create_tile([128, 112], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for base in pl.range(0, D, D // 2):
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7)
            bd_pairs: pl.Tile[[48, 224], pl.UINT8, pl.MemRef("mx_b_pairs"), pl.Mem.Mat] = pl.load(
                wa_sf, [base // 64, 2 * column], [48, 224], valid_shape=[40, 224], target_memory=pl.Mem.Mat,
                cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            pl.tile.set_validshape(bd_pairs, 48, 224)
            bd_scale: pl.Tile[[96, 112], pl.FP8E8M0, pl.MemRef("mx_b_pairs"), pl.Mem.Mat,
                             pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create(
                [96, 112], pl.FP8E8M0, target_memory=pl.Mem.Mat,
            )
            if base == 0:
                first_half: pl.Tile[[112, 1024], pl.UINT8, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.load(
                    wa, [column, base], [112, 1024], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                pl.tile.set_validshape(first_half, 112, 1024)
                for slot in pl.unroll(3):
                    tail: pl.Tile[[112, 512], pl.UINT8, pl.MemRef("C_q_latent", slots=3)[slot], pl.Mem.Mat] = pl.load(
                        wa, [column, base + 1024 + 512 * slot], [112, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    pl.tile.set_validshape(tail, 112, 512)
            else:
                for final_slot in pl.unroll(2):
                    late_tail: pl.Tile[[112, 512], pl.UINT8, pl.MemRef("C_q_latent", slots=3)[final_slot + 1], pl.Mem.Mat] = pl.load(
                        wa, [column, D - 1024 + 512 * final_slot], [112, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    pl.tile.set_validshape(late_tail, 112, 512)
            if base == 0:
                pl.system.wait_intra_block(12, pipe=pl.PipeType.MTE2)
                pl.system.wait_intra_block(28, pipe=pl.PipeType.MTE2)
                pl.system.sync_set(11, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
                pl.system.sync_wait(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            ad_pairs: pl.Tile[[48, 128], pl.INT16, pl.MemRef("mx_a_pairs"), pl.Mem.Mat,
                             pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(
                xs, [base // 64, first], [48, 128], valid_shape=[40, live_down], target_memory=pl.Mem.Mat,
            )
            pl.tile.set_validshape(ad_pairs, 48, 128)
            ad_scale: pl.Tile[[128, 96], pl.FP8E8M0, pl.MemRef("mx_a_pairs"), pl.Mem.Mat,
                             pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create(
                [128, 96], pl.FP8E8M0, target_memory=pl.Mem.Mat,
            )
            head: pl.Tile[[112, 1024], pl.FP8E4M3FN, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                [112, 1024], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
            )
            head_t = pl.tile.transpose_view(head)
            for initial in pl.unroll(4):
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, initial)
            for k in pl.range(0, D // 2, 512):
                for tile in pl.unroll(2):
                    shift = tile * 256
                    credit = k // 256 % 4 + tile
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, credit)
                    data: pl.Tile[[128, 512], pl.FP8E4M3FN, pl.MemRef("B_q_weight", slots=2)[k // 512 % 2], pl.Mem.Mat] = pl.tile.create(
                        [128, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                    )
                    data = pl.tile.gather_row(
                        data, x, [0, shift], [first, base + k + shift], [128, 256], valid_shape=[live_down, 256],
                    )
                    pl.tile.set_validshape(data, 128, 512)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, credit)
                    if tile == 1 and base == 0 and k >= 1536:
                        if k == 1536:
                            next_head: pl.Tile[[112, 1024], pl.UINT8, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.load(
                                wa, [column, D // 2], [112, 1024], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                            )
                            pl.tile.set_validshape(next_head, 112, 1024)
                        else:
                            next_tail: pl.Tile[[112, 512], pl.UINT8, pl.MemRef("C_q_latent", slots=3)[((k - 2048) // 512)], pl.Mem.Mat] = pl.load(
                                wa, [column, D // 2 + k - 1024], [112, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                            )
                            pl.tile.set_validshape(next_tail, 112, 512)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, credit)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, tile)
                    if clip:
                        a: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[tile], pl.Mem.Left] = pl.tile.extract(pl.set_validshape(data, live_down, 512), 0, shift, [128, 256], target_memory=pl.Mem.Left)
                    else:
                        a: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[tile], pl.Mem.Left] = pl.tile.extract(data, 0, shift, [128, 256], target_memory=pl.Mem.Left)
                    if k < 1024:
                        b: pl.Tile[[256, 112], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[tile], pl.Mem.Right] = pl.tile.extract(head_t, k + shift, 0, [256, 112], target_memory=pl.Mem.Right)
                    else:
                        extra: pl.Tile[[112, 512], pl.FP8E4M3FN, pl.MemRef("C_q_latent", slots=3)[(k - 1024) // 512], pl.Mem.Mat] = pl.tile.create(
                            [112, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                        )
                        b: pl.Tile[[256, 112], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[tile], pl.Mem.Right] = pl.tile.extract(pl.tile.transpose_view(extra), shift, 0, [256, 112], target_memory=pl.Mem.Right)
                    sa: pl.Tile[[128, 8], pl.FP8E8M0, pl.MemRef("mx_l0_sa", slots=2)[tile], pl.Mem.LeftScale] = pl.tile.extract(ad_scale, 0, (k + shift) // 32, [128, 8], target_memory=pl.Mem.LeftScale)
                    sb: pl.Tile[[8, 112], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[tile], pl.Mem.RightScale] = pl.tile.extract(bd_scale, (k + shift) // 32, 0, [8, 112], target_memory=pl.Mem.RightScale)
                    # The next half also reuses the weight and scale panels. Release after all four extracts.
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, credit)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, tile)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, tile)
                    if base + k + shift == 0:
                        acc = pl.matmul_mx(a, sa, b, sb, acc_phase=partial_phase)
                    else:
                        if base + k + shift == D - 256:
                            acc = pl.matmul_mx_acc(acc, a, sa, b, sb, acc_phase=final_phase)
                            down = pl.store(acc, [first, column], down, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                        else:
                            acc = pl.matmul_mx_acc(acc, a, sa, b, sb, acc_phase=partial_phase)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, tile)
            for release in pl.unroll(4):
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, release)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7)

    else:
        # At 128 tokens the down projection needs 28 blocks for 1,792 columns.
        # The other four still join the barrier and release the two weight slots.
        tasks = (tokens + M_TILE - 1) // M_TILE * (QKV_WIDTH // 64)
        if block >= tasks:
            if not CUBE_QB:
                pl.system.set_intra_block(2, pipe=pl.PipeType.MTE1)
                pl.system.set_intra_block(18, pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(12, pipe=pl.PipeType.MTE2)
            pl.system.wait_intra_block(28, pipe=pl.PipeType.MTE2)
            pl.system.sync_set(11, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
            pl.system.sync_wait(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
        for task in pl.range(block, tasks, blocks):
            first = task // (QKV_WIDTH // 64) * M_TILE
            column = task % (QKV_WIDTH // 64) * 64
            if ONE_TILE:
                live = tokens
            else:
                live = pl.min(M_TILE, tokens - first)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7)
            bd_pairs: pl.Tile[[80, 2 * 64], pl.UINT8, pl.MemRef("mx_b_pairs"), pl.Mem.Mat] = pl.load(
                wa_sf, [0, 2 * column], [80, 2 * 64], valid_shape=[D // 64, 2 * 64], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            pl.tile.set_validshape(bd_pairs, 80, 2 * 64)
            bd_scale: pl.Tile[[160, 64], pl.FP8E8M0, pl.MemRef("mx_b_pairs"), pl.Mem.Mat,
                             pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create(
                [160, 64], pl.FP8E8M0, target_memory=pl.Mem.Mat,
            )
            if clip:
                acc: pl.Tile[[M_TILE, 64], pl.FP32, pl.Mem.Acc] = pl.create_tile([M_TILE, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            else:
                acc: pl.Tile[[M_TILE, 64], pl.FP32, pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([M_TILE, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            if ONE_TILE:
                acc = pl.set_validshape(acc, pl.min(live, M_TILE), 64)
            elif EXACT:
                acc = pl.set_validshape(acc, live, 64)
            if clip:
                for half in pl.unroll(2):
                    full_b: pl.Tile[[64, D // 2], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[half], pl.Mem.Mat] = pl.load(
                        wa, [column, half * (D // 2)], [64, D // 2], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    pl.tile.set_validshape(full_b, 64, D // 2)
            else:
                full_b: pl.Tile[[64, D // 2], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[1], pl.Mem.Mat] = pl.load(
                    wa, [column, 1 * (D // 2)], [64, D // 2], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                pl.tile.set_validshape(full_b, 64, D // 2)
            if task == block:
                pl.system.wait_intra_block(12, pipe=pl.PipeType.MTE2)
                pl.system.wait_intra_block(28, pipe=pl.PipeType.MTE2)
                pl.system.sync_set(11, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
                pl.system.sync_wait(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            ad_pairs: pl.Tile[[80, M_TILE], pl.INT16, pl.MemRef("mx_a_pairs"), pl.Mem.Mat,
                             pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(
                xs, [0, first], [80, M_TILE], valid_shape=[D // 64, live], target_memory=pl.Mem.Mat,
            )
            pl.tile.set_validshape(ad_pairs, 80, M_TILE)
            ad_scale: pl.Tile[[M_TILE, 160], pl.FP8E8M0, pl.MemRef("mx_a_pairs"), pl.Mem.Mat,
                             pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create(
                [M_TILE, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat,
            )
            for slot in pl.unroll(4):
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
            if not clip and M_TILE == 128:
                for initial in pl.unroll(2):
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, initial)
                    if ONE_TILE:
                        initial_words = pl.tensor.view(post_work, [M_TILE // 2, D], offsets=[0, 0])
                        initial_stripes = pl.tensor.view(initial_words, [D // K_TILE, M_TILE * K_TILE // 2])
                        initial_data: pl.Tile[[4, M_TILE * K_TILE // 2], pl.BF16, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                            [4, M_TILE * K_TILE // 2], pl.BF16, target_memory=pl.Mem.Mat, flat_layout=True,
                        )
                        initial_data = pl.tile.gather_row(initial_data, initial_stripes, [initial, 0], [initial, 0], [1, M_TILE * K_TILE // 2], valid_shape=[1, M_TILE * K_TILE // 2])
                        pl.tile.set_validshape(initial_data, 4, M_TILE * K_TILE // 2)
                    else:
                        initial_stripes = pl.tensor.view(x, [D // K_TILE, M_TILE * K_TILE])
                        initial_data: pl.Tile[[4, M_TILE * K_TILE], pl.FP8E4M3FN, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                            [4, M_TILE * K_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat, flat_layout=True,
                        )
                        initial_data = pl.tile.gather_row(initial_data, initial_stripes, [initial, 0], [initial, 0], [1, M_TILE * K_TILE], valid_shape=[1, M_TILE * K_TILE])
                        pl.tile.set_validshape(initial_data, 4, M_TILE * K_TILE)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, initial)
            for k in pl.range(0, D, K_TILE):
                slot = k // K_TILE % 4
                stage = k // K_TILE % 2
                if not clip and M_TILE == 128:
                    if k < D - 2 * K_TILE:
                        future_slot = (k // K_TILE + 2) % 4
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, future_slot)
                        if ONE_TILE:
                            future_words = pl.tensor.view(post_work, [M_TILE // 2, D], offsets=[0, 0])
                            future_stripes = pl.tensor.view(future_words, [D // K_TILE, M_TILE * K_TILE // 2])
                            future_data: pl.Tile[[4, M_TILE * K_TILE // 2], pl.BF16, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                                [4, M_TILE * K_TILE // 2], pl.BF16, target_memory=pl.Mem.Mat, flat_layout=True,
                            )
                            future_data = pl.tile.gather_row(future_data, future_stripes, [future_slot, 0], [k // K_TILE + 2, 0], [1, M_TILE * K_TILE // 2], valid_shape=[1, M_TILE * K_TILE // 2])
                            pl.tile.set_validshape(future_data, 4, M_TILE * K_TILE // 2)
                        else:
                            future_stripes = pl.tensor.view(x, [D // K_TILE, M_TILE * K_TILE])
                            future_data: pl.Tile[[4, M_TILE * K_TILE], pl.FP8E4M3FN, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                                [4, M_TILE * K_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat, flat_layout=True,
                            )
                            future_data = pl.tile.gather_row(future_data, future_stripes, [future_slot, 0], [k // K_TILE + 2, 0], [1, M_TILE * K_TILE], valid_shape=[1, M_TILE * K_TILE])
                            pl.tile.set_validshape(future_data, 4, M_TILE * K_TILE)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, future_slot)
                else:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
                    nd_data: pl.Tile[[M_TILE, 4 * K_TILE], pl.FP8E4M3FN, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                        [M_TILE, 4 * K_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                    )
                    nd_data = pl.tile.gather_row(
                        nd_data, x, [0, slot * K_TILE], [first, k], [M_TILE, K_TILE], valid_shape=[live, K_TILE],
                    )
                    pl.tile.set_validshape(nd_data, M_TILE, 4 * K_TILE)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot)
                activation: pl.Tile[[M_TILE, 4 * K_TILE], pl.FP8E4M3FN, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                    [M_TILE, 4 * K_TILE], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                if ONE_TILE:
                    data = pl.set_validshape(activation, live, 4 * K_TILE)
                else:
                    data = pl.set_validshape(activation, M_TILE, 4 * K_TILE)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, stage)
                a: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[stage], pl.Mem.Left] = pl.tile.extract(data, 0, slot * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                if not clip and M_TILE == 128:
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
                if EXACT:
                    a = pl.set_validshape(a, live, K_TILE)
                head: pl.Tile[[64, D // 2], pl.FP8E4M3FN, pl.MemRef("B_q_weight", slots=2)[k // (D // 2)], pl.Mem.Mat] = pl.tile.create(
                    [64, D // 2], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                head_t = pl.tile.transpose_view(head)
                right_0: pl.Tile[[K_TILE, 64], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[stage], pl.Mem.Right] = pl.tile.extract(head_t, k % (D // 2), 0, [K_TILE, 64], target_memory=pl.Mem.Right)
                sa: pl.Tile[[M_TILE, K_TILE // 32], pl.FP8E8M0, pl.MemRef("mx_l0_sa", slots=2)[stage], pl.Mem.LeftScale] = pl.tile.extract(ad_scale, 0, (k) // 32, [M_TILE, K_TILE // 32], target_memory=pl.Mem.LeftScale)
                sb: pl.Tile[[K_TILE // 32, 64], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[stage], pl.Mem.RightScale] = pl.tile.extract(bd_scale, (k) // 32, 0, [K_TILE // 32, 64], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, stage)
                if not CUBE_QB:
                    if k == D // 2 - K_TILE and task + blocks >= tasks:
                        pl.system.set_intra_block(2, pipe=pl.PipeType.MTE1)
                        pl.system.set_intra_block(18, pipe=pl.PipeType.MTE1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, stage)
                if k == 0:
                    acc = pl.matmul_mx(a, sa, right_0, sb, acc_phase=partial_phase)
                else:
                    if k == D - K_TILE:
                        acc = pl.matmul_mx_acc(acc, a, sa, right_0, sb, acc_phase=final_phase)
                        if clip:
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
                            down = pl.store(pl.set_validshape(acc, live, 64), [first, column], down, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
                            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
                        else:
                            down = pl.store(acc, [first, column], down, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                    else:
                        acc = pl.matmul_mx_acc(acc, a, sa, right_0, sb, acc_phase=partial_phase)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, stage)
                if clip or M_TILE != 128:
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
            for finish in pl.unroll(4):
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, finish)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7)
    if M_TILE == 256:
        pl.system.set_intra_block(2, pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(18, pipe=pl.PipeType.MTE1)
    if not CUBE_QB:
        pl.system.set_intra_block(3, pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(19, pipe=pl.PipeType.MTE1)
    # All columns must reach GM before a lane normalizes its rows.
    pl.system.sync_set(8, pipe=pl.PipeType.FIX, ffts_mode=0, core_type=pl.KernelType.AIC)
    pl.system.sync_wait(8, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(8, pipe=pl.PipeType.FIX)
    pl.system.set_intra_block(24, pipe=pl.PipeType.FIX)
    if M_TILE == 256:
        scale_stripes: pl.Tile[[32, 5120], pl.UINT8, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
            [32, 5120], pl.UINT8, target_memory=pl.Mem.Mat,
        )
        for preload in pl.unroll(2):
            scale_stripes = pl.tile.gather_row(
                scale_stripes, wb_sf, [0, 4096 + preload * 512], [0, 2 * (block + preload * DECODE_CLUSTERS) * 256],
                [32, 512], valid_shape=[Q_LORA // 64, 512],
            )
        pl.tile.set_validshape(scale_stripes, 32, 5120)
    else:
        early_column_sf: pl.Tile[[32, 5120], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[0], pl.Mem.Mat] = pl.tile.create(
            [32, 5120], pl.UINT8, target_memory=pl.Mem.Mat,
        )
        early_column_sf = pl.tile.gather_row(
            early_column_sf, wb_sf, [0, 4096], [0, 2 * block * 512], [32, 1024], valid_shape=[Q_LORA // 64, 1024],
        )
        if SWEEPS == 2:
            next_column_sf: pl.Tile[[32, 5120], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[1], pl.Mem.Mat] = pl.tile.create(
                [32, 5120], pl.UINT8, target_memory=pl.Mem.Mat,
            )
            next_column_sf = pl.tile.gather_row(
                next_column_sf, wb_sf, [0, 4096], [0, 2 * (DECODE_CLUSTERS + block) * 512], [32, 1024], valid_shape=[Q_LORA // 64, 1024],
            )
    # Event 9 publishes the first 256 latent columns. Event 10 covers the rest.
    q_bytes = pl.tensor.view(packed, [QUERY_WIDTH * Q_LORA], offsets=[up_start])
    q_rows = pl.tensor.view(q_bytes, [QUERY_WIDTH, Q_LORA])
    if CUBE_QB:
        for slot_q in pl.unroll(2):
            initial_b: pl.Tile[[256, 640], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[slot_q], pl.Mem.Mat] = pl.tile.create(
                [256, 640], pl.UINT8, target_memory=pl.Mem.Mat,
            )
            for stripe_q in pl.unroll(2):
                initial_b = pl.tile.gather_row(
                    initial_b, q_rows, [0, stripe_q * 256], [block * 512 + stripe_q * 256, slot_q * 256], [256, 256],
                )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2 + slot_q)
    if not clip or M_TILE == 256:
        pl.system.wait_intra_block(9, pipe=pl.PipeType.FIX)
        pl.system.sync_set(9, pipe=pl.PipeType.FIX, ffts_mode=0, core_type=pl.KernelType.AIC)
        pl.system.wait_intra_block(10, pipe=pl.PipeType.FIX)
        pl.system.sync_set(10, pipe=pl.PipeType.FIX, ffts_mode=0, core_type=pl.KernelType.AIC)
        pl.system.sync_wait(9, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    else:
        pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
        pl.system.sync_set(10, pipe=pl.PipeType.MTE2, ffts_mode=0, core_type=pl.KernelType.AIC)
        pl.system.sync_wait(10, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)
    if M_TILE == 256:
        # One Q-A tile serves all four waves of the up projection.
        if clip:
            live_up = tokens
        else:
            live_up = 256
        au_pairs: pl.Tile[[32, 256], pl.INT16, pl.MemRef("mx_a_pairs"), pl.Mem.Mat] = pl.tile.create(
            [32, 256], pl.INT16, target_memory=pl.Mem.Mat,
        )
        qa_head: pl.Tile[[256, 512], pl.FP8E4M3FN, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
            [256, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
        )
        qa_head = pl.tile.gather_row(qa_head, latent, [0, 0], [0, 0], [256, 256], valid_shape=[live_up, 256])
        au_pairs = pl.tile.gather_row(au_pairs, latent_pairs, [0, 0], [0, 0], [16, 256], valid_shape=[4, live_up])
        pl.tile.set_validshape(au_pairs, 32, 256)
        au_scale: pl.Tile[[256, 64], pl.FP8E8M0, pl.MemRef("mx_a_pairs"), pl.Mem.Mat,
                         pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create(
            [256, 64], pl.FP8E8M0, target_memory=pl.Mem.Mat,
        )
        step = 0
        for col in pl.range(block * 256, QUERY_WIDTH, blocks * 256):
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)
            if clip:
                low: pl.Tile[[256, 128], pl.FP32, pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([256, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                low = pl.set_validshape(low, pl.min(live_up, 256), 128)
            else:
                low = pl.create_tile([256, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            if clip:
                high: pl.Tile[[256, 128], pl.FP32, pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([256, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                high = pl.set_validshape(high, pl.min(live_up, 256), 128)
            else:
                high = pl.create_tile([256, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6)
            if step == 0:
                pl.system.sync_wait(10, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                qa_head = pl.tile.gather_row(qa_head, latent, [0, 256], [0, 256], [256, 512 - 256], valid_shape=[live_up, 512 - 256])
                au_pairs = pl.tile.gather_row(au_pairs, latent_pairs, [16, 0], [16, 0], [16, 256], valid_shape=[16, live_up])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                for slot in pl.unroll(3):
                    qa_rest: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("C_q_latent", slots=3)[slot], pl.Mem.Mat] = pl.load(
                        latent, [0, 512 + slot * 256], [256, 256], valid_shape=[live_up, 256], target_memory=pl.Mem.Mat,
                    )
                    pl.tile.set_validshape(qa_rest, 256, 256)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot + 1)
            if step == 5 or step == 10:
                sf_next: pl.Tile[[32, 5120], pl.UINT8, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                    [32, 5120], pl.UINT8, target_memory=pl.Mem.Mat,
                )
                sf_next = pl.tile.gather_row(
                    sf_next, wb_sf, [0, 4096 + (step // 5 - 1) * 512], [0, 2 * (col + DECODE_CLUSTERS * 256)],
                    [32, 512], valid_shape=[Q_LORA // 64, 512],
                )
                pl.tile.set_validshape(sf_next, 32, 5120)
            bu_scale: pl.Tile[[64, 2560], pl.FP8E8M0, pl.MemRef("A_hc_post"), pl.Mem.Mat,
                              pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create(
                [64, 2560], pl.FP8E8M0, target_memory=pl.Mem.Mat,
            )
            sf_start = 2048 + col // (DECODE_CLUSTERS * 256) % 2 * 256
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6)
            for k in pl.range(0, Q_LORA, 256):
                if step > 0 and step < 5:
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, step - 1)
                stage = step % 2
                weight: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("B_q_weight", slots=2)[stage], pl.Mem.Mat] = pl.tile.create(
                    [256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                wt = pl.tile.transpose_view(weight)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                if k < 512:
                    if clip:
                        a0: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(pl.set_validshape(qa_head, live_up, 512), 0, k, [256, 128], target_memory=pl.Mem.Left)
                    else:
                        a0: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(qa_head, 0, k, [256, 128], target_memory=pl.Mem.Left)
                else:
                    tail_a: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("C_q_latent", slots=3)[(k - 512) // 256], pl.Mem.Mat] = pl.tile.create(
                        [256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                    )
                    if clip:
                        a0: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(pl.set_validshape(tail_a, live_up, 256), 0, 0, [256, 128], target_memory=pl.Mem.Left)
                    else:
                        a0: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(tail_a, 0, 0, [256, 128], target_memory=pl.Mem.Left)
                pair_k = k // 32 + pl.min(k, 256) // 256 * 24
                a0s: pl.Tile[[256, 4], pl.FP8E8M0, pl.MemRef("mx_l0_sa", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(au_scale, 0, pair_k, [256, 4], target_memory=pl.Mem.LeftScale)
                pl.system.wait_intra_block(pl.cast(stage, pl.INT32), pipe=pl.PipeType.MTE1)
                b0: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[0], pl.Mem.Right] = pl.tile.extract(wt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                b0s: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(bu_scale, k // 32 + 0, sf_start + 0, [4, 128], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                if k == 0:
                    low = pl.matmul_mx(a0, a0s, b0, b0s, acc_phase=partial_phase)
                else:
                    low = pl.matmul_mx_acc(low, a0, a0s, b0, b0s, acc_phase=partial_phase)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                if k < 512:
                    if clip:
                        a1: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(pl.set_validshape(qa_head, live_up, 512), 0, k + 128, [256, 128], target_memory=pl.Mem.Left)
                    else:
                        a1: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(qa_head, 0, k + 128, [256, 128], target_memory=pl.Mem.Left)
                else:
                    tail_b: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("C_q_latent", slots=3)[(k - 512) // 256], pl.Mem.Mat] = pl.tile.create(
                        [256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                    )
                    if clip:
                        a1: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(pl.set_validshape(tail_b, live_up, 256), 0, 128, [256, 128], target_memory=pl.Mem.Left)
                    else:
                        a1: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(tail_b, 0, 128, [256, 128], target_memory=pl.Mem.Left)
                pair_k = k // 32 + pl.min(k, 256) // 256 * 24
                a1s: pl.Tile[[256, 4], pl.FP8E8M0, pl.MemRef("mx_l0_sa", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(au_scale, 0, pair_k + 4, [256, 4], target_memory=pl.Mem.LeftScale)
                b1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[1], pl.Mem.Right] = pl.tile.extract(wt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                b1s: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(bu_scale, k // 32 + 4, sf_start + 0, [4, 128], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.set_intra_block(pl.cast(2 + stage, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                if k == Q_LORA - 256:
                    low = pl.matmul_mx_acc(low, a1, a1s, b1, b1s, acc_phase=final_phase)
                    query = pl.store(low, [0, col + 0], query, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                else:
                    low = pl.matmul_mx_acc(low, a1, a1s, b1, b1s, acc_phase=partial_phase)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_intra_block(pl.cast(16 + stage, pl.INT32), pipe=pl.PipeType.MTE1)
                b2: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[0], pl.Mem.Right] = pl.tile.extract(wt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                b2s: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(bu_scale, k // 32 + 0, sf_start + 128, [4, 128], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                if k == 0:
                    high = pl.matmul_mx(a0, a0s, b2, b2s, acc_phase=partial_phase)
                else:
                    high = pl.matmul_mx_acc(high, a0, a0s, b2, b2s, acc_phase=partial_phase)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                b3: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[1], pl.Mem.Right] = pl.tile.extract(wt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                b3s: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(bu_scale, k // 32 + 4, sf_start + 128, [4, 128], target_memory=pl.Mem.RightScale)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.set_intra_block(pl.cast(18 + stage, pl.INT32), pipe=pl.PipeType.MTE1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                if k == Q_LORA - 256:
                    high = pl.matmul_mx_acc(high, a1, a1s, b3, b3s, acc_phase=final_phase)
                    query = pl.store(high, [0, col + 128], query, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                else:
                    high = pl.matmul_mx_acc(high, a1, a1s, b3, b3s, acc_phase=partial_phase)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                step = step + 1
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)
    else:
        step = 0
        # All Q-B columns on this core reuse the same Q-A rows. For a single
        # activation tile both sweeps fit together. A single event 6
        # exchange covers their two resident scale panels.
        if SWEEPS == 2:
            project_rows = M_TILE
            stripe_stop = block * 512 + 1
        else:
            project_rows = tokens
            stripe_stop = QUERY_WIDTH
        for first in pl.range(0, project_rows, M_TILE):
            if SWEEPS == 2:
                if ONE_TILE:
                    live = tokens
                else:
                    live = M_TILE
            else:
                if ONE_TILE:
                    live = tokens
                else:
                    live = pl.min(M_TILE, tokens - first)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)
            if SWEEPS == 1:
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)
            qa_data: pl.Tile[[M_TILE, Q_LORA], pl.FP8E4M3FN, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.tile.create(
                [M_TILE, Q_LORA], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
            )
            if not clip:
                qa_data = pl.tile.gather_row(qa_data, latent, [0, 0], [first, 0], [M_TILE, 256], valid_shape=[live, 256])
            else:
                qa_data = pl.tile.gather_row(qa_data, latent, [0, 0], [first, 0], [M_TILE, Q_LORA], valid_shape=[live, Q_LORA])
            pl.tile.set_validshape(qa_data, M_TILE, Q_LORA)
            au_pairs: pl.Tile[[32, M_TILE], pl.INT16, pl.MemRef("mx_a_pairs"), pl.Mem.Mat] = pl.tile.create(
                [32, M_TILE], pl.INT16, target_memory=pl.Mem.Mat,
            )
            if not clip:
                au_pairs = pl.tile.gather_row(au_pairs, latent_pairs, [0, 0], [0, first], [16, M_TILE], valid_shape=[4, live])
            else:
                au_pairs = pl.tile.gather_row(au_pairs, latent_pairs, [0, 0], [0, first], [32, M_TILE], valid_shape=[Q_LORA // 64, live])
            pl.tile.set_validshape(au_pairs, 32, M_TILE)
            au_scale: pl.Tile[[M_TILE, 64], pl.FP8E8M0, pl.MemRef("mx_a_pairs"), pl.Mem.Mat,
                             pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create(
                [M_TILE, 64], pl.FP8E8M0, target_memory=pl.Mem.Mat,
            )
            # The last 32 KiB of each 160 KiB weight slot hold the scale pairs.
            # Keep literal slot indices so inlining preserves the E8M0 layout.
            for stripe in pl.range(block * 512, stripe_stop, blocks * 512 * SWEEPS):
                for sweep in pl.unroll(SWEEPS):
                    column = stripe + sweep * DECODE_CLUSTERS * 512
                    if SWEEPS == 1:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)
                        if step != 0:
                            bu_pairs: pl.Tile[[32, 5120], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[0], pl.Mem.Mat] = pl.tile.create(
                                [32, 5120], pl.UINT8, target_memory=pl.Mem.Mat,
                            )
                            bu_pairs = pl.tile.gather_row(
                                bu_pairs, wb_sf, [0, 4096], [0, 2 * column], [32, 1024], valid_shape=[Q_LORA // 64, 1024],
                            )
                    if sweep == 0:
                        bu_scale: pl.Tile[[64, 2560], pl.FP8E8M0, pl.MemRef("B_q_weight", slots=2)[0], pl.Mem.Mat,
                                          pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create(
                            [64, 2560], pl.FP8E8M0, target_memory=pl.Mem.Mat,
                        )
                    else:
                        bu_scale: pl.Tile[[64, 2560], pl.FP8E8M0, pl.MemRef("B_q_weight", slots=2)[1], pl.Mem.Mat,
                                          pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create(
                            [64, 2560], pl.FP8E8M0, target_memory=pl.Mem.Mat,
                        )
                    if clip:
                        low: pl.Tile[[M_TILE, 256], pl.FP32, pl.Mem.Acc] = pl.create_tile([M_TILE, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    else:
                        low: pl.Tile[[M_TILE, 256], pl.FP32, pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([M_TILE, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    if ONE_TILE:
                        low = pl.set_validshape(low, pl.min(live, M_TILE), 256)
                    elif EXACT:
                        low = pl.set_validshape(low, live, 256)
                    if clip:
                        high: pl.Tile[[M_TILE, 256], pl.FP32, pl.Mem.Acc] = pl.create_tile([M_TILE, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    else:
                        high: pl.Tile[[M_TILE, 256], pl.FP32, pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([M_TILE, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    if ONE_TILE:
                        high = pl.set_validshape(high, pl.min(live, M_TILE), 256)
                    elif EXACT:
                        high = pl.set_validshape(high, live, 256)
                    if sweep == 0:
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6)
                    for k in pl.range(0, Q_LORA, 256):
                        stage = step % 2
                        ring: pl.Tile[[256, 640], pl.FP8E4M3FN, pl.MemRef("B_q_weight", slots=2)[stage], pl.Mem.Mat] = pl.tile.create(
                            [256, 640], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                        )
                        wt = pl.tile.transpose_view(ring)
                        qa_offset = k
                        if not clip:
                            if step == 1:
                                pl.system.sync_wait(10, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                                au_pairs = pl.tile.gather_row(au_pairs, latent_pairs, [16, 0], [16, first], [16, M_TILE], valid_shape=[16, live])
                            if step >= 1 and step < 5:
                                qa_data = pl.tile.gather_row(
                                    qa_data, latent, [0, k], [first, k], [M_TILE, 256], valid_shape=[live, 256],
                                )
                                pl.tile.set_validshape(qa_data, M_TILE, Q_LORA)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5)
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5)
                        # Each 256-column half has a different producer. Load the two
                        # activation fragments once and reuse them across both halves.
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                        if ONE_TILE:
                            a0: pl.Tile[[M_TILE, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(pl.set_validshape(qa_data, live, Q_LORA), 0, qa_offset, [M_TILE, 128], target_memory=pl.Mem.Left)
                        else:
                            a0: pl.Tile[[M_TILE, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(qa_data, 0, qa_offset, [M_TILE, 128], target_memory=pl.Mem.Left)
                        if EXACT:
                            a0 = pl.set_validshape(a0, live, 128)
                        if not clip:
                            pair_k = k // 32 + pl.min(k, 256) // 256 * 24
                        else:
                            pair_k = k // 32
                        a0s: pl.Tile[[M_TILE, 4], pl.FP8E8M0, pl.MemRef("mx_l0_sa", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(au_scale, 0, pair_k, [M_TILE, 4], target_memory=pl.Mem.LeftScale)
                        if CUBE_QB:
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2 + stage)
                        else:
                            pl.system.wait_intra_block(pl.cast(stage, pl.INT32), pipe=pl.PipeType.MTE1)
                        b0: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[0], pl.Mem.Right] = pl.tile.extract(wt, 0, 0, [128, 256], target_memory=pl.Mem.Right)
                        b0s: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(bu_scale, k // 32 + 0, 2048 + 0, [4, 256], target_memory=pl.Mem.RightScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                        if k == 0:
                            low = pl.matmul_mx(a0, a0s, b0, b0s, acc_phase=partial_phase)
                        else:
                            low = pl.matmul_mx_acc(low, a0, a0s, b0, b0s, acc_phase=partial_phase)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                        if ONE_TILE:
                            a1: pl.Tile[[M_TILE, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(pl.set_validshape(qa_data, live, Q_LORA), 0, qa_offset + 128, [M_TILE, 128], target_memory=pl.Mem.Left)
                        else:
                            a1: pl.Tile[[M_TILE, 128], pl.FP8E4M3FN, pl.MemRef("mx_l0_a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(qa_data, 0, qa_offset + 128, [M_TILE, 128], target_memory=pl.Mem.Left)
                        if EXACT:
                            a1 = pl.set_validshape(a1, live, 128)
                        a1s: pl.Tile[[M_TILE, 4], pl.FP8E8M0, pl.MemRef("mx_l0_sa", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(au_scale, 0, pair_k + 4, [M_TILE, 4], target_memory=pl.Mem.LeftScale)
                        b1: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[1], pl.Mem.Right] = pl.tile.extract(wt, 128, 0, [128, 256], target_memory=pl.Mem.Right)
                        b1s: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(bu_scale, k // 32 + 4, 2048 + 0, [4, 256], target_memory=pl.Mem.RightScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                        if not CUBE_QB:
                            pl.system.set_intra_block(pl.cast(2 + stage, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                        if k == Q_LORA - 256:
                            low = pl.matmul_mx_acc(low, a1, a1s, b1, b1s, acc_phase=final_phase)
                            if clip:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
                                query = pl.store(pl.set_validshape(low, live, 256), [first, column + 0], query, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
                            elif M_TILE < 128:
                                query = pl.store(low, [first, column + 0], query, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            else:
                                query = pl.store(low, [first, column + 0], query, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                        else:
                            low = pl.matmul_mx_acc(low, a1, a1s, b1, b1s, acc_phase=partial_phase)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                        if not CUBE_QB:
                            pl.system.wait_intra_block(pl.cast(16 + stage, pl.INT32), pipe=pl.PipeType.MTE1)
                        b2: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[0], pl.Mem.Right] = pl.tile.extract(wt, 256, 0, [128, 256], target_memory=pl.Mem.Right)
                        b2s: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(bu_scale, k // 32 + 0, 2048 + 256, [4, 256], target_memory=pl.Mem.RightScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                        if k == 0:
                            high = pl.matmul_mx(a0, a0s, b2, b2s, acc_phase=partial_phase)
                        else:
                            high = pl.matmul_mx_acc(high, a0, a0s, b2, b2s, acc_phase=partial_phase)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                        b3: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("mx_l0_b", slots=2)[1], pl.Mem.Right] = pl.tile.extract(wt, 384, 0, [128, 256], target_memory=pl.Mem.Right)
                        b3s: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("mx_l0_sb", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(bu_scale, k // 32 + 4, 2048 + 256, [4, 256], target_memory=pl.Mem.RightScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                        if CUBE_QB:
                            if step < 8:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2 + stage)
                                next_column = ((step + 2) // 5 * DECODE_CLUSTERS + block) * 512
                                next_k = (step + 2) % 5 * 256
                                next_b: pl.Tile[[256, 640], pl.UINT8, pl.MemRef("B_q_weight", slots=2)[stage], pl.Mem.Mat] = pl.tile.create(
                                    [256, 640], pl.UINT8, target_memory=pl.Mem.Mat,
                                )
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2 + stage)
                                for stripe_q in pl.unroll(2):
                                    next_b = pl.tile.gather_row(
                                        next_b, q_rows, [0, stripe_q * 256], [next_column + stripe_q * 256, next_k], [256, 256],
                                    )
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2 + stage)
                        else:
                            pl.system.set_intra_block(pl.cast(18 + stage, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                        if k == Q_LORA - 256:
                            high = pl.matmul_mx_acc(high, a1, a1s, b3, b3s, acc_phase=final_phase)
                            if clip:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
                                query = pl.store(pl.set_validshape(high, live, 256), [first, column + 256], query, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
                            elif M_TILE < 128:
                                query = pl.store(high, [first, column + 256], query, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            else:
                                query = pl.store(high, [first, column + 256], query, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                        else:
                            high = pl.matmul_mx_acc(high, a1, a1s, b3, b3s, acc_phase=partial_phase)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                        step = step + 1
                    if SWEEPS == 1:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)
            if SWEEPS == 2:
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)

    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    # Both producers drain the final two L1 credits before releasing the task.
    pl.system.wait_intra_block(13, pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(29, pipe=pl.PipeType.MTE1)
    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    return partials, down, query


@pl.jit.inline(auto_scope=False)
def _project_hc_128(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    next_residual: pl.Tensor, next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor,
    SPLITS: pl.constexpr,
    CLIP: pl.constexpr,
    post_work: pl.Tensor,
):
    """Retain one 16 x 640 activation in UB per lane and share just its square sums."""
    block = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    split_rows = pl.tensor.dim(partials, 0) // SPLITS
    first = (2 * (block // SPLITS) + lane) * ROW_TILE
    split = block % SPLITS
    depth = split * (D // SPLITS)
    rms_offset = DECODE_PARTIAL_ROWS * MIX_PAD
    hc_offset = rms_offset + DECODE_PARTIAL_ROWS
    if CLIP:
        rows = pl.tensor.dim(previous, 0)
    else:
        rows = DECODE_PARTIAL_ROWS
    if not CLIP or first < rows:
        if CLIP:
            active = pl.min(ROW_TILE, rows - first)
        else:
            active = ROW_TILE
        pre_tile, post_tile, comb_tile = _post_coefficients(pre, post, comb, first, active)
        prior0, values0 = _post_inputs(previous, residual, first, depth, active, ROW_TILE, QUAD_HIDDEN_TILE, False)
        if not CLIP:
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        prior1, values1 = _post_inputs(previous, residual, first, depth + QUAD_HIDDEN_TILE, active, ROW_TILE, QUAD_HIDDEN_TILE, False)
        if not CLIP:
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
        activation = pl.create_tile([ROW_TILE * (D // SPLITS)], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        routes = pl.create_tile([ROW_TILE * HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        row_sums = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE * 2], pl.BF16, pl.MemRef("A_hc_post"), pl.Mem.Mat] = pl.create_tile(
            [32, HC_MULT * QUAD_HIDDEN_TILE * 2], dtype=pl.BF16, target_memory=pl.Mem.Mat,
        )
        if not CLIP:
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        _publish_slab_pairs(
            panel, prior0, values0, pre_tile, post_tile, comb_tile, routes, row_sums,
            next_residual, first, active, lane, 0, depth, ROW_TILE, ROW_TILE, SPLITS, 2, activation, D // SPLITS, 3 if not CLIP else 0,
        )
        if not CLIP:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
        _publish_slab_pairs(
            panel, prior1, values1, pre_tile, post_tile, comb_tile, routes, row_sums,
            next_residual, first, active, lane, 1, depth + QUAD_HIDDEN_TILE, ROW_TILE, ROW_TILE, SPLITS, 2, activation, D // SPLITS, 3 if not CLIP else 0,
        )
        target = pl.tensor.view(partials, [SPLITS * (MIX_PAD + 3), DECODE_PARTIAL_ROWS])
        outgoing = pl.set_validshape(pl.reshape(row_sums, [2, 32]), 2, active)
        if not CLIP:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
        pl.store(outgoing, [split * (MIX_PAD + 3) + MIX_PAD, first], target)
        if not CLIP:
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 1)
        pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
        pl.system.sync_set(3, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        if not CLIP:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
        gain = pl.load(norm_weight, [depth], [D // SPLITS], target_memory=pl.Mem.Vec)
        pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        matrix = pl.tensor.view(partials, [SPLITS, split_rows * MIX_PAD])
        if not CLIP:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 1)
        sums = pl.load(matrix, [0, rms_offset + first], [SPLITS, ROW_TILE], target_memory=pl.Mem.Vec)
        values = pl.reshape(sums, [SPLITS * ROW_TILE])
        if not CLIP:
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
        y = _norm_hidden_tile(activation, values, gain, ROW_TILE, D // SPLITS, SPLITS, ROW_TILE, 0, 4 if CLIP else 2, False)
        quant = pl.create_tile([ROW_TILE * (D // SPLITS)], dtype=pl.INT8, target_memory=pl.Mem.Vec)
        sf = pl.create_tile([D // SPLITS // 64 * ROW_TILE], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        if CLIP:
            _quantize_groups(y, quant, sf, 0, ROW_TILE, D // SPLITS, False, True, 64, ROW_TILE, True, 1, 128)
            # Write 32-byte NZ blocks in the order consumed by the first projection.
            # The first 64 BF16 work rows hold 128 rows of paired FP8 input data.
            words = pl.tensor.view(post_work, [DECODE_PARTIAL_ROWS // 2, D], offsets=[0, 0])
            columns = pl.tensor.view(words, [D // 32, DECODE_PARTIAL_ROWS * 16])
            packed = pl.reinterpret_view(quant, pl.BF16, shape=[D // SPLITS // 32, ROW_TILE * 16])
            pl.store(packed, [depth // 32, first * 16], columns)
            scale_tile = pl.reinterpret_view(sf, pl.INT16, shape=[D // SPLITS // 64, ROW_TILE])
            pl.store(pl.set_validshape(scale_tile, D // SPLITS // 64, active), [depth // 64, first], scales)
        else:
            _quantize_groups(y, quant, sf, 0, ROW_TILE, D // SPLITS, False, True, 64, ROW_TILE, True, 1, 128)
            # Write 32-byte NZ blocks in the order consumed by the first projection.
            columns = pl.tensor.view(payload, [D // 32, DECODE_PARTIAL_ROWS * 32])
            fp8_columns = pl.reinterpret_view(quant, pl.FP8E4M3FN, shape=[D // SPLITS // 32, ROW_TILE * 32])
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 5)
            pl.store(fp8_columns, [depth // 32, first * 32], columns)
            scale_tile = pl.reinterpret_view(sf, pl.INT16, shape=[D // SPLITS // 64, ROW_TILE])
            pl.store(scale_tile, [depth // 64, first], scales)
    else:
        for slot in pl.unroll(2):
            pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
            pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
            pl.system.set_intra_block(6, pipe=pl.PipeType.MTE3)
        pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
        pl.system.sync_set(3, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    if not CLIP:
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 2)
    _projection_ready()
    if not CLIP:
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 2)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
    if lane == 0 or (CLIP and block * 4 >= rows):
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    else:
        mix_first = block * 4
        if CLIP:
            mix_count = pl.min(4, rows - mix_first)
        else:
            mix_count = 4
        inv = _stream_inverse(partials, mix_first, split_rows, hc_offset, NORM_ROW_TILE, SPLITS, 3 if not CLIP else 0)
        if not CLIP:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        _hc_sinkhorn_tile(inv, partials, scale, base, next_pre, next_post, next_comb,
                          mix_first, mix_count, rows, mix_first, ROW_TILE, True, MHC_PROJECT_SPLITS, not CLIP, 0, 3 if not CLIP else 0)
    if not CLIP:
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return next_residual, next_pre, next_post, next_comb, payload, scales


@pl.jit.incore(level=pl.Level.AIV)
def _mhc_project_vector(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    down: pl.Tensor, packed: pl.Tensor, weight: pl.Tensor, rope: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor], next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    latent: pl.Out[pl.Tensor], latent_sf: pl.Out[pl.Tensor],
    splits: pl.constexpr, lane_rows: pl.constexpr, clip: pl.constexpr, M_TILE: pl.constexpr, band: pl.constexpr,
    ONE_TILE: pl.constexpr,
):
    pl.func_attr({
        "split_aiv": True,
        "split": pl.SplitMode.NONE,
    })
    rows = pl.tensor.dim(previous, 0)
    if M_TILE == DECODE_PARTIAL_ROWS and (not clip or ONE_TILE):
        next_residual, next_pre, next_post, next_comb, payload, scales = _project_hc_128(
            previous, residual, pre, post, comb, scale, base, norm_weight, partials,
            next_residual, next_pre, next_post, next_comb, payload, scales, MHC_PROJECT_SPLITS, clip, normalized,
        )
    else:
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mhc_decode_vectors(
            rows, previous, residual, pre, post, comb, scale, base, norm_weight, partials,
            next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
            splits, lane_rows, clip, False, ONE_TILE, band if M_TILE == 256 and clip else 0,
            2 if splits == WIDE_DECODE_SPLITS or (lane_rows > 0 and M_TILE <= 80) else 0,
        )
    cache, latent, latent_sf = _decode_qkv_vector(
        down, packed, weight, rope, positions, slots, cache, latent, latent_sf, M_TILE, band, clip and not ONE_TILE, not clip,
        (M_TILE == 128 and not clip) or M_TILE <= 80,
    )
    return cache, next_residual, next_pre, next_post, next_comb, payload, normalized, scales, latent, latent_sf


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mhc_project_group(
    rows: pl.Scalar[pl.INDEX], previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor,
    post: pl.Tensor, comb: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    norm_weight: pl.Tensor, packed: pl.Tensor, weight: pl.Tensor, rope: pl.Tensor,
    positions: pl.Tensor, slots: pl.Tensor, cache: pl.InOut[pl.Tensor],
    partials: pl.InOut[pl.Tensor], payload: pl.InOut[pl.Tensor], scales: pl.InOut[pl.Tensor],
    down: pl.InOut[pl.Tensor], latent: pl.InOut[pl.Tensor], latent_sf: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    splits: pl.constexpr, lane_rows: pl.constexpr, clip: pl.constexpr, M_TILE: pl.constexpr, band: pl.constexpr,
    ONE_TILE: pl.constexpr,
):
    partials, down, query = _mhc_project_cube(
        rows, function, payload, scales, packed, latent, latent_sf, normalized, partials, down, query, splits, lane_rows, M_TILE, 512 if M_TILE <= 64 else 256, clip and not ONE_TILE,
        pl.AccPhase.Unspecified if clip and not ONE_TILE and M_TILE != 256 else pl.AccPhase.Partial,
        pl.AccPhase.Unspecified if clip and not ONE_TILE and M_TILE != 256 else pl.AccPhase.Final,
        2 if ((not clip or ONE_TILE) and M_TILE == DECODE_PARTIAL_ROWS) or M_TILE <= 80 else 1,
        ONE_TILE, not clip, (M_TILE == 128 and not clip) or M_TILE <= 80,
    )
    cache, next_residual, next_pre, next_post, next_comb, payload, normalized, scales, latent, latent_sf = _mhc_project_vector(
        previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        down, packed, weight, rope, positions, slots, cache, next_residual,
        next_pre, next_post, next_comb, payload, normalized, scales, latent, latent_sf,
        splits, lane_rows, clip, M_TILE, band, ONE_TILE,
    )
    return (
        cache, partials, payload, scales, down, latent, latent_sf, next_residual, next_pre, next_post,
        next_comb, normalized, query,
    )


@pl.jit.inline(auto_scope=False)
def _launch_mhc_project(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Tensor, next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    normalized: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor,
    packed: pl.Tensor, weight: pl.Tensor, rope: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
    cache: pl.Tensor, query: pl.Tensor, splits: pl.constexpr, lane_rows: pl.constexpr,
    clip: pl.constexpr, M_TILE: pl.constexpr, band: pl.constexpr,
    ONE_TILE: pl.constexpr,
):
    clusters = pl.system.available_cluster_count()
    rows = pl.tensor.dim(previous, 0)
    live = pl.reshape(previous, [rows, D])
    if clip and M_TILE == 256:
        padded = WIDE_DECODE_TOKENS
    else:
        padded = (rows + 2 * ROW_TILE - 1) // (2 * ROW_TILE) * (2 * ROW_TILE)
    if lane_rows > 0:
        split_rows = pl.max(padded, (DECODE_CLUSTERS // splits) * 2 * ROW_TILE) + 2 * STATS_TOKEN_STRIDE // MIX_PAD
    else:
        split_rows = padded + 3 * padded // MIX_PAD
    partials = pl.create_tensor([splits * split_rows, MIX_PAD], dtype=pl.FP32)
    down = pl.create_tensor([rows, QKV_WIDTH], dtype=pl.BF16)
    latent = pl.create_tensor([rows, Q_LORA], dtype=pl.FP8E4M3FN)
    latent_sf = pl.create_tensor([rows, 32], dtype=pl.INT16)
    with pl.spmd(clusters, sync_start=True, name_hint="mhc_project"):
        _mhc_project_group(
            padded, live, residual, pre, post, comb, function, scale, base, norm_weight,
            packed, weight, rope, positions, slots, cache, partials, payload, scales, down, latent, latent_sf,
            next_residual, next_pre, next_post, next_comb, normalized, query,
            splits, lane_rows, clip, M_TILE, band, ONE_TILE,
        )


@pl.jit.inline(auto_scope=False)
def mhc_project(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor, post_mix: pl.Tensor,
    residual_mix: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor], next_mix: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], weights: pl.Tensor, kv_norm: pl.Tensor,
    rope: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, window: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
):
    """Project the HC activation and update the local KV window in a single MIX task."""
    rows = pl.tensor.dim(previous, 0)
    clusters = pl.system.available_cluster_count()
    extent = pl.tensor.dim(residual, 0)
    residual_flat = pl.reshape(residual, [extent, HC_DIM])
    next_flat = pl.reshape(next_residual, [extent, HC_DIM])
    pre = pl.reshape(pre_mix, [extent, HC_MULT])
    post = pl.reshape(post_mix, [extent, HC_MULT])
    comb = pl.reshape(residual_mix, [extent, HC_MULT * HC_MULT])
    out_pre = pl.reshape(next_pre, [extent, HC_MULT])
    out_post = pl.reshape(next_post, [extent, HC_MULT])
    out_comb = pl.reshape(next_mix, [extent, HC_MULT * HC_MULT])
    scale_row = pl.reshape(scale, [1, 3])
    base_row = pl.reshape(base, [1, MIX_HC])
    cache = pl.reshape(window, [pl.tensor.dim(window, 0) * pl.tensor.dim(window, 1), WINDOW_CACHE_BYTES])
    if clusters != DECODE_CLUSTERS:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, 1, 0, True, 128, 4, False,
        )
    elif rows > 0 and rows <= SMALL_DECODE_TOKENS:
        # Mask the 32-row tile for short batches so the Cube loads Q-B weights directly into L1.
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, SMALL_K_SPLITS, ROW_TILE // 2, True, 32, 1, True,
        )
    elif rows > SMALL_DECODE_TOKENS and rows <= MEDIUM_DECODE_TOKENS:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, SMALL_K_SPLITS, ROW_TILE, True, 64, 2, True,
        )
    elif rows > MEDIUM_DECODE_TOKENS and rows <= DECODE_TOKENS:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, MHC_PROJECT_SPLITS, DECODE_LANE_ROWS, True, 80, 3, True,
        )
    elif rows == DECODE_PARTIAL_ROWS:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, MHC_PROJECT_SPLITS, 0, False, 128, 4, False,
        )
    elif rows == WIDE_DECODE_TOKENS:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, WIDE_DECODE_SPLITS, 0, False, 256, 8, False,
        )
    elif rows > DECODE_TOKENS and rows <= 96:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, MHC_PROJECT_SPLITS, 0, True, 96, 3, True,
        )
    elif rows > 96 and rows < DECODE_PARTIAL_ROWS:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, MHC_PROJECT_SPLITS, 0, True, 128, 4, True,
        )
    elif rows > DECODE_PARTIAL_ROWS and rows <= 160:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, WIDE_DECODE_SPLITS, 0, True, 256, 5, False,
        )
    elif rows > 160 and rows <= 192:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, WIDE_DECODE_SPLITS, 0, True, 256, 6, False,
        )
    elif rows > 192 and rows <= 224:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, WIDE_DECODE_SPLITS, 0, True, 256, 7, False,
        )
    elif rows > 224 and rows < WIDE_DECODE_TOKENS:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, WIDE_DECODE_SPLITS, 0, True, 256, 8, False,
        )
    else:
        _launch_mhc_project(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            next_flat, out_pre, out_post, out_comb, normalized, payload, scales,
            weights, kv_norm, rope, positions, slots, cache, query, MHC_PROJECT_SPLITS, 0, True, 128, 4, False,
        )


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_reduce_mix(
    partials: pl.Tensor, squares: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
):
    """Reduce split-K projection and compute all three HC mixes in registers."""
    pre_flat = pl.tensor.view(pre, [1, rows * 4])
    post_flat = pl.tensor.view(post, [1, rows * 4])
    out = pl.tensor.view(mix, [rows, 16])
    bias_flat = pl.tensor.view(base, [1, MIX_HC])
    scale_flat = pl.tensor.view(scale, [1, 3])
    blocks = (rows + 3) // 4
    workers = pl.tile.get_block_num()
    worker = pl.tile.get_block_idx()
    bias = pl.reshape(pl.load(bias_flat, [0, 0], [1, 32], valid_shape=[1, MIX_HC], target_memory=pl.Mem.Vec), [32])
    scale_values = pl.reshape(pl.load(scale_flat, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.Mem.Vec), [8])
    for block in pl.range(worker, blocks, workers):
        first = block * 4
        live = pl.min(4, rows - first)
        acc = pl.load(partials, [0, first, 0], [PROJECTION_SPLITS, 4, MIX_HC], target_memory=pl.Mem.Vec)
        flat = pl.reshape(acc, [PROJECTION_SPLITS, 4 * MIX_HC])
        sums = pl.reshape(pl.tile.col_sum(flat), [4 * MIX_HC])
        square_blocks = pl.load(squares, [0, first], [PROJECTION_SPLITS, 8], valid_shape=[PROJECTION_SPLITS, 4], target_memory=pl.Mem.Vec)
        square = pl.reshape(pl.tile.col_sum(square_blocks), [8])
        pre_values = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        post_values = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        dest = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            pl.reg.mem_bar("VST_VLD")
            small = pl.reg.active_mask(16, lanes=64)
            full = pl.reg.full_mask(lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            col = pl.reg.bitwise_and(lane, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), small)
            tk = pl.reg.shift_rights(lane, 2, small)
            index = pl.reg.add(pl.reg.shift_lefts(tk, 4, small), pl.reg.shift_lefts(tk, 3, small), small)
            index = pl.reg.add(index, col, small)
            post_index = pl.reg.adds(index, 4, small)
            sq = pl.reg.gather(square, tk, small)
            variance = pl.reg.adds(pl.reg.muls(sq, HC_DIM_INV, small), NORM_EPS, small)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            inverse = pl.reg.sqrt(pl.reg.div(one, variance, small), small)
            b0 = pl.reg.gather(bias, col, small)
            b1 = pl.reg.gather(bias, pl.reg.adds(col, 4, small), small)
            s0 = pl.reg.broadcast(pl.reg.load(scale_values, 0, lanes=1), lanes=64, dtype=pl.FP32)
            s1 = pl.reg.broadcast(pl.reg.load(scale_values, 1, lanes=1), lanes=64, dtype=pl.FP32)
            v0 = pl.reg.mul(pl.reg.gather(sums, index, small), inverse, small)
            v1 = pl.reg.mul(pl.reg.gather(sums, post_index, small), inverse, small)
            pre_val = pl.reg.add(pl.reg.mul(v0, s0, small), b0, small)
            post_val = pl.reg.add(pl.reg.mul(v1, s1, small), b1, small)
            pre_neg = pl.reg.muls(pre_val, -1.0, small)
            post_neg = pl.reg.muls(post_val, -1.0, small)
            pre_exp = pl.reg.exp(pre_neg, small)
            post_exp = pl.reg.exp(post_neg, small)
            pre_denom = pl.reg.adds(pre_exp, 1.0, small)
            post_denom = pl.reg.adds(post_exp, 1.0, small)
            pre_sig = pl.reg.div(one, pre_denom, small)
            post_sig = pl.reg.div(one, post_denom, small)
            _pre = pl.reg.store(pre_values, 0, pl.reg.adds(pre_sig, HC_EPS, small), small)
            _post = pl.reg.store(post_values, 0, pl.reg.muls(post_sig, 2.0, small), small)
            inner = pl.reg.bitwise_and(lane, pl.reg.broadcast(15, lanes=64, dtype=pl.UINT32), full)
            token = pl.reg.bitwise_and(lane, pl.reg.broadcast(48, lanes=64, dtype=pl.UINT32), full)
            tk16 = pl.reg.shift_rights(lane, 4, full)
            comb_index = pl.reg.add(pl.reg.shift_lefts(tk16, 4, full), pl.reg.shift_lefts(tk16, 3, full), full)
            comb_index = pl.reg.add(comb_index, pl.reg.adds(inner, 8, full), full)
            sqw = pl.reg.gather(square, tk16, full)
            varw = pl.reg.adds(pl.reg.muls(sqw, HC_DIM_INV, full), NORM_EPS, full)
            invw = pl.reg.sqrt(pl.reg.div(one, varw, full), full)
            b2 = pl.reg.gather(bias, pl.reg.adds(inner, 8, full), full)
            s2 = pl.reg.broadcast(pl.reg.load(scale_values, 2, lanes=1), lanes=64, dtype=pl.FP32)
            raw = pl.reg.mul(pl.reg.gather(sums, comb_index, full), invw, full)
            value = pl.reg.add(pl.reg.mul(raw, s2, full), b2, full)
            colw = pl.reg.bitwise_and(inner, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), full)
            roww = pl.reg.shift_rights(inner, 2, full)
            perm = pl.reg.add(pl.reg.add(token, pl.reg.shift_lefts(colw, 2, full), full), roww, full)
            perm1 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
            perm2 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32), full)
            maximum_pair = pl.reg.maximum(value, pl.reg.gather_lanes(value, perm1), full)
            maximum = pl.reg.maximum(maximum_pair, pl.reg.gather_lanes(maximum_pair, perm2), full)
            value = pl.reg.exp(pl.reg.sub(value, maximum, full), full)
            total_pair = pl.reg.add(value, pl.reg.gather_lanes(value, perm1), full)
            total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
            value = pl.reg.adds(pl.reg.div(value, total, full), HC_EPS, full)
            tr = pl.reg.gather_lanes(value, perm)
            total_pair = pl.reg.add(tr, pl.reg.gather_lanes(tr, perm1), full)
            total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
            tr = pl.reg.div(tr, pl.reg.adds(total, HC_EPS, full), full)
            cur = pl.reg.gather_lanes(tr, perm)
            for iteration, (cur,) in pl.hardware_loop(HC_SINKHORN_ITER - 1, init_values=(cur,)):
                total_pair = pl.reg.add(cur, pl.reg.gather_lanes(cur, perm1), full)
                total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
                cur = pl.reg.div(cur, pl.reg.adds(total, HC_EPS, full), full)
                tr = pl.reg.gather_lanes(cur, perm)
                total_pair = pl.reg.add(tr, pl.reg.gather_lanes(tr, perm1), full)
                total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
                tr = pl.reg.div(tr, pl.reg.adds(total, HC_EPS, full), full)
                cur = pl.reg.gather_lanes(tr, perm)
                cur = pl.yield_(cur)
            _mix = pl.reg.store(dest, 0, cur, full)
        pre_tile = pl.set_validshape(pl.reshape(pre_values, [1, 64]), 1, live * 4)
        pl.store(pre_tile, [0, first * 4], pre_flat)
        post_tile = pl.set_validshape(pl.reshape(post_values, [1, 64]), 1, live * 4)
        pl.store(post_tile, [0, first * 4], post_flat)
        mix_tile = pl.set_validshape(pl.reshape(dest, [4, 16]), live, 16)
        pl.store(mix_tile, [first, 0], out)


    return pre, post, mix


@pl.jit.inline
def _hc_quantize_native_row(
    normalized: pl.Tile[[1, D], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[16, HC_MX_SCALE_GROUPS], pl.UINT8, pl.Mem.Vec],
    local: pl.Scalar[pl.INDEX],
):
    """Round 32-value BF16 groups upward to their E8M0 scales and store E4M3 bytes."""
    source = pl.reshape(normalized, [D])
    payload_tile = pl.create_tile([D], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    payload_words = pl.reinterpret_view(payload_tile, pl.UINT32, shape=[D // 4])
    packed_flat = pl.reshape(packed, [16 * HC_MX_SCALE_GROUPS])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        wide_mask = pl.reg.full_mask(lanes=256)
        group_mask = pl.reg.full_mask(lanes=8)
        # BF16 magnitude bits encode the upward-rounded E8M0 exponent of amax / 448.
        abs_mask = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
        exp_bias = pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16)
        exp_mask = pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16)
        inv_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
        for batch in pl.hardware_loop(D // 256):
            values = pl.reg.load(source, batch * 256, lanes=256)
            bits = pl.reg.interpret_cast(values, dtype=pl.UINT16)
            magnitude = pl.reg.bitwise_and(bits, abs_mask, wide_mask)
            maxima = pl.reg.reduce_max(magnitude, wide_mask, group_size=32)
            bounded = pl.reg.maximums(maxima, 14433, group_mask)
            exponent = pl.reg.sub(bounded, exp_bias, group_mask)
            shared = pl.reg.bitwise_and(exponent, exp_mask, group_mask)
            inv = pl.reg.sub(inv_bias, shared, group_mask)
            reciprocal = pl.reg.interpret_cast(pl.reg.group_broadcast(inv, lanes=256), dtype=pl.BF16)
            scaled = pl.reg.mul(values, reciprocal)
            wide = pl.reg.convert(scaled, dtype=pl.FP32)
            fp8 = pl.reg.convert(wide, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            words = pl.reg.interpret_cast(fp8, dtype=pl.UINT32)
            _payload = pl.reg.store(payload_words, batch * 64, words)
            code = pl.reg.shift_rights(shared, 7, group_mask)
            byte_codes = pl.reg.convert(code, dtype=pl.UINT8, saturate=False)
            _codes = pl.reg.store(packed_flat, local * HC_MX_SCALE_GROUPS + batch * 8, byte_codes, group_mask)
    return pl.reshape(payload_tile, [1, D])


@pl.jit.inline
def _hc_collapse_rows(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    output: pl.Tensor,
    norm_weight: pl.Tensor,
    raw_output: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX],
    worker_limit: pl.constexpr,
    row_tile: pl.constexpr,
    store_raw: pl.constexpr,
):
    """Normalize the BF16 collapse and optionally retain the raw collapse."""
    tokens = pl.tensor.dim(x_hc, 0)
    x_flat = pl.reshape(x_hc, [tokens, HC_DIM])
    mix_flat = pl.reshape(pre_mix, [1, tokens * HC_MULT])
    work_rows = tokens
    workers = pl.min((work_rows + row_tile - 1) // row_tile, pl.min(worker_limit, pl.system.available_aiv_count()))
    with pl.spmd(
        pl.max(workers, 1),
        name_hint="hc_collapse_norm",
        allow_early_resolve=True,
    ):
        block = pl.tile.get_block_idx()
        gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
        for start in pl.range(block * row_tile, tokens, pl.tile.get_block_num() * row_tile):
            rows = pl.min(row_tile, tokens - start)
            mix = pl.load(
                mix_flat, [0, start * HC_MULT], [1, MIX_PAD],
                valid_shape=[1, rows * HC_MULT], target_memory=pl.MemorySpace.Vec,
            )
            for local in pl.pipeline(rows, stage=2):
                row = start + local
                source = pl.load(x_flat, [row, 0], [1, HC_DIM], target_memory=pl.MemorySpace.Vec)
                source = pl.reshape(source, [HC_DIM])
                collapsed = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.MemorySpace.Vec)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    mix0 = pl.reg.load(mix, offset=local * HC_MULT, lanes=1)
                    mix1 = pl.reg.load(mix, offset=local * HC_MULT + 1, lanes=1)
                    mix2 = pl.reg.load(mix, offset=local * HC_MULT + 2, lanes=1)
                    mix3 = pl.reg.load(mix, offset=local * HC_MULT + 3, lanes=1)
                    p0 = pl.reg.broadcast(mix0, lanes=64, dtype=pl.FP32)
                    p1 = pl.reg.broadcast(mix1, lanes=64, dtype=pl.FP32)
                    p2 = pl.reg.broadcast(mix2, lanes=64, dtype=pl.FP32)
                    p3 = pl.reg.broadcast(mix3, lanes=64, dtype=pl.FP32)
                    for chunk in pl.hardware_loop(D // 64):
                        offset = chunk * 64
                        stream0 = pl.reg.convert(pl.reg.load(source, offset=offset, lanes=64), dtype=pl.FP32)
                        x0 = pl.reg.mul(stream0, p0, full)
                        stream1 = pl.reg.convert(pl.reg.load(source, offset=D + offset, lanes=64), dtype=pl.FP32)
                        x1 = pl.reg.mul(stream1, p1, full)
                        stream2 = pl.reg.convert(pl.reg.load(source, offset=2 * D + offset, lanes=64), dtype=pl.FP32)
                        x2 = pl.reg.mul(stream2, p2, full)
                        stream3 = pl.reg.convert(pl.reg.load(source, offset=3 * D + offset, lanes=64), dtype=pl.FP32)
                        x3 = pl.reg.mul(stream3, p3, full)
                        value = pl.reg.add(pl.reg.add(pl.reg.add(x0, x1, full), x2, full), x3, full)
                        rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                        _stored = pl.reg.store(collapsed, offset=offset, value=rounded, mask=full)
                collapsed = pl.reshape(collapsed, [1, D])
                if store_raw:
                    pl.store(collapsed, [row, 0], raw_output)
                if row < active_rows:
                    normalized = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
                    normalized = pl.reshape(normalized, [1, D])
                    pl.store(normalized, [row, 0], output)
                else:
                    zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                    pl.store(zero, [row, 0], output)
                    if store_raw:
                        pl.store(zero, [row, 0], raw_output)
    return output


@pl.jit.inline(auto_scope=False)
def hc_head_norm(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Tensor,
    worker_limit: pl.constexpr,
):
    """Collapse HC streams and normalize their rounded BF16 values."""
    tokens = pl.tensor.dim(x_hc, 0)
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, output, tokens, worker_limit, PRE_NORM_T_TILE,
        store_raw=False,
    )


@pl.jit.inline(auto_scope=False)
def hc_head_norm_store(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor,
    output: pl.Tensor,
    collapsed: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    worker_limit: pl.constexpr,
):
    """Store collapsed and normalized active rows and zero both padded tails."""
    tokens = pl.tensor.dim(x_hc, 0)
    active_rows = pl.max(pl.min(pl.cast(num_tokens, pl.INDEX), tokens), 0)
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, collapsed, active_rows,
        worker_limit, PRE_NORM_STORE_T_TILE, store_raw=True,
    )


@pl.jit.inline
def zero_bf16_padding(x: pl.Tensor, valid_rows: pl.Scalar[pl.INT32]):
    """Zero padding rows beyond the local active token count."""
    tokens = pl.tensor.dim(x, 0)
    if tokens > 0 and valid_rows < tokens:
        tiles = (tokens - valid_rows + PADDING_ROW_TILE - 1) // PADDING_ROW_TILE
        workers = pl.min(pl.min(tiles, 32), pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="zero_bf16_padding"):
            for first in pl.range(valid_rows + worker * PADDING_ROW_TILE, tokens, workers * PADDING_ROW_TILE):
                if first + PADDING_ROW_TILE <= tokens:
                    x[first : first + PADDING_ROW_TILE, 0:D] = pl.full([PADDING_ROW_TILE, D], dtype=pl.BF16, value=0.0)
                else:
                    for row in pl.range(pl.max(first, valid_rows), tokens):
                        x[row : row + 1, 0:D] = pl.full([1, D], dtype=pl.BF16, value=0.0)


@pl.jit.incore
def _hc_capture(
    row_indices: pl.Tensor,
    residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT * D], pl.BF16]],
    captured: pl.InOut[pl.Tensor[[T_DYN, 3 * D], pl.BF16]],
    active_rows: pl.Scalar[pl.INT32],
    column: pl.Scalar[pl.INT32],
    launch_rows: pl.Scalar[pl.INDEX],
    clear_suffix: pl.constexpr,
    indexed: pl.constexpr,
):
    """Average the four BF16 residual streams into one captured column."""
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    block_rows = (active_rows + workers - 1) // workers
    first = pl.min(block * block_rows, active_rows)
    last = pl.min(first + block_rows, active_rows)
    for row in pl.pipeline(first, last, 1, stage=2):
        source = row
        if indexed:
            source = pl.cast(pl.read(row_indices, [row]), pl.INDEX)
        view = pl.load(residual, [source, 0], [1, HC_MULT * D], target_memory=pl.Mem.Vec)
        inputs = pl.reshape(view, [HC_MULT * D])
        mean = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=LANES)
            for part in pl.hardware_loop(D // LANES):
                offset = part * LANES
                x0 = pl.reg.convert(pl.reg.load(inputs, offset, lanes=LANES), dtype=pl.FP32)
                x1 = pl.reg.convert(pl.reg.load(inputs, D + offset, lanes=LANES), dtype=pl.FP32)
                x2 = pl.reg.convert(pl.reg.load(inputs, 2 * D + offset, lanes=LANES), dtype=pl.FP32)
                x3 = pl.reg.convert(pl.reg.load(inputs, 3 * D + offset, lanes=LANES), dtype=pl.FP32)
                total = pl.reg.add(x0, x1, mask)
                total = pl.reg.add(total, x2, mask)
                total = pl.reg.add(total, x3, mask)
                average = pl.reg.muls(total, 0.25, mask)
                bf16 = pl.reg.convert(average, dtype=pl.BF16, rounding="R", saturate=False)
                _stored = pl.reg.store(mean, offset, bf16, mask)
        pl.store(pl.reshape(mean, [1, D]), [row, column], captured)
    if clear_suffix:
        for row in pl.range(active_rows + block, launch_rows, workers):
            zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
            pl.store(zero, [row, column], captured)
    return residual, captured


@pl.jit.inline(auto_scope=False)
def hc_capture(
    residual: pl.InOut[pl.Tensor], captured: pl.InOut[pl.Tensor],
    active_rows: pl.Scalar[pl.INT32], column: pl.Scalar[pl.INT32],
    launch_rows: pl.Scalar[pl.INDEX], clear_suffix: pl.constexpr,
):
    """Capture active residual rows and optionally initialize the planned suffix."""
    workers = pl.max(1, pl.min(launch_rows, pl.system.available_aiv_count()))
    row_indices = pl.create_tensor([1], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="hc_capture"):
        _hc_capture(row_indices, residual, captured, active_rows, column, launch_rows, clear_suffix, False)


@pl.jit.inline(auto_scope=False)
def hc_capture_indexed(
    residual: pl.Tensor, captured: pl.Tensor, row_indices: pl.Tensor,
    active_rows: pl.Scalar[pl.INT32], column: pl.Scalar[pl.INT32],
):
    """Capture the selected residual rows in compact order."""
    launch_rows = pl.cast(active_rows, pl.INDEX)
    workers = pl.max(1, pl.min(launch_rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="hc_capture_indexed"):
        _hc_capture(row_indices, residual, captured, active_rows, column, launch_rows, False, True)


@pl.jit.inline
def hc_post(
    x: pl.Tensor, residual: pl.Tensor, post: pl.Tensor,
    comb: pl.Tensor, output: pl.Out[pl.Tensor], width: pl.constexpr,
    deps: pl.Array[2, pl.TASK_ID], dep_count: pl.constexpr,
):
    """Accumulate HC_MULT post in FP32 and store the residual in BF16."""
    tokens = pl.tensor.dim(x, 0)
    post = pl.reshape(post, [tokens, HC_MULT])
    comb = pl.reshape(comb, [tokens, HC_MULT * HC_MULT])
    residual = pl.reshape(residual, [tokens * HC_MULT, D])
    out = pl.reshape(output, [tokens * HC_MULT, D])
    tiles = tokens * (D // width)
    workers = pl.min(tiles, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="hc_post", deps=[deps[i] for i in range(dep_count)]):
        block = pl.tile.get_block_idx()
        block_tiles = (tiles + workers - 1) // workers
        # Give idle workers an empty pipeline range, including its stage-2 tail.
        first = pl.min(block * block_tiles, tiles)
        last = pl.min(first + block_tiles, tiles)
        for work in pl.pipeline(first, last, 1, stage=2):
            row = work % tokens
            col = work // tokens * width
            value = pl.reshape(pl.load(x, [row, col], [1, width], target_memory=pl.Mem.Vec), [width])
            streams = pl.load(residual, [row * HC_MULT, col], [HC_MULT, width], target_memory=pl.Mem.Vec)
            streams = pl.reshape(streams, [HC_MULT * width])
            mix = pl.reshape(pl.load(comb, [row, 0], [1, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec), [HC_MULT * HC_MULT])
            weights = pl.load(post, [row, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
            weights = pl.reshape(weights, [8])
            result = pl.create_tile([HC_MULT * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=LANES)
                p0 = pl.reg.broadcast(pl.reg.load(weights, 0, lanes=1), lanes=LANES, dtype=pl.FP32)
                c00 = pl.reg.broadcast(pl.reg.load(mix, 0, lanes=1), lanes=LANES, dtype=pl.FP32)
                c10 = pl.reg.broadcast(pl.reg.load(mix, 4, lanes=1), lanes=LANES, dtype=pl.FP32)
                c20 = pl.reg.broadcast(pl.reg.load(mix, 8, lanes=1), lanes=LANES, dtype=pl.FP32)
                c30 = pl.reg.broadcast(pl.reg.load(mix, 12, lanes=1), lanes=LANES, dtype=pl.FP32)
                p1 = pl.reg.broadcast(pl.reg.load(weights, 1, lanes=1), lanes=LANES, dtype=pl.FP32)
                c01 = pl.reg.broadcast(pl.reg.load(mix, 1, lanes=1), lanes=LANES, dtype=pl.FP32)
                c11 = pl.reg.broadcast(pl.reg.load(mix, 5, lanes=1), lanes=LANES, dtype=pl.FP32)
                c21 = pl.reg.broadcast(pl.reg.load(mix, 9, lanes=1), lanes=LANES, dtype=pl.FP32)
                c31 = pl.reg.broadcast(pl.reg.load(mix, 13, lanes=1), lanes=LANES, dtype=pl.FP32)
                p2 = pl.reg.broadcast(pl.reg.load(weights, 2, lanes=1), lanes=LANES, dtype=pl.FP32)
                c02 = pl.reg.broadcast(pl.reg.load(mix, 2, lanes=1), lanes=LANES, dtype=pl.FP32)
                c12 = pl.reg.broadcast(pl.reg.load(mix, 6, lanes=1), lanes=LANES, dtype=pl.FP32)
                c22 = pl.reg.broadcast(pl.reg.load(mix, 10, lanes=1), lanes=LANES, dtype=pl.FP32)
                c32 = pl.reg.broadcast(pl.reg.load(mix, 14, lanes=1), lanes=LANES, dtype=pl.FP32)
                p3 = pl.reg.broadcast(pl.reg.load(weights, 3, lanes=1), lanes=LANES, dtype=pl.FP32)
                c03 = pl.reg.broadcast(pl.reg.load(mix, 3, lanes=1), lanes=LANES, dtype=pl.FP32)
                c13 = pl.reg.broadcast(pl.reg.load(mix, 7, lanes=1), lanes=LANES, dtype=pl.FP32)
                c23 = pl.reg.broadcast(pl.reg.load(mix, 11, lanes=1), lanes=LANES, dtype=pl.FP32)
                c33 = pl.reg.broadcast(pl.reg.load(mix, 15, lanes=1), lanes=LANES, dtype=pl.FP32)
                for part in pl.hardware_loop(width // LANES):
                    i = part * LANES
                    activation = pl.reg.convert(pl.reg.load(value, i, lanes=LANES), dtype=pl.FP32)
                    r0 = pl.reg.convert(pl.reg.load(streams, i, lanes=LANES), dtype=pl.FP32)
                    r1 = pl.reg.convert(pl.reg.load(streams, width + i, lanes=LANES), dtype=pl.FP32)
                    r2 = pl.reg.convert(pl.reg.load(streams, 2 * width + i, lanes=LANES), dtype=pl.FP32)
                    r3 = pl.reg.convert(pl.reg.load(streams, 3 * width + i, lanes=LANES), dtype=pl.FP32)
                    acc0 = pl.reg.mul(activation, p0, mask)
                    acc0 = pl.reg.mula(acc0, r0, c00, mask)
                    acc0 = pl.reg.mula(acc0, r1, c10, mask)
                    acc0 = pl.reg.mula(acc0, r2, c20, mask)
                    acc0 = pl.reg.mula(acc0, r3, c30, mask)
                    bf0 = pl.reg.convert(acc0, dtype=pl.BF16, rounding="R", saturate=False)
                    _store0 = pl.reg.store(result, 0 * width + i, bf0, mask)
                    acc1 = pl.reg.mul(activation, p1, mask)
                    acc1 = pl.reg.mula(acc1, r0, c01, mask)
                    acc1 = pl.reg.mula(acc1, r1, c11, mask)
                    acc1 = pl.reg.mula(acc1, r2, c21, mask)
                    acc1 = pl.reg.mula(acc1, r3, c31, mask)
                    bf1 = pl.reg.convert(acc1, dtype=pl.BF16, rounding="R", saturate=False)
                    _store1 = pl.reg.store(result, 1 * width + i, bf1, mask)
                    acc2 = pl.reg.mul(activation, p2, mask)
                    acc2 = pl.reg.mula(acc2, r0, c02, mask)
                    acc2 = pl.reg.mula(acc2, r1, c12, mask)
                    acc2 = pl.reg.mula(acc2, r2, c22, mask)
                    acc2 = pl.reg.mula(acc2, r3, c32, mask)
                    bf2 = pl.reg.convert(acc2, dtype=pl.BF16, rounding="R", saturate=False)
                    _store2 = pl.reg.store(result, 2 * width + i, bf2, mask)
                    acc3 = pl.reg.mul(activation, p3, mask)
                    acc3 = pl.reg.mula(acc3, r0, c03, mask)
                    acc3 = pl.reg.mula(acc3, r1, c13, mask)
                    acc3 = pl.reg.mula(acc3, r2, c23, mask)
                    acc3 = pl.reg.mula(acc3, r3, c33, mask)
                    bf3 = pl.reg.convert(acc3, dtype=pl.BF16, rounding="R", saturate=False)
                    _store3 = pl.reg.store(result, 3 * width + i, bf3, mask)
            pl.store(pl.reshape(result, [HC_MULT, width]), [row * HC_MULT, col], out)
    return output


@pl.jit.inline
def _hc_norm_pair(
    source: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec],
    gamma: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
):
    """Normalize two BF16 rows while sharing each gamma vector."""
    x = pl.reshape(source, [2 * D])
    out = pl.create_tile([2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for part, (sum0, sum1) in pl.hardware_loop(D // 64, init_values=(zero, zero)):
            a = pl.reg.convert(pl.reg.load(x, part * 64, lanes=64), dtype=pl.FP32)
            b = pl.reg.convert(pl.reg.load(x, D + part * 64, lanes=64), dtype=pl.FP32)
            sum0 = pl.reg.mula(sum0, a, a, full)
            sum1 = pl.reg.mula(sum1, b, b, full)
            sum0, sum1 = pl.yield_(sum0, sum1)
        total0 = pl.reg.broadcast(pl.reg.reduce_sum(sum0, full, reassoc=True), lanes=64, dtype=pl.FP32)
        total1 = pl.reg.broadcast(pl.reg.reduce_sum(sum1, full, reassoc=True), lanes=64, dtype=pl.FP32)
        variance0 = pl.reg.adds(pl.reg.muls(total0, 1.0 / D, full), NORM_EPS, full)
        variance1 = pl.reg.adds(pl.reg.muls(total1, 1.0 / D, full), NORM_EPS, full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        inv0 = pl.reg.sqrt(pl.reg.div(one, variance0, full), full)
        inv1 = pl.reg.sqrt(pl.reg.div(one, variance1, full), full)
        for part in pl.hardware_loop(D // 64):
            offset = part * 64
            value0 = pl.reg.convert(pl.reg.load(x, offset, lanes=64), dtype=pl.FP32)
            value1 = pl.reg.convert(pl.reg.load(x, D + offset, lanes=64), dtype=pl.FP32)
            weight = pl.reg.convert(pl.reg.load(gamma, offset, lanes=64), dtype=pl.FP32)
            scaled0 = pl.reg.mul(pl.reg.mul(value0, inv0, full), weight, full)
            scaled1 = pl.reg.mul(pl.reg.mul(value1, inv1, full), weight, full)
            _w0 = pl.reg.store(out, offset, pl.reg.convert(scaled0, dtype=pl.BF16, rounding="R", saturate=False), full)
            _w1 = pl.reg.store(out, D + offset, pl.reg.convert(scaled1, dtype=pl.BF16, rounding="R", saturate=False), full)
    return pl.reshape(out, [2, D])


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_apply_norm_quant(
    x: pl.Tensor, incoming: pl.Tensor, weight: pl.Tensor,
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    row_tile: pl.Scalar[pl.INDEX],
):
    """Fuse BF16 collapse, paired RMS normalization and native MXFP8 quantization."""
    rows = pl.tensor.dim(x, 0)
    input_flat = pl.tensor.view(x, [rows, HC_DIM])
    coeff_flat = pl.tensor.view(incoming, [1, rows * HC_MULT])
    blocks = (rows + row_tile - 1) // row_tile
    workers = pl.tile.get_block_num()
    worker = pl.tile.get_block_idx()
    gamma = pl.load(weight, [0], [D], target_memory=pl.Mem.Vec)
    for block in pl.range(worker, blocks, workers):
        first = block * row_tile
        live = pl.min(row_tile, rows - first)
        packed = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
        for pair in pl.range((live + 1) // 2):
            row = first + pair * 2
            pair_rows = pl.min(2, rows - row)
            source_tile = pl.load(input_flat, [row, 0], [2, HC_DIM],
                                  valid_shape=[pair_rows, HC_DIM], target_memory=pl.Mem.Vec)
            source_padded = pl.tile.fillpad_inplace(source_tile, pad_value=pl.PadValue.zero)
            source_full = pl.set_validshape(source_padded, 2, HC_DIM)
            source = pl.reshape(source_full, [2 * HC_DIM])
            coeff_tile = pl.load(coeff_flat, [0, row * HC_MULT], [1, 8],
                                 valid_shape=[1, pair_rows * HC_MULT], target_memory=pl.Mem.Vec)
            coeff_padded = pl.tile.fillpad_inplace(coeff_tile, pad_value=pl.PadValue.zero)
            coeff_full = pl.set_validshape(coeff_padded, 1, 8)
            coeff = pl.reshape(coeff_full, [8])
            collapsed = pl.create_tile([2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope(auto_sync=False):
                pl.reg.mem_bar("VST_VLD")
                full = pl.reg.full_mask(lanes=64)
                for j in pl.hardware_loop(2):
                    c0 = pl.reg.broadcast(pl.reg.load(coeff, j * 4, lanes=1), lanes=64, dtype=pl.FP32)
                    c1 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 1, lanes=1), lanes=64, dtype=pl.FP32)
                    c2 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 2, lanes=1), lanes=64, dtype=pl.FP32)
                    c3 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 3, lanes=1), lanes=64, dtype=pl.FP32)
                    for k in pl.hardware_loop(D // 64):
                        offset = j * HC_DIM + k * 64
                        v0 = pl.reg.convert(pl.reg.load(source, offset, lanes=64), dtype=pl.FP32)
                        v1 = pl.reg.convert(pl.reg.load(source, offset + D, lanes=64), dtype=pl.FP32)
                        v2 = pl.reg.convert(pl.reg.load(source, offset + 2 * D, lanes=64), dtype=pl.FP32)
                        v3 = pl.reg.convert(pl.reg.load(source, offset + 3 * D, lanes=64), dtype=pl.FP32)
                        acc = pl.reg.mul(v0, c0, full)
                        acc = pl.reg.mula(acc, v1, c1, full)
                        acc = pl.reg.mula(acc, v2, c2, full)
                        acc = pl.reg.mula(acc, v3, c3, full)
                        bf = pl.reg.convert(acc, dtype=pl.BF16, rounding="R", saturate=False)
                        _v = pl.reg.store(collapsed, j * D + k * 64, bf, full)
            norm_rows = _hc_norm_pair(pl.reshape(collapsed, [2, D]), gamma)
            norm_live = pl.set_validshape(norm_rows, pair_rows, D)
            pl.store(norm_live, [row, 0], norm)
            first_norm = norm_rows[0:1, :]
            first_payload = _hc_quantize_native_row(first_norm, packed, pair * 2)
            pl.store(pl.reinterpret_view(first_payload, pl.FP8E4M3FN), [row, 0], payload)
            if pair_rows == 2:
                second_norm = norm_rows[1:2, :]
                second_payload = _hc_quantize_native_row(second_norm, packed, pair * 2 + 1)
                pl.store(pl.reinterpret_view(second_payload, pl.FP8E4M3FN), [row + 1, 0], payload)
        bytes_2d = pl.reshape(packed, [1, 16 * HC_MX_SCALE_GROUPS])
        scratch = pl.create_tile([1, 64 + HC_MX_SCALE_GROUPS], dtype=pl.UINT8)
        zz = pl.tmov_x2zz(bytes_2d, scratch, group_axis=1, dst_rows=16, dst_cols=HC_MX_SCALE_GROUPS)
        flat_codes = pl.reshape(zz, [D // 64 * 32])
        pairs = pl.reinterpret_view(flat_codes, pl.INT16, shape=[D // 64, 16])
        band = pl.set_validshape(pairs, D // 64, live)
        pl.store(band, [0, first], scales)


    return norm, payload, scales


@pl.jit.incore(level=pl.Level.AIC)
def _hc_pre_projection_aic(
    weight: pl.Tensor, partials: pl.Out[pl.Tensor], row_blocks: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr, slots: pl.constexpr,
):
    """Consume the shared L1 activation ring with double-buffered L0 panels."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    pitch = row_blocks * row_tile
    partial_flat = pl.tensor.view(partials, [PROJECTION_SPLITS * pitch, MIX_HC])
    for work in pl.range(worker, row_blocks * PROJECTION_SPLITS, workers):
        row = work % row_blocks * row_tile
        split = work // row_blocks
        k_base = split * (HC_DIM // PROJECTION_SPLITS)
        for slot in pl.unroll(slots):
            pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
        acc = pl.tile.create([row_tile, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
        for stage in pl.range(HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
            slot = stage % slots
            w_slot = stage % 2
            # The native weight ring is independent of the AIV activation ring.
            if stage >= 2:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot + 4, core_type=pl.KernelType.AIC)
            weights: pl.Tile[[32, PROJECTION_K_TILE], pl.FP32, pl.MemRef("hc_projection_weight", slots=2)[w_slot], pl.Mem.Mat] = pl.load(weight, [0, k_base + stage * PROJECTION_K_TILE], [32, PROJECTION_K_TILE], valid_shape=[24, PROJECTION_K_TILE], target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot + 4, core_type=pl.KernelType.AIC)
            activation: pl.Tile[[row_tile, PROJECTION_K_TILE], pl.FP32, pl.MemRef("hc_projection_l1", slots=slots)[slot], pl.Mem.Mat] = pl.tile.create([row_tile, PROJECTION_K_TILE], pl.FP32, target_memory=pl.Mem.Mat)
            transposed = pl.tile.transpose_view(weights)
            pl.system.wait_intra_block(pl.cast(slot + slots, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(pl.cast(slot + slots + 16, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot + 4, core_type=pl.KernelType.AIC)
            for inner in pl.range(PROJECTION_K_TILE // PROJECTION_L0_K_TILE):
                l0_slot = inner % 2
                if stage > 0 or inner >= 2:
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot, core_type=pl.KernelType.AIC)
                left: pl.Tile[[row_tile, PROJECTION_L0_K_TILE], pl.FP32, pl.MemRef("hc_projection_left", slots=2)[l0_slot], pl.Mem.Left] = pl.tile.extract(activation, 0, inner * PROJECTION_L0_K_TILE, [row_tile, PROJECTION_L0_K_TILE], target_memory=pl.Mem.Left)
                right: pl.Tile[[PROJECTION_L0_K_TILE, MIX_PAD], pl.FP32, pl.MemRef("hc_projection_right", slots=2)[l0_slot], pl.Mem.Right] = pl.tile.extract(transposed, inner * PROJECTION_L0_K_TILE, 0, [PROJECTION_L0_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot, core_type=pl.KernelType.AIC)
                if inner == PROJECTION_K_TILE // PROJECTION_L0_K_TILE - 1:
                    if stage + slots < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                        pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    if stage + 2 < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot + 4, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot, core_type=pl.KernelType.AIC)
                acc = pl.tile.matmul_acc(acc, left, right, init_cond=(stage == 0 and inner == 0), tf32_mode="round_even")
                if stage < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE) - 1 or inner < 2:
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot, core_type=pl.KernelType.AIC)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 7, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 7, core_type=pl.KernelType.AIC)
        output = pl.set_validshape(acc, row_tile, MIX_HC)
        pl.store(output, [split * pitch + row, 0], partial_flat)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 7, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 7, core_type=pl.KernelType.AIC)
        # Drain PIPE_FIX stores to GM before kernel exit and before reusing the L0/L1 ring.
        pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    return partials


@pl.jit.inline
def _hc_pre_projection_convert(
    flat: pl.Tile[[lane_rows * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)],
    sums: pl.Tile[[lane_rows], pl.FP32, pl.Mem.Vec],
    lane_rows: pl.constexpr,
):
    """Write FP32 NZ bytes through a padded BF16 carrier and accumulate row squares."""
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        single = pl.reg.full_mask(lanes=1)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for local in pl.hardware_loop(lane_rows):
            for part, (square,) in pl.hardware_loop(PROJECTION_K_TILE // LANES, init_values=(zero,)):
                offset = local * PROJECTION_K_TILE + part * LANES
                b16 = pl.reg.load(flat, offset, lanes=64)
                wide = pl.reg.convert(b16, dtype=pl.FP32)
                carrier = pl.reg.interpret_cast(wide, dtype=pl.BF16)
                nz_offset = part * 128 * (lane_rows + 1) + local * 16
                _written = pl.reg.store(packed, nz_offset, carrier, block_stride=lane_rows + 1)
                square = pl.reg.mula(square, wide, wide, full)
                square = pl.yield_(square)
            sum_value = pl.reg.reduce_sum(square, full, reassoc=True)
            old = pl.reg.load(sums, local, lanes=1)
            total = pl.reg.add(old, sum_value, single)
            _sum = pl.reg.store(sums, local, total, single)


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_projection_aiv(
    x: pl.Tensor, squares: pl.Out[pl.Tensor], row_blocks: pl.Scalar[pl.INDEX],
    lane_rows: pl.constexpr, slots: pl.constexpr,
):
    """Prefetch BF16 panels and stream padded NZ bytes into the shared L1 ring."""
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    rows = pl.tensor.dim(x, 0)
    for work in pl.range(worker, row_blocks * PROJECTION_SPLITS, workers):
        first = work % row_blocks * (2 * lane_rows)
        split = work // row_blocks
        k = split * (HC_DIM // PROJECTION_SPLITS)
        real_row = first + lane * lane_rows
        row = pl.min(real_row, rows - 1)
        active = pl.min(lane_rows, rows - row)
        row_square = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=0.0)
        sums = pl.reshape(row_square, [lane_rows])
        flat_x = pl.tensor.view(x, [rows, HC_DIM])
        for preload in pl.unroll(slots):
            raw_pre: pl.Tile[[lane_rows, PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_raw", slots=slots)[preload], pl.Mem.Vec] = pl.load(
                flat_x, [row, k + preload * PROJECTION_K_TILE], [lane_rows, PROJECTION_K_TILE],
                valid_shape=[active, PROJECTION_K_TILE], target_memory=pl.Mem.Vec,
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, preload)
        # Fixed NZ buffers retain their RowPlusOne physical view after K-loop unrolling.
        packed0: pl.Tile[[lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_nz", slots=2)[0], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create(
            [lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec,
        )
        packed1: pl.Tile[[lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_nz", slots=2)[1], pl.Mem.Vec, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512, compact=pl.CompactMode.row_plus_one)] = pl.tile.create(
            [lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec,
        )
        for stage in pl.unroll(HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
            if stage >= 2:
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, stage % 2 + 4)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, stage % slots)
            raw: pl.Tile[[lane_rows, PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_raw", slots=slots)[stage % slots], pl.Mem.Vec] = pl.tile.create(
                [lane_rows, PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec,
            )
            valid = pl.set_validshape(raw, active, PROJECTION_K_TILE)
            padded = pl.tile.fillpad_inplace(valid, pad_value=pl.PadValue.zero)
            full_source = pl.set_validshape(padded, lane_rows, PROJECTION_K_TILE)
            flat = pl.reshape(full_source, [lane_rows * PROJECTION_K_TILE])
            if stage % 2 == 0:
                _hc_pre_projection_convert(flat, packed0, sums, lane_rows)
            else:
                _hc_pre_projection_convert(flat, packed1, sums, lane_rows)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, stage % 2 + 4)
            if stage + slots < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, stage % slots)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, stage % slots)
                next_raw: pl.Tile[[lane_rows, PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_raw", slots=slots)[stage % slots], pl.Mem.Vec] = pl.load(
                    flat_x, [row, k + (stage + slots) * PROJECTION_K_TILE], [lane_rows, PROJECTION_K_TILE],
                    valid_shape=[active, PROJECTION_K_TILE], target_memory=pl.Mem.Vec,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, stage % slots)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, stage % 2 + 4)
            pl.system.wait_intra_block(pl.cast(stage % slots, pl.INT32), pipe=pl.PipeType.MTE3)
            dest: pl.Tile[[2 * lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("hc_projection_l1", slots=slots)[stage % slots], pl.Mem.Mat] = pl.tile.create(
                [2 * lane_rows, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Mat,
            )
            if stage % 2 == 0:
                _sent0 = pl.tile.assemble(dest, packed0, [lane * lane_rows, 0])
            else:
                _sent1 = pl.tile.assemble(dest, packed1, [lane * lane_rows, 0])
            pl.system.set_intra_block(pl.cast(stage % slots + slots, pl.INT32), pipe=pl.PipeType.MTE3)
            if stage + 2 < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, stage % 2 + 4)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        pl.store(row_square, [split, real_row], squares)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
        # Drain PIPE_MTE3 stores to GM before kernel exit and before reusing the raw ring.
        pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
    return squares


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _hc_pre_projection(
    x: pl.Tensor, weight: pl.Tensor, partials: pl.Out[pl.Tensor], squares: pl.Out[pl.Tensor],
    row_blocks: pl.Scalar[pl.INDEX], row_tile: pl.constexpr, slots: pl.constexpr,
):
    partials = _hc_pre_projection_aic(weight, partials, row_blocks, row_tile, slots)
    squares = _hc_pre_projection_aiv(x, squares, row_blocks, row_tile // 2, slots)
    return partials, squares


@pl.jit.inline
def _normalize_pair(
    source: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec], gamma: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
    destination: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec],
):
    """Reduce two rows, refine both inverse RMS values, then apply the shared gamma."""
    x = pl.reshape(source, [2 * D])
    x_bits = pl.reinterpret_view(x, pl.UINT32, shape=[D])
    out = pl.reshape(destination, [2 * D])
    rstd: pl.Tile[[64], pl.FP32, pl.MemRef("h_rstd"), pl.Mem.Vec] = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        for row in pl.hardware_loop(2):
            full = pl.reg.full_mask(lanes=64)
            upper_mask = pl.reg.broadcast(4294901760, lanes=64, dtype=pl.UINT32)
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for part, (sum0, sum1, sum2, sum3) in pl.hardware_loop(D // 256, init_values=(zero, zero, zero, zero)):
                offset = row * (D // 2) + part * 128
                lo = pl.reg.load(x_bits, offset, lanes=64)
                hi = pl.reg.load(x_bits, offset + 64, lanes=64)
                x0 = pl.reg.interpret_cast(pl.reg.shift_lefts(lo, 16, full), dtype=pl.FP32)
                x1 = pl.reg.interpret_cast(pl.reg.bitwise_and(lo, upper_mask, full), dtype=pl.FP32)
                x2 = pl.reg.interpret_cast(pl.reg.shift_lefts(hi, 16, full), dtype=pl.FP32)
                x3 = pl.reg.interpret_cast(pl.reg.bitwise_and(hi, upper_mask, full), dtype=pl.FP32)
                sum0 = pl.reg.mula(sum0, x0, x0, full)
                sum1 = pl.reg.mula(sum1, x1, x1, full)
                sum2 = pl.reg.mula(sum2, x2, x2, full)
                sum3 = pl.reg.mula(sum3, x3, x3, full)
                sum0, sum1, sum2, sum3 = pl.yield_(sum0, sum1, sum2, sum3)
            accum = pl.reg.add(pl.reg.add(pl.reg.add(sum0, sum1, full), sum2, full), sum3, full)
            reduced = pl.reg.reduce_sum(accum, full, reassoc=True)
            _ss = pl.reg.store(rstd, row, reduced)
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        total = pl.reg.load(rstd, 0, lanes=64)
        # Compensated sum / 5120 + 1e-6, including the FP32 rounding residual of each constant.
        inv_d_hi = pl.reg.broadcast(0.00019531250291038305, lanes=64, dtype=pl.FP32)
        inv_d_lo = pl.reg.broadcast(-2.9103830348313486e-12, lanes=64, dtype=pl.FP32)
        product = pl.reg.muls(total, 0.00019531250291038305, full)
        variance = pl.reg.adds(product, 9.999999974752427e-07, full)
        virtual_eps = pl.reg.sub(variance, product, full)
        product_sum_error = pl.reg.sub(product, pl.reg.sub(variance, virtual_eps, full), full)
        eps_sum_error = pl.reg.adds(pl.reg.neg(virtual_eps, full), 9.999999974752427e-07, full)
        sum_error = pl.reg.add(product_sum_error, eps_sum_error, full)
        product_error = pl.reg.mula(pl.reg.neg(product, full), total, inv_d_hi, full)
        variance_error = pl.reg.add(product_error, sum_error, full)
        variance_error = pl.reg.mula(variance_error, total, inv_d_lo, full)
        variance_error = pl.reg.adds(variance_error, 2.5247572468697606e-15, full)
        # Select the nearest quotient using the three fused division residuals.
        denominator = pl.reg.sqrt(variance, full)
        z = pl.reg.div(one, denominator, full)
        sign = pl.reg.broadcast(2147483648, lanes=64, dtype=pl.UINT32)
        encoded = pl.reg.bitwise_or(pl.reg.interpret_cast(z, dtype=pl.UINT32), sign, full)
        is_zero = pl.reg.compares(z, 0.0, full, predicate="eq")
        is_nonfinite = pl.reg.compares(encoded, 4286578688, full, predicate="ge")
        special = pl.reg.mask_or(is_nonfinite, is_zero, full)
        opposite = pl.reg.muls(denominator, -1.0, full)
        signed = pl.reg.interpret_cast(z, dtype=pl.INT32)
        previous = pl.reg.interpret_cast(pl.reg.adds(signed, -1, full), dtype=pl.FP32)
        following = pl.reg.interpret_cast(pl.reg.adds(signed, 1, full), dtype=pl.FP32)
        error = pl.reg.abs(pl.reg.mula(one, z, opposite, full), full)
        previous_error = pl.reg.abs(pl.reg.mula(one, previous, opposite, full), full)
        following_error = pl.reg.abs(pl.reg.mula(one, following, opposite, full), full)
        lower = pl.reg.compare(error, previous_error, full, predicate="lt")
        selected_error = pl.reg.select(lower, error, previous_error)
        selected = pl.reg.select(lower, z, previous)
        upper = pl.reg.compare(following_error, selected_error, full, predicate="lt")
        rounded = pl.reg.select(upper, following, selected)
        estimate = pl.reg.select(special, z, rounded)
        squared = pl.reg.mul(estimate, estimate, full)
        square_error = pl.reg.mula(pl.reg.neg(squared, full), estimate, estimate, full)
        neg_v = pl.reg.neg(variance, full)
        neg_err = pl.reg.neg(variance_error, full)
        residual = pl.reg.mula(one, neg_v, squared, full)
        residual = pl.reg.mula(residual, neg_v, square_error, full)
        residual = pl.reg.mula(residual, neg_err, squared, full)
        residual = pl.reg.mula(residual, neg_err, square_error, full)
        refined = pl.reg.mula(estimate, pl.reg.muls(estimate, 0.5, full), residual, full)
        _write_rstd = pl.reg.store(rstd, 0, refined, full)
        pl.reg.mem_bar("VST_VLD")
        for column in pl.hardware_loop(D // 128):
            col = column * 128
            w0 = pl.reg.convert(pl.reg.load(gamma, col, lanes=64), dtype=pl.FP32)
            w1 = pl.reg.convert(pl.reg.load(gamma, col + 64, lanes=64), dtype=pl.FP32)
            off_row0 = col
            inv_row0 = pl.reg.broadcast(pl.reg.load(rstd, 0, lanes=1), lanes=64, dtype=pl.FP32)
            v0_row0 = pl.reg.convert(pl.reg.load(x, off_row0, lanes=64), dtype=pl.FP32)
            v1_row0 = pl.reg.convert(pl.reg.load(x, off_row0 + 64, lanes=64), dtype=pl.FP32)
            scaled0_row0 = pl.reg.mul(pl.reg.mul(v0_row0, inv_row0, full), w0, full)
            scaled1_row0 = pl.reg.mul(pl.reg.mul(v1_row0, inv_row0, full), w1, full)
            bf0_row0 = pl.reg.convert(scaled0_row0, dtype=pl.BF16, rounding="R", saturate=True)
            bf1_row0 = pl.reg.convert(scaled1_row0, dtype=pl.BF16, rounding="R", saturate=True)
            _bf0_row0 = pl.reg.store(out, off_row0, bf0_row0, full)
            _bf1_row0 = pl.reg.store(out, off_row0 + 64, bf1_row0, full)
            off_row1 = D + col
            inv_row1 = pl.reg.broadcast(pl.reg.load(rstd, 1, lanes=1), lanes=64, dtype=pl.FP32)
            v0_row1 = pl.reg.convert(pl.reg.load(x, off_row1, lanes=64), dtype=pl.FP32)
            v1_row1 = pl.reg.convert(pl.reg.load(x, off_row1 + 64, lanes=64), dtype=pl.FP32)
            scaled0_row1 = pl.reg.mul(pl.reg.mul(v0_row1, inv_row1, full), w0, full)
            scaled1_row1 = pl.reg.mul(pl.reg.mul(v1_row1, inv_row1, full), w1, full)
            bf0_row1 = pl.reg.convert(scaled0_row1, dtype=pl.BF16, rounding="R", saturate=True)
            bf1_row1 = pl.reg.convert(scaled1_row1, dtype=pl.BF16, rounding="R", saturate=True)
            _bf0_row1 = pl.reg.store(out, off_row1, bf0_row1, full)
            _bf1_row1 = pl.reg.store(out, off_row1 + 64, bf1_row1, full)
        pl.reg.mem_bar("VST_VLD")
    return pl.reshape(out, [2, D])


@pl.jit.inline
def _quantize_pair(
    normalized: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec], packet: pl.Tile[[2, D], pl.INT8, pl.Mem.Vec],
    packed: pl.Tile[[16 * EMBEDDING_NORM_SCALE_TILE], pl.UINT8, pl.Mem.Vec], pair: pl.Scalar[pl.INDEX],
):
    """Store eight maxima per tile, compute 64 scales at once and convert the two rows to E4M3."""
    src = pl.reshape(normalized, [2 * D])
    words = pl.reinterpret_view(pl.reshape(packet, [2 * D]), pl.UINT32, shape=[2 * D // 4])
    peaks: pl.Tile[[2 * EMBEDDING_NORM_SCALE_TILE], pl.FP32, pl.MemRef("g_peaks"), pl.Mem.Vec] = pl.create_tile([2 * EMBEDDING_NORM_SCALE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    inverses = pl.reinterpret_view(peaks, pl.UINT16, shape=[4 * EMBEDDING_NORM_SCALE_TILE])
    with pl.reg_scope(auto_sync=False):
        wide = pl.reg.full_mask(lanes=256)
        signless = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
        for row in pl.hardware_loop(2):
            for part in pl.hardware_loop(D // 256):
                values = pl.reg.load(src, row * D + part * 256, lanes=256)
                bits = pl.reg.interpret_cast(values, dtype=pl.UINT16)
                absolute = pl.reg.bitwise_and(bits, signless, wide)
                maximum = pl.reg.reduce_max(absolute, wide, group_size=32)
                amax = pl.reg.convert(pl.reg.interpret_cast(maximum, dtype=pl.BF16), dtype=pl.FP32)
                _amax = pl.reg.store(peaks, row * EMBEDDING_NORM_SCALE_TILE + part * 8, amax)
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        # Encode the upward-rounded power of two with an E8M0 exponent and its reciprocal.
        mask = pl.reg.broadcast(2139095040, lanes=64, dtype=pl.UINT32)
        inv_bias = pl.reg.broadcast(2130706432, lanes=64, dtype=pl.UINT32)
        for token in pl.hardware_loop(2):
            for batch in pl.hardware_loop(3):
                offset = token * EMBEDDING_NORM_SCALE_TILE + batch * 64
                peak = pl.reg.load(peaks, offset, lanes=64)
                clamped = pl.reg.maximums(peak, 0.0001, full)
                rounded = pl.reg.adds(pl.reg.interpret_cast(clamped, dtype=pl.UINT32), 4229955583, full)
                shared = pl.reg.bitwise_and(rounded, mask, full)
                inv = pl.reg.interpret_cast(pl.reg.sub(inv_bias, shared, full), dtype=pl.FP32)
                code = pl.reg.shift_rights(shared, 23, full)
                reciprocal = pl.reg.convert(inv, dtype=pl.BF16, rounding="R", saturate=True)
                byte_codes = pl.reg.convert(code, dtype=pl.UINT8, saturate=False)
                _inv = pl.reg.store(inverses, offset, pl.reg.interpret_cast(reciprocal, dtype=pl.UINT16))
                _codes = pl.reg.store(packed, pair * (2 * EMBEDDING_NORM_SCALE_TILE) + offset, byte_codes)
        pl.reg.mem_bar("VST_VLD")
        for local in pl.hardware_loop(2):
            for step in pl.hardware_loop(D // 256):
                base = local * D + step * 256
                raw = pl.reg.load(src, base, lanes=256)
                factors = pl.reg.load(inverses, local * EMBEDDING_NORM_SCALE_TILE + step * 8, lanes=8)
                weights = pl.reg.interpret_cast(pl.reg.group_broadcast(factors, lanes=256), dtype=pl.BF16)
                scaled = pl.reg.mul(raw, weights)
                dense = pl.reg.convert(scaled, dtype=pl.FP32)
                bytes_out = pl.reg.convert(dense, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
                data = pl.reg.interpret_cast(bytes_out, dtype=pl.UINT32)
                _payload = pl.reg.store(words, local * (D // 4) + step * 64, data)
    return packet


@pl.jit.incore(level=pl.Level.AIV)
def hc_embedding_norm_quant(
    x: pl.Tensor, weight: pl.Tensor,
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    """Read the first D columns of each flattened HC row. Each block covers 16 whole rows."""
    rows = pl.tensor.dim(x, 0)
    blocks = rows // 16
    workers = pl.tile.get_block_num()
    worker = pl.tile.get_block_idx()
    for bank in pl.unroll(4):
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, bank)
    for bank in pl.unroll(4):
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
    indices: pl.Tile[[128], pl.UINT16, pl.MemRef("i_indices"), pl.Mem.Vec] = pl.create_tile([128], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        mask = pl.reg.full_mask(lanes=128)
        select = pl.reg.broadcast(15, lanes=128, dtype=pl.UINT16)
        token = pl.reg.bitwise_and(lane, select, mask)
        field = pl.reg.shift_rights(lane, 4, mask)
        index = pl.reg.add(pl.reg.muls(token, EMBEDDING_NORM_SCALE_TILE // 2, mask), field, mask)
        _index = pl.reg.store(indices, 0, index, mask)
        pl.reg.mem_bar("VST_VLD")
    gamma: pl.Tile[[D], pl.BF16, pl.MemRef("d_gamma"), pl.Mem.Vec] = pl.load(weight, [0], [D], target_memory=pl.Mem.Vec)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
    for block in pl.range(worker, blocks, workers):
        first = block * 16
        packed: pl.Tile[[16 * EMBEDDING_NORM_SCALE_TILE], pl.UINT8, pl.MemRef("e_scale_codes"), pl.Mem.Vec] = pl.tile.create(
            [16 * EMBEDDING_NORM_SCALE_TILE], pl.UINT8, target_memory=pl.Mem.Vec,
        )
        for group in pl.range(2):
            for bank in pl.unroll(4):
                pair = group * 4 + bank
                row = first + pair * 2
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
                raw: pl.Tile[[2, D], pl.BF16, pl.MemRef("a_input", slots=4)[bank], pl.Mem.Vec] = pl.load(
                    x, [row, 0], [2, D], target_memory=pl.Mem.Vec,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, bank)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank)
                bf: pl.Tile[[2, D], pl.BF16, pl.MemRef("b_normalized", slots=4)[bank], pl.Mem.Vec] = pl.tile.create(
                    [2, D], pl.BF16, target_memory=pl.Mem.Vec,
                )
                packet: pl.Tile[[2, D], pl.INT8, pl.MemRef("c_payload", slots=4)[bank], pl.Mem.Vec] = pl.tile.create(
                    [2, D], pl.INT8, target_memory=pl.Mem.Vec,
                )
                bf = _normalize_pair(raw, gamma, bf)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
                packet = _quantize_pair(bf, packet, packed, pair)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank)
                pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank)
                fp8 = pl.reinterpret_view(packet, pl.FP8E4M3FN)
                pl.store(fp8, [row, 0], payload, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                pl.system.barrier(pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
                pl.store(bf, [row, 0], norm, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, bank)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
        # Transpose packed scale pairs into the column-major layout consumed by QA/KV.
        src = pl.reinterpret_view(packed, pl.UINT16, shape=[16 * EMBEDDING_NORM_SCALE_TILE // 2])
        dst: pl.Tile[[1536], pl.UINT16, pl.MemRef("f_scale_words"), pl.Mem.Vec] = pl.tile.create(
            [1536], pl.UINT16, target_memory=pl.Mem.Vec,
        )
        with pl.reg_scope(auto_sync=False):
            gather_index = pl.reg.load(indices, 0, lanes=128)
            all_lanes = pl.reg.full_mask(lanes=128)
            for step in pl.hardware_loop(10):
                values = pl.reg.gather(src, gather_index, all_lanes, base_offset=step * 8)
                _packed = pl.reg.store(dst, step * 128, values, all_lanes)
        scales_out = pl.reinterpret_view(pl.slice(pl.reshape(dst, [EMBEDDING_NORM_SCALE_TILE // 2, 16]), [D // 64, 16], [0, 0]), pl.INT16)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 4)
        pl.store(scales_out, [0, first], scales, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
    for bank in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, bank)
    for bank in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 4)
    return norm, payload, scales


@pl.jit.inline
def _extract_activation(slot: pl.Scalar[pl.INDEX], inner: pl.Scalar[pl.INDEX]):
    l0_slot = inner % 2
    l1: pl.Tile[[CHUNKED_PROJECTION_M_TILE, PROJECTION_K_TILE], pl.FP32, pl.MemRef("activation_l1", slots=CHUNKED_PROJECTION_L1_SLOTS)[slot], pl.Mem.Mat] = pl.tile.create(
        [CHUNKED_PROJECTION_M_TILE, PROJECTION_K_TILE], pl.FP32, target_memory=pl.Mem.Mat,
    )
    left: pl.Tile[[CHUNKED_PROJECTION_M_TILE, 64], pl.FP32, pl.MemRef("activation_l0", slots=2)[l0_slot], pl.Mem.Left] = pl.tile.extract(
        l1, 0, inner * 64, [CHUNKED_PROJECTION_M_TILE, 64], target_memory=pl.Mem.Left,
    )
    return pl.set_validshape(left, CHUNKED_PROJECTION_M_TILE, 64)


@pl.jit.inline
def _accumulator(tile_idx: pl.Scalar[pl.INDEX]):
    acc: pl.Tile[[CHUNKED_PROJECTION_M_TILE, 32], pl.FP32, pl.MemRef("token_acc", slots=CHUNKED_PROJECTION_TILES_PER_CORE)[tile_idx], pl.Mem.Acc] = pl.tile.create(
        [CHUNKED_PROJECTION_M_TILE, 32], pl.FP32, target_memory=pl.Mem.Acc,
    )
    return pl.set_validshape(acc, CHUNKED_PROJECTION_M_TILE, MIX_HC)


@pl.jit.inline
def _final_tile(
    tile_idx: pl.Scalar[pl.INDEX], start_slot: pl.Scalar[pl.INDEX],
    right0: pl.Tile[[64, 32], pl.FP32, pl.Mem.Right], right1: pl.Tile[[64, 32], pl.FP32, pl.Mem.Right],
    right2: pl.Tile[[64, 32], pl.FP32, pl.Mem.Right], right3: pl.Tile[[64, 32], pl.FP32, pl.Mem.Right],
):
    """Issue the last four MADs for one tile and pass its Final value to FIX."""
    slot = (start_slot + tile_idx) % CHUNKED_PROJECTION_L1_SLOTS
    acc = _accumulator(tile_idx)
    pl.system.wait_intra_block(pl.cast(slot + CHUNKED_PROJECTION_L1_SLOTS + 16, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(pl.cast(slot + CHUNKED_PROJECTION_L1_SLOTS, pl.INT32), pipe=pl.PipeType.MTE1)
    l0_slot = 0
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    left = _extract_activation(slot, 0)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    rhs = pl.set_validshape(right0, 64, MIX_HC)
    _updated = pl.tile.matmul_acc(acc, left, rhs, tf32_mode="round_even", acc_phase=pl.AccPhase.Partial)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    l0_slot = 1
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    left = _extract_activation(slot, 1)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    rhs = pl.set_validshape(right1, 64, MIX_HC)
    _updated = pl.tile.matmul_acc(acc, left, rhs, tf32_mode="round_even", acc_phase=pl.AccPhase.Partial)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    l0_slot = 0
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    left = _extract_activation(slot, 2)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    rhs = pl.set_validshape(right2, 64, MIX_HC)
    _updated = pl.tile.matmul_acc(acc, left, rhs, tf32_mode="round_even", acc_phase=pl.AccPhase.Partial)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    l0_slot = 1
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    left = _extract_activation(slot, 3)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
    rhs = pl.set_validshape(right3, 64, MIX_HC)
    finished = pl.tile.matmul_acc(acc, left, rhs, tf32_mode="round_even", acc_phase=pl.AccPhase.Final)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
    return finished


@pl.jit.incore(level=pl.Level.AIC)
def _project_cube(weight: pl.Tensor, partials: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INDEX]):
    worker = pl.tile.get_block_idx()
    split = worker // 2
    parity = worker % 2
    flat = pl.tensor.view(partials, [PROJECTION_SPLITS * rows, MIX_HC])
    # Prime the three L1 activation slots on both AIV lanes.
    pl.system.set_intra_block(pl.cast(0, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(1, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(2, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(16, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(17, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(18, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 2)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 3)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
    for chunk in pl.range((rows + CHUNKED_PROJECTION_ROWS - 1) // CHUNKED_PROJECTION_ROWS):
        chunk_row = chunk * CHUNKED_PROJECTION_ROWS
        live_tiles = pl.min(CHUNKED_PROJECTION_TILES_PER_CORE, (rows - chunk_row) // (CHUNKED_PROJECTION_M_TILE * 2))
        for stage in pl.range(CHUNKED_PROJECTION_STAGES):
            w_slot = (chunk * CHUNKED_PROJECTION_STAGES + stage) % 2
            w_event = w_slot + 2
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot)
            weight_panel: pl.Tile[[32, PROJECTION_K_TILE], pl.FP32, pl.MemRef("weight_l1", slots=2)[w_slot], pl.Mem.Mat] = pl.load(
                weight, [0, (split * CHUNKED_PROJECTION_STAGES + stage) * PROJECTION_K_TILE], [32, PROJECTION_K_TILE],
                valid_shape=[MIX_HC, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, w_event)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot)
            transposed = pl.tile.transpose_view(weight_panel)
            for inner in pl.range(PROJECTION_K_TILE // 64):
                _right_panel: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + inner], pl.Mem.Right] = pl.tile.extract(
                    transposed, inner * 64, 0, [64, 32], target_memory=pl.Mem.Right,
                )
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, w_event)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, w_event)

            if stage < CHUNKED_PROJECTION_STAGES - 1:
                for tile_idx in pl.range(live_tiles):
                    slot = (chunk * CHUNKED_PROJECTION_STAGES * CHUNKED_PROJECTION_TILES_PER_CORE + stage * live_tiles + tile_idx) % CHUNKED_PROJECTION_L1_SLOTS
                    pl.system.wait_intra_block(pl.cast(slot + CHUNKED_PROJECTION_L1_SLOTS + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.wait_intra_block(pl.cast(slot + CHUNKED_PROJECTION_L1_SLOTS, pl.INT32), pipe=pl.PipeType.MTE1)
                    acc = _accumulator(tile_idx)
                    for inner in pl.range(4):
                        l0_slot = inner % 2
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
                        left = _extract_activation(slot, inner)
                        right: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + inner], pl.Mem.Right] = pl.tile.create(
                            [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
                        if inner == 3:
                            pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
                            pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
                        rhs = pl.set_validshape(right, 64, MIX_HC)
                        init = stage == 0 and inner == 0
                        _updated = pl.tile.matmul_acc(acc, left, rhs, init_cond=init, tf32_mode="round_even", acc_phase=pl.AccPhase.Partial)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, w_event)
            else:
                right0: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + 0], pl.Mem.Right] = pl.tile.create(
                    [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                )
                right1: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + 1], pl.Mem.Right] = pl.tile.create(
                    [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                )
                right2: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + 2], pl.Mem.Right] = pl.tile.create(
                    [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                )
                right3: pl.Tile[[64, 32], pl.FP32, pl.MemRef("weight_l0", slots=8)[w_slot * 4 + 3], pl.Mem.Right] = pl.tile.create(
                    [64, 32], pl.FP32, target_memory=pl.Mem.Right,
                )
                start_slot = chunk * CHUNKED_PROJECTION_STAGES * CHUNKED_PROJECTION_TILES_PER_CORE + stage * live_tiles
                first = split * rows + chunk_row + parity * CHUNKED_PROJECTION_M_TILE
                # Keep the Final producers and their FIX consumers in one straight-line region.
                if live_tiles == 8:
                    finished0 = _final_tile(0, start_slot, right0, right1, right2, right3)
                    finished1 = _final_tile(1, start_slot, right0, right1, right2, right3)
                    finished2 = _final_tile(2, start_slot, right0, right1, right2, right3)
                    finished3 = _final_tile(3, start_slot, right0, right1, right2, right3)
                    finished4 = _final_tile(4, start_slot, right0, right1, right2, right3)
                    finished5 = _final_tile(5, start_slot, right0, right1, right2, right3)
                    finished6 = _final_tile(6, start_slot, right0, right1, right2, right3)
                    finished7 = _final_tile(7, start_slot, right0, right1, right2, right3)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, w_event)
                    pl.store(finished0, [first, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished1, [first + 2 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished2, [first + 4 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished3, [first + 6 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished4, [first + 8 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished5, [first + 10 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished6, [first + 12 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished7, [first + 14 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                else:
                    finished0 = _final_tile(0, start_slot, right0, right1, right2, right3)
                    finished1 = _final_tile(1, start_slot, right0, right1, right2, right3)
                    finished2 = _final_tile(2, start_slot, right0, right1, right2, right3)
                    finished3 = _final_tile(3, start_slot, right0, right1, right2, right3)
                    finished4 = _final_tile(4, start_slot, right0, right1, right2, right3)
                    finished5 = _final_tile(5, start_slot, right0, right1, right2, right3)
                    finished6 = _final_tile(6, start_slot, right0, right1, right2, right3)
                    finished7 = _final_tile(7, start_slot, right0, right1, right2, right3)
                    finished8 = _final_tile(8, start_slot, right0, right1, right2, right3)
                    finished9 = _final_tile(9, start_slot, right0, right1, right2, right3)
                    finished10 = _final_tile(10, start_slot, right0, right1, right2, right3)
                    finished11 = _final_tile(11, start_slot, right0, right1, right2, right3)
                    finished12 = _final_tile(12, start_slot, right0, right1, right2, right3)
                    finished13 = _final_tile(13, start_slot, right0, right1, right2, right3)
                    finished14 = _final_tile(14, start_slot, right0, right1, right2, right3)
                    finished15 = _final_tile(15, start_slot, right0, right1, right2, right3)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, w_event)
                    pl.store(finished0, [first, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished1, [first + 2 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished2, [first + 4 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished3, [first + 6 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished4, [first + 8 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished5, [first + 10 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished6, [first + 12 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished7, [first + 14 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished8, [first + 16 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished9, [first + 18 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished10, [first + 20 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished11, [first + 22 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished12, [first + 24 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished13, [first + 26 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished14, [first + 28 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
                    pl.store(finished15, [first + 30 * CHUNKED_PROJECTION_M_TILE, 0], flat, st_phase=pl.STPhase.Final)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 2)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 3)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    return partials


@pl.jit.inline
def _convert_panel_first(
    raw: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[(CHUNKED_PROJECTION_LANE_ROWS + 1) * PROJECTION_K_TILE], pl.FP32, pl.Mem.Vec],
    sums: pl.Tile[[CHUNKED_PROJECTION_TILES_PER_CORE * CHUNKED_PROJECTION_LANE_ROWS], pl.FP32, pl.Mem.Vec],
    token_tile: pl.Scalar[pl.INDEX],
):
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        zero_bf16 = pl.reg.broadcast(0.0, lanes=128, dtype=pl.BF16)
        row_indices = pl.reg.index_gen(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for row, (row_squares, current_row) in pl.hardware_loop(CHUNKED_PROJECTION_LANE_ROWS, init_values=(zero, zero)):
            for panel, (squared,) in pl.hardware_loop(2, init_values=(zero,)):
                offset = row * PROJECTION_K_TILE + panel * 128
                values = pl.reg.load(raw, offset, lanes=128)
                low, high = pl.reg.intlv(zero_bf16, values)
                x0 = pl.reg.interpret_cast(low, dtype=pl.FP32)
                x1 = pl.reg.interpret_cast(high, dtype=pl.FP32)
                squared = pl.reg.add(squared, pl.reg.mul(x0, x0, mask), mask)
                squared = pl.reg.add(squared, pl.reg.mul(x1, x1, mask), mask)
                dest = panel * 128 * (CHUNKED_PROJECTION_LANE_ROWS + 1) + row * 8
                _low = pl.reg.store(packed, dest, x0, block_stride=CHUNKED_PROJECTION_LANE_ROWS + 1)
                _high = pl.reg.store(packed, dest + 64 * (CHUNKED_PROJECTION_LANE_ROWS + 1), x1, block_stride=CHUNKED_PROJECTION_LANE_ROWS + 1)
                squared = pl.yield_(squared)
            row_sum = pl.reg.reduce_sum(squared, mask, reassoc=True)
            broadcast = pl.reg.broadcast(row_sum, lanes=64, dtype=pl.FP32)
            active = pl.reg.compare(row_indices, current_row, mask, predicate="eq")
            updated = pl.reg.select(active, broadcast, row_squares)
            next_row = pl.reg.add(current_row, one, mask)
            row_squares, current_row = pl.yield_(updated, next_row)
        bounded_tile = pl.min(CHUNKED_PROJECTION_TILES_PER_CORE - 1, pl.max(0, token_tile))
        square_offset = bounded_tile * CHUNKED_PROJECTION_LANE_ROWS
        _sums = pl.reg.store(sums, square_offset, row_squares, mask)
    return packed


@pl.jit.inline
def _convert_panel(
    raw: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[(CHUNKED_PROJECTION_LANE_ROWS + 1) * PROJECTION_K_TILE], pl.FP32, pl.Mem.Vec],
    sums: pl.Tile[[CHUNKED_PROJECTION_TILES_PER_CORE * CHUNKED_PROJECTION_LANE_ROWS], pl.FP32, pl.Mem.Vec],
    token_tile: pl.Scalar[pl.INDEX],
):
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        mask = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        zero_bf16 = pl.reg.broadcast(0.0, lanes=128, dtype=pl.BF16)
        row_indices = pl.reg.index_gen(0.0, lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for row, (row_squares, current_row) in pl.hardware_loop(CHUNKED_PROJECTION_LANE_ROWS, init_values=(zero, zero)):
            for panel, (squared,) in pl.hardware_loop(2, init_values=(zero,)):
                offset = row * PROJECTION_K_TILE + panel * 128
                values = pl.reg.load(raw, offset, lanes=128)
                low, high = pl.reg.intlv(zero_bf16, values)
                x0 = pl.reg.interpret_cast(low, dtype=pl.FP32)
                x1 = pl.reg.interpret_cast(high, dtype=pl.FP32)
                squared = pl.reg.add(squared, pl.reg.mul(x0, x0, mask), mask)
                squared = pl.reg.add(squared, pl.reg.mul(x1, x1, mask), mask)
                dest = panel * 128 * (CHUNKED_PROJECTION_LANE_ROWS + 1) + row * 8
                _low = pl.reg.store(packed, dest, x0, block_stride=CHUNKED_PROJECTION_LANE_ROWS + 1)
                _high = pl.reg.store(packed, dest + 64 * (CHUNKED_PROJECTION_LANE_ROWS + 1), x1, block_stride=CHUNKED_PROJECTION_LANE_ROWS + 1)
                squared = pl.yield_(squared)
            row_sum = pl.reg.reduce_sum(squared, mask, reassoc=True)
            broadcast = pl.reg.broadcast(row_sum, lanes=64, dtype=pl.FP32)
            active = pl.reg.compare(row_indices, current_row, mask, predicate="eq")
            updated = pl.reg.select(active, broadcast, row_squares)
            next_row = pl.reg.add(current_row, one, mask)
            row_squares, current_row = pl.yield_(updated, next_row)
        bounded_tile = pl.min(CHUNKED_PROJECTION_TILES_PER_CORE - 1, pl.max(0, token_tile))
        square_offset = bounded_tile * CHUNKED_PROJECTION_LANE_ROWS
        previous = pl.reg.load(sums, square_offset, lanes=64)
        combined = pl.reg.add(row_squares, previous, mask)
        _sums = pl.reg.store(sums, square_offset, combined, mask)
    return packed


@pl.jit.incore(level=pl.Level.AIV)
def _project_vector(x: pl.Tensor, squares: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INDEX]):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    split = worker // 2
    parity = worker % 2
    lane = pl.tile.get_subblock_idx()
    # Three raw slots feed two NZ slots. Event 2 on MTE3 to V protects the square sums.
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
    for chunk in pl.range((rows + CHUNKED_PROJECTION_ROWS - 1) // CHUNKED_PROJECTION_ROWS):
        chunk_row = chunk * CHUNKED_PROJECTION_ROWS
        live_tiles = pl.min(CHUNKED_PROJECTION_TILES_PER_CORE, (rows - chunk_row) // (2 * CHUNKED_PROJECTION_M_TILE))
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
        sum_tiles: pl.Tile[[CHUNKED_PROJECTION_TILES_PER_CORE, CHUNKED_PROJECTION_LANE_ROWS], pl.FP32, pl.MemRef("sum_tiles"), pl.Mem.Vec] = pl.tile.create(
            [CHUNKED_PROJECTION_TILES_PER_CORE, CHUNKED_PROJECTION_LANE_ROWS], pl.FP32, target_memory=pl.Mem.Vec,
        )
        sums = pl.reshape(sum_tiles, [CHUNKED_PROJECTION_TILES_PER_CORE * CHUNKED_PROJECTION_LANE_ROWS])
        for stage in pl.range(CHUNKED_PROJECTION_STAGES):
            column = (split * CHUNKED_PROJECTION_STAGES + stage) * PROJECTION_K_TILE
            for tile_idx in pl.range(live_tiles):
                sequence = chunk * CHUNKED_PROJECTION_STAGES * CHUNKED_PROJECTION_TILES_PER_CORE + stage * live_tiles + tile_idx
                raw_slot = sequence % 3
                nz_slot = sequence % 2
                row = chunk_row + (2 * tile_idx + parity) * CHUNKED_PROJECTION_M_TILE + lane * CHUNKED_PROJECTION_LANE_ROWS
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
                _incoming: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS, PROJECTION_K_TILE], pl.BF16, pl.MemRef("raw", slots=3)[raw_slot], pl.Mem.Vec] = pl.load(
                    x, [row, column], [CHUNKED_PROJECTION_LANE_ROWS, PROJECTION_K_TILE], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, raw_slot)
                # Six static VF capture pairs cover the repeating 3-input, 2-output ring.
                for phase in pl.unroll(6):
                    if sequence % 6 == phase:
                        raw: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS, PROJECTION_K_TILE], pl.BF16, pl.MemRef("raw", slots=3)[phase % 3], pl.Mem.Vec] = pl.tile.create(
                            [CHUNKED_PROJECTION_LANE_ROWS, PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec,
                        )
                        packed: pl.Tile[[(CHUNKED_PROJECTION_LANE_ROWS + 1) * PROJECTION_K_TILE], pl.FP32, pl.MemRef("nz", slots=2)[phase % 2], pl.Mem.Vec] = pl.tile.create(
                            [(CHUNKED_PROJECTION_LANE_ROWS + 1) * PROJECTION_K_TILE], pl.FP32, target_memory=pl.Mem.Vec,
                        )
                        flat = pl.reshape(raw, [CHUNKED_PROJECTION_LANE_ROWS * PROJECTION_K_TILE])
                        if stage == 0:
                            _initial = _convert_panel_first(flat, packed, sums, tile_idx)
                        else:
                            _updated = _convert_panel(flat, packed, sums, tile_idx)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, raw_slot)
                pl.system.wait_intra_block(pl.cast(raw_slot, pl.INT32), pipe=pl.PipeType.MTE3)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, nz_slot)
                l1: pl.Tile[[CHUNKED_PROJECTION_M_TILE, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("activation_l1", slots=CHUNKED_PROJECTION_L1_SLOTS)[raw_slot], pl.Mem.Mat] = pl.tile.create(
                    [CHUNKED_PROJECTION_M_TILE, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Mat,
                )
                # Transfer the FP32 NZ bytes through RowPlusOne BF16 views of the same slots.
                packed0: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("nz", slots=2)[0], pl.Mem.Vec, pl.TileView(
                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512,
                    compact=pl.CompactMode.row_plus_one,
                )] = pl.tile.create([CHUNKED_PROJECTION_LANE_ROWS, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec)
                packed1: pl.Tile[[CHUNKED_PROJECTION_LANE_ROWS, 2 * PROJECTION_K_TILE], pl.BF16, pl.MemRef("nz", slots=2)[1], pl.Mem.Vec, pl.TileView(
                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512,
                    compact=pl.CompactMode.row_plus_one,
                )] = pl.tile.create([CHUNKED_PROJECTION_LANE_ROWS, 2 * PROJECTION_K_TILE], pl.BF16, target_memory=pl.Mem.Vec)
                if nz_slot == 0:
                    _sent0 = pl.tile.assemble(l1, packed0, [lane * CHUNKED_PROJECTION_LANE_ROWS, 0])
                else:
                    _sent1 = pl.tile.assemble(l1, packed1, [lane * CHUNKED_PROJECTION_LANE_ROWS, 0])
                pl.system.set_intra_block(pl.cast(raw_slot + CHUNKED_PROJECTION_L1_SLOTS, pl.INT32), pipe=pl.PipeType.MTE3)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, nz_slot)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
        for tile_idx in pl.range(live_tiles):
            row = chunk_row + (2 * tile_idx + parity) * CHUNKED_PROJECTION_M_TILE + lane * CHUNKED_PROJECTION_LANE_ROWS
            row_sums = pl.slice(sum_tiles, [1, CHUNKED_PROJECTION_LANE_ROWS], [tile_idx, 0])
            pl.store(row_sums, [split, row], squares)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
    for slot in pl.unroll(CHUNKED_PROJECTION_L1_SLOTS):
        pl.system.wait_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE3)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 2)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
    return squares


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def hc_pre_projection_chunk(
    x: pl.Tensor, weight: pl.Tensor, partials: pl.Out[pl.Tensor], squares: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
):
    """Project a positive multiple of 2048 HC rows on 32 AICs and 64 AIVs."""
    partials = _project_cube(weight, partials, rows)
    squares = _project_vector(x, squares, rows)
    return partials, squares


@pl.jit.inline(auto_scope=False)
def _hc_pre_weighted_norm(
    x: pl.Tensor, incoming: pl.Tensor, weight: pl.Tensor, norm: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    rows = pl.tensor.dim(x, 0)
    norm_row_tile = 4
    if rows <= 64:
        norm_row_tile = 2
    norm_blocks = (rows + norm_row_tile - 1) // norm_row_tile
    norm_workers = pl.min(norm_blocks, pl.system.available_aiv_count())
    with pl.spmd(norm_workers, name_hint="hc_pre_apply_norm_quant"):
        norm, payload, scales = _hc_pre_apply_norm_quant(x, incoming, weight, norm, payload, scales, norm_row_tile)


@pl.jit.inline(auto_scope=False)
def _hc_pre_reduce(
    partials: pl.Tensor, squares: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
):
    # Limit output stores to the live rows, independently of the split-K scratch pitch.
    rows = pl.tensor.dim(pre, 0)
    reduce_workers = pl.min((rows + 3) // 4, pl.system.available_aiv_count())
    with pl.spmd(reduce_workers, name_hint="hc_pre_reduce_mix"):
        pre, post, mix = _hc_pre_reduce_mix(partials, squares, scale, base, pre, post, mix, rows)


@pl.jit.inline(auto_scope=False)
def _hc_pre_project_mix(
    x: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
    projection_row_tile: pl.constexpr,
):
    rows = pl.tensor.dim(x, 0)
    blocks = (rows + projection_row_tile - 1) // projection_row_tile
    project_workers = pl.min(blocks * PROJECTION_SPLITS, pl.system.available_cluster_count())
    project_workers = pl.min(project_workers, pl.system.available_aiv_count() // 2)
    # Each split uses two workers and a whole or half chunk of row tiles.
    half_chunk = CHUNKED_PROJECTION_ROWS // 2
    if rows >= half_chunk and rows % half_chunk == 0 and project_workers >= 32:
        flat_x = pl.reshape(x, [rows, HC_DIM])
        chunks = pl.create_tensor([PROJECTION_SPLITS, rows, MIX_HC], dtype=pl.FP32)
        sums = pl.create_tensor([PROJECTION_SPLITS, rows], dtype=pl.FP32)
        with pl.spmd(32, sync_start=True, name_hint="hc_pre_projection_chunk"):
            partials, squares = hc_pre_projection_chunk(flat_x, function, chunks, sums, rows)
        _hc_pre_reduce(partials, squares, scale, base, pre, post, mix)
    else:
        pitch = blocks * projection_row_tile
        padded = pl.create_tensor([PROJECTION_SPLITS, pitch, MIX_HC], dtype=pl.FP32)
        padded_sums = pl.create_tensor([PROJECTION_SPLITS, pitch], dtype=pl.FP32)
        with pl.spmd(project_workers, name_hint="hc_pre_projection"):
            partial_tiles, square_tiles = _hc_pre_projection(
                x, function, padded, padded_sums, blocks, projection_row_tile, 4 - projection_row_tile // 128,
            )
        _hc_pre_reduce(partial_tiles, square_tiles, scale, base, pre, post, mix)


@pl.jit.inline(auto_scope=False)
def hc_pre(
    x: pl.Tensor, incoming: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    weight: pl.Tensor, pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    projection_row_tile: pl.constexpr, identity_mix: pl.Scalar[pl.BOOL],
):
    """Produce HC mixes and QKV activations. Identity mix selects residual stream zero."""
    rows = pl.tensor.dim(x, 0)
    # Use the embedding schedule when there are enough full row tiles to fill the vector cores.
    if identity_mix and rows >= EMBEDDING_NORM_MIN_ROWS and rows % EMBEDDING_NORM_ROW_TILE == 0:
        flat_embedding = pl.reshape(x, [rows, HC_DIM])
        norm_workers = pl.min(rows // EMBEDDING_NORM_ROW_TILE, pl.system.available_aiv_count())
        with pl.spmd(norm_workers, name_hint="hc_embedding_norm_quant"):
            _norm, _payload, _scales = hc_embedding_norm_quant(flat_embedding, weight, norm, payload, scales)
    else:
        _hc_pre_weighted_norm(x, incoming, weight, norm, payload, scales)

    _hc_pre_project_mix(x, function, scale, base, pre, post, mix, projection_row_tile)


def _round_hf32(value: torch.Tensor, *, ties_to_even: bool = False) -> torch.Tensor:
    """Round finite FP32 values to E8M10 using the requested halfway rule."""
    bits = value.contiguous().view(torch.int32)
    bias = 4095 + ((bits >> 13) & 1) if ties_to_even else 4096
    rounded = ((bits + bias) & -8192).view(torch.float32)
    return torch.where(torch.isfinite(value), rounded, value)


def golden_hc_mixes(
    x_hc: torch.Tensor,
    function: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    iterations: int = M.hc_sinkhorn_iters,
    *,
    ties_to_even: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project one HC stream into pre, post, and doubly-stochastic residual mixes."""
    flat = x_hc.flatten(-2).float()
    inverse_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + M.rms_norm_eps)
    projection_input = _round_hf32(flat, ties_to_even=ties_to_even)
    projection_weight = _round_hf32(function.float(), ties_to_even=ties_to_even)
    mixes = F.linear(projection_input, projection_weight) * inverse_rms
    hc = M.hc_mult
    pre_raw, post_raw, residual_raw = mixes.split((hc, hc, hc * hc), dim=-1)
    pre = torch.sigmoid(pre_raw * scale[0] + base[:hc]) + M.hc_eps
    post = 2 * torch.sigmoid(post_raw * scale[1] + base[hc : 2 * hc])
    residual_base = base[2 * hc :].unflatten(-1, (hc, hc))
    residual = (residual_raw.unflatten(-1, (hc, hc)) * scale[2] + residual_base).softmax(dim=-1)
    residual = residual + M.hc_eps
    residual = residual / (residual.sum(dim=-2, keepdim=True) + M.hc_eps)
    for _ in range(iterations - 1):
        residual = residual / (residual.sum(dim=-1, keepdim=True) + M.hc_eps)
        residual = residual / (residual.sum(dim=-2, keepdim=True) + M.hc_eps)
    return pre, post, residual


def golden_hc_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse four HC streams in recipe order with FP32 products and sums."""
    products = x.float() * pre_mix.float().unsqueeze(-1)
    total = torch.zeros_like(products[..., 0, :])
    for stream in range(M.hc_mult):
        total = total + products[..., stream, :]
    return total.to(x.dtype)


def golden_hc_norm(collapsed: torch.Tensor, norm_weight: torch.Tensor) -> torch.Tensor:
    """Apply the shared CANN RMSNorm reference to collapsed BF16 rows."""
    return golden_rms_norm(collapsed, norm_weight)


def golden_hc_head_norm(x: torch.Tensor, pre_mix: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Collapse four HC streams to BF16 and normalize the resulting rows."""
    collapsed = golden_hc_collapse(x, pre_mix).bfloat16()
    return golden_hc_norm(collapsed, weight)


def golden_hc_post(
    sublayer: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    residual_mix: torch.Tensor,
) -> torch.Tensor:
    """Accumulate in FP32 and store the residual in its input dtype."""
    value = post_mix.float().unsqueeze(-1) * sublayer.float().unsqueeze(-2)
    for stream in range(M.hc_mult):
        source = residual[..., stream, :].double().unsqueeze(-2)
        coefficient = residual_mix[..., stream, :].double().unsqueeze(-1)
        value = (value.double() + source * coefficient).float()
    return value.to(residual.dtype)


_DECODE_HC_FIXTURE_NAMES = (
    "previous", "residual", "prev_post_mix", "prev_residual_mix", "pre_mix",
    "output", "next_residual", "next_post_mix", "next_residual_mix", "next_pre_mix",
)


def decode_attention_fixture_inputs(fixture_names, *, resident_rope=False):
    """Select operands provided by the existing cache and weight fixtures."""
    generated = _DECODE_HC_FIXTURE_NAMES
    if not resident_rope:
        generated = (*generated, "qkv_rope_table", "qkv_positions")
    return [name for name in fixture_names if name not in generated]


def build_decode_attention_hc_specs(specs, fixture_names, seed, *, trim_rows=None):
    """Prepare lazy HC state and native KV metadata for standalone decode."""
    from golden import TensorSpec

    by_name = {spec.name: spec for spec in specs}
    scalar = by_name["num_tokens"]
    active = int(scalar.value)
    cosine = by_name["rope_cos"].create_tensor()
    sine = by_name["rope_sin"].create_tensor()
    slots = by_name["window_slots"].create_tensor()
    rows = cosine.shape[0] if trim_rows is None else trim_rows
    cosine, sine, slots = cosine[:rows], sine[:rows], slots[:rows]
    if trim_rows is not None:
        indices = by_name["window_indices"].create_tensor()[:rows].contiguous()
        by_name["window_indices"] = TensorSpec("window_indices", list(indices.shape), indices.dtype, init_value=indices)
    generator = torch.Generator().manual_seed(seed + 1)
    native_slots = torch.full((rows,), -1, dtype=torch.int32)
    last_writer = {slot: row for row, slot in enumerate(slots[:active].tolist()) if 0 <= slot <= 0x7fffffff}
    for slot, row in last_writer.items():
        native_slots[row] = slot
    values = {
        "previous": torch.randn(rows, D, generator=generator).bfloat16(),
        "residual": torch.randn(rows, HC_MULT, D, generator=generator).bfloat16(),
        "pre_mix": torch.randn(rows, HC_MULT, 1, generator=generator).sigmoid(),
        "prev_post_mix": torch.randn(rows, HC_MULT, 1, generator=generator).sigmoid() * 2,
        "prev_residual_mix": torch.randn(rows, HC_MULT, HC_MULT, generator=generator).softmax(dim=-1),
        "output": torch.zeros(rows, D, dtype=torch.bfloat16),
        "next_residual": torch.zeros(rows, HC_MULT, D, dtype=torch.bfloat16),
        "next_post_mix": torch.zeros(rows, HC_MULT, 1),
        "next_pre_mix": torch.zeros(rows, HC_MULT, 1),
        "next_residual_mix": torch.zeros(rows, HC_MULT, HC_MULT),
        "rope_cos": cosine,
        "rope_sin": sine,
        "window_slots": native_slots,
    }
    if "qkv_rope_table" not in by_name:
        values["qkv_rope_table"] = torch.cat((cosine, sine), dim=1)
        values["qkv_positions"] = torch.arange(rows, dtype=torch.int32)
    for name, value in values.items():
        by_name[name] = TensorSpec(name, list(value.shape), value.dtype, init_value=value)
    return [by_name[name] for name in fixture_names]


def _golden_mega_hc_post(previous, residual, post_mix, residual_mix):
    """Match the two K fragments of each of the three BF16 MADs in mhc.cpp."""
    streams = residual.double()
    x = previous.float().unsqueeze(-2)
    mix = residual_mix.float()
    post = post_mix.float()
    value = torch.zeros_like(residual, dtype=torch.float32)
    for _ in range(3):
        mix_part = mix.bfloat16().float()
        post_part = post.bfloat16().float()
        mix = mix - mix_part
        post = post - post_part
        # Round after the four-stream dot, then accumulate the previous sublayer.
        value += (mix_part.transpose(-1, -2).double() @ streams).float()
        value += post_part.unsqueeze(-1) * x
    return value.to(residual.dtype)


def golden_mega_hc_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Round each Mega HC route FMA once, then round the RMS input to BF16."""
    value = torch.zeros_like(x[..., 0, :], dtype=torch.float32)
    for stream in range(M.hc_mult):
        coefficient = pre_mix[..., stream].double().unsqueeze(-1)
        value = (value.double() + x[..., stream, :].double() * coefficient).float()
    return value.bfloat16()


def golden_mega_mhc(tensors, weights):
    """Validate the incoming BF16 post and next FP32 mixes for local or stacked ranks."""
    residual = _golden_mega_hc_post(
        tensors["previous"], tensors["residual"], tensors["prev_post_mix"].squeeze(-1),
        tensors["prev_residual_mix"],
    )
    tensors["next_residual"].copy_(residual)
    ranked = residual.ndim == 4
    rows = residual if ranked else residual.unsqueeze(0)
    weight_values = tuple(tensors[name] if ranked else tensors[name].unsqueeze(0) for name in weights)
    out_pre = tensors["next_pre_mix"] if ranked else tensors["next_pre_mix"].unsqueeze(0)
    out_post = tensors["next_post_mix"] if ranked else tensors["next_post_mix"].unsqueeze(0)
    out_mix = tensors["next_residual_mix"] if ranked else tensors["next_residual_mix"].unsqueeze(0)
    for rank, local in enumerate(rows):
        pre, post, mix = golden_hc_mixes(local, *(value[rank] for value in weight_values))
        out_pre[rank].copy_(pre.unsqueeze(-1))
        out_post[rank].copy_(post.unsqueeze(-1))
        out_mix[rank].copy_(mix)
    return residual


def golden_decode_attention_hc(tensors, reference_fn, *, swa_outputs=False):
    """Adapt lazy HC state to the decode attention fixture."""
    residual = golden_mega_mhc(tensors, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    reference = dict(tensors)
    reference["x_hc"] = residual.float()
    reference["pre_mix"] = tensors["pre_mix"].squeeze(-1)
    reference["output"] = torch.empty_like(reference["x_hc"])
    reference["next_pre_mix"] = torch.empty_like(tensors["next_pre_mix"].squeeze(-1))
    if swa_outputs:
        reference["incoming_pre_mix"] = reference["pre_mix"]
        reference["attention_hidden"] = reference["output"]
        reference["attention_pre_mix"] = reference["next_pre_mix"]
    reference_fn(reference)
    tensors["output"].copy_(reference["attention_output"])


def build_stacked_hc_specs(specs, param_names, seed, *, residual_name="hc_input", pre_mix_name="hc_pre_mix"):
    """Prepare stacked rank-local lazy HC inputs for a standalone entry."""
    from golden import TensorSpec

    by_name = {spec.name: spec for spec in specs}
    residual = by_name[residual_name]
    incoming_mix = by_name[pre_mix_name]
    ranks, rows = residual.shape[:2]

    def previous():
        generator = torch.Generator().manual_seed(seed + 1)
        return (0.125 * torch.randn(ranks, rows, D, generator=generator)).bfloat16()
    mix_shape = (ranks, rows, HC_MULT, 1)
    matrix_shape = (ranks, rows, HC_MULT, HC_MULT)
    values = {
        "previous": ((ranks, rows, D), torch.bfloat16, previous),
        "residual": (residual.shape, torch.bfloat16, lambda: residual.create_tensor().bfloat16()),
        "prev_post_mix": (mix_shape, torch.float32, lambda: torch.full(mix_shape, 0.5)),
        "prev_residual_mix": (matrix_shape, torch.float32, lambda: torch.eye(HC_MULT).expand(matrix_shape).contiguous()),
        "pre_mix": (mix_shape, torch.float32, lambda: incoming_mix.create_tensor().unsqueeze(-1).contiguous()),
        "output": ((ranks, rows, D), torch.bfloat16, None),
        "next_residual": (residual.shape, torch.bfloat16, None),
        "next_post_mix": (mix_shape, torch.float32, None),
        "next_residual_mix": (matrix_shape, torch.float32, None),
        "next_pre_mix": (mix_shape, torch.float32, None),
    }
    for name, (shape, dtype, init) in values.items():
        by_name[name] = TensorSpec(name, list(shape), dtype, init_value=init, resident="stacked")
    return [by_name[name] for name in param_names]


def golden_prefill_attention_hc(tensors, reference_fn):
    """Adapt lazy HC state to the stacked attention fixture."""
    residual = golden_mega_mhc(tensors, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    reference = dict(tensors)
    reference["hc_input"] = residual.float()
    reference["hc_pre_mix"] = tensors["pre_mix"].squeeze(-1)
    reference["attention_projection"] = tensors["output"]
    reference_fn(reference)


def golden_l2_hc_pre(tensors):
    """Compute the four outputs with the incoming mix independent of the next mix."""
    pre_mix, post_mix, residual_mix = golden_hc_mixes(
        tensors["x_hc"], tensors["function"], tensors["scale"], tensors["base"], ties_to_even=True,
    )
    tensors["pre_mix"][:] = pre_mix
    tensors["post_mix"][:] = post_mix
    tensors["residual_mix"][:] = residual_mix
    from quant import quantize_mxfp8_upward_reference

    normalized = golden_hc_head_norm(tensors["x_hc"], tensors["incoming_pre_mix"], tensors["norm_weight"])
    tensors["output"].copy_(normalized)
    payload, scales = quantize_mxfp8_upward_reference(normalized)
    tensors["payload"].copy_(payload)
    tensors["scales"][:, :normalized.shape[0]].copy_(scales.view(torch.int16).T)


def golden_l2_hc_post(tensors):
    """Fill BF16 residual state after fused accumulation."""
    tensors["output"][:] = golden_hc_post(
        tensors["sublayer"], tensors["residual"], tensors["post_mix"], tensors["residual_mix"],
    )


def golden_l2_hc_head_norm(tensors):
    """Fill the expected normalized HC head output."""
    tensors["output"][:] = golden_hc_head_norm(tensors["x_hc"], tensors["pre_mix"], tensors["norm_weight"])


def make_hc_inputs(tokens, seed, case):
    """Seeded HC fixtures with V4.1 layer-1 attention weight statistics."""
    gen = torch.Generator().manual_seed(seed)
    magnitudes = (0.5 + torch.arange(tokens) % 4).reshape(-1, 1, 1)
    x_hc = (torch.randn(tokens, HC_MULT, D, generator=gen) * magnitudes).bfloat16().float()

    # Per-row standard deviations and gate parameters from the V4.1 Flash 1017 checkpoint.
    function_std = torch.tensor([
        0.029376, 0.031490, 0.055490, 0.049310, 0.023323, 0.181760, 0.112393, 0.096347,
        0.033303, 0.034775, 0.035849, 0.039710, 0.033325, 0.030450, 0.034318, 0.033540,
        0.033511, 0.050113, 0.030742, 0.028955, 0.027775, 0.029948, 0.031218, 0.038125,
    ])
    scale = torch.tensor([0.070230, 0.019080, 0.172269])
    base = torch.tensor([
        -2.338990, 2.601740, -2.912670, -3.033931, -0.503342, -0.577662, -3.500769, -2.494710,
        2.750622, -2.458451, -3.305034, -3.223911, -2.937424, 2.832767, -0.933163, -2.659624,
        -2.655424, -1.275563, 2.152474, -3.270429, -2.550060, -2.554717, -2.587215, 2.604832,
    ])

    # Incoming gates use the preceding layer's FFN pre-gate weight statistics.
    incoming_std = torch.tensor([0.041462, 0.027009, 0.054705, 0.025310]) * math.sqrt(HC_DIM) * 0.031293
    incoming_base = torch.tensor([2.531060, -2.808948, -3.796850, -2.947976])
    incoming_logits = torch.randn(tokens, HC_MULT, generator=gen) * incoming_std + incoming_base
    values = {
        "x_hc": x_hc,
        "pre_mix": torch.sigmoid(incoming_logits) + HC_EPS,
        "hc_attn_fn": torch.randn(MIX_HC, HC_DIM, generator=gen) * function_std[:, None],
        "hc_attn_scale": scale,
        "hc_attn_base": base,
        "attn_norm_weight": (torch.randn(D, generator=gen) * 0.001745 + 0.021617).bfloat16(),
    }
    if case == "zero":
        values["x_hc"] = torch.zeros_like(x_hc)
    return values


HC_SCALE_PITCH_DYN = pl.dynamic("HC_SCALE_PITCH_DYN")


@pl.jit
def l2_mega_mhc(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    next_residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
    payload: pl.InOut[pl.Tensor[[T_DYN, D], pl.FP8E4M3FN]],
    scales: pl.InOut[pl.Tensor[[D // 64, HC_SCALE_PITCH_DYN], pl.INT16]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Validate MegaMHC including its native MXFP8 outputs and active-row clamping."""
    previous.bind_dynamic(0, T_DYN)
    scales.bind_dynamic(1, HC_SCALE_PITCH_DYN)
    pl.system.set_outer_calendar_hash(pl.cast(T_DYN, pl.INT64) * 1315423911 + num_tokens)
    if num_tokens < 0:
        mega_mhc(
            previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, payload, scales,
        )
    elif num_tokens > 0:
        active = pl.min(num_tokens, pl.tensor.dim(previous, 0))
        mega_mhc(
            previous[:active, :], residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, payload, scales,
        )


def build_l2_mega_mhc_specs(batch: int = 33, sequence: int = 1, active_rows: int = -1):
    """Build deterministic lazy-HC state and native activation fixtures."""
    from golden import ScalarSpec, TensorSpec

    rows = batch * sequence
    pitch = (rows + 3) // 4 * 4
    generator = torch.Generator().manual_seed(33)
    previous = torch.randn(rows, D, generator=generator).bfloat16()
    residual = torch.randn(rows, HC_MULT, D, generator=generator).bfloat16()
    function = torch.randn(MIX_HC, HC_DIM, generator=generator) * 0.002
    payload_sentinel = torch.full((rows, D), 0x5A, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return [
        TensorSpec("previous", [rows, D], torch.bfloat16, init_value=previous),
        TensorSpec("residual", [rows, HC_MULT, D], torch.bfloat16, init_value=residual),
        TensorSpec("pre_mix", [rows, HC_MULT, 1], torch.float32, init_value=0.5),
        TensorSpec("prev_post_mix", [rows, HC_MULT, 1], torch.float32, init_value=0.5),
        TensorSpec("prev_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32, init_value=0.25),
        TensorSpec("hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=function),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=0.1),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=0.0),
        TensorSpec("attn_norm_weight", [D], torch.bfloat16, init_value=1.0),
        TensorSpec("next_residual", [rows, HC_MULT, D], torch.bfloat16, init_value=-7.0),
        TensorSpec("next_pre_mix", [rows, HC_MULT, 1], torch.float32, init_value=-7.0),
        TensorSpec("next_post_mix", [rows, HC_MULT, 1], torch.float32, init_value=-7.0),
        TensorSpec("next_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32, init_value=-7.0),
        TensorSpec("normalized", [rows, D], torch.bfloat16, init_value=-7.0),
        TensorSpec("payload", [rows, D], torch.float8_e4m3fn, init_value=payload_sentinel),
        TensorSpec("scales", [D // 64, pitch], torch.int16, init_value=0x5A5A),
        ScalarSpec("num_tokens", torch.int32, active_rows, compile_runtime=True),
    ]


def _mega_mhc_active_count(inputs, total_rows: int) -> int:
    requested = int(inputs.get("num_tokens", -1))
    return total_rows if requested < 0 else min(requested, total_rows)


def golden_l2_mega_mhc(tensors):
    """Reference residual, mixes, normalization, and native MXFP8 activations."""
    from quant import quantize_mxfp8_upward_reference

    total_rows = tensors["previous"].shape[0]
    active = _mega_mhc_active_count(tensors, total_rows)
    if active == 0:
        return
    sliced = {
        name: (value[:active] if isinstance(value, torch.Tensor) and name in {
            "previous", "residual", "pre_mix", "prev_post_mix", "prev_residual_mix",
            "next_residual", "next_pre_mix", "next_post_mix", "next_residual_mix",
        } else value)
        for name, value in tensors.items()
    }
    residual = golden_mega_mhc(sliced, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    normalized = golden_hc_head_norm(residual, sliced["pre_mix"].squeeze(-1), tensors["attn_norm_weight"])
    tensors["normalized"][:active].copy_(normalized)
    payload, scales = quantize_mxfp8_upward_reference(normalized)
    tensors["payload"][:active].copy_(payload)
    tensors["scales"][:, :active].copy_(scales.view(torch.int16).T)


def compare_mega_mhc_payload(actual, expected, *, inputs=None, actual_outputs, **kwargs):
    from quant import quantize_mxfp8_upward_reference

    normalized = actual_outputs.get("normalized", actual_outputs.get("output"))
    active = _mega_mhc_active_count(inputs or {}, normalized.shape[0])
    if active > 0:
        payload, _ = quantize_mxfp8_upward_reference(normalized[:active])
        if not torch.equal(actual[:active].view(torch.uint8), payload.view(torch.uint8)):
            return False, "MXFP8 payload from normalized"
    if not torch.equal(actual[active:].view(torch.uint8), expected[active:].view(torch.uint8)):
        return False, "Inactive MXFP8 payload rows modified"
    return True, "MXFP8 payload from normalized"


def compare_mega_mhc_scales(actual, expected, *, inputs=None, actual_outputs, **kwargs):
    from quant import quantize_mxfp8_upward_reference

    normalized = actual_outputs.get("normalized", actual_outputs.get("output"))
    total_rows = normalized.shape[0]
    expected_pitch = (total_rows + 3) // 4 * 4
    if actual.shape[1] != expected_pitch:
        return False, f"Expected scale pitch {expected_pitch}, got {actual.shape[1]}"
    active = _mega_mhc_active_count(inputs or {}, total_rows)
    if active > 0:
        _, scales = quantize_mxfp8_upward_reference(normalized[:active])
        if not torch.equal(actual[:, :active], scales.view(torch.int16).T):
            return False, "Packed column-major MXFP8 scales"
    aligned_active = (active + 3) // 4 * 4
    if aligned_active < expected_pitch and not torch.equal(actual[:, aligned_active:], expected[:, aligned_active:]):
        return False, "Inactive MXFP8 scale columns modified"
    return True, "Packed column-major MXFP8 scales"


@pl.jit
def _validate_mhc_replay(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    replay_rows: pl.Tensor[[T_DYN], pl.INT32],
    next_residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
    payload: pl.InOut[pl.Tensor[[T_DYN, D], pl.FP8E4M3FN]],
    scales: pl.InOut[pl.Tensor[[D // 64, HC_SCALE_PITCH_DYN], pl.INT16]],
    num_tokens: pl.Scalar[pl.INT32],
    decoder_tokens: pl.Scalar[pl.INT32],
    q_hidden: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
):
    """Check all encoder KV inputs and the compact decoder HC state."""
    previous.bind_dynamic(0, T_DYN)
    scales.bind_dynamic(1, HC_SCALE_PITCH_DYN)
    pl.system.set_outer_calendar_hash(pl.cast(num_tokens, pl.INT64) * 1315423911 + decoder_tokens)
    mega_mhc_replay(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        replay_rows, num_tokens, decoder_tokens,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        q_hidden, normalized, payload, scales,
    )


def _mhc_replay_specs():
    """Two disjoint tails, a skipped M32, an odd start, a hole and a repeated source."""
    from golden import ScalarSpec, TensorSpec

    rows = 96
    replay = [*range(19, 32), -1, 81, *range(81, 93)]
    indices = torch.full((rows,), -1, dtype=torch.int32)
    indices[:len(replay)] = torch.tensor(replay, dtype=torch.int32)
    specs = build_l2_mega_mhc_specs(rows, active_rows=93)
    first_output = next(i for i, spec in enumerate(specs) if spec.name == "next_residual")
    specs.insert(first_output, TensorSpec("replay_rows", [rows], torch.int32, init_value=indices))
    return [
        *specs,
        ScalarSpec("decoder_tokens", torch.int32, len(replay), compile_runtime=True),
        TensorSpec("q_hidden", [rows, D], torch.bfloat16, init_value=-7.0),
    ]


def _golden_mhc_replay(tensors):
    """Gather from the ordinary full MegaMHC reference, preserving inactive BF16 rows."""
    coeffs = ("next_pre_mix", "next_post_mix", "next_residual_mix")
    full = dict(tensors)
    for name in (*coeffs, "next_residual", "payload", "scales"):
        full[name] = torch.empty_like(tensors[name])
    golden_l2_mega_mhc(full)
    count = int(tensors["decoder_tokens"])
    indices = tensors["replay_rows"][:count].long()
    for name in (*coeffs, "next_residual", "q_hidden"):
        source = full["normalized" if name == "q_hidden" else name]
        selected = source[indices.clamp_min(0)]
        selected[indices < 0] = 0
        tensors[name][:count].copy_(selected)
        if name in coeffs:
            tensors[name][count:].zero_()
    if count:
        from quant import quantize_mxfp8_upward_reference

        payload, scales = quantize_mxfp8_upward_reference(tensors["q_hidden"][:count])
        tensors["payload"][:count].copy_(payload)
        tensors["scales"][:, :count].copy_(scales.view(torch.int16).T)


def _compare_replay_quant(compare):
    """Check the decoder MXFP8 rows against the compact BF16 queries."""
    def check(actual, expected, *, inputs, actual_outputs, **kwargs):
        return compare(
            actual, expected, inputs={"num_tokens": inputs["decoder_tokens"]},
            actual_outputs={"normalized": actual_outputs["q_hidden"]}, **kwargs,
        )

    return check


_MHC_MOE_WINDOW_CAPACITY = 64
_MHC_MOE_PAYLOAD_OFFSET = 512
_MHC_MOE_SCALE_OFFSET = _MHC_MOE_PAYLOAD_OFFSET + _MHC_MOE_WINDOW_CAPACITY * D
_MHC_MOE_WINDOW_BYTES = _MHC_MOE_SCALE_OFFSET + _MHC_MOE_WINDOW_CAPACITY * (D // 32)


@pl.jit
def l2_mega_mhc_moe(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    next_residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
    moe_workspace: pl.InOut[pl.Tensor[[_MHC_MOE_WINDOW_BYTES], pl.UINT8]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Validate MoE-window MegaMHC row-major outputs and active-row clamping."""
    previous.bind_dynamic(0, T_DYN)
    pl.system.set_outer_calendar_hash(pl.cast(T_DYN, pl.INT64) * 1315423911 + num_tokens)
    if num_tokens < 0:
        mega_mhc_moe(
            previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, moe_workspace, _MHC_MOE_PAYLOAD_OFFSET, _MHC_MOE_SCALE_OFFSET,
        )
    elif num_tokens > 0:
        active = pl.min(num_tokens, pl.tensor.dim(previous, 0))
        mega_mhc_moe(
            previous[:active, :], residual, pre_mix, prev_post_mix, prev_residual_mix,
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix,
            normalized, moe_workspace, _MHC_MOE_PAYLOAD_OFFSET, _MHC_MOE_SCALE_OFFSET,
        )


def build_l2_mega_mhc_moe_specs(batch: int = 33, sequence: int = 1, active_rows: int = 16):
    """Build single-device MoE-window MegaMHC fixtures with sentinel tails."""
    from golden import ScalarSpec, TensorSpec

    rows = batch * sequence
    if rows > _MHC_MOE_WINDOW_CAPACITY:
        raise ValueError(f"MoE MegaMHC test window supports up to {_MHC_MOE_WINDOW_CAPACITY} rows, got {rows}")
    generator = torch.Generator().manual_seed(33)
    previous = torch.randn(rows, D, generator=generator).bfloat16()
    residual = torch.randn(rows, HC_MULT, D, generator=generator).bfloat16()
    function = torch.randn(MIX_HC, HC_DIM, generator=generator) * 0.002
    return [
        TensorSpec("previous", [rows, D], torch.bfloat16, init_value=previous),
        TensorSpec("residual", [rows, HC_MULT, D], torch.bfloat16, init_value=residual),
        TensorSpec("pre_mix", [rows, HC_MULT, 1], torch.float32, init_value=0.5),
        TensorSpec("prev_post_mix", [rows, HC_MULT, 1], torch.float32, init_value=0.5),
        TensorSpec("prev_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32, init_value=0.25),
        TensorSpec("hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=function),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=0.1),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=0.0),
        TensorSpec("attn_norm_weight", [D], torch.bfloat16, init_value=1.0),
        TensorSpec("next_residual", [rows, HC_MULT, D], torch.bfloat16, init_value=-7.0),
        TensorSpec("next_pre_mix", [rows, HC_MULT, 1], torch.float32, init_value=-7.0),
        TensorSpec("next_post_mix", [rows, HC_MULT, 1], torch.float32, init_value=-7.0),
        TensorSpec("next_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32, init_value=-7.0),
        TensorSpec("normalized", [rows, D], torch.bfloat16, init_value=-7.0),
        TensorSpec("moe_workspace", [_MHC_MOE_WINDOW_BYTES], torch.uint8, init_value=0x5A),
        ScalarSpec("num_tokens", torch.int32, active_rows, compile_runtime=True),
    ]


def golden_l2_mega_mhc_moe(tensors):
    """Reference active-row MoE-window MegaMHC outputs with sentinel inactive rows."""
    from quant import quantize_mxfp8_upward_reference

    total_rows = tensors["previous"].shape[0]
    active = _mega_mhc_active_count(tensors, total_rows)
    if active == 0:
        return
    sliced = {
        name: (value[:active] if isinstance(value, torch.Tensor) and name in {
            "previous", "residual", "pre_mix", "prev_post_mix", "prev_residual_mix",
            "next_residual", "next_pre_mix", "next_post_mix", "next_residual_mix",
        } else value)
        for name, value in tensors.items()
    }
    residual = golden_mega_mhc(sliced, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    normalized = golden_hc_head_norm(residual, sliced["pre_mix"].squeeze(-1), tensors["attn_norm_weight"])
    tensors["normalized"][:active].copy_(normalized)
    payload, scales = quantize_mxfp8_upward_reference(normalized)
    window = tensors["moe_workspace"]
    window[_MHC_MOE_PAYLOAD_OFFSET : _MHC_MOE_PAYLOAD_OFFSET + active * D].copy_(payload.view(torch.uint8).reshape(-1))
    window[_MHC_MOE_SCALE_OFFSET : _MHC_MOE_SCALE_OFFSET + active * (D // 32)].copy_(scales.view(torch.uint8).reshape(-1))


def compare_mega_mhc_moe_workspace(actual, expected, *, inputs=None, actual_outputs, **kwargs):
    from quant import quantize_mxfp8_upward_reference

    normalized = actual_outputs["normalized"]
    active = _mega_mhc_active_count(inputs or {}, normalized.shape[0])
    payload_end = _MHC_MOE_PAYLOAD_OFFSET + active * D
    scale_end = _MHC_MOE_SCALE_OFFSET + active * (D // 32)
    if not torch.equal(actual[:_MHC_MOE_PAYLOAD_OFFSET], expected[:_MHC_MOE_PAYLOAD_OFFSET]):
        return False, "MoE workspace header modified"
    if active > 0:
        payload, scales = quantize_mxfp8_upward_reference(normalized[:active])
        if not torch.equal(actual[_MHC_MOE_PAYLOAD_OFFSET:payload_end], payload.view(torch.uint8).reshape(-1)):
            return False, "Row-major MoE MXFP8 payload from normalized"
        if not torch.equal(actual[_MHC_MOE_SCALE_OFFSET:scale_end], scales.view(torch.uint8).reshape(-1)):
            return False, "Row-major MoE MXFP8 scales"
    if not torch.equal(actual[payload_end:_MHC_MOE_SCALE_OFFSET], expected[payload_end:_MHC_MOE_SCALE_OFFSET]):
        return False, "Inactive MoE MXFP8 payload rows modified"
    if not torch.equal(actual[scale_end:], expected[scale_end:]):
        return False, "Inactive MoE MXFP8 scale rows modified"
    return True, "Row-major MoE MXFP8 window"


PROJECT_ROWS = 16
_QUERY_COLS = M.num_attention_heads * M.head_dim


@pl.jit
def _validate_mhc_project(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_WEIGHT_BYTES], pl.UINT8],
    kv_norm: pl.Tensor[[M.head_dim], pl.BF16],
    rope: pl.Tensor[[T_DYN, M.qk_rope_head_dim], pl.FP32],
    positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window: pl.InOut[pl.Tensor[[1, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    query: pl.Out[pl.Tensor[[T_DYN, _QUERY_COLS], pl.BF16]],
):
    """Check the linked projection and the HC state used by the next FFN."""
    previous.bind_dynamic(0, T_DYN)
    query.bind_dynamic(0, T_DYN)
    rows = pl.tensor.dim(previous, 0)
    pl.system.set_outer_calendar_hash(rows)
    norm = pl.create_tensor([rows, D], dtype=pl.BF16)
    payload = pl.create_tensor([rows, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([D // 64, rows], dtype=pl.INT16)
    mhc_project(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, norm, payload, scales,
        wqkv, kv_norm, rope, positions, window_slots, window, query,
    )
    return window, next_residual, next_pre_mix, next_post_mix, next_residual_mix, query


def build_mhc_project_specs(rows=PROJECT_ROWS):
    from golden import TensorSpec
    from qkv_proj_rope import zero_qkv_proj_weights

    specs = build_l2_mega_mhc_specs(rows)
    # Signed unit activations and one-hot projection rows make the
    # intermediate BF16 rounding points exactly representable in MXFP8.
    generator = torch.Generator().manual_seed(744)
    signs = torch.randint(2, (rows, D), generator=generator).bfloat16() * 2 - 1
    specs[0].init_value = signs
    specs[1].init_value = 0.0
    down = M.q_lora_rank + M.head_dim
    packed = zero_qkv_proj_weights((NATIVE_WEIGHT_BYTES,))
    down_values = packed[:down * D].reshape(down, D)
    up_start = down * (D + D // 32)
    up_values = packed[up_start:up_start + _QUERY_COLS * M.q_lora_rank].reshape(_QUERY_COLS, M.q_lora_rank)
    for matrix, stride in ((down_values, 193), (up_values, 29)):
        indices = torch.arange(matrix.shape[0])
        matrix[indices, indices * stride % matrix.shape[1]] = 0x38  # E4M3 encoding of 1.
    packed[-2 * M.q_lora_rank:].view(torch.bfloat16).fill_(0.5)
    # Encode the position in exact quarter turns on different channel pairs.
    half = M.qk_rope_head_dim // 2
    turns = torch.arange(rows)[:, None] >> (torch.arange(half) % 4) & 1
    angles = torch.cat((1 - turns, turns), dim=1).float()
    positions = torch.randperm(rows, generator=generator, dtype=torch.int32)
    return [
        *specs[:9],
        TensorSpec("wqkv", [NATIVE_WEIGHT_BYTES], torch.uint8, init_value=packed),
        TensorSpec("kv_norm", [M.head_dim], torch.bfloat16, init_value=1.0),
        TensorSpec("rope", list(angles.shape), torch.float32, init_value=angles),
        TensorSpec("positions", [rows], torch.int32, init_value=positions),
        TensorSpec("window_slots", [rows], torch.int32, init_value=torch.randperm(BLOCK_SIZE, generator=generator)[:rows].int()),
        TensorSpec("window", [1, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], torch.uint8, init_value=0x5A),
        *specs[9:13],
        TensorSpec("query", [rows, _QUERY_COLS], torch.bfloat16),
    ]


def golden_mhc_project(tensors):
    from qkv_proj_rope import golden_rope_tail
    from quant import pack_quantized_cache, quantize_mxfp8_cache

    state = golden_mega_mhc(tensors, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    normalized = golden_hc_head_norm(state, tensors["pre_mix"].squeeze(-1), tensors["attn_norm_weight"])
    # Both projections gather signed unit channels. Only KV is rotated before caching.
    latent = normalized[:, torch.arange(M.q_lora_rank) * 193 % D]
    kv = normalized[:, (torch.arange(M.head_dim) + M.q_lora_rank) * 193 % D]
    cos, sin = tensors["rope"][tensors["positions"].long()].chunk(2, dim=1)
    kv = golden_rope_tail(kv, cos, sin)
    tensors["window"][0, tensors["window_slots"].long(), 0] = pack_quantized_cache(*quantize_mxfp8_cache(kv))
    tensors["query"].copy_(latent[:, torch.arange(_QUERY_COLS) * 29 % M.q_lora_rank])



# The equivalent EP64 target routes over 48 experts.
_GATE_ROWS = _MHC_MOE_WINDOW_CAPACITY
_GATE_EXPERTS = M.n_routed_experts // 8
_GATE_TOPK = M.num_experts_per_tok


@pl.jit
def _validate_mhc_gate(
    previous: pl.Tensor[[_GATE_ROWS, D], pl.BF16],
    residual: pl.Tensor[[_GATE_ROWS, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[_GATE_ROWS, HC_MULT, 1], pl.FP32],
    prev_post_mix: pl.Tensor[[_GATE_ROWS, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[_GATE_ROWS, HC_MULT, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[_GATE_EXPERTS, D], pl.BF16],
    gate_bias: pl.Tensor[[T_DYN, _GATE_EXPERTS], pl.FP32],
    l2p: pl.Tensor[[_GATE_EXPERTS, 2], pl.INT32],
    counts: pl.Tensor[[_GATE_EXPERTS], pl.INT32],
    next_residual: pl.InOut[pl.Tensor[[_GATE_ROWS, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.InOut[pl.Tensor[[_GATE_ROWS, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.InOut[pl.Tensor[[_GATE_ROWS, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.InOut[pl.Tensor[[_GATE_ROWS, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.InOut[pl.Tensor[[_GATE_ROWS, D], pl.BF16]],
    moe_workspace: pl.InOut[pl.Tensor[[_MHC_MOE_WINDOW_BYTES], pl.UINT8]],
    indices: pl.Out[pl.Tensor[[_GATE_ROWS, _GATE_TOPK], pl.INT32]],
    weights: pl.Out[pl.Tensor[[_GATE_ROWS, _GATE_TOPK], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Check that the gate reads freshly normalized rows and clears its route tail."""
    pl.system.set_outer_calendar_hash(pl.cast(pl.tensor.dim(gate_bias, 0), pl.INT64) * 1315423911 + num_tokens)
    mhc_gate(
        previous[:num_tokens, :], residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, moe_workspace,
        _MHC_MOE_PAYLOAD_OFFSET, _MHC_MOE_SCALE_OFFSET,
        gate_weight, gate_bias, l2p, counts, indices, weights, num_tokens, 0, 7, _GATE_EXPERTS, _GATE_ROWS,
        0, 1, 0, _GATE_TOPK,
    )
    return next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, moe_workspace, indices, weights


def _mhc_gate_specs(active, *, token_bias=False):
    from golden import TensorSpec

    specs = build_l2_mega_mhc_moe_specs(_GATE_ROWS, active_rows=active)
    # Separate the winning scores so small BF16 differences do not change
    # the rank order. The route weights still depend on the HC result.
    matrix = torch.eye(_GATE_EXPERTS, D, dtype=torch.bfloat16) * 0.25
    bias = torch.zeros(active if token_bias else 1, _GATE_EXPERTS)
    bias[:, :_GATE_TOPK] = 8 * torch.arange(_GATE_TOPK, 0, -1)
    if token_bias:
        # With zero logits, adjacent rows must select disjoint expert sets.
        matrix.zero_()
        bias[1::2] = bias[1::2].roll(_GATE_TOPK, dims=1)
    replicas = torch.arange(2 * _GATE_EXPERTS, dtype=torch.int32).reshape(2, -1).T.contiguous()
    return [
        *specs[:9],
        TensorSpec("gate_weight", [_GATE_EXPERTS, D], torch.bfloat16, init_value=matrix),
        TensorSpec("gate_bias", list(bias.shape), torch.float32, init_value=bias),
        TensorSpec("l2p", [_GATE_EXPERTS, 2], torch.int32, init_value=replicas),
        TensorSpec("counts", [_GATE_EXPERTS], torch.int32, init_value=2),
        *specs[9:-1],
        TensorSpec("indices", [_GATE_ROWS, _GATE_TOPK], torch.int32, init_value=-1),
        TensorSpec("weights", [_GATE_ROWS, _GATE_TOPK], torch.float32, init_value=-1.0),
        specs[-1],
    ]


def _golden_mhc_gate(tensors):
    golden_l2_mega_mhc_moe(tensors)
    active = int(tensors["num_tokens"])
    logits = tensors["normalized"][:active].float() @ tensors["gate_weight"].float().T
    scores = F.softplus(logits).sqrt()
    chosen = torch.argsort(-(scores + tensors["gate_bias"]), dim=1, stable=True)[:, :_GATE_TOPK]
    weights = scores.gather(1, chosen)
    seed = torch.arange(active)[:, None] + 3 * torch.arange(_GATE_TOPK) + 7
    replicas = seed % tensors["counts"][chosen]
    tensors["indices"].zero_()[:active] = tensors["l2p"][chosen, replicas]
    tensors["weights"].zero_()[:active] = weights / weights.sum(1, keepdim=True) * M.routed_scaling_factor


@pl.jit
def l2_hc_pre(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    incoming_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    function: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    scale: pl.Tensor[[3], pl.FP32],
    base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    payload: pl.Out[pl.Tensor[[T_DYN, D], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[D // 64, HC_SCALE_PITCH_DYN], pl.INT16]],
    prefill_layer: pl.constexpr = -1,
) -> None:
    """Validate the shared HcPre computation."""
    x_hc.bind_dynamic(0, T_DYN)
    incoming_pre_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    post_mix.bind_dynamic(0, T_DYN)
    residual_mix.bind_dynamic(0, T_DYN)
    payload.bind_dynamic(0, T_DYN)
    scales.bind_dynamic(1, HC_SCALE_PITCH_DYN)
    pl.system.set_outer_calendar_hash(T_DYN)
    if pl.tensor.dim(x_hc, 0) <= 128:
        hc_pre(
            x_hc, incoming_pre_mix, function, scale, base, norm_weight, pre_mix, post_mix, residual_mix,
            output, payload, scales, 64, prefill_layer == 0,
        )
    else:
        hc_pre(
            x_hc, incoming_pre_mix, function, scale, base, norm_weight, pre_mix, post_mix, residual_mix,
            output, payload, scales, 128, prefill_layer == 0,
        )


def build_l2_hc_pre_specs(batch: int = 33, sequence: int = 1, prefill_layer: int = -1):
    """Build coefficient and independent incoming-mix fixtures."""
    from golden import TensorSpec

    tokens = batch * sequence
    inputs = make_hc_inputs(tokens, seed=3, case="normal")
    if prefill_layer == 0:
        inputs["x_hc"] = inputs["x_hc"][:, :1].expand(-1, HC_MULT, -1).contiguous()
        inputs["pre_mix"].zero_()
        inputs["pre_mix"][:, 0] = 1.0
    pitch = (tokens + 3) // 4 * 4
    return [
        TensorSpec("x_hc", [tokens, HC_MULT, D], torch.bfloat16, init_value=inputs["x_hc"].bfloat16()),
        TensorSpec("incoming_pre_mix", [tokens, HC_MULT], torch.float32, init_value=inputs["pre_mix"]),
        TensorSpec("function", [MIX_HC, HC_DIM], torch.float32, init_value=inputs["hc_attn_fn"]),
        TensorSpec("scale", [3], torch.float32, init_value=inputs["hc_attn_scale"]),
        TensorSpec("base", [MIX_HC], torch.float32, init_value=inputs["hc_attn_base"]),
        TensorSpec("norm_weight", [D], torch.bfloat16, init_value=inputs["attn_norm_weight"]),
        TensorSpec("output", [tokens, D], torch.bfloat16),
        TensorSpec("pre_mix", [tokens, HC_MULT], torch.float32),
        TensorSpec("post_mix", [tokens, HC_MULT], torch.float32),
        TensorSpec("residual_mix", [tokens, HC_MULT, HC_MULT], torch.float32),
        TensorSpec("payload", [tokens, D], torch.float8_e4m3fn),
        TensorSpec("scales", [D // 64, pitch], torch.int16),
    ]


@pl.jit
def l2_hc_post(
    sublayer: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
):
    """Validate HC post mapping and residual mixing."""
    sublayer.bind_dynamic(0, T_DYN)
    residual.bind_dynamic(0, T_DYN)
    post_mix.bind_dynamic(0, T_DYN)
    residual_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    pl.system.set_outer_calendar_hash(T_DYN)
    hc_post(sublayer, residual, post_mix, residual_mix, output, D // 2, None, 0)
    return output


def build_l2_hc_post_specs(batch: int = 33, sequence: int = 1):
    """Build BF16-valued residual streams and nonsymmetric mixing coefficients."""
    from golden import TensorSpec

    tokens = batch * sequence
    generator = torch.Generator().manual_seed(7)

    def init_sublayer():
        return torch.randn(tokens, D, generator=generator).bfloat16()

    def init_residual():
        return torch.randn(tokens, HC_MULT, D, generator=generator).bfloat16()

    def init_post_mix():
        return 2 * torch.sigmoid(torch.randn(tokens, HC_MULT, generator=generator))

    def init_residual_mix():
        mix = torch.rand(tokens, HC_MULT, HC_MULT, generator=generator) + HC_EPS
        for _ in range(HC_SINKHORN_ITER):
            mix = mix / (mix.sum(dim=-1, keepdim=True) + HC_EPS)
            mix = mix / (mix.sum(dim=-2, keepdim=True) + HC_EPS)
        return mix

    return [
        TensorSpec("sublayer", [tokens, D], torch.bfloat16, init_value=init_sublayer),
        TensorSpec("residual", [tokens, HC_MULT, D], torch.bfloat16, init_value=init_residual),
        TensorSpec("post_mix", [tokens, HC_MULT], torch.float32, init_value=init_post_mix),
        TensorSpec("residual_mix", [tokens, HC_MULT, HC_MULT], torch.float32, init_value=init_residual_mix),
        TensorSpec("output", [tokens, HC_MULT, D], torch.bfloat16),
    ]


@pl.jit
def l2_hc_head_norm(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
):
    """Validate the fused final HC collapse and normalization."""
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    pl.system.set_outer_calendar_hash(T_DYN)
    hc_head_norm(x_hc, pre_mix, norm_weight, output, worker_limit=64)
    return output


def build_l2_hc_head_norm_specs(batch: int = 33, sequence: int = 1):
    """Build deterministic inputs and output for HC head normalization."""
    from golden import TensorSpec

    tokens = batch * sequence
    generator = torch.Generator().manual_seed(3)

    def init_x_hc():
        return torch.randn(tokens, HC_MULT, D, generator=generator).bfloat16()

    def init_pre_mix():
        return torch.rand(tokens, HC_MULT, generator=generator)

    return [
        TensorSpec("x_hc", [tokens, HC_MULT, D], torch.bfloat16, init_value=init_x_hc),
        TensorSpec("pre_mix", [tokens, HC_MULT], torch.float32, init_value=init_pre_mix),
        TensorSpec("norm_weight", [D], torch.bfloat16, init_value=lambda: torch.rand(D, generator=generator).bfloat16()),
        TensorSpec("output", [tokens, D], torch.bfloat16),
    ]


@pl.jit
def l2_hc_capture_indexed(
    residual: pl.Tensor[[3, 8, HC_MULT * D], pl.BF16],
    indices: pl.Tensor[[3], pl.INT32],
    captured: pl.InOut[pl.Tensor[[4, 3 * D], pl.BF16]],
):
    pl.system.set_outer_calendar_hash(0)
    for tap in pl.unroll(3):
        hc_capture_indexed(residual[tap], captured, indices, 3, tap * D)
    return captured


def _indexed_capture_specs(_batch, _sequence):
    from golden import TensorSpec

    row = torch.arange(8, dtype=torch.float32)
    stream = torch.arange(HC_MULT, dtype=torch.float32)
    tap = torch.arange(3, dtype=torch.float32)
    residual = tap[:, None, None, None] * 16 + row[None, :, None, None] + stream[None, None, :, None]
    residual = residual.expand(-1, -1, -1, D).reshape(3, 8, HC_MULT * D).bfloat16()
    return [
        TensorSpec("residual", list(residual.shape), torch.bfloat16, init_value=residual),
        TensorSpec("indices", [3], torch.int32, init_value=torch.tensor([5, 1, 7], dtype=torch.int32)),
        TensorSpec("captured", [4, 3 * D], torch.bfloat16, init_value=-64),
    ]


def _golden_indexed_capture(values):
    selected = values["residual"][:, values["indices"].long()].reshape(3, 3, HC_MULT, D)
    values["captured"][:3] = selected.float().mean(dim=2).transpose(0, 1).flatten(1)


def _check_hc_pre_fast_paths(work_dir, prior_traces):
    """Verify the two optimized schedules from this run's device trace."""
    traces = (Path(work_dir) / "dfx_outputs").glob("merged_swimlane_*.json")
    fresh = [(p.stat().st_mtime_ns, p) for p in traces if p.stat().st_mtime_ns != prior_traces.get(p)]
    if not fresh:
        return "No fresh HCPre device trace was captured"
    _, trace = max(fresh)
    events = json.loads(trace.read_text())["traceEvents"]
    names = {e["name"].split("_spmd(", 1)[0] for e in events if e.get("ph") == "X"}
    expected = {"hc_embedding_norm_quant", "_project_cube", "_project_vector"}
    missing = expected - names
    if missing:
        return f"HCPre fast-path dispatch missing: {', '.join(sorted(missing))}"
    print(f"[HC] Verified embedding Norm and chunked Projection dispatch in {trace}", flush=True)
    return None


if __name__ == "__main__":
    import argparse

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 MegaMHC, HC pre, post, and head validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--sequence", type=int, default=None)
    parser.add_argument("--op", choices=["megamhc", "pre", "post", "head", "capture", "all"], default="all")
    parser.add_argument("--prefill-layer", type=int, choices=[0, 1, 14], help="prefill HC boundary for --op pre")
    parser.add_argument(
        "--expect-fast-paths", action="store_true", help="verify both HCPre fast paths in a device trace",
    )
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--enable-chip-swimlane", type=int, choices=[1, 2, 3, 4], default=0)
    args = parser.parse_args()
    if args.prefill_layer is not None and args.op != "pre":
        parser.error("--prefill-layer requires --op pre")
    explicit_shape = args.batch is not None or args.sequence is not None
    args.batch = 33 if args.batch is None else args.batch
    args.sequence = 1 if args.sequence is None else args.sequence
    if args.expect_fast_paths:
        rows = args.batch * args.sequence
        half_chunk = CHUNKED_PROJECTION_ROWS // 2
        if args.op != "pre" or args.prefill_layer != 0 or rows < half_chunk or rows % half_chunk:
            parser.error("--expect-fast-paths requires --op pre --prefill-layer 0 and a positive multiple of 2048 rows")
        if args.compile_only:
            parser.error("--expect-fast-paths requires a device run")
        args.enable_chip_swimlane = max(1, args.enable_chip_swimlane)
    if args.op == "all" and (args.golden_data or args.runtime_dir):
        parser.error("replay requires selecting one --op")
    if args.op == "pre" and args.runtime_dir:
        manifest = Path(args.runtime_dir) / "kernel_config.py"
        if not manifest.is_file():
            parser.error(f"missing HCPre runtime manifest: {manifest}")
        identity_kernel = re.search(
            r"""["']name["']\s*:\s*["']hc_embedding_norm_quant(?:__\d+)?["']""", manifest.read_text(),
        )
        if bool(identity_kernel) != (args.prefill_layer == 0):
            parser.error("HCPre runtime artifact and --prefill-layer disagree on identity mix")
    if args.op == "pre" and args.prefill_layer == 0 and args.golden_data:
        mix_file = Path(args.golden_data) / "in" / "incoming_pre_mix.pt"
        if not mix_file.is_file():
            parser.error(f"missing HCPre replay input: {mix_file}")
        incoming = torch.load(mix_file, map_location="cpu", weights_only=True)
        if not isinstance(incoming, torch.Tensor) or incoming.ndim != 2 or incoming.shape[1] != HC_MULT:
            parser.error(f"invalid HCPre replay mix shape: {mix_file}")
        expected = torch.zeros_like(incoming)
        expected[:, 0] = 1
        if not torch.equal(incoming, expected):
            parser.error("--prefill-layer 0 requires identity incoming_pre_mix in every golden replay row")
    cases = [
        ("megamhc", l2_mega_mhc, build_l2_mega_mhc_specs, golden_l2_mega_mhc),
        ("pre", l2_hc_pre, build_l2_hc_pre_specs, golden_l2_hc_pre),
        ("post", l2_hc_post, build_l2_hc_post_specs, golden_l2_hc_post),
        ("head", l2_hc_head_norm, build_l2_hc_head_norm_specs, golden_l2_hc_head_norm),
        ("capture", l2_hc_capture_indexed, _indexed_capture_specs, _golden_indexed_capture),
    ]
    failures = []
    for name, fn, build_specs, golden_fn in cases:
        if args.op == "all" and name == "head":
            print("[HC] head: skipped in default MegaMHC/pre/post suite; use --op head.", flush=True)
            continue
        if args.op != "all" and args.op != name:
            continue
        print(f"[HC] {name}", flush=True)
        if name == "megamhc":
            mix_compare = ratio_allclose(atol=2.5e-5, rtol=5e-3)
            compare_fn = {
                "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
                "next_pre_mix": mix_compare,
                "next_post_mix": mix_compare,
                "next_residual_mix": mix_compare,
                "normalized": ratio_allclose(atol=0.015, rtol=0.015),
                "payload": compare_mega_mhc_payload,
                "scales": compare_mega_mhc_scales,
            }
        elif name == "pre":
            if args.prefill_layer is not None:
                fn = fn.specialize(prefill_layer=args.prefill_layer)
            compare_fn = {
                "pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            }
            compare_fn["output"] = ratio_allclose(atol=1e-4, rtol=1.0 / 128)
            compare_fn["payload"] = compare_mega_mhc_payload
            compare_fn["scales"] = compare_mega_mhc_scales
        elif name == "post":
            compare_fn = {"output": ratio_allclose(atol=1e-4, rtol=1.0 / 128)}
        elif name == "capture":
            compare_fn = {"captured": ratio_allclose(atol=0, rtol=0)}
        else:
            compare_fn = {"output": ratio_allclose(atol=1e-4, rtol=1.0 / 128)}
        config = {"backend_type": args.backend_type, "execution_mode": args.execution_mode}
        config.update(device_id=args.device, enable_chip_swimlane=args.enable_chip_swimlane)
        shapes = [(args.batch, args.sequence)]
        if name == "head" and not explicit_shape and not args.golden_data and not args.runtime_dir:
            shapes = [(rows, 1) for rows in (8, 9, 33)]
        default_mhc = name == "megamhc" and not explicit_shape and not args.golden_data and not args.runtime_dir
        if default_mhc and not args.compile_only:
            shapes.extend((rows, 1) for rows in (MOE_TOKENS, DRAFT_MHC_ROWS) if rows <= FIXED_HC_ROW_LIMIT)
        for batch, sequence in shapes:
            active_cases = (-1, 16) if default_mhc and batch == args.batch else (-1,)
            for active_rows in active_cases:
                label = f"rows={batch * sequence}" if active_rows < 0 else f"rows={active_rows}/{batch * sequence}"
                print(f"[HC] {name} {label}", flush=True)
                if name == "megamhc":
                    specs = build_specs(batch, sequence, active_rows=active_rows)
                elif name == "pre" and args.prefill_layer is not None:
                    specs = build_specs(batch, sequence, prefill_layer=args.prefill_layer)
                else:
                    specs = build_specs(batch, sequence)
                prior_traces = {}
                if args.expect_fast_paths and args.runtime_dir:
                    traces = (Path(args.runtime_dir) / "dfx_outputs").glob("merged_swimlane_*.json")
                    prior_traces = {trace: trace.stat().st_mtime_ns for trace in traces}
                result = run(
                    a5_default_runtime="host_build_graph",
                    fn=fn,
                    specs=specs,
                    golden_fn=golden_fn,
                    config=config,
                    rtol=1e-3,
                    atol=1e-3,
                    compare_fn=compare_fn,
                    compile_only=args.compile_only,
                    save_data=args.save_data,
                    golden_data=args.golden_data,
                    runtime_dir=args.runtime_dir,
                )
                if not result.passed:
                    failures.append(f"{name}[{label}]: {result.error or 'validation failed'}")
                elif args.expect_fast_paths:
                    failure = _check_hc_pre_fast_paths(result.work_dir, prior_traces)
                    if failure:
                        failures.append(f"{name}[{label}]: {failure}")
                if args.compile_only:
                    break
        if default_mhc:
            print("[HC] mhc_replay", flush=True)
            replay_result = run(
                a5_default_runtime="host_build_graph",
                fn=_validate_mhc_replay,
                specs=_mhc_replay_specs(),
                golden_fn=_golden_mhc_replay,
                config=config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn={
                    **compare_fn,
                    "q_hidden": compare_fn["normalized"],
                    "payload": _compare_replay_quant(compare_mega_mhc_payload),
                    "scales": _compare_replay_quant(compare_mega_mhc_scales),
                },
                compile_only=args.compile_only,
                save_data=args.save_data,
            )
            if not replay_result.passed:
                failures.append(f"mhc_replay {replay_result.error or 'validation failed'}")
            projection_checks = {
                key: compare_fn[key] for key in ("next_residual", "next_pre_mix", "next_post_mix", "next_residual_mix")
            }
            project_cases = [PROJECT_ROWS]
            if not args.compile_only and PROJECT_ROWS < MOE_TOKENS <= BLOCK_SIZE:
                project_cases.append(MOE_TOKENS)
            for rows in project_cases:
                print(f"[HC] mhc_project rows={rows}", flush=True)
                projection = run(
                    a5_default_runtime="host_build_graph",
                    fn=_validate_mhc_project,
                    specs=build_mhc_project_specs(rows),
                    golden_fn=golden_mhc_project,
                    config=config,
                    rtol=1e-3,
                    atol=1e-3,
                    compare_fn=projection_checks,
                    compile_only=args.compile_only,
                    save_data=args.save_data,
                )
                if not projection.passed:
                    failures.append(f"mhc_project[{rows}]: {projection.error or 'validation failed'}")
            moe_active = 16
            print(f"[HC] megamhc_moe rows={moe_active}/{args.batch * args.sequence}", flush=True)
            moe_compare = {
                "next_residual": compare_fn["next_residual"],
                "next_pre_mix": compare_fn["next_pre_mix"],
                "next_post_mix": compare_fn["next_post_mix"],
                "next_residual_mix": compare_fn["next_residual_mix"],
                "normalized": compare_fn["normalized"],
                "moe_workspace": compare_mega_mhc_moe_workspace,
            }
            moe_result = run(
                a5_default_runtime="host_build_graph",
                fn=l2_mega_mhc_moe,
                specs=build_l2_mega_mhc_moe_specs(args.batch, args.sequence, active_rows=moe_active),
                golden_fn=golden_l2_mega_mhc_moe,
                config=config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn=moe_compare,
                compile_only=args.compile_only,
                save_data=args.save_data,
            )
            if not moe_result.passed:
                failures.append(
                    f"megamhc_moe[rows={moe_active}/{args.batch * args.sequence}]: "
                    f"{moe_result.error or 'validation failed'}"
                )
            gate_active = _GATE_ROWS - 1
            for token_bias in (False, True):
                print(f"[HC] mhc_gate rows={gate_active}/{_GATE_ROWS} token_bias={token_bias}", flush=True)
                gate_result = run(
                    a5_default_runtime="host_build_graph",
                    fn=_validate_mhc_gate,
                    specs=_mhc_gate_specs(gate_active, token_bias=token_bias),
                    golden_fn=_golden_mhc_gate,
                    config=config,
                    rtol=1e-3,
                    atol=1e-3,
                    compare_fn=moe_compare,
                    compile_only=args.compile_only,
                    save_data=args.save_data,
                )
                if not gate_result.passed:
                    failures.append(f"mhc_gate[token_bias={token_bias}]: {gate_result.error or 'validation failed'}")
    if failures:
        raise SystemExit("; ".join(failures))
