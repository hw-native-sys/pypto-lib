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

import math

import pypto.language as pl
import torch
import torch.nn.functional as F

from config import FLASH as M, T_DYN
from rmsnorm import _rms_norm_rows, golden_rms_norm


# Dynamic shape variables.
lane_rows = pl.dynamic("lane_rows")
RESIDUAL_TILE_ELEMENTS = pl.dynamic("RESIDUAL_TILE_ELEMENTS")
PRIOR_TILE_ELEMENTS = pl.dynamic("PRIOR_TILE_ELEMENTS")
INPUT_TILE_ELEMENTS = pl.dynamic("INPUT_TILE_ELEMENTS")
NZ_TILE_ELEMENTS = pl.dynamic("NZ_TILE_ELEMENTS")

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

LANES = 64
PROJECTION_SPLITS = 16
PROJECTION_K_TILE = 256
PROJECTION_L0_K_TILE = 64


# Fused MegaMHC tiling.
ROW_TILE = 16
HC_PAD = 8
POST_K_TILE = 512
POST_NZ_PITCH = ROW_TILE + 1
MHC_PROJECT_K_TILE = 128
MHC_PROJECT_SPLITS = 8

NORM_ROW_TILE = 8
NORM_HIDDEN_TILE = 1024
HIDDEN_PARTS = D // NORM_HIDDEN_TILE

PAIR_HIDDEN_TILE = 640
PAIR_K_TILE = 128
SMALL_K_SPLITS = 16
SMALL_HIDDEN_TILE = D // SMALL_K_SPLITS
SMALL_K_TILE = 160

# Each large-token Post slab publishes all four routes to the projection.
QUAD_HIDDEN_TILE = 320
QUAD_K_TILE = 160

# The 72-token path uses four token groups and eight K splits. At 32 and 64 tokens two groups use sixteen splits.
DECODE_TOKENS = 72
SMALL_DECODE_TOKENS = 32
MEDIUM_DECODE_TOKENS = 64
DECODE_CLUSTERS = 32
DECODE_GROUPS = DECODE_CLUSTERS // MHC_PROJECT_SPLITS
DECODE_LANE_ROWS = 2 * ((DECODE_TOKENS + 4 * DECODE_GROUPS - 1) // (4 * DECODE_GROUPS))
POST_ROWS_TILE = DECODE_LANE_ROWS
POST_INPUT_ROW_TILE = 8
WAVE_ROW_TILE = 16
WAVE_TOKENS = DECODE_GROUPS * 2 * POST_INPUT_ROW_TILE
WAVE_NORM_ROW_TILE = 16
WAVE_NORM_HIDDEN_TILE = 1280
WAVE_NORM_WORKERS = 32
PREFILL_MIN_WINDOW_ROWS = 2048
PREFILL_PROJECT_SPLITS = 2
PREFILL_WAVE_TOKENS = DECODE_CLUSTERS // PREFILL_PROJECT_SPLITS * (2 * WAVE_ROW_TILE)
# A full wave gives each cluster all hidden columns for one group of 32 tokens.
PREFILL_FULL_WAVE_TOKENS = DECODE_CLUSTERS * (2 * WAVE_ROW_TILE)
PREFILL_MIX_ROWS = 16
PREFILL_SPLIT_STRIDE = PREFILL_MIX_ROWS * MIX_PAD
PREFILL_NORM_WORKERS = 48
DECODE_PARTIAL_ROWS = DECODE_GROUPS * 2 * ROW_TILE
STATS_TOKEN_STRIDE = (DECODE_TOKENS + 15) // 16 * 16
# Each K split stores its padded projection first, then one RMS and one HC square sum per token.
SPLIT_ROWS = DECODE_PARTIAL_ROWS + 2 * STATS_TOKEN_STRIDE // MIX_PAD
SHORT_PARTIAL_ROWS = (DECODE_CLUSTERS // SMALL_K_SPLITS) * 2 * ROW_TILE + 2 * STATS_TOKEN_STRIDE // MIX_PAD


@pl.jit.inline(auto_scope=False)
def _hc_sinkhorn_tile(
    inverse: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    partials: pl.Tensor, scale_flat: pl.Tensor, bias_flat: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, comb_flat: pl.Tensor,
    start: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    token_rows: pl.Scalar[pl.INDEX], partial_start: pl.Scalar[pl.INDEX],
    lane_rows: pl.Scalar[pl.INDEX], FOUR_ROWS: pl.constexpr, PAIRWISE_COLUMNS: pl.constexpr,
    SPLITS: pl.constexpr,
):
    """Reduce the projection splits and normalize up to four token mixing matrices."""
    partial_rows = pl.tensor.dim(partials, 0) // SPLITS
    by_split = pl.tensor.view(partials, [SPLITS, partial_rows * MIX_PAD])
    values0 = pl.load(by_split, [0, partial_start * MIX_PAD], [SPLITS, 2 * MIX_PAD],
                     valid_shape=[SPLITS, pl.min(rows, 2) * MIX_PAD], target_memory=pl.Mem.Vec)
    values0 = pl.tile.fillpad_inplace(values0, pad_value=pl.PadValue.zero)
    values0 = pl.set_validshape(values0, SPLITS, 2 * MIX_PAD)
    source0 = pl.reshape(values0, [SPLITS * 2 * MIX_PAD])
    if FOUR_ROWS:
        # The second token pair can begin in the next padded projection panel.
        second = pl.min(start + 2, token_rows - 1)
        second_start = second // lane_rows * ROW_TILE + second % lane_rows
        values1 = pl.load(by_split, [0, second_start * MIX_PAD], [SPLITS, 2 * MIX_PAD],
                         valid_shape=[SPLITS, pl.max(0, rows - 2) * MIX_PAD], target_memory=pl.Mem.Vec)
        values1 = pl.tile.fillpad_inplace(values1, pad_value=pl.PadValue.zero)
        values1 = pl.set_validshape(values1, SPLITS, 2 * MIX_PAD)
        source1 = pl.reshape(values1, [SPLITS * 2 * MIX_PAD])
    else:
        source1 = source0
    bias = pl.load(bias_flat, [0, 0], [1, 32], valid_shape=[1, MIX_HC], target_memory=pl.Mem.Vec)
    bias = pl.reshape(bias, [32])
    scales = pl.reshape(pl.load(scale_flat, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.Mem.Vec), [8])
    pre = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    post = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    comb = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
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
        if FOUR_ROWS:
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
        else:
            sums1 = sums0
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
        for iteration in pl.unroll(HC_SINKHORN_ITER - 1):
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
    pl.store(pl.set_validshape(pl.reshape(pre, [1, 64]), 1, rows * HC_MULT), [0, start * HC_MULT], pre_flat)
    pl.store(pl.set_validshape(pl.reshape(post, [1, 64]), 1, rows * HC_MULT), [0, start * HC_MULT], post_flat)
    pl.store(pl.set_validshape(pl.reshape(comb, [4, 16]), rows, 16), [start, 0], comb_flat)


@pl.jit.inline(auto_scope=False)
def _mega_mhc_barrier():
    """Publish GM tiles between the phases of a full-cluster MIX task."""
    pl.system.cacheinvalid()
    pl.system.fence()
    pl.system.syncall(core_type=pl.KernelType.MIX)
    pl.system.cacheinvalid()


@pl.jit.inline(auto_scope=False)
def _post_panel(
    previous: pl.Tensor,
    residual: pl.Tensor,
    post_tile: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    comb_tile: pl.Tile[[ROW_TILE * 16], pl.FP32, pl.Mem.Vec],
    next_residual: pl.Tensor,
    first: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX],
    stream: pl.Scalar[pl.INDEX],
    depth: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
):
    """Write one lane's BF16 residual rows to GM and their padded FP32 NZ panel to L1."""
    prior = pl.load(
        previous, [first, depth], [ROW_TILE, POST_K_TILE],
        valid_shape=[active, POST_K_TILE], target_memory=pl.Mem.Vec,
    )
    prior = pl.reshape(pl.set_validshape(prior, ROW_TILE, POST_K_TILE), [ROW_TILE * POST_K_TILE])
    # Four consecutive rows in this view are the four residual streams of one token.
    token_rows = pl.tensor.dim(residual, 0)
    residual_rows = pl.tensor.view(residual, [token_rows * HC_MULT, D])
    sources = pl.load(residual_rows, [first * HC_MULT, depth], [ROW_TILE * HC_MULT, POST_K_TILE],
                      valid_shape=[active * HC_MULT, POST_K_TILE], target_memory=pl.Mem.Vec)
    sources = pl.set_validshape(sources, ROW_TILE * HC_MULT, POST_K_TILE)
    sources = pl.reshape(sources, [ROW_TILE * HC_MULT * POST_K_TILE])
    output = pl.create_tile([ROW_TILE * POST_K_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    # The register writer and the padded TINSERT source share post_nz in UB.
    words: pl.Tile[
        [POST_NZ_PITCH * POST_K_TILE], pl.FP32, pl.MemRef("post_nz"), pl.Mem.Vec,
    ] = pl.create_tile([POST_NZ_PITCH * POST_K_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    pl.system.get_buf(0, pipe=pl.PipeType.V)
    # Each chunk writes distinct BF16 and NZ words. Order reads after the preceding VF stores.
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(active):
            post_offset = row * HC_PAD + stream
            comb_offset = row * 16 + stream
            c0 = pl.reg.broadcast(pl.reg.load(post_tile, post_offset, lanes=1), lanes=64, dtype=pl.FP32)
            c1 = pl.reg.broadcast(pl.reg.load(comb_tile, comb_offset, lanes=1), lanes=64, dtype=pl.FP32)
            c2 = pl.reg.broadcast(pl.reg.load(comb_tile, comb_offset + 4, lanes=1), lanes=64, dtype=pl.FP32)
            c3 = pl.reg.broadcast(pl.reg.load(comb_tile, comb_offset + 8, lanes=1), lanes=64, dtype=pl.FP32)
            c4 = pl.reg.broadcast(pl.reg.load(comb_tile, comb_offset + 12, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(POST_K_TILE // 64):
                offset = row * POST_K_TILE + chunk * 64
                x = pl.reg.convert(pl.reg.load(prior, offset, lanes=64), dtype=pl.FP32)
                a_offset = row * HC_MULT * POST_K_TILE + chunk * 64
                a = pl.reg.convert(pl.reg.load(sources, a_offset, lanes=64), dtype=pl.FP32)
                b_offset = (row * HC_MULT + 1) * POST_K_TILE + chunk * 64
                b = pl.reg.convert(pl.reg.load(sources, b_offset, lanes=64), dtype=pl.FP32)
                c_offset = (row * HC_MULT + 2) * POST_K_TILE + chunk * 64
                c = pl.reg.convert(pl.reg.load(sources, c_offset, lanes=64), dtype=pl.FP32)
                d_offset = (row * HC_MULT + 3) * POST_K_TILE + chunk * 64
                d = pl.reg.convert(pl.reg.load(sources, d_offset, lanes=64), dtype=pl.FP32)
                value = pl.reg.mul(x, c0, full)
                value = pl.reg.mula(value, a, c1, full)
                value = pl.reg.mula(value, b, c2, full)
                value = pl.reg.mula(value, c, c3, full)
                value = pl.reg.mula(value, d, c4, full)
                rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                wide = pl.reg.convert(rounded, dtype=pl.FP32)
                _bf16 = pl.reg.store(output, offset, rounded)
                # Eight FP32 lanes fill a 32-byte block. Consecutive NZ columns have a 17-row pitch.
                physical_offset = chunk * 64 * POST_NZ_PITCH + row * 8
                _nz = pl.reg.store(words, physical_offset, wide, full, block_stride=POST_NZ_PITCH)
    pl.system.rls_buf(0, pipe=pl.PipeType.V)
    packed: pl.Tile[
        [16, POST_K_TILE], pl.FP32, pl.MemRef("post_nz"), pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=pl.CompactMode.row_plus_one),
    ] = pl.create_tile([16, POST_K_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    resident: pl.Tile[
        [32, POST_K_TILE], pl.FP32, pl.MemRef("post_l1", slots=2)[0], pl.Mem.Mat,
    ] = pl.create_tile([32, POST_K_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat)
    pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
    pl.system.get_buf(0, pipe=pl.PipeType.MTE3)
    # Each AIV updates its half of the fresh L1 panel before the Cube consumes it.
    resident = pl.assemble(resident, packed, [lane * 16, 0])
    pl.system.rls_buf(0, pipe=pl.PipeType.MTE3)
    pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
    residual_tile = pl.set_validshape(pl.reshape(output, [ROW_TILE, POST_K_TILE]), active, POST_K_TILE)
    pl.store(residual_tile, [first, stream * D + depth], next_residual)


@pl.jit.inline(auto_scope=False)
def _project_post_block(
    function: pl.Tensor, partials: pl.Tensor,
    task: pl.Scalar[pl.INDEX], partial_rows: pl.Scalar[pl.INDEX],
):
    """Project the two AIV panels and publish one split."""
    first = task // MHC_PROJECT_SPLITS * 32
    split = task % MHC_PROJECT_SPLITS
    acc = pl.tile.create([32, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
    acc = pl.set_validshape(acc, 32, MIX_HC)
    for panel in pl.range(HC_DIM // (MHC_PROJECT_SPLITS * POST_K_TILE)):
        k = split * (HC_DIM // MHC_PROJECT_SPLITS) + panel * POST_K_TILE
        resident: pl.Tile[
            [32, POST_K_TILE], pl.FP32, pl.MemRef("post_l1", slots=2)[0], pl.Mem.Mat,
        ] = pl.create_tile([32, POST_K_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat)
        # Each AIV has a free/ready flag pair. The peer lane is offset by 16.
        pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
        pl.system.get_buf(1, pipe=pl.PipeType.MTE2)
        weights: pl.Tile[
            [32, POST_K_TILE], pl.FP32, pl.MemRef("post_l1", slots=2)[1], pl.Mem.Mat,
        ] = pl.load(function, [0, k], [MIX_PAD, POST_K_TILE], valid_shape=[MIX_HC, POST_K_TILE], target_memory=pl.Mem.Mat)
        pl.system.rls_buf(1, pipe=pl.PipeType.MTE2)
        transposed = pl.tile.transpose_view(weights)
        pl.system.wait_intra_block(5, pipe=pl.PipeType.MTE1)
        pl.system.wait_intra_block(21, pipe=pl.PipeType.MTE1)
        pl.system.get_buf(1, pipe=pl.PipeType.MTE1)
        # The compact accumulator keeps the physical row pitch of both AIV panels.
        panel_view = pl.set_validshape(resident, 32, POST_K_TILE)
        for inner in pl.pipeline(POST_K_TILE // MHC_PROJECT_K_TILE, stage=2):
            k0 = inner * MHC_PROJECT_K_TILE
            left = pl.tile.extract(panel_view, 0, k0, [32, MHC_PROJECT_K_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(transposed, k0, 0, [MHC_PROJECT_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
            init = panel * (POST_K_TILE // MHC_PROJECT_K_TILE) + inner == 0
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=init, tf32_mode="round_away")
        pl.system.rls_buf(1, pipe=pl.PipeType.MTE1)
    partials = pl.store(acc, [split * partial_rows + first, 0], partials)
    return partials


@pl.jit.incore(level=pl.Level.AIC)
def _mega_mhc_cube(
    function: pl.Tensor, partials: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], lane_rows: pl.Scalar[pl.INDEX], ONE_WAVE: pl.constexpr,
):
    """Consume both halves of each local L1 panel and publish the split-K products."""
    partial_rows = pl.tensor.dim(partials, 0) // MHC_PROJECT_SPLITS
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    # Every cluster owns exactly one project block on the target decode.
    if ONE_WAVE:
        partials = _project_post_block(function, partials, block, SPLIT_ROWS)
    else:
        for task in pl.range(block, (rows + 2 * lane_rows - 1) // (2 * lane_rows) * MHC_PROJECT_SPLITS, blocks):
            partials = _project_post_block(function, partials, task, partial_rows)
    if ONE_WAVE:
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(7, pipe=pl.PipeType.S)
        pl.system.set_intra_block(23, pipe=pl.PipeType.S)
    else:
        _mega_mhc_barrier()
    return partials


@pl.jit.inline(auto_scope=False)
def _measure_hc(
    residual: pl.Tensor, inv: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    first: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
):
    """Compute the inverse RMS for mixing over the four residual streams."""
    tile = pl.load(residual, [first, 0], [4, HC_DIM], valid_shape=[rows, HC_DIM], target_memory=pl.Mem.Vec)
    tile = pl.set_validshape(tile, 4, HC_DIM)
    source = pl.reshape(tile, [4 * HC_DIM])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        all_lanes = pl.reg.full_mask(lanes=64)
        for local in pl.hardware_loop(rows):
            acc = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(D // 64):
                for stream in pl.unroll(HC_MULT):
                    offset = local * HC_DIM + stream * D + chunk * 64
                    x = pl.reg.convert(pl.reg.load(source, offset, lanes=64), dtype=pl.FP32)
                    acc = pl.reg.mula(acc, x, x, all_lanes)
            total = pl.reg.broadcast(pl.reg.reduce_sum(acc, all_lanes, reassoc=True), lanes=64, dtype=pl.FP32)
            variance = pl.reg.adds(pl.reg.muls(total, HC_DIM_INV, all_lanes), NORM_EPS, all_lanes)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            result = pl.reg.sqrt(pl.reg.div(one, variance, all_lanes), all_lanes)
            idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            _inv = pl.reg.scatter(inv, idx, result, pl.reg.active_mask(1, lanes=64), base_offset=local)


@pl.jit.inline(auto_scope=False)
def _collapse_row(
    residual: pl.Tensor,
    pre: pl.Tensor,
    inverse: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    row: pl.Scalar[pl.INDEX],
    local: pl.Scalar[pl.INDEX], HC_STATS: pl.constexpr,
):
    """Collapse the published BF16 HC state and compute both row norms."""
    source = pl.load(residual, [row, 0], [1, HC_DIM], target_memory=pl.Mem.Vec)
    source = pl.reshape(source, [HC_DIM])
    pre_tile = pl.load(pre, [row, 0], [1, HC_PAD], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
    pre_tile = pl.reshape(pre_tile, [HC_PAD])
    collapsed = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    norm_inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        square_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        norm_square_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for chunk in pl.hardware_loop(D // 64):
            offset = chunk * 64
            accum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for stream in pl.unroll(HC_MULT):
                wide = pl.reg.convert(pl.reg.load(source, stream * D + offset, lanes=64), dtype=pl.FP32)
                if HC_STATS:
                    square_sum = pl.reg.mula(square_sum, wide, wide, full)
                c = pl.reg.broadcast(pl.reg.load(pre_tile, stream, lanes=1), lanes=64, dtype=pl.FP32)
                if stream == 0:
                    accum = pl.reg.mul(wide, c, full)
                else:
                    accum = pl.reg.mula(accum, wide, c, full)
            rounded = pl.reg.convert(accum, dtype=pl.BF16, rounding="R", saturate=False)
            _collapsed = pl.reg.store(collapsed, offset, rounded)
            wide = pl.reg.convert(rounded, dtype=pl.FP32)
            norm_square_sum = pl.reg.mula(norm_square_sum, wide, wide, full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        if HC_STATS:
            total = pl.reg.reduce_sum(square_sum, full, reassoc=True)
            total = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
            mean = pl.reg.muls(total, HC_DIM_INV, full)
            variance = pl.reg.adds(mean, NORM_EPS, full)
            inv = pl.reg.sqrt(pl.reg.div(one, variance, full), full)
            indices = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            _inv = pl.reg.scatter(inverse, indices, inv, pl.reg.active_mask(1, lanes=64), base_offset=local)
        norm_total = pl.reg.reduce_sum(norm_square_sum, full, reassoc=True)
        norm_total = pl.reg.broadcast(norm_total, lanes=64, dtype=pl.FP32)
        norm_mean = pl.reg.muls(norm_total, 1.0 / D, full)
        norm_var = pl.reg.adds(norm_mean, NORM_EPS, full)
        inv = pl.reg.sqrt(pl.reg.div(one, norm_var, full), full)
        _norm = pl.reg.store(norm_inverse, 0, inv, full)
    return collapsed, norm_inverse


@pl.jit.inline
def _quantize_mxfp8_row(
    normalized: pl.Tile[[1, D], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[16, HC_MX_SCALE_GROUPS], pl.UINT8, pl.Mem.Vec],
    local: pl.Scalar[pl.INDEX], ROW_MAJOR: pl.constexpr,
):
    """Round 32-value BF16 groups upward to their E8M0 scales and store E4M3 bytes."""
    source = pl.reshape(normalized, [D])
    payload_tile = pl.create_tile([D], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    payload_words = pl.reinterpret_view(payload_tile, pl.UINT32, shape=[D // 4])
    packed_flat = pl.reinterpret_view(packed, pl.UINT16, shape=[16 * HC_MX_SCALE_GROUPS // 2])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        wide_mask = pl.reg.full_mask(lanes=256)
        group_mask = pl.reg.full_mask(lanes=8)
        # For BF16 mantissas 0..96, ceil(log2(amax / 448)) subtracts 8 from the exponent.
        # Mantissas 97..127 subtract 7. Subtracting 7 * 128 + 97 handles both ranges.
        abs_mask = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
        exp_bias = pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16)
        exp_mask = pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16)
        inv_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
        for batch in pl.hardware_loop(D // 256):
            values = pl.reg.load(source, batch * 256, lanes=256)
            bits = pl.reg.interpret_cast(values, dtype=pl.UINT16)
            magnitude = pl.reg.bitwise_and(bits, abs_mask, wide_mask)
            maxima = pl.reg.reduce_max(magnitude, wide_mask, group_size=32)
            # BF16 bits 0x3861 are the first that yield the scale for the 1e-4 floor.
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
            pair = pl.reg.interpret_cast(byte_codes, dtype=pl.UINT16)
            pairs = pl.reg.full_mask(lanes=4)
            if ROW_MAJOR:
                _codes = pl.reg.store(packed_flat, local * (D // 64) + batch * 4, pair, pairs)
            else:
                idx = pl.reg.index_gen(0, lanes=4, dtype=pl.UINT16)
                idx = pl.reg.shift_lefts(idx, 4, pairs)
                _codes = pl.reg.scatter(packed_flat, idx, pair, pairs, base_offset=batch * 64 + local)
    return pl.reshape(payload_tile, [1, D])


@pl.jit.inline(auto_scope=False)
def _mega_mhc_quantize_band(
    residual: pl.Tensor,
    pre: pl.Tensor,
    band_inverse: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    gamma: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
    payload: pl.Tensor,
    normalized: pl.Tensor,
    scales: pl.Tensor,
    start: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX], HC_STATS: pl.constexpr, ROW_MAJOR: pl.constexpr,
):
    """Normalize a token band and store its MXFP8 payload and exponent pairs."""
    sf = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
    for local in pl.range(rows):
        row = start + local
        source, inv_tile = _collapse_row(residual, pre, band_inverse, row, local, HC_STATS)
        norm = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            pl.reg.mem_bar("VST_VLD")
            norm_mask = pl.reg.full_mask(lanes=64)
            row_inverse = pl.reg.load(inv_tile, 0, lanes=1)
            row_inverse = pl.reg.broadcast(row_inverse, lanes=64, dtype=pl.FP32)
            for norm_chunk in pl.hardware_loop(D // 64):
                norm_offset = norm_chunk * 64
                norm_value = pl.reg.convert(pl.reg.load(source, norm_offset, lanes=64), dtype=pl.FP32)
                gain = pl.reg.convert(pl.reg.load(gamma, norm_offset, lanes=64), dtype=pl.FP32)
                norm_value = pl.reg.mul(pl.reg.mul(norm_value, row_inverse, norm_mask), gain, norm_mask)
                rounded = pl.reg.convert(norm_value, dtype=pl.BF16, rounding="R", saturate=False)
                _norm = pl.reg.store(norm, norm_offset, rounded)

        norm_row = pl.reshape(norm, [1, D])
        quant = _quantize_mxfp8_row(norm_row, sf, local, ROW_MAJOR)
        if ROW_MAJOR:
            payload_view = pl.tensor.view(payload, [1, pl.tensor.dim(payload, 0)])
            pl.store(pl.reinterpret_view(quant, pl.UINT8), [0, row * D], payload_view)
        else:
            pl.store(pl.reinterpret_view(quant, pl.FP8E4M3FN), [row, 0], payload)
        pl.store(pl.reshape(norm, [1, D]), [row, 0], normalized)
    if ROW_MAJOR:
        scales_view = pl.tensor.view(scales, [1, pl.tensor.dim(scales, 0)])
        for local in pl.range(rows):
            scale_row = pl.slice(sf, [1, HC_MX_SCALE_GROUPS], [local, 0])
            pl.store(scale_row, [0, (start + local) * HC_MX_SCALE_GROUPS], scales_view)
    else:
        columns = pl.reinterpret_view(sf, pl.INT16, shape=[D // 64, 16])
        band = pl.set_validshape(columns, D // 64, rows)
        pl.store(band, [0, start], scales)


@pl.jit.inline(auto_scope=False)
def _produce_post_block(
    previous: pl.Tensor, residual: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, next_residual: pl.Tensor,
    task: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    lane_rows: pl.Scalar[pl.INDEX], ALL_LANES: pl.constexpr,
):
    """Publish every Post panel or return its completion credit on an empty lane."""
    first = (2 * (task // MHC_PROJECT_SPLITS) + lane) * lane_rows
    split = task % MHC_PROJECT_SPLITS
    stream = split // 2
    if ALL_LANES:
        safe_first = first
        active = pl.min(lane_rows, rows - first)
    else:
        safe_first = pl.min(first, rows - 1)
        active = pl.max(0, pl.min(lane_rows, rows - first))
    post_tile = pl.load(post, [safe_first, 0], [ROW_TILE, HC_PAD], valid_shape=[active, HC_MULT], target_memory=pl.Mem.Vec)
    post_tile = pl.reshape(pl.set_validshape(post_tile, ROW_TILE, HC_PAD), [ROW_TILE * HC_PAD])
    comb_tile = pl.load(comb, [safe_first, 0], [ROW_TILE, 16], valid_shape=[active, 16], target_memory=pl.Mem.Vec)
    comb_tile = pl.reshape(pl.set_validshape(comb_tile, ROW_TILE, 16), [ROW_TILE * 16])
    for panel in pl.range(HC_DIM // (MHC_PROJECT_SPLITS * POST_K_TILE)):
        if ALL_LANES or first < rows:
            active = pl.min(lane_rows, rows - first)
            depth = split % 2 * (D // 2) + panel * POST_K_TILE
            _post_panel(previous, residual, post_tile, comb_tile, next_residual, first, active, stream, depth, lane)
        else:
            # Return the completion credit when the peer Cube is waiting on an empty lane.
            pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
            pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _norm_hidden_tile(
    y: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    inverse: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    gamma: pl.Tensor,
    normalized: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    first: pl.Scalar[pl.INDEX],
    depth: pl.Scalar[pl.INDEX], TILE_ROWS: pl.constexpr, TILE_HIDDEN: pl.constexpr, ROW_MAJOR: pl.constexpr,
):
    """Normalize resident activations and emit BF16, MXFP8 and shared exponents."""
    y = pl.reshape(y, [TILE_ROWS * TILE_HIDDEN])
    gain = pl.load(gamma, [depth], [TILE_HIDDEN], target_memory=pl.Mem.Vec)
    quant = pl.create_tile([TILE_ROWS * TILE_HIDDEN], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    words = pl.reinterpret_view(quant, pl.UINT32, shape=[TILE_ROWS * TILE_HIDDEN // 4])
    if ROW_MAJOR:
        sf = pl.create_tile([TILE_ROWS * ((TILE_HIDDEN + 1023) // 1024 * 16)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    else:
        sf = pl.create_tile([TILE_HIDDEN // 64 * 16], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        mask = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(TILE_ROWS):
            scalar = pl.reg.broadcast(pl.reg.load(inverse, row, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(TILE_HIDDEN // 64):
                element = row * TILE_HIDDEN + chunk * 64
                v = pl.reg.convert(pl.reg.load(y, element, lanes=64), dtype=pl.FP32)
                g = pl.reg.convert(pl.reg.load(gain, chunk * 64, lanes=64), dtype=pl.FP32)
                v = pl.reg.mul(pl.reg.mul(v, scalar, mask), g, mask)
                rounded = pl.reg.convert(v, dtype=pl.BF16, rounding="R", saturate=False)
                _norm = pl.reg.store(y, element, rounded)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=256)
        groups = pl.reg.full_mask(lanes=8)
        pairs = pl.reg.full_mask(lanes=4)
        abs_mask = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
        exp_bias = pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16)
        exp_mask = pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16)
        inv_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
        idx = pl.reg.index_gen(0, lanes=4, dtype=pl.UINT16)
        idx = pl.reg.shift_lefts(idx, 4, pairs)
        for local in pl.hardware_loop(TILE_ROWS):
            for batch in pl.hardware_loop(TILE_HIDDEN // 256):
                offset = local * TILE_HIDDEN + batch * 256
                norm_values = pl.reg.load(y, offset, lanes=256)
                bits = pl.reg.interpret_cast(norm_values, dtype=pl.UINT16)
                maximum = pl.reg.reduce_max(pl.reg.bitwise_and(bits, abs_mask, full), full, group_size=32)
                bounded = pl.reg.maximums(maximum, 14433, groups)
                shared = pl.reg.bitwise_and(pl.reg.sub(bounded, exp_bias, groups), exp_mask, groups)
                inv = pl.reg.sub(inv_bias, shared, groups)
                reciprocal = pl.reg.interpret_cast(pl.reg.group_broadcast(inv, lanes=256), dtype=pl.BF16)
                scaled = pl.reg.convert(pl.reg.mul(norm_values, reciprocal), dtype=pl.FP32)
                fp8 = pl.reg.convert(scaled, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                _payload = pl.reg.store(words, offset // 4, pl.reg.interpret_cast(fp8, dtype=pl.UINT32))
                code = pl.reg.shift_rights(shared, 7, groups)
                packed = pl.reg.interpret_cast(pl.reg.convert(code, dtype=pl.UINT8, saturate=False), dtype=pl.UINT16)
                if ROW_MAJOR:
                    pair_offset = local * ((TILE_HIDDEN + 1023) // 1024 * 16) + batch * 4
                    _codes = pl.reg.store(sf, pair_offset, packed, pairs)
                else:
                    _codes = pl.reg.scatter(sf, idx, packed, pairs, base_offset=batch * 64 + local)
    pl.store(pl.reshape(y, [TILE_ROWS, TILE_HIDDEN]), [first, depth], normalized)
    if ROW_MAJOR:
        payload_rows = pl.tensor.view(payload, [TILE_ROWS * D], offsets=[first * D])
        payload_view = pl.tensor.view(payload_rows, [TILE_ROWS, D])
        payload_bytes = pl.reinterpret_view(quant, pl.UINT8, shape=[TILE_ROWS, TILE_HIDDEN])
        pl.store(payload_bytes, [0, depth], payload_view)
        scale_rows = pl.tensor.view(scales, [TILE_ROWS * HC_MX_SCALE_GROUPS], offsets=[first * HC_MX_SCALE_GROUPS])
        scales_view = pl.tensor.view(scale_rows, [TILE_ROWS, HC_MX_SCALE_GROUPS])
        scale_bytes = pl.reinterpret_view(sf, pl.UINT8, shape=[TILE_ROWS, (TILE_HIDDEN + 1023) // 1024 * 32])
        scale_band = pl.tile.slice(scale_bytes, [TILE_ROWS, (TILE_HIDDEN + 1023) // 1024 * 32], [0, 0], valid_shape=[TILE_ROWS, TILE_HIDDEN // 32])
        pl.store(scale_band, [0, depth // 32], scales_view)
    else:
        pl.store(pl.reinterpret_view(quant, pl.FP8E4M3FN, shape=[TILE_ROWS, TILE_HIDDEN]), [first, depth], payload)
        scale_tile = pl.reinterpret_view(sf, pl.INT16, shape=[TILE_HIDDEN // 64, 16])
        pl.store(pl.set_validshape(scale_tile, TILE_HIDDEN // 64, TILE_ROWS), [depth // 64, first], scales)


@pl.jit.incore(level=pl.Level.AIV)
def _mega_mhc_vector(
    lane_rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    comb: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    partials: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr,
):
    """Publish FP32 Post tiles to the local Cube, then normalize activations and compute the mixing coefficients."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    rows = pl.tensor.dim(previous, 0)
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    for task in pl.range(block, (rows + 2 * lane_rows - 1) // (2 * lane_rows) * MHC_PROJECT_SPLITS, blocks):
        _produce_post_block(previous, residual, post, comb, next_residual, task, lane, rows, lane_rows, False)
    _mega_mhc_barrier()
    worker = block * 2 + lane
    workers = blocks * 2
    # Assign normalization and Sinkhorn to separate AIVs when both teams fit in one wave.
    if (rows + 1) // 2 + (rows + 3) // 4 <= workers and workers > 1:
        norm_workers = (rows + 1) // 2
        mix_workers = workers - norm_workers
        if worker < norm_workers:
            gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
            for band in pl.range(worker, (rows + 1) // 2, norm_workers):
                first = band * 2
                active = pl.min(2, rows - first)
                inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                _mega_mhc_quantize_band(next_residual, pre, inverse, gamma, payload, normalized, scales, first, active, False, ROW_MAJOR)
        else:
            for band in pl.range(worker - norm_workers, (rows + 3) // 4, mix_workers):
                first = band * 4
                active = pl.min(4, rows - first)
                inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                _measure_hc(next_residual, inverse, first, active)
                partial_start = first // lane_rows * 16 + first % lane_rows
                _hc_sinkhorn_tile(inverse, partials, scale, base, next_pre, next_post, next_comb,
                                  first, active, rows, partial_start, lane_rows, True, False, MHC_PROJECT_SPLITS)
    else:
        band_rows = pl.max(1, pl.min((rows + workers - 1) // workers, 2))
        gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
        for band in pl.range(worker, (rows + band_rows - 1) // band_rows, workers):
            first = band * band_rows
            active = pl.min(band_rows, rows - first)
            inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            _mega_mhc_quantize_band(next_residual, pre, inverse, gamma, payload, normalized, scales, first, active, True, ROW_MAJOR)
            # Map the logical token band back to its AIV's sixteen physical partial rows.
            partial_start = first // lane_rows * 16 + first % lane_rows
            _hc_sinkhorn_tile(
                inverse, partials, scale, base, next_pre, next_post, next_comb,
                first, active, rows, partial_start, lane_rows, False, False, MHC_PROJECT_SPLITS)
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mega_mhc_group(
    rows: pl.Scalar[pl.INDEX], lane_rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    comb: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr,
):
    """Pair the local Cube projection with its two vector producers."""
    partials = _mega_mhc_cube(function, partials, rows, lane_rows, False)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_vector(
        lane_rows,
        previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR,
    )
    return partials, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.inline(auto_scope=False)
def _post_routes(
    prior: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    values: pl.Tile[[INPUT_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    post: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    comb: pl.Tile[[ROW_TILE * 16], pl.FP32, pl.Mem.Vec],
    out0: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    out1: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    words: pl.Tile[[NZ_TILE_ELEMENTS], pl.FP32, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX], row_base: pl.Scalar[pl.INDEX], ROUTE: pl.constexpr,
    INPUT_ROWS: pl.constexpr, OUTPUT_ROWS: pl.constexpr,
    HIDDEN_TILE: pl.constexpr,
):
    """Compute two BF16 residual routes and pack their rounded values into the Cube's FP32 NZ panel."""
    prior = pl.reshape(prior, [INPUT_ROWS * HIDDEN_TILE])
    values = pl.reshape(values, [INPUT_ROWS * HC_MULT * HIDDEN_TILE])
    words = pl.reshape(words, [POST_NZ_PITCH * 2 * HIDDEN_TILE])
    out0 = pl.reshape(out0, [OUTPUT_ROWS * HIDDEN_TILE])
    out1 = pl.reshape(out1, [OUTPUT_ROWS * HIDDEN_TILE])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(active):
            output_row = row + row_base
            post_weight0_scalar = pl.reg.load(post, output_row * HC_PAD + ROUTE, lanes=1)
            post_weight0 = pl.reg.broadcast(post_weight0_scalar, lanes=64, dtype=pl.FP32)
            mix0_to0_scalar = pl.reg.load(comb, output_row * 16 + ROUTE, lanes=1)
            mix0_to0 = pl.reg.broadcast(mix0_to0_scalar, lanes=64, dtype=pl.FP32)
            mix1_to0_scalar = pl.reg.load(comb, output_row * 16 + ROUTE + 4, lanes=1)
            mix1_to0 = pl.reg.broadcast(mix1_to0_scalar, lanes=64, dtype=pl.FP32)
            mix2_to0_scalar = pl.reg.load(comb, output_row * 16 + ROUTE + 8, lanes=1)
            mix2_to0 = pl.reg.broadcast(mix2_to0_scalar, lanes=64, dtype=pl.FP32)
            mix3_to0_scalar = pl.reg.load(comb, output_row * 16 + ROUTE + 12, lanes=1)
            mix3_to0 = pl.reg.broadcast(mix3_to0_scalar, lanes=64, dtype=pl.FP32)
            post_weight1_scalar = pl.reg.load(post, output_row * HC_PAD + ROUTE + 1, lanes=1)
            post_weight1 = pl.reg.broadcast(post_weight1_scalar, lanes=64, dtype=pl.FP32)
            mix0_to1_scalar = pl.reg.load(comb, output_row * 16 + ROUTE + 1, lanes=1)
            mix0_to1 = pl.reg.broadcast(mix0_to1_scalar, lanes=64, dtype=pl.FP32)
            mix1_to1_scalar = pl.reg.load(comb, output_row * 16 + ROUTE + 5, lanes=1)
            mix1_to1 = pl.reg.broadcast(mix1_to1_scalar, lanes=64, dtype=pl.FP32)
            mix2_to1_scalar = pl.reg.load(comb, output_row * 16 + ROUTE + 9, lanes=1)
            mix2_to1 = pl.reg.broadcast(mix2_to1_scalar, lanes=64, dtype=pl.FP32)
            mix3_to1_scalar = pl.reg.load(comb, output_row * 16 + ROUTE + 13, lanes=1)
            mix3_to1 = pl.reg.broadcast(mix3_to1_scalar, lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(HIDDEN_TILE // 64):
                at = row * HIDDEN_TILE + chunk * 64
                offset = row * HC_MULT * HIDDEN_TILE + chunk * 64
                x_bf16 = pl.reg.load(prior, at, lanes=64)
                x = pl.reg.convert(x_bf16, dtype=pl.FP32)
                a_bf16 = pl.reg.load(values, offset, lanes=64)
                a = pl.reg.convert(a_bf16, dtype=pl.FP32)
                b_bf16 = pl.reg.load(values, offset + 1 * HIDDEN_TILE, lanes=64)
                b = pl.reg.convert(b_bf16, dtype=pl.FP32)
                c_bf16 = pl.reg.load(values, offset + 2 * HIDDEN_TILE, lanes=64)
                c = pl.reg.convert(c_bf16, dtype=pl.FP32)
                d_bf16 = pl.reg.load(values, offset + 3 * HIDDEN_TILE, lanes=64)
                d = pl.reg.convert(d_bf16, dtype=pl.FP32)
                value0 = pl.reg.mul(x, post_weight0, full)
                value0 = pl.reg.mula(value0, a, mix0_to0, full)
                value0 = pl.reg.mula(value0, b, mix1_to0, full)
                value0 = pl.reg.mula(value0, c, mix2_to0, full)
                value0 = pl.reg.mula(value0, d, mix3_to0, full)
                rounded0 = pl.reg.convert(value0, dtype=pl.BF16, rounding="R", saturate=False)
                wide0 = pl.reg.convert(rounded0, dtype=pl.FP32)
                _out0 = pl.reg.store(out0, row_base * HIDDEN_TILE + at, rounded0)
                nz0 = (chunk * 64) * POST_NZ_PITCH + output_row * 8
                _nz0 = pl.reg.store(words, nz0, wide0, full, block_stride=POST_NZ_PITCH)
                value1 = pl.reg.mul(x, post_weight1, full)
                value1 = pl.reg.mula(value1, a, mix0_to1, full)
                value1 = pl.reg.mula(value1, b, mix1_to1, full)
                value1 = pl.reg.mula(value1, c, mix2_to1, full)
                value1 = pl.reg.mula(value1, d, mix3_to1, full)
                rounded1 = pl.reg.convert(value1, dtype=pl.BF16, rounding="R", saturate=False)
                wide1 = pl.reg.convert(rounded1, dtype=pl.FP32)
                _out1 = pl.reg.store(out1, row_base * HIDDEN_TILE + at, rounded1)
                nz1 = (HIDDEN_TILE + chunk * 64) * POST_NZ_PITCH + output_row * 8
                _nz1 = pl.reg.store(words, nz1, wide1, full, block_stride=POST_NZ_PITCH)


@pl.jit.inline(auto_scope=False)
def _preapply_post(
    res0: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    res1: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    res2: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    res3: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    activation: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    pre: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    totals: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    squares: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX], OUTPUT_ROWS: pl.constexpr,
    HIDDEN_TILE: pl.constexpr,
):
    """Collapse four resident BF16 residuals and reduce the HC and rounded activation square sums."""
    res0 = pl.reshape(res0, [OUTPUT_ROWS * HIDDEN_TILE])
    res1 = pl.reshape(res1, [OUTPUT_ROWS * HIDDEN_TILE])
    res2 = pl.reshape(res2, [OUTPUT_ROWS * HIDDEN_TILE])
    res3 = pl.reshape(res3, [OUTPUT_ROWS * HIDDEN_TILE])
    activation = pl.reshape(activation, [OUTPUT_ROWS * HIDDEN_TILE])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        one = pl.reg.active_mask(1, lanes=64)
        for row in pl.hardware_loop(active):
            hc = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            if HIDDEN_TILE == SMALL_HIDDEN_TILE:
                sum0 = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
                sum1 = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            rms = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            p0 = pl.reg.broadcast(pl.reg.load(pre, row * HC_PAD + 0, lanes=1), lanes=64, dtype=pl.FP32)
            p1 = pl.reg.broadcast(pl.reg.load(pre, row * HC_PAD + 1, lanes=1), lanes=64, dtype=pl.FP32)
            p2 = pl.reg.broadcast(pl.reg.load(pre, row * HC_PAD + 2, lanes=1), lanes=64, dtype=pl.FP32)
            p3 = pl.reg.broadcast(pl.reg.load(pre, row * HC_PAD + 3, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(HIDDEN_TILE // 64):
                at = row * HIDDEN_TILE + chunk * 64
                w0 = pl.reg.convert(pl.reg.load(res0, at, lanes=64), dtype=pl.FP32)
                w1 = pl.reg.convert(pl.reg.load(res1, at, lanes=64), dtype=pl.FP32)
                w2 = pl.reg.convert(pl.reg.load(res2, at, lanes=64), dtype=pl.FP32)
                w3 = pl.reg.convert(pl.reg.load(res3, at, lanes=64), dtype=pl.FP32)
                mix = pl.reg.mul(w0, p0, full)
                mix = pl.reg.mula(mix, w1, p1, full)
                mix = pl.reg.mula(mix, w2, p2, full)
                mix = pl.reg.mula(mix, w3, p3, full)
                if HIDDEN_TILE == SMALL_HIDDEN_TILE:
                    sum0 = pl.reg.mula(sum0, w0, w0, full)
                    sum1 = pl.reg.mula(sum1, w1, w1, full)
                    sum0 = pl.reg.mula(sum0, w2, w2, full)
                    sum1 = pl.reg.mula(sum1, w3, w3, full)
                else:
                    hc = pl.reg.mula(hc, w0, w0, full)
                    hc = pl.reg.mula(hc, w1, w1, full)
                    hc = pl.reg.mula(hc, w2, w2, full)
                    hc = pl.reg.mula(hc, w3, w3, full)
                y = pl.reg.convert(mix, dtype=pl.BF16, rounding="R", saturate=False)
                wide = pl.reg.convert(y, dtype=pl.FP32)
                rms = pl.reg.mula(rms, wide, wide, full)
                _y = pl.reg.store(activation, at, y)
            if HIDDEN_TILE == SMALL_HIDDEN_TILE:
                hc = pl.reg.add(sum0, sum1, full)
            ht = pl.reg.broadcast(pl.reg.reduce_sum(hc, full, reassoc=True), lanes=64, dtype=pl.FP32)
            rt = pl.reg.broadcast(pl.reg.reduce_sum(rms, full, reassoc=True), lanes=64, dtype=pl.FP32)
            _hc = pl.reg.scatter(totals, idx, ht, one, base_offset=row)
            _rms = pl.reg.scatter(squares, idx, rt, one, base_offset=row)


@pl.jit.inline(auto_scope=False)
def _resident_projection(
    function: pl.Tensor, partials: pl.Tensor, task: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, K_TILE: pl.constexpr,
):
    """Project a pair of residual panels into one row group of the K split."""
    first = task // SPLITS * 32
    split = task % SPLITS
    depth = split * HIDDEN_TILE
    acc = pl.tile.create([32, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
    acc = pl.set_validshape(acc, 32, MIX_HC)
    for step in pl.range(HC_MULT // 2):
        stream = step * 2
        panel: pl.Tile[[32, 2 * HIDDEN_TILE], pl.FP32, pl.MemRef("pair_l1", slots=3)[0], pl.Mem.Mat] = pl.create_tile([32, 2 * HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat)
        pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
        pl.system.get_buf(1, pipe=pl.PipeType.MTE2)
        weight0: pl.Tile[[MIX_PAD, HIDDEN_TILE], pl.FP32, pl.MemRef("pair_l1", slots=3)[1], pl.Mem.Mat] = pl.load(function, [0, stream * D + depth], [MIX_PAD, HIDDEN_TILE], valid_shape=[MIX_HC, HIDDEN_TILE], target_memory=pl.Mem.Mat)
        weight1: pl.Tile[[MIX_PAD, HIDDEN_TILE], pl.FP32, pl.MemRef("pair_l1", slots=3)[2], pl.Mem.Mat] = pl.load(function, [0, (stream + 1) * D + depth], [MIX_PAD, HIDDEN_TILE], valid_shape=[MIX_HC, HIDDEN_TILE], target_memory=pl.Mem.Mat)
        pl.system.rls_buf(1, pipe=pl.PipeType.MTE2)
        pl.system.wait_intra_block(5, pipe=pl.PipeType.MTE1)
        pl.system.wait_intra_block(21, pipe=pl.PipeType.MTE1)
        pl.system.get_buf(1, pipe=pl.PipeType.MTE1)
        transposed0 = pl.tile.transpose_view(weight0)
        for inner in pl.pipeline(HIDDEN_TILE // K_TILE, stage=3):
            k0 = inner * K_TILE
            left = pl.tile.extract(panel, 0, k0, [32, K_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(transposed0, k0, 0, [K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
            init = step == 0 and inner == 0
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=init, tf32_mode="round_away")
        transposed1 = pl.tile.transpose_view(weight1)
        for inner in pl.pipeline(HIDDEN_TILE // K_TILE, stage=3):
            k0 = inner * K_TILE
            left = pl.tile.extract(panel, 0, HIDDEN_TILE + k0, [32, K_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(transposed1, k0, 0, [K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=False, tf32_mode="round_away")
        pl.system.rls_buf(1, pipe=pl.PipeType.MTE1)
    partials = pl.store(acc, [split * split_rows + first, 0], partials)
    return partials


@pl.jit.inline(auto_scope=False)
def _post_slab_pair(
    prior: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    values: pl.Tile[[INPUT_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    post: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    comb: pl.Tile[[ROW_TILE * 16], pl.FP32, pl.Mem.Vec],
    routes: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    words: pl.Tile[[POST_NZ_PITCH * HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX],
    OUTPUT_ROWS: pl.constexpr, ROUTE: pl.constexpr,
):
    """Mix two routes and publish their BF16 and padded FP32 values."""
    prior = pl.reshape(prior, [OUTPUT_ROWS * QUAD_HIDDEN_TILE])
    values = pl.reshape(values, [OUTPUT_ROWS * HC_MULT * QUAD_HIDDEN_TILE])
    routes = pl.reshape(routes, [OUTPUT_ROWS * HC_MULT * QUAD_HIDDEN_TILE])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(active):
            output_row = row
            x0 = pl.reg.broadcast(pl.reg.load(post, output_row * HC_PAD + ROUTE + 0, lanes=1), lanes=64, dtype=pl.FP32)
            a0 = pl.reg.broadcast(pl.reg.load(comb, output_row * 16 + ROUTE + 0, lanes=1), lanes=64, dtype=pl.FP32)
            b0 = pl.reg.broadcast(pl.reg.load(comb, output_row * 16 + ROUTE + 4, lanes=1), lanes=64, dtype=pl.FP32)
            c0 = pl.reg.broadcast(pl.reg.load(comb, output_row * 16 + ROUTE + 8, lanes=1), lanes=64, dtype=pl.FP32)
            d0 = pl.reg.broadcast(pl.reg.load(comb, output_row * 16 + ROUTE + 12, lanes=1), lanes=64, dtype=pl.FP32)
            x1 = pl.reg.broadcast(pl.reg.load(post, output_row * HC_PAD + ROUTE + 1, lanes=1), lanes=64, dtype=pl.FP32)
            a1 = pl.reg.broadcast(pl.reg.load(comb, output_row * 16 + ROUTE + 1, lanes=1), lanes=64, dtype=pl.FP32)
            b1 = pl.reg.broadcast(pl.reg.load(comb, output_row * 16 + ROUTE + 5, lanes=1), lanes=64, dtype=pl.FP32)
            c1 = pl.reg.broadcast(pl.reg.load(comb, output_row * 16 + ROUTE + 9, lanes=1), lanes=64, dtype=pl.FP32)
            d1 = pl.reg.broadcast(pl.reg.load(comb, output_row * 16 + ROUTE + 13, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(QUAD_HIDDEN_TILE // 64):
                at = row * QUAD_HIDDEN_TILE + chunk * 64
                offset = row * HC_MULT * QUAD_HIDDEN_TILE + chunk * 64
                x_bf16 = pl.reg.load(prior, at, lanes=64)
                x = pl.reg.convert(x_bf16, dtype=pl.FP32)
                a_bf16 = pl.reg.load(values, offset, lanes=64)
                a = pl.reg.convert(a_bf16, dtype=pl.FP32)
                b_bf16 = pl.reg.load(values, offset + 1 * QUAD_HIDDEN_TILE, lanes=64)
                b = pl.reg.convert(b_bf16, dtype=pl.FP32)
                c_bf16 = pl.reg.load(values, offset + 2 * QUAD_HIDDEN_TILE, lanes=64)
                c = pl.reg.convert(c_bf16, dtype=pl.FP32)
                d_bf16 = pl.reg.load(values, offset + 3 * QUAD_HIDDEN_TILE, lanes=64)
                d = pl.reg.convert(d_bf16, dtype=pl.FP32)
                z0 = pl.reg.mul(x, x0, full)
                z0 = pl.reg.mula(z0, a, a0, full)
                z0 = pl.reg.mula(z0, b, b0, full)
                z0 = pl.reg.mula(z0, c, c0, full)
                z0 = pl.reg.mula(z0, d, d0, full)
                bf0 = pl.reg.convert(z0, dtype=pl.BF16, rounding="R", saturate=False)
                _out0 = pl.reg.store(routes, (row * HC_MULT + ROUTE + 0) * QUAD_HIDDEN_TILE + chunk * 64, bf0)
                wide0 = pl.reg.convert(bf0, dtype=pl.FP32)
                nz0 = ((ROUTE + 0) * QUAD_HIDDEN_TILE + chunk * 64) * POST_NZ_PITCH + row * 8
                _nz0 = pl.reg.store(words, nz0, wide0, full, block_stride=POST_NZ_PITCH)
                z1 = pl.reg.mul(x, x1, full)
                z1 = pl.reg.mula(z1, a, a1, full)
                z1 = pl.reg.mula(z1, b, b1, full)
                z1 = pl.reg.mula(z1, c, c1, full)
                z1 = pl.reg.mula(z1, d, d1, full)
                bf1 = pl.reg.convert(z1, dtype=pl.BF16, rounding="R", saturate=False)
                _out1 = pl.reg.store(routes, (row * HC_MULT + ROUTE + 1) * QUAD_HIDDEN_TILE + chunk * 64, bf1)
                wide1 = pl.reg.convert(bf1, dtype=pl.FP32)
                nz1 = ((ROUTE + 1) * QUAD_HIDDEN_TILE + chunk * 64) * POST_NZ_PITCH + row * 8
                _nz1 = pl.reg.store(words, nz1, wide1, full, block_stride=POST_NZ_PITCH)


@pl.jit.inline(auto_scope=False)
def _preapply_slab(
    routes: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    activation: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    pre: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    row_sums: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX], OUTPUT_ROWS: pl.constexpr, ADD_PREVIOUS: pl.constexpr,
):
    """Collapse one hidden slab and accumulate its two square sums for each token."""
    routes = pl.reshape(routes, [OUTPUT_ROWS * HC_MULT * QUAD_HIDDEN_TILE])
    activation = pl.reshape(activation, [OUTPUT_ROWS * QUAD_HIDDEN_TILE])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        one = pl.reg.active_mask(1, lanes=64)
        for row in pl.hardware_loop(active):
            hc = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            rms = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            p0 = pl.reg.broadcast(pl.reg.load(pre, row * HC_PAD + 0, lanes=1), lanes=64, dtype=pl.FP32)
            p1 = pl.reg.broadcast(pl.reg.load(pre, row * HC_PAD + 1, lanes=1), lanes=64, dtype=pl.FP32)
            p2 = pl.reg.broadcast(pl.reg.load(pre, row * HC_PAD + 2, lanes=1), lanes=64, dtype=pl.FP32)
            p3 = pl.reg.broadcast(pl.reg.load(pre, row * HC_PAD + 3, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(QUAD_HIDDEN_TILE // 64):
                at = row * QUAD_HIDDEN_TILE + chunk * 64
                w0 = pl.reg.convert(pl.reg.load(routes, (row * HC_MULT + 0) * QUAD_HIDDEN_TILE + chunk * 64, lanes=64), dtype=pl.FP32)
                w1 = pl.reg.convert(pl.reg.load(routes, (row * HC_MULT + 1) * QUAD_HIDDEN_TILE + chunk * 64, lanes=64), dtype=pl.FP32)
                w2 = pl.reg.convert(pl.reg.load(routes, (row * HC_MULT + 2) * QUAD_HIDDEN_TILE + chunk * 64, lanes=64), dtype=pl.FP32)
                w3 = pl.reg.convert(pl.reg.load(routes, (row * HC_MULT + 3) * QUAD_HIDDEN_TILE + chunk * 64, lanes=64), dtype=pl.FP32)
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
            hc_total = pl.reg.reduce_sum(hc, full, reassoc=True)
            rms_total = pl.reg.reduce_sum(rms, full, reassoc=True)
            if ADD_PREVIOUS:
                one_lane = pl.reg.full_mask(lanes=1)
                hc_total = pl.reg.add(pl.reg.load(row_sums, 32 + row, lanes=1), hc_total, one_lane)
                rms_total = pl.reg.add(pl.reg.load(row_sums, row, lanes=1), rms_total, one_lane)
            hc_values = pl.reg.broadcast(hc_total, lanes=64, dtype=pl.FP32)
            rms_values = pl.reg.broadcast(rms_total, lanes=64, dtype=pl.FP32)
            _hc = pl.reg.scatter(row_sums, idx, hc_values, one, base_offset=32 + row)
            _rms = pl.reg.scatter(row_sums, idx, rms_values, one, base_offset=row)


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
def _post_loaded_slab(
    prior: pl.Tile[[PRIOR_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    values: pl.Tile[[INPUT_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    pre_tile: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    post_tile: pl.Tile[[ROW_TILE * HC_PAD], pl.FP32, pl.Mem.Vec],
    comb_tile: pl.Tile[[ROW_TILE * 16], pl.FP32, pl.Mem.Vec],
    routes: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    activation: pl.Tile[[RESIDUAL_TILE_ELEMENTS], pl.BF16, pl.Mem.Vec],
    row_sums: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    next_residual: pl.Tensor, normalized: pl.Tensor, first: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX], slab: pl.Scalar[pl.INDEX],
    offset: pl.Scalar[pl.INDEX], OUTPUT_ROWS: pl.constexpr, SPLITS: pl.constexpr,
):
    """Publish a loaded Post panel to the Cube and accumulate the vector statistics."""
    row_capacity = pl.tensor.dim(next_residual, 0)
    residual_rows = pl.tensor.view(next_residual, [row_capacity * HC_MULT, D])
    words: pl.Tile[[POST_NZ_PITCH * HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_nz"), pl.Mem.Vec] = pl.create_tile([POST_NZ_PITCH * HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    pl.system.get_buf(0, pipe=pl.PipeType.V)
    _post_slab_pair(prior, values, post_tile, comb_tile, routes, words, active, OUTPUT_ROWS, 0)
    _post_slab_pair(prior, values, post_tile, comb_tile, routes, words, active, OUTPUT_ROWS, 2)
    pl.system.rls_buf(0, pipe=pl.PipeType.V)
    packed: pl.Tile[[ROW_TILE, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_nz"), pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=pl.CompactMode.row_plus_one),
    ] = pl.create_tile([ROW_TILE, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_l1"), pl.Mem.Mat] = pl.create_tile([32, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat)
    pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
    pl.system.get_buf(0, pipe=pl.PipeType.MTE3)
    panel = pl.assemble(panel, packed, [lane * ROW_TILE, 0])
    pl.system.rls_buf(0, pipe=pl.PipeType.MTE3)
    pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
    flight = pl.reshape(routes, [OUTPUT_ROWS * HC_MULT, QUAD_HIDDEN_TILE])
    flight = pl.set_validshape(flight, active * HC_MULT, QUAD_HIDDEN_TILE)
    if SPLITS <= PREFILL_PROJECT_SPLITS:
        pl.store(flight, [first * HC_MULT, offset], residual_rows, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
    else:
        pl.store(flight, [first * HC_MULT, offset], residual_rows)
    if slab == 0:
        _preapply_slab(routes, activation, pre_tile, row_sums, active, OUTPUT_ROWS, False)
    else:
        _preapply_slab(routes, activation, pre_tile, row_sums, active, OUTPUT_ROWS, True)
    produced = pl.set_validshape(pl.reshape(activation, [OUTPUT_ROWS, QUAD_HIDDEN_TILE]), active, QUAD_HIDDEN_TILE)
    if SPLITS == 1:
        pl.store(produced, [first, offset], normalized, cache=pl.CachePolicy.NORMAL_LAST_VICTIM)
    else:
        pl.store(produced, [first, offset], normalized)


@pl.jit.inline(auto_scope=False)
def _post_slab(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    next_residual: pl.Tensor, normalized: pl.Tensor, partials: pl.Tensor,
    first: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX], split: pl.Scalar[pl.INDEX],
    split_rows: pl.Scalar[pl.INDEX], rms_offset: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX],
    OUTPUT_ROWS: pl.constexpr, SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr,
):
    """Compute the four residual routes and publish projection panels, activations and square sums."""
    depth = split * HIDDEN_TILE
    post_tile = pl.load(post, [first, 0], [ROW_TILE, HC_PAD], valid_shape=[active, HC_MULT], target_memory=pl.Mem.Vec)
    post_tile = pl.reshape(pl.set_validshape(post_tile, ROW_TILE, HC_PAD), [ROW_TILE * HC_PAD])
    comb_tile = pl.load(comb, [first, 0], [ROW_TILE, 16], valid_shape=[active, 16], target_memory=pl.Mem.Vec)
    comb_tile = pl.reshape(pl.set_validshape(comb_tile, ROW_TILE, 16), [ROW_TILE * 16])
    pre_tile = pl.load(pre, [first, 0], [ROW_TILE, HC_PAD], valid_shape=[active, HC_MULT], target_memory=pl.Mem.Vec)
    pre_tile = pl.reshape(pl.set_validshape(pre_tile, ROW_TILE, HC_PAD), [ROW_TILE * HC_PAD])
    routes = pl.create_tile([OUTPUT_ROWS * HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    activation = pl.create_tile([OUTPUT_ROWS * QUAD_HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    row_sums = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    total_rows = pl.tensor.dim(next_residual, 0)
    if SPLITS <= PREFILL_PROJECT_SPLITS:
        # Queue two adjacent input panels before running the first vector Post.
        for pair in pl.range(HIDDEN_TILE // (2 * QUAD_HIDDEN_TILE)):
            slab = pair * 2
            offset = depth + slab * QUAD_HIDDEN_TILE
            prior0, values0 = _post_inputs(previous, residual, first, offset, active, OUTPUT_ROWS, QUAD_HIDDEN_TILE, True)
            prior1, values1 = _post_inputs(previous, residual, first, offset + QUAD_HIDDEN_TILE, active, OUTPUT_ROWS, QUAD_HIDDEN_TILE, True)
            _post_loaded_slab(
                prior0, values0, pre_tile, post_tile, comb_tile, routes, activation, row_sums,
                next_residual, normalized, first, active, lane, slab, offset, OUTPUT_ROWS, SPLITS,
            )
            _post_loaded_slab(
                prior1, values1, pre_tile, post_tile, comb_tile, routes, activation, row_sums,
                next_residual, normalized, first, active, lane, slab + 1, offset + QUAD_HIDDEN_TILE, OUTPUT_ROWS, SPLITS,
            )
    else:
        for slab in pl.range(HIDDEN_TILE // QUAD_HIDDEN_TILE):
            offset = depth + slab * QUAD_HIDDEN_TILE
            prior, values = _post_inputs(previous, residual, first, offset, active, OUTPUT_ROWS, QUAD_HIDDEN_TILE, False)
            _post_loaded_slab(
                prior, values, pre_tile, post_tile, comb_tile, routes, activation, row_sums,
                next_residual, normalized, first, active, lane, slab, offset, OUTPUT_ROWS, SPLITS,
            )
    target = pl.tensor.view(partials, [SPLITS * (MIX_PAD + 3), total_rows])
    outgoing = pl.set_validshape(pl.reshape(row_sums, [2, 32]), 2, active)
    pl.store(outgoing, [split * (MIX_PAD + 3) + MIX_PAD, first], target)


@pl.jit.inline(auto_scope=False)
def _project_slab(
    function: pl.Tensor, partials: pl.Tensor, task: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr,
):
    """Accumulate four routes across the hidden slabs for a 32-token projection."""
    first = task // SPLITS * 32
    split = task % SPLITS
    depth = split * HIDDEN_TILE
    acc = pl.tile.create([32, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
    acc = pl.set_validshape(acc, 32, MIX_HC)
    for slab in pl.range(HIDDEN_TILE // QUAD_HIDDEN_TILE):
        offset = depth + slab * QUAD_HIDDEN_TILE
        panel: pl.Tile[[32, HC_MULT * QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_l1"), pl.Mem.Mat] = pl.create_tile([32, HC_MULT * QUAD_HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat)
        pl.system.set_intra_block(4, pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(20, pipe=pl.PipeType.MTE1)
        pl.system.get_buf(1, pipe=pl.PipeType.MTE2)
        weight0: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_weight", slots=4)[0], pl.Mem.Mat] = pl.load(function, [0, 0 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
        weight1: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_weight", slots=4)[1], pl.Mem.Mat] = pl.load(function, [0, 1 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
        weight2: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_weight", slots=4)[2], pl.Mem.Mat] = pl.load(function, [0, 2 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
        weight3: pl.Tile[[MIX_PAD, QUAD_HIDDEN_TILE], pl.FP32, pl.MemRef("quad_weight", slots=4)[3], pl.Mem.Mat] = pl.load(function, [0, 3 * D + offset], [MIX_PAD, QUAD_HIDDEN_TILE], valid_shape=[MIX_HC, QUAD_HIDDEN_TILE], target_memory=pl.Mem.Mat)
        pl.system.rls_buf(1, pipe=pl.PipeType.MTE2)
        pl.system.wait_intra_block(5, pipe=pl.PipeType.MTE1)
        pl.system.wait_intra_block(21, pipe=pl.PipeType.MTE1)
        pl.system.get_buf(1, pipe=pl.PipeType.MTE1)
        transposed0 = pl.tile.transpose_view(weight0)
        for inner in pl.pipeline(QUAD_HIDDEN_TILE // QUAD_K_TILE, stage=3):
            k0 = inner * QUAD_K_TILE
            left = pl.tile.extract(panel, 0, 0 * QUAD_HIDDEN_TILE + k0, [32, QUAD_K_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(transposed0, k0, 0, [QUAD_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=slab == 0 and inner == 0, tf32_mode="round_away")
        transposed1 = pl.tile.transpose_view(weight1)
        for inner in pl.pipeline(QUAD_HIDDEN_TILE // QUAD_K_TILE, stage=3):
            k0 = inner * QUAD_K_TILE
            left = pl.tile.extract(panel, 0, 1 * QUAD_HIDDEN_TILE + k0, [32, QUAD_K_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(transposed1, k0, 0, [QUAD_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=False, tf32_mode="round_away")
        transposed2 = pl.tile.transpose_view(weight2)
        for inner in pl.pipeline(QUAD_HIDDEN_TILE // QUAD_K_TILE, stage=3):
            k0 = inner * QUAD_K_TILE
            left = pl.tile.extract(panel, 0, 2 * QUAD_HIDDEN_TILE + k0, [32, QUAD_K_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(transposed2, k0, 0, [QUAD_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=False, tf32_mode="round_away")
        transposed3 = pl.tile.transpose_view(weight3)
        for inner in pl.pipeline(QUAD_HIDDEN_TILE // QUAD_K_TILE, stage=3):
            k0 = inner * QUAD_K_TILE
            left = pl.tile.extract(panel, 0, 3 * QUAD_HIDDEN_TILE + k0, [32, QUAD_K_TILE], target_memory=pl.Mem.Left)
            right = pl.tile.extract(transposed3, k0, 0, [QUAD_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
            acc = pl.tile.matmul_acc(acc, left, right, init_cond=False, tf32_mode="round_away")
        pl.system.rls_buf(1, pipe=pl.PipeType.MTE1)
    partials = pl.store(acc, [split * split_rows + first, 0], partials)
    return partials


@pl.jit.incore(level=pl.Level.AIC)
def _mega_mhc_pair_cube(
    rows: pl.Scalar[pl.INDEX],
    function: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    MULTI_WAVE: pl.constexpr,
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, K_TILE: pl.constexpr,
):
    """Project four residual routes from successive FP32 NZ panels."""
    block = pl.tile.get_block_idx()
    if MULTI_WAVE:
        blocks = pl.tile.get_block_num()
        split_rows = pl.tensor.dim(partials, 0) // SPLITS
        tasks = rows // (2 * WAVE_ROW_TILE) * SPLITS
        for task in pl.range(block, tasks, blocks):
            partials = _project_slab(function, partials, task, split_rows, SPLITS, HIDDEN_TILE)
            if SPLITS == 1:
                pl.system.set_intra_block(7, pipe=pl.PipeType.FIX)
                pl.system.set_intra_block(23, pipe=pl.PipeType.FIX)
    else:
        partials = _resident_projection(function, partials, block, (DECODE_CLUSTERS // SPLITS) * 2 * ROW_TILE + 2 * STATS_TOKEN_STRIDE // MIX_PAD, SPLITS, HIDDEN_TILE, K_TILE)
    if MULTI_WAVE:
        if SPLITS != 1:
            pl.system.set_intra_block(7, pipe=pl.PipeType.FIX)
            pl.system.set_intra_block(23, pipe=pl.PipeType.FIX)
    else:
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(7, pipe=pl.PipeType.S)
        pl.system.set_intra_block(23, pipe=pl.PipeType.S)
    return partials


@pl.jit.inline(auto_scope=False)
def _stream_inverse(
    partials: pl.Tensor, first: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    offset: pl.Scalar[pl.INDEX], RMS: pl.constexpr, TILE_ROWS: pl.constexpr,
    SPLITS: pl.constexpr,
):
    """Reduce the K splits to obtain one inverse RMS or HC norm per token."""
    view = pl.tensor.view(partials, [SPLITS, split_rows * MIX_PAD])
    if RMS:
        factor = 1.0 / D
    else:
        factor = HC_DIM_INV
    values = pl.load(view, [0, offset + first], [SPLITS, TILE_ROWS], target_memory=pl.Mem.Vec)
    values = pl.reshape(values, [SPLITS * TILE_ROWS])
    inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        mask = pl.reg.full_mask(lanes=TILE_ROWS)
        total = pl.reg.load(values, 0, lanes=TILE_ROWS)
        for part in pl.unroll(SPLITS - 1):
            total = pl.reg.add(total, pl.reg.load(values, (part + 1) * TILE_ROWS, lanes=TILE_ROWS), mask)
        mean = pl.reg.adds(pl.reg.muls(total, factor, mask), NORM_EPS, mask)
        one = pl.reg.broadcast(1.0, lanes=TILE_ROWS, dtype=pl.FP32)
        inv = pl.reg.sqrt(pl.reg.div(one, mean, mask), mask)
        _inv = pl.reg.store(inverse, 0, inv, mask)
    return inverse


@pl.jit.inline(auto_scope=False)
def _resident_post(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    next_residual: pl.Tensor, normalized: pl.Tensor, partials: pl.Tensor,
    first: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX], split: pl.Scalar[pl.INDEX],
    split_rows: pl.Scalar[pl.INDEX], rms_offset: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX],
    OUTPUT_ROWS: pl.constexpr,
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr,
):
    """Compute the four residual routes and publish projection panels, activations and square sums."""
    depth = split * HIDDEN_TILE
    post_tile = pl.load(post, [first, 0], [ROW_TILE, HC_PAD], valid_shape=[active, HC_MULT], target_memory=pl.Mem.Vec)
    post_tile = pl.reshape(pl.set_validshape(post_tile, ROW_TILE, HC_PAD), [ROW_TILE * HC_PAD])
    comb_tile = pl.load(comb, [first, 0], [ROW_TILE, 16], valid_shape=[active, 16], target_memory=pl.Mem.Vec)
    comb_tile = pl.reshape(pl.set_validshape(comb_tile, ROW_TILE, 16), [ROW_TILE * 16])
    pre_tile = pl.load(pre, [first, 0], [ROW_TILE, HC_PAD], valid_shape=[active, HC_MULT], target_memory=pl.Mem.Vec)
    pre_tile = pl.reshape(pl.set_validshape(pre_tile, ROW_TILE, HC_PAD), [ROW_TILE * HC_PAD])
    prior, values = _post_inputs(previous, residual, first, depth, active, OUTPUT_ROWS, HIDDEN_TILE, False)
    activation = pl.create_tile([OUTPUT_ROWS * HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    totals = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    squares = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    res0 = pl.create_tile([OUTPUT_ROWS * HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    res1 = pl.create_tile([OUTPUT_ROWS * HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    res2 = pl.create_tile([OUTPUT_ROWS * HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    res3 = pl.create_tile([OUTPUT_ROWS * HIDDEN_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    for step in pl.range(HC_MULT // 2):
        words: pl.Tile[[POST_NZ_PITCH * 2 * HIDDEN_TILE], pl.FP32, pl.MemRef("pair_nz"), pl.Mem.Vec] = pl.create_tile([POST_NZ_PITCH * 2 * HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        pl.system.get_buf(0, pipe=pl.PipeType.V)
        if step == 0:
            _post_routes(prior, values, post_tile, comb_tile, res0, res1, words, active, 0, 0, OUTPUT_ROWS, OUTPUT_ROWS, HIDDEN_TILE)
        else:
            _post_routes(prior, values, post_tile, comb_tile, res2, res3, words, active, 0, 2, OUTPUT_ROWS, OUTPUT_ROWS, HIDDEN_TILE)
        pl.system.rls_buf(0, pipe=pl.PipeType.V)
        packed: pl.Tile[[ROW_TILE, 2 * HIDDEN_TILE], pl.FP32, pl.MemRef("pair_nz"), pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=pl.CompactMode.row_plus_one),
        ] = pl.create_tile([ROW_TILE, 2 * HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        panel: pl.Tile[[32, 2 * HIDDEN_TILE], pl.FP32, pl.MemRef("pair_l1", slots=3)[0], pl.Mem.Mat] = pl.create_tile([32, 2 * HIDDEN_TILE], dtype=pl.FP32, target_memory=pl.Mem.Mat)
        pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
        pl.system.get_buf(0, pipe=pl.PipeType.MTE3)
        panel = pl.assemble(panel, packed, [lane * ROW_TILE, 0])
        pl.system.rls_buf(0, pipe=pl.PipeType.MTE3)
        pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
    _preapply_post(res0, res1, res2, res3, activation, pre_tile, totals, squares, active, OUTPUT_ROWS, HIDDEN_TILE)
    flight0 = pl.set_validshape(pl.reshape(res0, [OUTPUT_ROWS, HIDDEN_TILE]), active, HIDDEN_TILE)
    pl.store(flight0, [first, 0 * D + depth], next_residual)
    flight1 = pl.set_validshape(pl.reshape(res1, [OUTPUT_ROWS, HIDDEN_TILE]), active, HIDDEN_TILE)
    pl.store(flight1, [first, 1 * D + depth], next_residual)
    flight2 = pl.set_validshape(pl.reshape(res2, [OUTPUT_ROWS, HIDDEN_TILE]), active, HIDDEN_TILE)
    pl.store(flight2, [first, 2 * D + depth], next_residual)
    flight3 = pl.set_validshape(pl.reshape(res3, [OUTPUT_ROWS, HIDDEN_TILE]), active, HIDDEN_TILE)
    pl.store(flight3, [first, 3 * D + depth], next_residual)
    produced = pl.set_validshape(pl.reshape(activation, [OUTPUT_ROWS, HIDDEN_TILE]), active, HIDDEN_TILE)
    pl.store(produced, [first, depth], normalized)
    stats = pl.tensor.view(partials, [SPLITS, split_rows * MIX_PAD])
    rms_part = pl.set_validshape(pl.reshape(squares, [1, 64]), 1, active)
    hc_part = pl.set_validshape(pl.reshape(totals, [1, 64]), 1, active)
    pl.store(rms_part, [split, rms_offset + first], stats)
    pl.store(hc_part, [split, hc_offset + first], stats)


@pl.jit.inline(auto_scope=False)
def _resident_norm(
    normalized: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    tile: pl.Scalar[pl.INDEX], groups: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    rms_offset: pl.Scalar[pl.INDEX], TILE_ROWS: pl.constexpr, TILE_HIDDEN: pl.constexpr,
    SPLITS: pl.constexpr, ROW_MAJOR: pl.constexpr,
):
    """Normalize and quantize a token tile of one hidden partition."""
    group = tile % groups
    first = group * TILE_ROWS
    depth = tile // groups * TILE_HIDDEN
    raw = pl.load(normalized, [first, depth], [TILE_ROWS, TILE_HIDDEN], target_memory=pl.Mem.Vec)
    y = pl.reshape(raw, [TILE_ROWS * TILE_HIDDEN])
    inv = _stream_inverse(partials, first, split_rows, rms_offset, True, TILE_ROWS, SPLITS)
    _norm_hidden_tile(y, inv, norm_weight, normalized, payload, scales, first, depth, TILE_ROWS, TILE_HIDDEN, ROW_MAJOR)


@pl.jit.inline(auto_scope=False)
def _prefill_mix_coefficients(
    partials: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    first: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    split_rows: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX], SPLITS: pl.constexpr,
):
    """Update the mixing coefficients for sixteen consecutive tokens."""
    inverse = _stream_inverse(partials, first, split_rows, hc_offset, False, PREFILL_MIX_ROWS, SPLITS)
    source = pl.tensor.view(partials, [SPLITS, split_rows * MIX_PAD])
    tile = pl.load(source, [0, first * MIX_PAD], [SPLITS, PREFILL_SPLIT_STRIDE], target_memory=pl.Mem.Vec)
    tile = pl.reshape(tile, [SPLITS * PREFILL_SPLIT_STRIDE])
    sums = pl.create_tile([PREFILL_SPLIT_STRIDE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        for pair in pl.hardware_loop(PREFILL_SPLIT_STRIDE // 64):
            pos = pair * 64
            if SPLITS == MHC_PROJECT_SPLITS:
                low0 = pl.reg.load(tile, pos, lanes=64)
                high0 = pl.reg.load(tile, pos + 4 * PREFILL_SPLIT_STRIDE, lanes=64)
                a = pl.reg.add(low0, high0, full)
                low1 = pl.reg.load(tile, pos + PREFILL_SPLIT_STRIDE, lanes=64)
                high1 = pl.reg.load(tile, pos + 5 * PREFILL_SPLIT_STRIDE, lanes=64)
                b = pl.reg.add(low1, high1, full)
                low2 = pl.reg.load(tile, pos + 2 * PREFILL_SPLIT_STRIDE, lanes=64)
                high2 = pl.reg.load(tile, pos + 6 * PREFILL_SPLIT_STRIDE, lanes=64)
                c = pl.reg.add(low2, high2, full)
                low3 = pl.reg.load(tile, pos + 3 * PREFILL_SPLIT_STRIDE, lanes=64)
                high3 = pl.reg.load(tile, pos + 7 * PREFILL_SPLIT_STRIDE, lanes=64)
                d = pl.reg.add(low3, high3, full)
                total = pl.reg.add(pl.reg.add(pl.reg.add(a, b, full), c, full), d, full)
            else:
                total = pl.reg.load(tile, pos, lanes=64)
                for part in pl.unroll(SPLITS - 1):
                    other = pl.reg.load(tile, pos + (part + 1) * PREFILL_SPLIT_STRIDE, lanes=64)
                    total = pl.reg.add(total, other, full)
            _save = pl.reg.store(sums, pos, total)
    bias = pl.load(base, [0, 0], [1, MIX_PAD], valid_shape=[1, MIX_HC], target_memory=pl.Mem.Vec)
    bias = pl.reshape(bias, [MIX_PAD])
    scales = pl.reshape(pl.load(scale, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.Mem.Vec), [8])
    pre = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    post = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    comb = pl.create_tile([256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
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
        for iteration in pl.hardware_loop(HC_SINKHORN_ITER - 1):
            a0 = pl.reg.add(mat0, pl.reg.gather_lanes(mat0, swap1), full)
            a1 = pl.reg.add(mat1, pl.reg.gather_lanes(mat1, swap1), full)
            a2 = pl.reg.add(mat2, pl.reg.gather_lanes(mat2, swap1), full)
            a3 = pl.reg.add(mat3, pl.reg.gather_lanes(mat3, swap1), full)
            a0 = pl.reg.add(a0, pl.reg.gather_lanes(a0, swap2), full)
            a1 = pl.reg.add(a1, pl.reg.gather_lanes(a1, swap2), full)
            a2 = pl.reg.add(a2, pl.reg.gather_lanes(a2, swap2), full)
            a3 = pl.reg.add(a3, pl.reg.gather_lanes(a3, swap2), full)
            mat0 = pl.reg.div(mat0, pl.reg.adds(a0, HC_EPS, full), full)
            mat1 = pl.reg.div(mat1, pl.reg.adds(a1, HC_EPS, full), full)
            mat2 = pl.reg.div(mat2, pl.reg.adds(a2, HC_EPS, full), full)
            mat3 = pl.reg.div(mat3, pl.reg.adds(a3, HC_EPS, full), full)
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
        _matrix0 = pl.reg.store(comb, 0, mat0, full)
        _matrix1 = pl.reg.store(comb, 64, mat1, full)
        _matrix2 = pl.reg.store(comb, 128, mat2, full)
        _matrix3 = pl.reg.store(comb, 192, mat3, full)
    pre_flat = pl.tensor.view(next_pre, [1, rows * HC_MULT])
    post_flat = pl.tensor.view(next_post, [1, rows * HC_MULT])
    pl.store(pl.reshape(pre, [1, 64]), [0, first * HC_MULT], pre_flat)
    pl.store(pl.reshape(post, [1, 64]), [0, first * HC_MULT], post_flat)
    pl.store(pl.reshape(comb, [16, 16]), [first, 0], next_comb)


@pl.jit.inline(auto_scope=False)
def _post_wave_rows(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    next_residual: pl.Tensor, normalized: pl.Tensor, partials: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], block: pl.Scalar[pl.INDEX], blocks: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX], split: pl.Scalar[pl.INDEX], split_rows: pl.Scalar[pl.INDEX],
    rms_offset: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX], SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr,
):
    """Publish residuals, projection panels and norms for a grid-strided sequence of token groups."""
    tasks = rows // (2 * WAVE_ROW_TILE) * SPLITS
    for task in pl.range(block, tasks, blocks):
        first = (2 * (task // SPLITS) + lane) * WAVE_ROW_TILE
        _post_slab(
            previous, residual, pre, post, comb, next_residual, normalized, partials,
            first, WAVE_ROW_TILE, lane, split, split_rows, rms_offset, hc_offset, WAVE_ROW_TILE, SPLITS, HIDDEN_TILE,
        )


@pl.jit.inline(auto_scope=False)
def _prefill_epilogue(
    normalized: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, next_pre: pl.Tensor, next_post: pl.Tensor, next_comb: pl.Tensor,
    worker: pl.Scalar[pl.INDEX], blocks: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    split_rows: pl.Scalar[pl.INDEX], rms_offset: pl.Scalar[pl.INDEX], hc_offset: pl.Scalar[pl.INDEX],
    SPLITS: pl.constexpr, ROW_MAJOR: pl.constexpr,
):
    """Distribute complete rows of RMSNorm, quantization and Sinkhorn over the vector workers."""
    # Full-width RMS and MXFP8 tiles use 48 AIVs. The other 16 update four mixing matrices per register.
    if worker < PREFILL_NORM_WORKERS:
        for tile in pl.range(worker, rows // NORM_ROW_TILE, PREFILL_NORM_WORKERS):
            _resident_norm(
                normalized, payload, scales, norm_weight, partials, tile, rows // NORM_ROW_TILE,
                split_rows, rms_offset, NORM_ROW_TILE, D, SPLITS, ROW_MAJOR,
            )
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    else:
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        mix_workers = blocks * 2 - PREFILL_NORM_WORKERS
        for band in pl.range(worker - PREFILL_NORM_WORKERS, rows // PREFILL_MIX_ROWS, mix_workers):
            _prefill_mix_coefficients(
                partials, scale, base, next_pre, next_post, next_comb,
                band * PREFILL_MIX_ROWS, rows, split_rows, hc_offset, SPLITS,
            )


@pl.jit.incore(level=pl.Level.AIV)
def _mega_mhc_resident_vector(
    lane_rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    comb: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    partials: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    MULTI_WAVE: pl.constexpr,
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, POST_ROWS: pl.constexpr, ROW_MAJOR: pl.constexpr,
    PREFILL_CAPABLE: pl.constexpr,
):
    """Produce four BF16 residuals and their local statistics, then normalize or compute mixing coefficients."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    rows = pl.tensor.dim(previous, 0)
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    split = block % SPLITS
    if MULTI_WAVE:
        split_rows = pl.tensor.dim(partials, 0) // SPLITS
        rms_offset = rows * (ROW_TILE // WAVE_ROW_TILE) * MIX_PAD
        hc_offset = rms_offset + rows
        _post_wave_rows(previous, residual, pre, post, comb, next_residual, normalized, partials,
                        rows, block, blocks, lane, split, split_rows, rms_offset, hc_offset, SPLITS, HIDDEN_TILE)
    else:
        split_rows = (DECODE_CLUSTERS // SPLITS) * 2 * ROW_TILE + 2 * STATS_TOKEN_STRIDE // MIX_PAD
        rms_offset = (DECODE_CLUSTERS // SPLITS) * 2 * ROW_TILE * MIX_PAD
        hc_offset = rms_offset + STATS_TOKEN_STRIDE
        first = (2 * (block // SPLITS) + lane) * lane_rows
        if SPLITS == SMALL_K_SPLITS:
            active = POST_ROWS
            lane_rows = POST_ROWS
        else:
            active = pl.min(lane_rows, rows - first)
        _resident_post(
            previous, residual, pre, post, comb, next_residual, normalized, partials,
            first, active, lane, split, split_rows, rms_offset, hc_offset, POST_ROWS, SPLITS, HIDDEN_TILE,
        )
    worker = lane * blocks + block
    pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
    if MULTI_WAVE:
        # Each vector lane publishes when its local Cube has finished the projection stores.
        pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
        pl.system.sync_set(3, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
    pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    if PREFILL_CAPABLE and rows >= PREFILL_FULL_WAVE_TOKENS:
        _prefill_epilogue(
            normalized, payload, scales, norm_weight, partials, scale, base, next_pre, next_post, next_comb,
            worker, blocks, rows, split_rows, rms_offset, hc_offset, MHC_PROJECT_SPLITS, ROW_MAJOR,
        )
    elif MULTI_WAVE and rows == 256:
        # Each AIV normalizes its producing token group and hidden band, then mixes four tokens.
        home_group = (block // SPLITS) * 2 + lane + (1 - split % 2) * 8
        home_depth = split // 2
        local_tile = home_depth * 16 + home_group
        _resident_norm(
            normalized, payload, scales, norm_weight, partials, local_tile, rows // WAVE_NORM_ROW_TILE,
            split_rows, rms_offset, WAVE_NORM_ROW_TILE, WAVE_NORM_HIDDEN_TILE, SPLITS, ROW_MAJOR,
        )
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        first = worker * 4
        inv = _stream_inverse(partials, first, split_rows, hc_offset, False, NORM_ROW_TILE, SPLITS)
        _hc_sinkhorn_tile(inv, partials, scale, base, next_pre, next_post, next_comb,
                          first, 4, rows, first, WAVE_ROW_TILE, True, True, SPLITS)
    else:
        groups = rows // NORM_ROW_TILE
        if MULTI_WAVE:
            groups = rows // WAVE_NORM_ROW_TILE
            norm_workers = WAVE_NORM_WORKERS
        else:
            if SPLITS == SMALL_K_SPLITS and POST_ROWS == ROW_TILE:
                groups = rows // 16
                norm_workers = groups * (D // 512)
            else:
                norm_workers = groups * HIDDEN_PARTS
        if worker < norm_workers:
            if MULTI_WAVE:
                for tile in pl.range(worker, groups * (D // WAVE_NORM_HIDDEN_TILE), WAVE_NORM_WORKERS):
                    _resident_norm(normalized, payload, scales, norm_weight, partials, tile, groups, split_rows, rms_offset, WAVE_NORM_ROW_TILE, WAVE_NORM_HIDDEN_TILE, SPLITS, ROW_MAJOR)
            else:
                if SPLITS == SMALL_K_SPLITS and POST_ROWS == ROW_TILE:
                    _resident_norm(normalized, payload, scales, norm_weight, partials, worker, groups, split_rows, rms_offset, 16, 512, SPLITS, ROW_MAJOR)
                else:
                    _resident_norm(normalized, payload, scales, norm_weight, partials, worker, groups, split_rows, rms_offset, NORM_ROW_TILE, NORM_HIDDEN_TILE, SPLITS, ROW_MAJOR)
            if MULTI_WAVE:
                pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
            else:
                pl.system.wait_intra_block(7, pipe=pl.PipeType.S)
        else:
            if MULTI_WAVE:
                pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
            else:
                pl.system.wait_intra_block(7, pipe=pl.PipeType.S)
                pl.system.cacheinvalid()
            for band in pl.range(worker - norm_workers, rows // 4, blocks * 2 - norm_workers):
                first = band * 4
                inv = _stream_inverse(partials, first, split_rows, hc_offset, False, NORM_ROW_TILE, SPLITS)
                partial_start = first // lane_rows * ROW_TILE + first % lane_rows
                _hc_sinkhorn_tile(inv, partials, scale, base, next_pre, next_post, next_comb,
                                  first, 4, rows, partial_start, lane_rows, True, MULTI_WAVE, SPLITS)
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.AIV)
def _mega_mhc_prefill_vector(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    comb: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    partials: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr, SPLITS: pl.constexpr,
):
    """Finish complete waves locally and reduce paired projections across the workers for half waves."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    rows = pl.tensor.dim(previous, 0)
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    split_rows = pl.tensor.dim(partials, 0) // SPLITS
    rms_offset = rows * MIX_PAD
    hc_offset = rms_offset + rows
    if SPLITS == 1:
        tasks = rows // (2 * WAVE_ROW_TILE)
        for task in pl.range(block, tasks, blocks):
            first = (2 * task + lane) * WAVE_ROW_TILE
            _post_slab(
                previous, residual, pre, post, comb, next_residual, normalized, partials, first, WAVE_ROW_TILE,
                lane, 0, split_rows, rms_offset, hc_offset, WAVE_ROW_TILE, 1, D,
            )
            # RMSNorm needs the completed vector stores. Only the mixing coefficients need the Cube result.
            pl.system.barrier(pipe=pl.PipeType.ALL)
            for tile in pl.range(WAVE_ROW_TILE // NORM_ROW_TILE):
                _resident_norm(
                    normalized, payload, scales, norm_weight, partials, first // NORM_ROW_TILE + tile,
                    rows // NORM_ROW_TILE, split_rows, rms_offset, NORM_ROW_TILE, D, 1, ROW_MAJOR,
                )
            pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE2)
            _prefill_mix_coefficients(
                partials, scale, base, next_pre, next_post, next_comb, first, rows, split_rows, hc_offset, 1,
            )

    else:
        _post_wave_rows(previous, residual, pre, post, comb, next_residual, normalized, partials,
                        rows, block, blocks, lane, block % SPLITS, split_rows, rms_offset, hc_offset, SPLITS, D // SPLITS)
        worker = lane * blocks + block
        pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        # Each vector lane publishes when its local Cube has finished the projection stores.
        pl.system.wait_intra_block(7, pipe=pl.PipeType.MTE3)
        pl.system.sync_set(3, pipe=pl.PipeType.MTE3, ffts_mode=0, core_type=pl.KernelType.AIV)
        pl.system.sync_wait(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        _prefill_epilogue(
            normalized, payload, scales, norm_weight, partials, scale, base, next_pre, next_post, next_comb,
            worker, blocks, rows, split_rows, rms_offset, hc_offset, SPLITS, ROW_MAJOR,
        )
    return next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mega_mhc_resident_group(
    rows: pl.Scalar[pl.INDEX],
    lane_rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    comb: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    MULTI_WAVE: pl.constexpr,
    SPLITS: pl.constexpr, HIDDEN_TILE: pl.constexpr, K_TILE: pl.constexpr, POST_ROWS: pl.constexpr, ROW_MAJOR: pl.constexpr,
    PREFILL_CAPABLE: pl.constexpr,
):
    """Pair the local Cube projection with its two vector producers."""
    partials = _mega_mhc_pair_cube(rows, function, partials, MULTI_WAVE, SPLITS, HIDDEN_TILE, K_TILE)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_resident_vector(
        lane_rows,
        previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
        MULTI_WAVE, SPLITS, HIDDEN_TILE, POST_ROWS, ROW_MAJOR, PREFILL_CAPABLE,
    )
    return partials, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mega_mhc_prefill_group(
    rows: pl.Scalar[pl.INDEX],
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    comb: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor],
    next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr, SPLITS: pl.constexpr,
):
    """Pair the local Cube projection with its two vector producers."""
    partials = _mega_mhc_pair_cube(rows, function, partials, True, SPLITS, D // SPLITS, PAIR_K_TILE)
    next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_prefill_vector(
        previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        next_residual, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, SPLITS,
    )
    return partials, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.inline(auto_scope=False)
def _mega_mhc_impl(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor],
    next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], ROW_MAJOR: pl.constexpr,
    PREFILL_CAPABLE: pl.constexpr,
) -> None:
    """Run HC post, coefficient projection, and MXFP8 pre-normalization as one MIX task."""
    rows = pl.tensor.dim(previous, 0)
    clusters = pl.system.available_cluster_count()
    teams = pl.max(1, clusters // MHC_PROJECT_SPLITS)
    # Each pair of AIVs shares a row group. Even lane sizes keep two-token epilogues contiguous.
    lane_rows = pl.max(2, pl.min(16, (rows + 4 * teams - 1) // (4 * teams) * 2))
    groups = (rows + 2 * lane_rows - 1) // (2 * lane_rows)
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
    # Fix the Post row count at each short shape so both vector lanes cover a full token group.
    if rows == SMALL_DECODE_TOKENS and clusters == DECODE_CLUSTERS:
        short_partials = pl.create_tensor([SMALL_K_SPLITS * SHORT_PARTIAL_ROWS, MIX_PAD], dtype=pl.FP32)
        with pl.spmd(clusters, name_hint="mega_mhc_short_8", sync_start=True):
            _mega_mhc_resident_group(
                rows, ROW_TILE // 2,
                previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                short_partials,
                next_flat, next_pre, next_post, next_comb, payload, normalized, scales, False,
                SMALL_K_SPLITS, SMALL_HIDDEN_TILE, SMALL_K_TILE, ROW_TILE // 2, ROW_MAJOR, False,
            )
    elif rows == MEDIUM_DECODE_TOKENS and clusters == DECODE_CLUSTERS:
        short_partials = pl.create_tensor([SMALL_K_SPLITS * SHORT_PARTIAL_ROWS, MIX_PAD], dtype=pl.FP32)
        with pl.spmd(clusters, name_hint="mega_mhc_short_16", sync_start=True):
            _mega_mhc_resident_group(
                rows, ROW_TILE,
                previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                short_partials,
                next_flat, next_pre, next_post, next_comb, payload, normalized, scales, False,
                SMALL_K_SPLITS, SMALL_HIDDEN_TILE, SMALL_K_TILE, ROW_TILE, ROW_MAJOR, False,
            )
    elif rows == DECODE_TOKENS and clusters == DECODE_CLUSTERS:
        hot_partials = pl.create_tensor([MHC_PROJECT_SPLITS * (groups * 32 + 2 * STATS_TOKEN_STRIDE // MIX_PAD), MIX_PAD], dtype=pl.FP32)
        with pl.spmd(clusters, name_hint="mega_mhc_single_wave", sync_start=True):
            _mega_mhc_resident_group(
                rows, lane_rows,
                previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                hot_partials,
                next_flat, next_pre, next_post, next_comb, payload, normalized, scales, False,
                MHC_PROJECT_SPLITS, PAIR_HIDDEN_TILE, PAIR_K_TILE, POST_ROWS_TILE, ROW_MAJOR, False,
            )
    elif rows >= 2 * WAVE_TOKENS and rows % WAVE_TOKENS == 0 and clusters == DECODE_CLUSTERS:
        projection_rows = rows * (ROW_TILE // WAVE_ROW_TILE)
        # Each split holds its projection, two adjacent square-sum rows and padding for the final vector load.
        split_rows = projection_rows + 3 * rows // MIX_PAD
        prefill_waves = (rows + PREFILL_WAVE_TOKENS - 1) // PREFILL_WAVE_TOKENS
        # Keep all hidden columns on one cluster when the final 1,024-token wave is almost full.
        full_wave_tail = rows % PREFILL_FULL_WAVE_TOKENS
        if (
            PREFILL_CAPABLE and rows >= PREFILL_FULL_WAVE_TOKENS
            and (full_wave_tail == 0 or full_wave_tail >= 7 * PREFILL_FULL_WAVE_TOKENS // 8)
        ):
            prefill_partials = pl.create_tensor([split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_prefill", sync_start=True):
                _mega_mhc_prefill_group(
                    rows,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    prefill_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, 1,
                )
        # Use two K splits when at least seven eighths of their scheduled token slots are active.
        elif PREFILL_CAPABLE and rows >= PREFILL_FULL_WAVE_TOKENS and 8 * rows >= 7 * prefill_waves * PREFILL_WAVE_TOKENS:
            pair_partials = pl.create_tensor([PREFILL_PROJECT_SPLITS * split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_prefill_pair", sync_start=True):
                _mega_mhc_prefill_group(
                    rows,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    pair_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR, PREFILL_PROJECT_SPLITS,
                )
        else:
            wave_partials = pl.create_tensor([MHC_PROJECT_SPLITS * split_rows, MIX_PAD], dtype=pl.FP32)
            with pl.spmd(clusters, name_hint="mega_mhc_waves", sync_start=True):
                _mega_mhc_resident_group(
                    rows, WAVE_ROW_TILE,
                    previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                    wave_partials, next_flat, next_pre, next_post, next_comb, payload, normalized, scales, True,
                    MHC_PROJECT_SPLITS, PAIR_HIDDEN_TILE, PAIR_K_TILE, POST_ROWS_TILE, ROW_MAJOR, PREFILL_CAPABLE,
                )
    else:
        partials = pl.create_tensor([MHC_PROJECT_SPLITS * groups * 32, MIX_PAD], dtype=pl.FP32)
        with pl.spmd(clusters, name_hint="mega_mhc", sync_start=True):
            _mega_mhc_group(
                rows, lane_rows,
                previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
                partials,
                next_flat, next_pre, next_post, next_comb, payload, normalized, scales, ROW_MAJOR,
            )


@pl.jit.inline(auto_scope=False)
def mega_mhc(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor],
    next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
) -> None:
    """Write lazy HC state, BF16 normalization and column-major MXFP8 exponent pairs."""
    _mega_mhc_impl(
        previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, payload, scales, False, False,
    )


@pl.jit.incore(level=pl.Level.AIV)
def _move_prefill_scale_tail(scales: pl.InOut[pl.Tensor], first: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX]):
    """Move up to 63 exponent pairs in each row while retaining the full scale pitch."""
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    for band in pl.range(block, D // 64, blocks):
        row = pl.load(scales, [band, 0], [1, WAVE_TOKENS], valid_shape=[1, rows - first], target_memory=pl.Mem.Vec)
        scales = pl.store(row, [band, first], scales)
    return scales


@pl.jit.inline(auto_scope=False)
def mega_mhc_prefill(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor, post_mix: pl.Tensor,
    residual_mix: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor], next_post_mix: pl.Out[pl.Tensor],
    next_residual_mix: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
) -> None:
    """Write column-major MXFP8 exponents using the long-wave schedule for prefill attention."""
    rows = pl.tensor.dim(previous, 0)
    if rows >= PREFILL_FULL_WAVE_TOKENS and rows % WAVE_TOKENS != 0 and pl.system.available_cluster_count() == DECODE_CLUSTERS:
        prefix = rows // WAVE_TOKENS * WAVE_TOKENS
        _mega_mhc_impl(
            previous[prefix:], residual[prefix:], pre_mix[prefix:], post_mix[prefix:], residual_mix[prefix:],
            function, scale, base, norm_weight, next_residual[prefix:], next_pre_mix[prefix:], next_post_mix[prefix:],
            next_residual_mix[prefix:], normalized[prefix:], payload[prefix:], scales, False, True,
        )
        # Move the tail exponents to their final columns before the prefix overwrites the first columns.
        with pl.spmd(pl.system.available_cluster_count(), name_hint="mega_mhc_prefill_scale_tail"):
            scales = _move_prefill_scale_tail(scales, prefix, rows)
    else:
        prefix = rows
    _mega_mhc_impl(
        previous[:prefix], residual[:prefix], pre_mix[:prefix], post_mix[:prefix], residual_mix[:prefix],
        function, scale, base, norm_weight, next_residual[:prefix], next_pre_mix[:prefix], next_post_mix[:prefix],
        next_residual_mix[:prefix], normalized[:prefix], payload[:prefix], scales, False, True,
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
        if rows >= PREFILL_FULL_WAVE_TOKENS and rows % WAVE_TOKENS != 0 and pl.system.available_cluster_count() == DECODE_CLUSTERS:
            step = rows // WAVE_TOKENS * WAVE_TOKENS
        else:
            step = pl.max(1, rows)
        # Give scratch statistics and every output view the same active row count.
        for first in pl.range(0, pl.max(1, rows), step):
            end = pl.min(rows, first + step)
            _mega_mhc_impl(
                previous[first:end], residual[first:end], pre_mix[first:end], post_mix[first:end],
                residual_mix[first:end], function, scale, base, norm_weight,
                next_residual[first:end], next_pre_mix[first:end], next_post_mix[first:end],
                next_residual_mix[first:end], normalized[first:end],
                payload_bytes[first * D:], scale_bytes[first * HC_MX_SCALE_GROUPS:], True, True,
            )
    else:
        _mega_mhc_impl(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, payload_bytes, scale_bytes, True, False,
        )


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_reduce_mix(
    partials: pl.Tensor, squares: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
):
    """Reduce split-K projection and compute all three HC mixes in registers."""
    rows = pl.tensor.dim(mix, 0)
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
        pre_values = pl.create_tile([16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        post_values = pl.create_tile([16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        dest = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            pl.reg.mem_bar("VST_VLD")
            small = pl.reg.full_mask(lanes=16)
            full = pl.reg.full_mask(lanes=64)
            lane = pl.reg.index_gen(0, lanes=16, dtype=pl.UINT32)
            col = pl.reg.bitwise_and(lane, pl.reg.broadcast(3, lanes=16, dtype=pl.UINT32), small)
            tk = pl.reg.shift_rights(lane, 2, small)
            index = pl.reg.add(pl.reg.shift_lefts(tk, 4, small), pl.reg.shift_lefts(tk, 3, small), small)
            index = pl.reg.add(index, col, small)
            post_index = pl.reg.adds(index, 4, small)
            sq = pl.reg.gather(square, tk, small)
            variance = pl.reg.adds(pl.reg.muls(sq, HC_DIM_INV, small), NORM_EPS, small)
            one = pl.reg.broadcast(1.0, lanes=16, dtype=pl.FP32)
            inverse = pl.reg.sqrt(pl.reg.div(one, variance, small), small)
            b0 = pl.reg.gather(bias, col, small)
            b1 = pl.reg.gather(bias, pl.reg.adds(col, 4, small), small)
            s0 = pl.reg.broadcast(pl.reg.load(scale_values, 0, lanes=1), lanes=16, dtype=pl.FP32)
            s1 = pl.reg.broadcast(pl.reg.load(scale_values, 1, lanes=1), lanes=16, dtype=pl.FP32)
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
            idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            inner = pl.reg.bitwise_and(idx, pl.reg.broadcast(15, lanes=64, dtype=pl.UINT32), full)
            token = pl.reg.bitwise_and(idx, pl.reg.broadcast(48, lanes=64, dtype=pl.UINT32), full)
            tk16 = pl.reg.shift_rights(idx, 4, full)
            comb_index = pl.reg.add(pl.reg.shift_lefts(tk16, 4, full), pl.reg.shift_lefts(tk16, 3, full), full)
            comb_index = pl.reg.add(comb_index, pl.reg.adds(inner, 8, full), full)
            sqw = pl.reg.gather(square, tk16, full)
            varw = pl.reg.adds(pl.reg.muls(sqw, HC_DIM_INV, full), NORM_EPS, full)
            one_w = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            invw = pl.reg.sqrt(pl.reg.div(one_w, varw, full), full)
            b2 = pl.reg.gather(bias, pl.reg.adds(inner, 8, full), full)
            s2 = pl.reg.broadcast(pl.reg.load(scale_values, 2, lanes=1), lanes=64, dtype=pl.FP32)
            raw = pl.reg.mul(pl.reg.gather(sums, comb_index, full), invw, full)
            value = pl.reg.add(pl.reg.mul(raw, s2, full), b2, full)
            colw = pl.reg.bitwise_and(inner, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), full)
            roww = pl.reg.shift_rights(inner, 2, full)
            perm = pl.reg.add(pl.reg.add(token, pl.reg.shift_lefts(colw, 2, full), full), roww, full)
            perm1 = pl.reg.bitwise_xor(idx, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
            perm2 = pl.reg.bitwise_xor(idx, pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32), full)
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
        pre_tile = pl.set_validshape(pl.reshape(pre_values, [1, 16]), 1, live * 4)
        pl.store(pre_tile, [0, first * 4], pre_flat)
        post_tile = pl.set_validshape(pl.reshape(post_values, [1, 16]), 1, live * 4)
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
    """Collapse all rows, normalize active rows, and zero normalized padding."""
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
        for row in pl.spmd(tokens, name_hint="zero_bf16_padding"):
            if row >= valid_rows:
                x[row : row + 1, 0:D] = pl.full([1, D], dtype=pl.BF16, value=0.0)


@pl.jit.incore
def _hc_capture(
    residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT * D], pl.BF16]],
    captured: pl.InOut[pl.Tensor[[T_DYN, 3 * D], pl.BF16]],
    active_rows: pl.Scalar[pl.INT32],
    column: pl.Scalar[pl.INT32],
):
    """Average the four BF16 residual streams into one captured column."""
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    block_rows = (active_rows + workers - 1) // workers
    first = block * block_rows
    last = pl.min(first + block_rows, active_rows)
    for row in pl.pipeline(first, last, 1, stage=2):
        view = pl.load(residual, [row, 0], [1, HC_MULT * D], target_memory=pl.Mem.Vec)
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
    return residual, captured


@pl.jit.inline(auto_scope=False)
def hc_capture(
    residual: pl.InOut[pl.Tensor], captured: pl.InOut[pl.Tensor],
    active_rows: pl.Scalar[pl.INT32], column: pl.Scalar[pl.INT32],
):
    """Capture the active residual rows."""
    workers = pl.max(1, pl.min(active_rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="hc_capture"):
        _hc_capture(residual, captured, active_rows, column)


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
    workers = pl.min(tokens * (D // width), pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="hc_post", deps=[deps[i] for i in range(dep_count)]):
        block = pl.tile.get_block_idx()
        block_tiles = (tokens * (D // width) + workers - 1) // workers
        first = block * block_tiles
        last = pl.min(first + block_tiles, tokens * (D // width))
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
                acc = pl.tile.matmul_acc(acc, left, right, init_cond=(stage == 0 and inner == 0), tf32_mode="round_away")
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


@pl.jit.inline(auto_scope=False)
def hc_pre(
    x: pl.Tensor, incoming: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    weight: pl.Tensor, pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    projection_row_tile: pl.constexpr,
):
    """Produce HC mixes and native QKV activations in three SPMD tasks."""
    rows = pl.tensor.dim(x, 0)
    norm_row_tile = 4
    if rows <= 64:
        norm_row_tile = 2
    norm_blocks = (rows + norm_row_tile - 1) // norm_row_tile
    norm_workers = pl.min(norm_blocks, pl.system.available_aiv_count())
    with pl.spmd(norm_workers, name_hint="hc_pre_apply_norm_quant"):
        norm, payload, scales = _hc_pre_apply_norm_quant(x, incoming, weight, norm, payload, scales, norm_row_tile)

    blocks = (rows + projection_row_tile - 1) // projection_row_tile
    pitch = blocks * projection_row_tile
    partials = pl.create_tensor([PROJECTION_SPLITS, pitch, MIX_HC], dtype=pl.FP32)
    squares = pl.create_tensor([PROJECTION_SPLITS, pitch], dtype=pl.FP32)
    project_workers = pl.min(blocks * PROJECTION_SPLITS, pl.system.available_cluster_count())
    project_workers = pl.min(project_workers, pl.system.available_aiv_count() // 2)
    with pl.spmd(project_workers, name_hint="hc_pre_projection"):
        project_partials, project_squares = _hc_pre_projection(
            x, function, partials, squares, blocks, projection_row_tile, 4 - projection_row_tile // 128,
        )

    reduce_workers = pl.min((rows + 3) // 4, pl.system.available_aiv_count())
    with pl.spmd(reduce_workers, name_hint="hc_pre_reduce_mix"):
        pre, post, mix = _hc_pre_reduce_mix(project_partials, project_squares, scale, base, pre, post, mix)


def _round_hf32(value: torch.Tensor) -> torch.Tensor:
    """Round finite FP32 values to E8M10, with halfway values away from zero."""
    bits = value.contiguous().view(torch.int32)
    rounded = ((bits + 4096) & -8192).view(torch.float32)
    return torch.where(torch.isfinite(value), rounded, value)


def golden_hc_mixes(
    x_hc: torch.Tensor,
    function: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    iterations: int = M.hc_sinkhorn_iters,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project one HC stream into pre, post, and doubly-stochastic residual mixes."""
    flat = x_hc.flatten(-2).float()
    inverse_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + M.rms_norm_eps)
    projection_input = _round_hf32(flat)
    projection_weight = _round_hf32(function.float())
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


def decode_attention_fixture_inputs(fixture_names):
    """Select operands provided by the existing cache and weight fixtures."""
    generated = (*_DECODE_HC_FIXTURE_NAMES, "qkv_rope_table", "qkv_positions")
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


def golden_mega_mhc(tensors, weights):
    """Validate the incoming BF16 post and next FP32 mixes for local or stacked ranks."""
    residual = golden_hc_post(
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
        tensors["x_hc"], tensors["function"], tensors["scale"], tensors["base"],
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


HC_INPUT_NAMES = ("x_hc", "pre_mix", "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_weight")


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
        TensorSpec("attn_norm_weight", [D], torch.bfloat16, init_value=(0.5 + torch.rand(D, generator=generator)).bfloat16()),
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


_MHC_MOE_WINDOW_CAPACITY = 256
_MHC_MOE_PAYLOAD_OFFSET = 512
_MHC_MOE_SCALE_OFFSET = _MHC_MOE_PAYLOAD_OFFSET + _MHC_MOE_WINDOW_CAPACITY * D + 128
_MHC_MOE_WINDOW_BYTES = _MHC_MOE_SCALE_OFFSET + _MHC_MOE_WINDOW_CAPACITY * (D // 32) + 128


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
        TensorSpec("attn_norm_weight", [D], torch.bfloat16, init_value=(0.5 + torch.rand(D, generator=generator)).bfloat16()),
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
    if pl.tensor.dim(x_hc, 0) <= 128:
        hc_pre(x_hc, incoming_pre_mix, function, scale, base, norm_weight, pre_mix, post_mix, residual_mix,
               output, payload, scales, 64)
    else:
        hc_pre(x_hc, incoming_pre_mix, function, scale, base, norm_weight, pre_mix, post_mix, residual_mix,
               output, payload, scales, 128)


def build_l2_hc_pre_specs(batch: int = 33, sequence: int = 1):
    """Build coefficient and independent incoming-mix fixtures."""
    from golden import TensorSpec

    tokens = batch * sequence
    inputs = make_hc_inputs(tokens, seed=3, case="normal")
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


if __name__ == "__main__":
    import argparse

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 MegaMHC, HC pre, post, and head validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--sequence", type=int, default=None)
    parser.add_argument("--op", choices=["megamhc", "megamhc_moe", "pre", "post", "head", "all"], default="all")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--enable-chip-swimlane", type=int, choices=[1, 2, 3, 4], default=0)
    args = parser.parse_args()
    explicit_shape = args.batch is not None or args.sequence is not None
    args.batch = 33 if args.batch is None else args.batch
    args.sequence = 1 if args.sequence is None else args.sequence
    if args.op == "all" and (args.golden_data or args.runtime_dir):
        parser.error("replay requires selecting one --op")
    cases = [
        ("megamhc", l2_mega_mhc, build_l2_mega_mhc_specs, golden_l2_mega_mhc),
        ("megamhc_moe", l2_mega_mhc_moe, build_l2_mega_mhc_moe_specs, golden_l2_mega_mhc_moe),
        ("pre", l2_hc_pre, build_l2_hc_pre_specs, golden_l2_hc_pre),
        ("post", l2_hc_post, build_l2_hc_post_specs, golden_l2_hc_post),
        ("head", l2_hc_head_norm, build_l2_hc_head_norm_specs, golden_l2_hc_head_norm),
    ]
    default_shapes = not (explicit_shape or args.golden_data or args.runtime_dir)
    failures = []
    for name, fn, build_specs, golden_fn in cases:
        if args.op == "all" and name == "head":
            print("[HC] head: skipped in default MegaMHC/pre/post suite; use --op head.", flush=True)
            continue
        if name == "megamhc_moe" and args.op == "all" and not default_shapes:
            continue
        include_window = name == "megamhc_moe" and args.op == "megamhc" and default_shapes
        if args.op not in ("all", name) and not include_window:
            continue
        print(f"[HC] {name}", flush=True)
        if name in ("megamhc", "megamhc_moe"):
            mix_compare = ratio_allclose(atol=2.5e-5, rtol=5e-3)
            compare_fn = {
                "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
                "next_pre_mix": mix_compare,
                "next_post_mix": mix_compare,
                "next_residual_mix": mix_compare,
                "normalized": ratio_allclose(atol=0.015, rtol=0.015),
            }
            if name == "megamhc":
                compare_fn.update(payload=compare_mega_mhc_payload, scales=compare_mega_mhc_scales)
            else:
                compare_fn["moe_workspace"] = compare_mega_mhc_moe_workspace
        elif name == "pre":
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
        else:
            compare_fn = {"output": ratio_allclose(atol=1e-4, rtol=1.0 / 128)}
        config = {"backend_type": args.backend_type, "execution_mode": args.execution_mode}
        config.update(device_id=args.device, enable_chip_swimlane=args.enable_chip_swimlane)
        shapes = [(args.batch, args.sequence)]
        if name == "head" and default_shapes:
            shapes = [(rows, 1) for rows in (8, 9, 33)]
        if name == "megamhc_moe" and default_shapes:
            shapes = [(33, 1)] if args.compile_only else [(33, 1), (256, 1)]
        for batch, sequence in shapes:
            active_cases = (-1,)
            if name == "megamhc" and default_shapes:
                active_cases = (-1, 16)
            if name == "megamhc_moe" and default_shapes and batch == 33:
                active_cases = (16, 32)
            for active_rows in active_cases:
                label = f"rows={batch * sequence}" if active_rows < 0 else f"rows={active_rows}/{batch * sequence}"
                print(f"[HC] {name} {label}", flush=True)
                specs = (
                    build_specs(batch, sequence, active_rows=active_rows)
                    if name in ("megamhc", "megamhc_moe")
                    else build_specs(batch, sequence)
                )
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
                if args.compile_only:
                    break
    if failures:
        raise SystemExit("; ".join(failures))
