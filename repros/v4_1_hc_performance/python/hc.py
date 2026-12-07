# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Standalone Python implementations of HC capture, pre and post from PR #2107."""

from __future__ import annotations


import pypto.language as pl
import torch
import torch.nn.functional as F

from config import FLASH as M, T_DYN
from rmsnorm import _rms_norm_rows, golden_rms_norm

D = M.hidden_size

HC_MULT = M.hc_mult

HC_DIM = M.hc_dim

MIX_HC = M.mix_hc

HC_DIM_INV = 1.0 / HC_DIM

HC_SINKHORN_ITER = M.hc_sinkhorn_iters

HC_EPS = M.hc_eps

NORM_EPS = M.rms_norm_eps

MIX_PAD = 32

HC_PAD = 8

HF32_LINEAR_K_L0_TILE = 64

LANES = 64

QUANT_ROWS = 4

PROJECTION_SPLITS = 16

MIXED_AIV_LANES = 2

HC_PRE_TILING = {
    32: (256, 3, 32, 4),
    64: (640, 2, 32, 8),
    128: (320, 2, 24, 16),
}

@pl.jit.inline
def hc_sinkhorn_workers(
    square_partials: pl.Tensor, partials: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    worker_limit: pl.constexpr, split_count: pl.constexpr,
    row_tile: pl.constexpr,
):
    """Reduce split-K projection and square sums, then compute HC mixes."""
    tokens = pl.tensor.dim(pre_mix, 0)
    padded_rows = pl.tensor.dim(square_partials, 1)
    split_partials = pl.reshape(partials, [split_count, padded_rows, MIX_PAD])
    scale_flat = pl.reshape(scale, [1, 3])
    bias_flat = pl.reshape(base, [1, MIX_HC])
    comb_flat = pl.reshape(residual_mix, [tokens, HC_MULT * HC_MULT])
    blocks = (tokens + row_tile - 1) // row_tile
    workers = pl.max(1, pl.min(blocks, pl.min(worker_limit, pl.system.available_aiv_count())))
    with pl.spmd(workers, name_hint="mhc_sinkhorn") as ready:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, blocks, pl.tile.get_block_num()):
            start = block * row_tile
            rows = pl.min(row_tile, tokens - start)
            block_partials = pl.load(split_partials, [0, start, 0], [split_count, row_tile, MIX_PAD], target_memory=pl.Mem.Vec)
            flat_partials = pl.reshape(block_partials, [split_count, row_tile * MIX_PAD])
            sums = pl.tile.col_sum(flat_partials)
            p0 = pl.reshape(sums, [row_tile * MIX_PAD])
            square_blocks = pl.load(square_partials, [0, start], [split_count, 16],
                                    valid_shape=[split_count, rows], target_memory=pl.Mem.Vec)
            squares = pl.tile.col_sum(square_blocks)
            bias = pl.load(bias_flat, [0, 0], [1, 32], valid_shape=[1, MIX_HC], target_memory=pl.MemorySpace.Vec)
            scales = pl.load(scale_flat, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.MemorySpace.Vec)
            s0_scalar = pl.tile.read(scales, [0, 0])
            s1_scalar = pl.tile.read(scales, [0, 1])
            s2_scalar = pl.tile.read(scales, [0, 2])
            # Scatter overwrites every valid output element before it is stored.
            # Allocate UB without initializing padding, matching the C++ kernel.
            pre = pl.create_tile([row_tile * HC_PAD], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            post = pl.create_tile([row_tile * HC_PAD], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            comb = pl.create_tile([row_tile * HC_MULT * HC_MULT], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                mask = pl.reg.active_mask(rows * HC_MULT, lanes=64)
                token = pl.reg.shift_rights(lane, 2, full)
                low_bits = pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32)
                column = pl.reg.bitwise_and(lane, low_bits, full)
                index = pl.reg.shift_lefts(token, 5, full)
                index = pl.reg.add(index, column, full)
                index4 = pl.reg.adds(index, 4, full)
                index8 = pl.reg.adds(index, 8, full)
                index12 = pl.reg.adds(index, 12, full)
                index16 = pl.reg.adds(index, 16, full)
                index20 = pl.reg.adds(index, 20, full)
                bias_index4 = pl.reg.adds(column, 4, full)
                bias_index8 = pl.reg.adds(column, 8, full)
                bias_index12 = pl.reg.adds(column, 12, full)
                bias_index16 = pl.reg.adds(column, 16, full)
                bias_index20 = pl.reg.adds(column, 20, full)
                pre_index = pl.reg.shift_lefts(token, 3, full)
                pre_index = pl.reg.add(pre_index, column, full)
                comb_index = pl.reg.shift_lefts(token, 4, full)
                comb_index = pl.reg.add(comb_index, column, full)
                comb_index4 = pl.reg.adds(comb_index, 4, full)
                comb_index8 = pl.reg.adds(comb_index, 8, full)
                comb_index12 = pl.reg.adds(comb_index, 12, full)
                xor1 = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
                xor2 = pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32)
                perm1 = pl.reg.bitwise_xor(lane, xor1, full)
                perm2 = pl.reg.bitwise_xor(lane, xor2, full)
                variance = pl.reg.gather(squares, token, mask)
                variance = pl.reg.adds(pl.reg.muls(variance, HC_DIM_INV, mask), NORM_EPS, mask)
                one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                rms = pl.reg.sqrt(pl.reg.div(one, variance, mask), mask)
                s0 = pl.reg.broadcast(s0_scalar, lanes=64, dtype=pl.FP32)
                s1 = pl.reg.broadcast(s1_scalar, lanes=64, dtype=pl.FP32)
                s2 = pl.reg.broadcast(s2_scalar, lanes=64, dtype=pl.FP32)
                one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                pre_value = pl.reg.gather(p0, index, mask)
                pre_value = pl.reg.mul(pre_value, rms, mask)
                pre_value = pl.reg.mul(pre_value, s0, mask)
                bias_value = pl.reg.gather(bias, column, mask)
                pre_value = pl.reg.add(pre_value, bias_value, mask)
                post_value = pl.reg.gather(p0, index4, mask)
                post_value = pl.reg.mul(post_value, rms, mask)
                post_value = pl.reg.mul(post_value, s1, mask)
                bias_value = pl.reg.gather(bias, bias_index4, mask)
                post_value = pl.reg.add(post_value, bias_value, mask)
                m0 = pl.reg.gather(p0, index8, mask)
                m0 = pl.reg.mul(m0, rms, mask)
                m0 = pl.reg.mul(m0, s2, mask)
                bias_value = pl.reg.gather(bias, bias_index8, mask)
                m0 = pl.reg.add(m0, bias_value, mask)
                m1 = pl.reg.gather(p0, index12, mask)
                m1 = pl.reg.mul(m1, rms, mask)
                m1 = pl.reg.mul(m1, s2, mask)
                bias_value = pl.reg.gather(bias, bias_index12, mask)
                m1 = pl.reg.add(m1, bias_value, mask)
                m2 = pl.reg.gather(p0, index16, mask)
                m2 = pl.reg.mul(m2, rms, mask)
                m2 = pl.reg.mul(m2, s2, mask)
                bias_value = pl.reg.gather(bias, bias_index16, mask)
                m2 = pl.reg.add(m2, bias_value, mask)
                m3 = pl.reg.gather(p0, index20, mask)
                m3 = pl.reg.mul(m3, rms, mask)
                m3 = pl.reg.mul(m3, s2, mask)
                bias_value = pl.reg.gather(bias, bias_index20, mask)
                m3 = pl.reg.add(m3, bias_value, mask)
                pre_value = pl.reg.muls(pre_value, -1.0, mask)
                pre_value = pl.reg.exp(pre_value, mask)
                pre_value = pl.reg.adds(pre_value, 1.0, mask)
                pre_value = pl.reg.div(one, pre_value, mask)
                pre_value = pl.reg.adds(pre_value, HC_EPS, mask)
                pre = pl.reg.scatter(pre, pre_index, pre_value, mask)
                post_value = pl.reg.muls(post_value, -1.0, mask)
                post_value = pl.reg.exp(post_value, mask)
                post_value = pl.reg.adds(post_value, 1.0, mask)
                post_value = pl.reg.div(one, post_value, mask)
                post_value = pl.reg.muls(post_value, 2.0, mask)
                post = pl.reg.scatter(post, pre_index, post_value, mask)
                # XOR1 pairs adjacent columns, XOR2 combines the two pairs.
                # This keeps the original (c0+c1)+(c2+c3) reduction order.
                adjacent = pl.reg.gather_lanes(m0, perm1)
                red = pl.reg.maximum(m0, adjacent, full)
                adjacent = pl.reg.gather_lanes(red, perm2)
                red = pl.reg.maximum(red, adjacent, full)
                m0 = pl.reg.sub(m0, red, mask)
                m0 = pl.reg.exp(m0, mask)
                adjacent = pl.reg.gather_lanes(m0, perm1)
                red = pl.reg.add(m0, adjacent, full)
                adjacent = pl.reg.gather_lanes(red, perm2)
                red = pl.reg.add(red, adjacent, full)
                m0 = pl.reg.div(m0, red, mask)
                m0 = pl.reg.adds(m0, HC_EPS, mask)
                adjacent = pl.reg.gather_lanes(m1, perm1)
                red = pl.reg.maximum(m1, adjacent, full)
                adjacent = pl.reg.gather_lanes(red, perm2)
                red = pl.reg.maximum(red, adjacent, full)
                m1 = pl.reg.sub(m1, red, mask)
                m1 = pl.reg.exp(m1, mask)
                adjacent = pl.reg.gather_lanes(m1, perm1)
                red = pl.reg.add(m1, adjacent, full)
                adjacent = pl.reg.gather_lanes(red, perm2)
                red = pl.reg.add(red, adjacent, full)
                m1 = pl.reg.div(m1, red, mask)
                m1 = pl.reg.adds(m1, HC_EPS, mask)
                adjacent = pl.reg.gather_lanes(m2, perm1)
                red = pl.reg.maximum(m2, adjacent, full)
                adjacent = pl.reg.gather_lanes(red, perm2)
                red = pl.reg.maximum(red, adjacent, full)
                m2 = pl.reg.sub(m2, red, mask)
                m2 = pl.reg.exp(m2, mask)
                adjacent = pl.reg.gather_lanes(m2, perm1)
                red = pl.reg.add(m2, adjacent, full)
                adjacent = pl.reg.gather_lanes(red, perm2)
                red = pl.reg.add(red, adjacent, full)
                m2 = pl.reg.div(m2, red, mask)
                m2 = pl.reg.adds(m2, HC_EPS, mask)
                adjacent = pl.reg.gather_lanes(m3, perm1)
                red = pl.reg.maximum(m3, adjacent, full)
                adjacent = pl.reg.gather_lanes(red, perm2)
                red = pl.reg.maximum(red, adjacent, full)
                m3 = pl.reg.sub(m3, red, mask)
                m3 = pl.reg.exp(m3, mask)
                adjacent = pl.reg.gather_lanes(m3, perm1)
                red = pl.reg.add(m3, adjacent, full)
                adjacent = pl.reg.gather_lanes(red, perm2)
                red = pl.reg.add(red, adjacent, full)
                m3 = pl.reg.div(m3, red, mask)
                m3 = pl.reg.adds(m3, HC_EPS, mask)
                total = pl.reg.add(m0, m1, mask)
                total = pl.reg.add(total, m2, mask)
                total = pl.reg.add(total, m3, mask)
                total = pl.reg.adds(total, HC_EPS, mask)
                m0 = pl.reg.div(m0, total, mask)
                m1 = pl.reg.div(m1, total, mask)
                m2 = pl.reg.div(m2, total, mask)
                m3 = pl.reg.div(m3, total, mask)
                for iteration, (m0, m1, m2, m3) in pl.hardware_loop(HC_SINKHORN_ITER - 1, init_values=(m0, m1, m2, m3)):
                    adjacent = pl.reg.gather_lanes(m0, perm1)
                    red = pl.reg.add(m0, adjacent, full)
                    adjacent = pl.reg.gather_lanes(red, perm2)
                    red = pl.reg.add(red, adjacent, full)
                    red = pl.reg.adds(red, HC_EPS, mask)
                    m0 = pl.reg.div(m0, red, mask)
                    adjacent = pl.reg.gather_lanes(m1, perm1)
                    red = pl.reg.add(m1, adjacent, full)
                    adjacent = pl.reg.gather_lanes(red, perm2)
                    red = pl.reg.add(red, adjacent, full)
                    red = pl.reg.adds(red, HC_EPS, mask)
                    m1 = pl.reg.div(m1, red, mask)
                    adjacent = pl.reg.gather_lanes(m2, perm1)
                    red = pl.reg.add(m2, adjacent, full)
                    adjacent = pl.reg.gather_lanes(red, perm2)
                    red = pl.reg.add(red, adjacent, full)
                    red = pl.reg.adds(red, HC_EPS, mask)
                    m2 = pl.reg.div(m2, red, mask)
                    adjacent = pl.reg.gather_lanes(m3, perm1)
                    red = pl.reg.add(m3, adjacent, full)
                    adjacent = pl.reg.gather_lanes(red, perm2)
                    red = pl.reg.add(red, adjacent, full)
                    red = pl.reg.adds(red, HC_EPS, mask)
                    m3 = pl.reg.div(m3, red, mask)
                    total = pl.reg.add(m0, m1, mask)
                    total = pl.reg.add(total, m2, mask)
                    total = pl.reg.add(total, m3, mask)
                    total = pl.reg.adds(total, HC_EPS, mask)
                    m0 = pl.reg.div(m0, total, mask)
                    m1 = pl.reg.div(m1, total, mask)
                    m2 = pl.reg.div(m2, total, mask)
                    m3 = pl.reg.div(m3, total, mask)
                    m0, m1, m2, m3 = pl.yield_(m0, m1, m2, m3)
                comb = pl.reg.scatter(comb, comb_index, m0, mask)
                comb = pl.reg.scatter(comb, comb_index4, m1, mask)
                comb = pl.reg.scatter(comb, comb_index8, m2, mask)
                comb = pl.reg.scatter(comb, comb_index12, m3, mask)
            pre = pl.reshape(pre, [row_tile, HC_PAD])
            post = pl.reshape(post, [row_tile, HC_PAD])
            comb = pl.reshape(comb, [row_tile, HC_MULT * HC_MULT])
            pre = pl.set_validshape(pre, rows, HC_MULT)
            post = pl.set_validshape(post, rows, HC_MULT)
            comb = pl.set_validshape(comb, rows, HC_MULT * HC_MULT)
            pl.store(pre, [start, 0], pre_mix)
            pl.store(post, [start, 0], post_mix)
            pl.store(comb, [start, 0], comb_flat)
    return ready

HC_MX_SCALE_GROUPS = D // 32

@pl.jit.inline(auto_scope=False)
def _hc_quantize_native_row(
    normalized: pl.Tile[[1, D], pl.BF16, pl.Mem.Vec],
    sf: pl.Tile[[16, HC_MX_SCALE_GROUPS], pl.UINT8, pl.Mem.Vec],
    local: pl.Scalar[pl.INDEX],
):
    """Round each group scale upward to match the native MegaMHC activation."""
    source = pl.reshape(normalized, [D])
    payload = pl.create_tile([D], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    sf_flat = pl.reshape(sf, [16 * HC_MX_SCALE_GROUPS])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        groups = pl.reg.full_mask(lanes=2)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        parity = pl.reg.bitwise_and(lanes, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
        group_lanes = pl.reg.shift_lefts(parity, 5, full)
        for band in pl.hardware_loop(HC_MX_SCALE_GROUPS // 32):
            zeros = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
            for pair, (codes,) in pl.hardware_loop(16, init_values=(zeros,)):
                offset = (band * 16 + pair) * 64
                values = pl.reg.convert(pl.reg.load(source, offset, lanes=64), dtype=pl.FP32)
                maximum = pl.reg.reduce_max(pl.reg.abs(values, full), full, group_size=32)
                ratio = pl.reg.muls(pl.reg.maximums(maximum, 1.0e-4, groups), 1.0 / 448.0, groups)
                bits = pl.reg.interpret_cast(ratio, dtype=pl.INT32)
                exponent = pl.reg.shift_rights(pl.reg.adds(bits, 8388607, groups), 23, groups)
                inverse = pl.reg.adds(pl.reg.muls(exponent, -1, groups), 254, groups)
                inverse_bits = pl.reg.shift_lefts(inverse, 23, groups)
                inverse_scale = pl.reg.interpret_cast(inverse_bits, dtype=pl.FP32)
                scaled = pl.reg.mul(values, pl.reg.group_broadcast(inverse_scale, lanes=64), full)
                fp8 = pl.reg.convert(scaled, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                _payload = pl.reg.store(payload, offset, pl.reg.interpret_cast(fp8, dtype=pl.INT8))
                expanded = pl.reg.group_broadcast(pl.reg.interpret_cast(exponent, dtype=pl.UINT32), lanes=64)
                repeated = pl.reg.gather_lanes(expanded, group_lanes)
                before = pl.reg.active_mask(pair * 2, lanes=64)
                through = pl.reg.active_mask(pair * 2 + 2, lanes=64)
                updated = pl.reg.select(pl.reg.mask_xor(before, through), repeated, codes)
                codes = pl.yield_(updated)
            byte_codes = pl.reg.convert(codes, dtype=pl.UINT8, saturate=False)
            _scales = pl.reg.store(
                sf_flat, local * HC_MX_SCALE_GROUPS + band * 32, byte_codes, pl.reg.active_mask(32, lanes=64),
            )
    return pl.reshape(payload, [1, D])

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
def _collapse_norm_quant(
    x: pl.Tensor, incoming: pl.Tensor, weight: pl.Tensor,
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    """Store BF16 norm and E4M3 with transposed packed MXFP8 scales."""
    rows = pl.tensor.dim(x, 0)
    flat = pl.reshape(x, [rows, HC_DIM])
    incoming = pl.reshape(incoming, [1, rows * HC_MULT])
    workers = pl.min((rows + QUANT_ROWS - 1) // QUANT_ROWS, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="hc_pre_norm_quant"):
        block = pl.tile.get_block_idx()
        gamma = pl.load(weight, [0], [D], target_memory=pl.Mem.Vec)
        for first in pl.range(block * QUANT_ROWS, rows, workers * QUANT_ROWS):
            valid = pl.min(QUANT_ROWS, rows - first)
            packed = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
            coefficients = pl.load(incoming, [0, first * HC_MULT], [1, QUANT_ROWS * HC_MULT], valid_shape=[1, valid * HC_MULT], target_memory=pl.Mem.Vec)
            coefficients = pl.reshape(coefficients, [QUANT_ROWS * HC_MULT])
            for local in pl.pipeline(valid, stage=2):
                row = first + local
                source = pl.reshape(pl.load(flat, [row, 0], [1, HC_DIM], target_memory=pl.Mem.Vec), [HC_DIM])
                collapsed = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    mask = pl.reg.full_mask(lanes=LANES)
                    c0 = pl.reg.broadcast(pl.reg.load(coefficients, local * HC_MULT, lanes=1), lanes=LANES, dtype=pl.FP32)
                    c1 = pl.reg.broadcast(pl.reg.load(coefficients, local * HC_MULT + 1, lanes=1), lanes=LANES, dtype=pl.FP32)
                    c2 = pl.reg.broadcast(pl.reg.load(coefficients, local * HC_MULT + 2, lanes=1), lanes=LANES, dtype=pl.FP32)
                    c3 = pl.reg.broadcast(pl.reg.load(coefficients, local * HC_MULT + 3, lanes=1), lanes=LANES, dtype=pl.FP32)
                    for part in pl.hardware_loop(D // LANES):
                        i = part * LANES
                        x0 = pl.reg.convert(pl.reg.load(source, i, lanes=LANES), dtype=pl.FP32)
                        x1 = pl.reg.convert(pl.reg.load(source, D + i, lanes=LANES), dtype=pl.FP32)
                        x2 = pl.reg.convert(pl.reg.load(source, 2 * D + i, lanes=LANES), dtype=pl.FP32)
                        x3 = pl.reg.convert(pl.reg.load(source, 3 * D + i, lanes=LANES), dtype=pl.FP32)
                        v0 = pl.reg.mul(x0, c0, mask)
                        v1 = pl.reg.mul(x1, c1, mask)
                        v2 = pl.reg.mul(x2, c2, mask)
                        v3 = pl.reg.mul(x3, c3, mask)
                        acc = pl.reg.add(v0, v1, mask)
                        acc = pl.reg.add(acc, v2, mask)
                        acc = pl.reg.add(acc, v3, mask)
                        bf16 = pl.reg.convert(acc, dtype=pl.BF16, rounding="R", saturate=False)
                        _stored = pl.reg.store(collapsed, i, bf16, mask)
                collapsed = pl.reshape(collapsed, [1, D])
                norm_row = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
                norm_row = pl.reshape(norm_row, [1, D])
                pl.store(norm_row, [row, 0], norm)
                payload_row = _hc_quantize_native_row(norm_row, packed, local)
                pl.store(pl.reinterpret_view(payload_row, pl.FP8E4M3FN), [row, 0], payload)
            bytes_2d = pl.reshape(packed, [1, 16 * HC_MX_SCALE_GROUPS])
            scratch = pl.create_tile([1, 64 + HC_MX_SCALE_GROUPS], dtype=pl.UINT8)
            zz = pl.tmov_x2zz(bytes_2d, scratch, group_axis=1, dst_rows=16, dst_cols=HC_MX_SCALE_GROUPS)
            pairs = pl.create_tile([D // 64, 16], dtype=pl.INT16, target_memory=pl.Mem.Vec)
            words = pl.reshape(pairs, [D // 64 * 16])
            flat_codes = pl.reshape(zz, [D // 64 * 32])
            with pl.reg_scope():
                pair_mask = pl.reg.full_mask(lanes=16)
                for group in pl.hardware_loop(D // 64):
                    codes = pl.reg.load(flat_codes, group * 32, lanes=32)
                    pair_words = pl.reg.interpret_cast(codes, dtype=pl.INT16)
                    _written = pl.reg.store(words, group * 16, pair_words, pair_mask)
            band = pl.set_validshape(pairs, D // 64, QUANT_ROWS)
            pl.store(band, [0, first], scales)

@pl.jit.inline
def _mixed_projection(
    x: pl.Tensor, weight: pl.Tensor, row_tile: pl.constexpr,
    k_stage: pl.constexpr, slots: pl.constexpr, worker_limit: pl.constexpr,
):
    """Compute HF32 projection and split-K square sums from BF16 residuals."""
    rows = pl.tensor.dim(x, 0)
    input_rows = pl.reshape(x, [rows, HC_DIM])
    pitch = (rows + row_tile - 1) // row_tile * row_tile
    partials = pl.create_tensor([PROJECTION_SPLITS * pitch, MIX_PAD], dtype=pl.FP32)
    work_items = (rows + row_tile - 1) // row_tile * PROJECTION_SPLITS
    lane_rows = row_tile // MIXED_AIV_LANES
    workers = pl.min(work_items, pl.system.available_cluster_count())
    workers = pl.min(workers, pl.system.available_aiv_count() // MIXED_AIV_LANES)
    workers = pl.min(workers, worker_limit)
    k_per_split = HC_DIM // PROJECTION_SPLITS
    num_stages = k_per_split // k_stage
    square_partials = pl.create_tensor([PROJECTION_SPLITS, pitch], dtype=pl.FP32)
    with pl.spmd(workers, name_hint="hc_project_mix", optimizations=[pl.cross_core_slot(slot_num=slots)]):
        block = pl.tile.get_block_idx()
        for work in pl.range(block, work_items, workers):
            first = work // PROJECTION_SPLITS * row_tile
            split = work % PROJECTION_SPLITS
            k_base = split * k_per_split
            seed = pl.tile.create([row_tile, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
            acc = pl.set_validshape(seed, row_tile, MIX_HC)
            for _ in pl.split_aiv(MIXED_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                row_squares = pl.tile.full([1, row_tile // MIXED_AIV_LANES], dtype=pl.FP32, value=0.0)
                row_square_acc = pl.reshape(row_squares, [row_tile // MIXED_AIV_LANES])
            for stage in pl.range(num_stages):
                k = k_base + stage * k_stage
                weights = pl.load(weight, [0, k], [MIX_PAD, k_stage], valid_shape=[MIX_HC, k_stage], target_memory=pl.Mem.Mat)
                transposed = pl.tile.transpose_view(weights)
                for lane in pl.split_aiv(MIXED_AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    real_row = first + lane * lane_rows
                    row = pl.min(real_row, rows - 1)
                    lane_valid = pl.min(lane_rows, rows - row)
                    source = pl.load(input_rows, [row, k], [lane_rows, k_stage], valid_shape=[lane_valid, k_stage],
                                     target_memory=pl.Mem.Vec)
                    padded = pl.tile.fillpad_inplace(source, pad_value=pl.PadValue.zero)
                    padded = pl.set_validshape(padded, lane_rows, k_stage)
                    widened = pl.create_tile([row_tile // MIXED_AIV_LANES, k_stage], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    flat_source = pl.reshape(padded, [row_tile // MIXED_AIV_LANES * k_stage])
                    flat_wide = pl.reshape(widened, [row_tile // MIXED_AIV_LANES * k_stage])
                    with pl.reg_scope():
                        full = pl.reg.full_mask(lanes=64)
                        first_only = pl.reg.full_mask(lanes=1)
                        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
                        for stage_row in pl.hardware_loop(row_tile // MIXED_AIV_LANES):
                            for part, (square,) in pl.hardware_loop(k_stage // 64, init_values=(zero,)):
                                offset = stage_row * k_stage + part * 64
                                value = pl.reg.load(flat_source, offset, lanes=64)
                                widened_reg = pl.reg.convert(value, dtype=pl.FP32)
                                _written = pl.reg.store(flat_wide, offset, widened_reg, full)
                                accumulated = pl.reg.mula(square, widened_reg, widened_reg, full)
                                square = pl.yield_(accumulated)
                            scalar_sum = pl.reg.reduce_sum(square, full, reassoc=True)
                            previous_sum = pl.reg.load(row_square_acc, stage_row, lanes=1)
                            accumulated_sum = pl.reg.add(previous_sum, scalar_sum, first_only)
                            _sum = pl.reg.store(row_square_acc, stage_row, accumulated_sum, first_only)
                    inputs = pl.aic_gather(widened)
                    if stage == num_stages - 1 and real_row < rows:
                        actual = pl.min(lane_rows, rows - real_row)
                        square_tile = pl.reshape(row_square_acc, [1, lane_rows])
                        square_tile = pl.set_validshape(square_tile, 1, actual)
                        pl.store(square_tile, [split, real_row], square_partials)
                for inner in pl.pipeline(k_stage // HF32_LINEAR_K_L0_TILE, stage=2):
                    offset = inner * HF32_LINEAR_K_L0_TILE
                    left = pl.tile.extract(inputs, 0, offset, [row_tile, HF32_LINEAR_K_L0_TILE], target_memory=pl.Mem.Left)
                    right = pl.tile.extract(transposed, offset, 0, [HF32_LINEAR_K_L0_TILE, MIX_PAD], target_memory=pl.Mem.Right)
                    acc = pl.tile.matmul_acc(acc, left, right, init_cond=(stage == 0 and inner == 0), tf32_mode="round_away")
            pl.store(acc, [split * pitch + first, 0], partials)
    return partials, square_partials

@pl.jit.inline(auto_scope=False)
def hc_pre(
    x: pl.Tensor, incoming: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    weight: pl.Tensor, pre: pl.Out[pl.Tensor], post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor],
    norm: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    projection_row_tile: pl.constexpr,
):
    """Produce HC mixes and native QKV activations from a BF16 residual."""
    rows = pl.tensor.dim(x, 0)
    flat_pre = pl.reshape(pre, [rows, HC_MULT])
    flat_post = pl.reshape(post, [rows, HC_MULT])
    partials, squares = _mixed_projection(
        x, function, projection_row_tile,
        HC_PRE_TILING[projection_row_tile][0], HC_PRE_TILING[projection_row_tile][1],
        HC_PRE_TILING[projection_row_tile][2],
    )
    hc_sinkhorn_workers(squares, partials, scale, base, flat_pre, flat_post, mix, 64, PROJECTION_SPLITS, HC_PRE_TILING[projection_row_tile][3])
    _collapse_norm_quant(x, incoming, weight, norm, payload, scales)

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

def golden_l2_hc_post(tensors):
    """Fill BF16 residual state after fused accumulation."""
    tensors["output"][:] = golden_hc_post(
        tensors["sublayer"], tensors["residual"], tensors["post_mix"], tensors["residual_mix"],
    )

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
