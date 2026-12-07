# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""V4.1 HC coefficient generation, stream collapse, residual expansion, and final collapse."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import torch
import torch.nn.functional as F

from config import FLASH as M, T_DYN
from rmsnorm import _rms_norm_rows, golden_rms_norm


# model config
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
HC_DIM_INV = 1.0 / HC_DIM
HC_SINKHORN_ITER = M.hc_sinkhorn_iters
HC_EPS = M.hc_eps
NORM_EPS = M.rms_norm_eps

# tiling
MIX_PAD = 32
HC_PAD = 8
HF32_LINEAR_K_L0_TILE = 64
PRE_NORM_T_TILE = 4
PRE_NORM_STORE_T_TILE = 2

LANES = 64
QUANT_ROWS = 4
PROJECTION_SPLITS = 16
MIXED_AIV_LANES = 2
# M tile: (K stage, cross-core slots, mixed clusters, Sinkhorn rows).
HC_PRE_TILING = {
    32: (256, 3, 32, 4),
    64: (640, 2, 32, 8),
    128: (320, 2, 24, 16),
}


MHC_SOURCE = Path(__file__).parent / "kernels" / "mhc.cpp"
_CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
MHC_INCLUDES = tuple(
    path for path in (_CANN / "asc", _CANN / "asc/include", _CANN / "asc/include/basic_api", _CANN / "include")
    if path.is_dir()
)


@pl.jit.extern(
    core_type="mixed", aic_source=MHC_SOURCE, aiv_source=MHC_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _mega_mhc(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    scale_offset: pl.Scalar[pl.INT64], moe_input: pl.Scalar[pl.INT64],
):
    ...


@pl.jit.inline(auto_scope=False)
def mega_mhc(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
) -> None:
    """Write lazy HC state, BF16 normalization, and native MXFP8 activations."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    # FFTS notifications need all available clusters to participate.
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mega_mhc"):
        _mega_mhc(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            next_residual, next_pre_mix, next_post_mix, next_residual_mix, payload, normalized, workspace, scales, 0, 0,
        )


@pl.jit.extern(
    core_type="mixed", aic_source=MHC_SOURCE, aiv_source=MHC_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)
def _mega_mhc_moe(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    moe_workspace: pl.InOut[pld.DistributedTensor],
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    payload_offset: pl.Scalar[pl.INT64], scale_offset: pl.Scalar[pl.INT64], moe_input: pl.Scalar[pl.INT64],
):
    ...


@pl.jit.inline(auto_scope=False)
def mega_mhc_moe(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], moe_workspace: pl.InOut[pld.DistributedTensor],
    payload_offset: pl.constexpr, scale_offset: pl.constexpr,
):
    """Write row-major MXFP8 directly into the symmetric MegaMoE input window."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mega_mhc"):
        _mega_mhc_moe(
            previous, residual, pre_mix, post_mix, residual_mix, function, scale, base, norm_weight,
            moe_workspace, next_residual, next_pre_mix, next_post_mix, next_residual_mix, normalized, workspace,
            payload_offset, scale_offset, 1,
        )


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
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    normalized: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    payload: pl.Out[pl.Tensor[[T_DYN, D], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[D // 64, HC_SCALE_PITCH_DYN], pl.INT16]],
):
    """Validate MegaMHC including its native MXFP8 outputs."""
    previous.bind_dynamic(0, T_DYN)
    scales.bind_dynamic(1, HC_SCALE_PITCH_DYN)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        normalized, payload, scales,
    )


def build_l2_mega_mhc_specs(batch: int = 33, sequence: int = 1):
    """Build deterministic lazy-HC state and native activation fixtures."""
    from golden import TensorSpec

    rows = batch * sequence
    pitch = (rows + 3) // 4 * 4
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
        TensorSpec("next_residual", [rows, HC_MULT, D], torch.bfloat16),
        TensorSpec("next_pre_mix", [rows, HC_MULT, 1], torch.float32),
        TensorSpec("next_post_mix", [rows, HC_MULT, 1], torch.float32),
        TensorSpec("next_residual_mix", [rows, HC_MULT, HC_MULT], torch.float32),
        TensorSpec("normalized", [rows, D], torch.bfloat16),
        TensorSpec("payload", [rows, D], torch.float8_e4m3fn),
        TensorSpec("scales", [D // 64, pitch], torch.int16),
    ]


def golden_l2_mega_mhc(tensors):
    """Reference residual, mixes, normalization, and native MXFP8 activations."""
    from quant import quantize_mxfp8_upward_reference

    residual = golden_mega_mhc(tensors, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
    normalized = golden_hc_head_norm(residual, tensors["pre_mix"].squeeze(-1), tensors["attn_norm_weight"])
    tensors["normalized"].copy_(normalized)
    payload, scales = quantize_mxfp8_upward_reference(normalized)
    tensors["payload"].copy_(payload)
    tensors["scales"][:, :normalized.shape[0]].copy_(scales.view(torch.int16).T)


def compare_mega_mhc_payload(actual, expected, *, actual_outputs, **kwargs):
    from quant import quantize_mxfp8_upward_reference

    normalized = actual_outputs.get("normalized", actual_outputs.get("output"))
    payload, _ = quantize_mxfp8_upward_reference(normalized)
    return torch.equal(actual.view(torch.uint8), payload.view(torch.uint8)), "MXFP8 payload from normalized"


def compare_mega_mhc_scales(actual, expected, *, actual_outputs, **kwargs):
    from quant import quantize_mxfp8_upward_reference

    normalized = actual_outputs.get("normalized", actual_outputs.get("output"))
    _, scales = quantize_mxfp8_upward_reference(normalized)
    rows = normalized.shape[0]
    return torch.equal(actual[:, :rows], scales.view(torch.int16).T), "Packed column-major MXFP8 scales"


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
    hc_pre(x_hc, incoming_pre_mix, function, scale, base, norm_weight, pre_mix, post_mix, residual_mix,
             output, payload, scales, 64)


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
    parser.add_argument("--op", choices=["megamhc", "pre", "post", "head", "all"], default="all")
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
        ("pre", l2_hc_pre, build_l2_hc_pre_specs, golden_l2_hc_pre),
        ("post", l2_hc_post, build_l2_hc_post_specs, golden_l2_hc_post),
        ("head", l2_hc_head_norm, build_l2_hc_head_norm_specs, golden_l2_hc_head_norm),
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
        if name == "head" and not explicit_shape and not args.golden_data and not args.runtime_dir:
            shapes = [(rows, 1) for rows in (8, 9, 33)]
        for batch, sequence in shapes:
            print(f"[HC] {name} rows={batch * sequence}", flush=True)
            result = run(
                a5_default_runtime="host_build_graph",
                fn=fn,
                specs=build_specs(batch, sequence),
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
                failures.append(f"{name}[{batch * sequence}]: {result.error or 'validation failed'}")
    if failures:
        raise SystemExit("; ".join(failures))
