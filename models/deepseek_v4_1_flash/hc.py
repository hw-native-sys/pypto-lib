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

import math
import os
from pathlib import Path

import pypto.language as pl
import torch
import torch.nn.functional as F

from config import FLASH as M, MOE_TOKENS, T_DYN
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
T_TILE = 8
LINEAR_T_TILE = 16
HF32_LINEAR_T_TILE = 80
HF32_LINEAR_K_L1_TILE = 512
HF32_LINEAR_K_L0_TILE = 64
SINKHORN_T_TILE = 6
SINKHORN_WIDE_T_TILE = 16
SINKHORN_WORKER_TILE = 12
RMS_K_TILE = 1024
LINEAR_OK = 4
# Map four K splits per row tile onto the 32 A5 cube cores.
MOE_LINEAR_ROW_GROUPS = 32 // LINEAR_OK
MOE_LINEAR_T_TILE = LINEAR_T_TILE
if MOE_TOKENS > MOE_LINEAR_ROW_GROUPS * LINEAR_T_TILE:
    MOE_LINEAR_T_TILE = 32 if MOE_TOKENS <= MOE_LINEAR_ROW_GROUPS * 32 else 64
if MOE_TOKENS == 384:
    MOE_LINEAR_T_TILE = 48
MOE_LINEAR_K_TILE = 128 if MOE_LINEAR_T_TILE > LINEAR_T_TILE else HF32_LINEAR_K_L0_TILE
if MOE_TOKENS == 80:
    MOE_LINEAR_K_TILE = 256
D_TILE = 2560
PRE_T_TILE = 8
PRE_NORM_T_TILE = 4
PRE_NORM_STORE_T_TILE = 2
POST_WORKER_TILE = 64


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
            next_residual, next_pre_mix, next_post_mix, next_residual_mix, payload, normalized, workspace, scales,
        )


@pl.jit.inline
def hc_sinkhorn_workers(
    inv_rms: pl.Tensor, partials: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
    worker_limit: pl.constexpr,
):
    """Normalize six HC matrices per worker, keeping all four rows in registers."""
    tokens = pl.tensor.dim(pre_mix, 0)
    padded_rows = pl.tensor.dim(inv_rms, 0)
    inverse_flat = pl.reshape(inv_rms, [1, padded_rows])
    scale_flat = pl.reshape(scale, [1, 3])
    bias_flat = pl.reshape(base, [1, MIX_HC])
    comb_flat = pl.reshape(residual_mix, [tokens, HC_MULT * HC_MULT])
    blocks = (tokens + SINKHORN_T_TILE - 1) // SINKHORN_T_TILE
    workers = pl.max(1, pl.min(blocks, pl.min(worker_limit, pl.system.available_aiv_count())))
    with pl.spmd(workers, name_hint="mhc_sinkhorn") as ready:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, blocks, pl.tile.get_block_num()):
            start = block * SINKHORN_T_TILE
            rows = pl.min(SINKHORN_T_TILE, tokens - start)
            p0 = pl.load(partials, [start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
            p1 = pl.load(partials, [padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
            p2 = pl.load(partials, [2 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
            p3 = pl.load(partials, [3 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
            inverse = pl.load(inverse_flat, [0, start], [1, 32], valid_shape=[1, rows], target_memory=pl.MemorySpace.Vec)
            bias = pl.load(bias_flat, [0, 0], [1, 32], valid_shape=[1, MIX_HC], target_memory=pl.MemorySpace.Vec)
            scales = pl.load(scale_flat, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.MemorySpace.Vec)
            s0_scalar = pl.tile.read(scales, [0, 0])
            s1_scalar = pl.tile.read(scales, [0, 1])
            s2_scalar = pl.tile.read(scales, [0, 2])
            # Scatter overwrites every valid output element before it is stored.
            # Allocate UB without initializing padding, matching the C++ kernel.
            pre = pl.create_tile([48], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            post = pl.create_tile([48], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
            comb = pl.create_tile([96], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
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
                rms = pl.reg.gather(inverse, token, mask)
                s0 = pl.reg.broadcast(s0_scalar, lanes=64, dtype=pl.FP32)
                s1 = pl.reg.broadcast(s1_scalar, lanes=64, dtype=pl.FP32)
                s2 = pl.reg.broadcast(s2_scalar, lanes=64, dtype=pl.FP32)
                one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                pre_value = pl.reg.gather(p0, index, mask)
                part = pl.reg.gather(p1, index, mask)
                pre_value = pl.reg.add(pre_value, part, mask)
                part = pl.reg.gather(p2, index, mask)
                pre_value = pl.reg.add(pre_value, part, mask)
                part = pl.reg.gather(p3, index, mask)
                pre_value = pl.reg.add(pre_value, part, mask)
                pre_value = pl.reg.mul(pre_value, rms, mask)
                pre_value = pl.reg.mul(pre_value, s0, mask)
                bias_value = pl.reg.gather(bias, column, mask)
                pre_value = pl.reg.add(pre_value, bias_value, mask)
                post_value = pl.reg.gather(p0, index4, mask)
                part = pl.reg.gather(p1, index4, mask)
                post_value = pl.reg.add(post_value, part, mask)
                part = pl.reg.gather(p2, index4, mask)
                post_value = pl.reg.add(post_value, part, mask)
                part = pl.reg.gather(p3, index4, mask)
                post_value = pl.reg.add(post_value, part, mask)
                post_value = pl.reg.mul(post_value, rms, mask)
                post_value = pl.reg.mul(post_value, s1, mask)
                bias_value = pl.reg.gather(bias, bias_index4, mask)
                post_value = pl.reg.add(post_value, bias_value, mask)
                m0 = pl.reg.gather(p0, index8, mask)
                part = pl.reg.gather(p1, index8, mask)
                m0 = pl.reg.add(m0, part, mask)
                part = pl.reg.gather(p2, index8, mask)
                m0 = pl.reg.add(m0, part, mask)
                part = pl.reg.gather(p3, index8, mask)
                m0 = pl.reg.add(m0, part, mask)
                m0 = pl.reg.mul(m0, rms, mask)
                m0 = pl.reg.mul(m0, s2, mask)
                bias_value = pl.reg.gather(bias, bias_index8, mask)
                m0 = pl.reg.add(m0, bias_value, mask)
                m1 = pl.reg.gather(p0, index12, mask)
                part = pl.reg.gather(p1, index12, mask)
                m1 = pl.reg.add(m1, part, mask)
                part = pl.reg.gather(p2, index12, mask)
                m1 = pl.reg.add(m1, part, mask)
                part = pl.reg.gather(p3, index12, mask)
                m1 = pl.reg.add(m1, part, mask)
                m1 = pl.reg.mul(m1, rms, mask)
                m1 = pl.reg.mul(m1, s2, mask)
                bias_value = pl.reg.gather(bias, bias_index12, mask)
                m1 = pl.reg.add(m1, bias_value, mask)
                m2 = pl.reg.gather(p0, index16, mask)
                part = pl.reg.gather(p1, index16, mask)
                m2 = pl.reg.add(m2, part, mask)
                part = pl.reg.gather(p2, index16, mask)
                m2 = pl.reg.add(m2, part, mask)
                part = pl.reg.gather(p3, index16, mask)
                m2 = pl.reg.add(m2, part, mask)
                m2 = pl.reg.mul(m2, rms, mask)
                m2 = pl.reg.mul(m2, s2, mask)
                bias_value = pl.reg.gather(bias, bias_index16, mask)
                m2 = pl.reg.add(m2, bias_value, mask)
                m3 = pl.reg.gather(p0, index20, mask)
                part = pl.reg.gather(p1, index20, mask)
                m3 = pl.reg.add(m3, part, mask)
                part = pl.reg.gather(p2, index20, mask)
                m3 = pl.reg.add(m3, part, mask)
                part = pl.reg.gather(p3, index20, mask)
                m3 = pl.reg.add(m3, part, mask)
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
            pre = pl.reshape(pre, [6, 8])
            post = pl.reshape(post, [6, 8])
            comb = pl.reshape(comb, [6, 16])
            pre = pl.set_validshape(pre, rows, HC_MULT)
            post = pl.set_validshape(post, rows, HC_MULT)
            comb = pl.set_validshape(comb, rows, HC_MULT * HC_MULT)
            pl.store(pre, [start, 0], pre_mix)
            pl.store(post, [start, 0], post_mix)
            pl.store(comb, [start, 0], comb_flat)
    return ready


@pl.jit.inline
def hc_sinkhorn(
    inv_rms: pl.Tensor, partials: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
):
    """Normalize six HC matrices per worker with the default attention worker cap."""
    return hc_sinkhorn_workers(
        inv_rms, partials, scale, base, pre_mix, post_mix, residual_mix, SINKHORN_WORKER_TILE,
    )


@pl.jit.inline
def hc_project(x_hc: pl.Tensor, function: pl.Tensor, rms_worker_limit: pl.constexpr):
    """Compute FP32 inverse RMS and split-K HC projection coefficients."""
    t_dim = pl.tensor.dim(x_hc, 0)
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])

    inv_rms = pl.create_tensor([t_linear, 1], dtype=pl.FP32)
    rms_blocks = (t_dim + T_TILE - 1) // T_TILE
    rms_workers = pl.max(pl.min(rms_blocks, rms_worker_limit), 1)
    for worker in pl.spmd(rms_workers, name_hint="hc_rms"):
        for block in pl.range(worker, rms_blocks, rms_workers):
            t0 = block * T_TILE
            valid_rows = pl.min(T_TILE, t_dim - t0)
            sq_sum = pl.full([1, T_TILE], dtype=pl.FP32, value=0.0)
            for kb in pl.pipeline(HC_DIM // RMS_K_TILE, stage=4):
                k0 = kb * RMS_K_TILE
                rms_x_tile = pl.slice(
                    x_flat,
                    [T_TILE, RMS_K_TILE],
                    [t0, k0],
                    valid_shape=[valid_rows, RMS_K_TILE],
                )
                sq_sum = pl.add(sq_sum, pl.reshape(pl.row_sum(pl.mul(rms_x_tile, rms_x_tile)), [1, T_TILE]))
            rms_arg = pl.add(pl.mul(sq_sum, HC_DIM_INV), NORM_EPS)
            inv_rms[t0 : t0 + T_TILE, 0:1] = pl.reshape(
                pl.rsqrt(rms_arg, high_precision=True), [T_TILE, 1]
            )

    partials = hc_linear(x_hc, function, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    return inv_rms, partials


@pl.jit.inline
def hc_linear(
    x_hc: pl.Tensor, function: pl.Tensor, row_tile: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Project HC coefficients in FP32 split-K tiles."""
    t_dim = pl.tensor.dim(x_hc, 0)
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])
    mixes_partials = pl.create_tensor([LINEAR_OK * t_linear, MIX_PAD], dtype=pl.FP32)
    tasks = ((t_dim + row_tile - 1) // row_tile) * LINEAR_OK
    workers = pl.min(tasks, pl.system.available_cluster_count())
    for worker in pl.spmd(workers, name_hint="hc_linear"):
        for task in pl.range(worker, tasks, pl.tile.get_block_num()):
            t0 = (task // LINEAR_OK) * row_tile
            split = task % LINEAR_OK
            k_base = split * (HC_DIM // LINEAR_OK)
            valid_rows = pl.min(row_tile, t_dim - t0)
            acc = pl.tile.create([row_tile, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
            acc = pl.set_validshape(acc, valid_rows, MIX_HC)
            for kb in pl.pipeline((HC_DIM // LINEAR_OK) // HF32_LINEAR_K_L1_TILE, stage=2):
                k0 = k_base + kb * HF32_LINEAR_K_L1_TILE
                a_l1 = pl.load(
                    x_flat, [t0, k0], [row_tile, HF32_LINEAR_K_L1_TILE],
                    valid_shape=[valid_rows, HF32_LINEAR_K_L1_TILE], target_memory=pl.Mem.Mat,
                )
                b_l1 = pl.load(
                    function, [0, k0], [MIX_PAD, HF32_LINEAR_K_L1_TILE],
                    valid_shape=[MIX_HC, HF32_LINEAR_K_L1_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
                )
                b_l1_t = pl.tile.transpose_view(b_l1)
                for inner in pl.pipeline(HF32_LINEAR_K_L1_TILE // k_tile, stage=2):
                    k_l0 = inner * k_tile
                    left = pl.tile.extract(
                        a_l1, 0, k_l0, [row_tile, k_tile], target_memory=pl.Mem.Left,
                    )
                    right = pl.tile.extract(
                        b_l1_t, k_l0, 0, [k_tile, MIX_PAD], target_memory=pl.Mem.Right,
                    )
                    first = kb * (HF32_LINEAR_K_L1_TILE // k_tile) + inner == 0
                    acc = pl.tile.matmul_acc(acc, left, right, init_cond=first, tf32_mode="round_away")
            partial = split * t_linear + t0
            pl.store(acc, [partial, 0], mixes_partials)

    return mixes_partials


_NORM_ONLY = 1
_NORM_AND_COLLAPSED = 2
_NORM_COLLAPSED_AND_INV_RMS = 3
_NORM_MX = 4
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


@pl.jit.inline(auto_scope=False)
def _hc_quantize_native(normalized: pl.Tensor, payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor]):
    """Store normalized HC rows in the native QKV activation layout."""
    rows = pl.tensor.dim(normalized, 0)
    workers = pl.min((rows + PRE_NORM_T_TILE - 1) // PRE_NORM_T_TILE, pl.system.available_aiv_count())
    with pl.spmd(pl.max(1, workers), name_hint="hc_quantize_native"):
        block = pl.tile.get_block_idx()
        for start in pl.range(block * PRE_NORM_T_TILE, rows, workers * PRE_NORM_T_TILE):
            sf_tile = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
            valid = pl.min(PRE_NORM_T_TILE, rows - start)
            for local in pl.range(valid):
                row = start + local
                norm = pl.load(normalized, [row, 0], [1, D])
                packed = _hc_quantize_native_row(norm, sf_tile, local)
                pl.store(pl.reinterpret_view(packed, pl.FP8E4M3FN), [row, 0], payload)
            codes = pl.reshape(sf_tile, [1, 16 * HC_MX_SCALE_GROUPS])
            scratch = pl.create_tile([1, 64 + HC_MX_SCALE_GROUPS], dtype=pl.UINT8)
            zz = pl.tmov_x2zz(codes, scratch, group_axis=1, dst_rows=16, dst_cols=HC_MX_SCALE_GROUPS)
            packed_pairs = pl.create_tile([D // 64, 16], dtype=pl.INT16, target_memory=pl.Mem.Vec)
            words = pl.reshape(packed_pairs, [D // 64 * 16])
            flat_codes = pl.reshape(zz, [D // 64 * 32])
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=16)
                for group in pl.hardware_loop(D // 64):
                    pair_codes = pl.reg.load(flat_codes, group * 32, lanes=32)
                    pair_words = pl.reg.interpret_cast(pair_codes, dtype=pl.INT16)
                    _stored = pl.reg.store(words, group * 16, pair_words, mask)
            band = pl.set_validshape(packed_pairs, D // 64, PRE_NORM_T_TILE)
            pl.store(band, [0, start], scales)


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
    outputs: pl.constexpr,
    cover_padding: pl.constexpr,
):
    """Normalize the BF16 collapse and optionally emit the raw collapse and the FP32 input inverse RMS."""
    tokens = pl.tensor.dim(x_hc, 0)
    if outputs == _NORM_COLLAPSED_AND_INV_RMS:
        padded = (tokens + LINEAR_T_TILE - 1) // LINEAR_T_TILE * LINEAR_T_TILE
        inv_rms = pl.create_tensor([padded, 1], dtype=pl.FP32)
    x_flat = pl.reshape(x_hc, [tokens, HC_DIM])
    mix_flat = pl.reshape(pre_mix, [1, tokens * HC_MULT])
    if cover_padding:
        work_rows = pl.tensor.dim(output, 0)
    else:
        work_rows = tokens
    workers = pl.min((work_rows + row_tile - 1) // row_tile, worker_limit)
    if outputs == _NORM_MX:
        workers = pl.min(workers, 2 * pl.system.available_cluster_count())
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
            if outputs == _NORM_MX:
                sf_tile = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
            for local in pl.pipeline(rows, stage=2):
                row = start + local
                source = pl.load(x_flat, [row, 0], [1, HC_DIM], target_memory=pl.MemorySpace.Vec)
                source = pl.reshape(source, [HC_DIM])
                collapsed = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.MemorySpace.Vec)
                rms_row = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    square_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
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
                        stream0 = pl.reg.load(source, offset=offset, lanes=64)
                        x0 = pl.reg.mul(stream0, p0, full)
                        stream1 = pl.reg.load(source, offset=D + offset, lanes=64)
                        x1 = pl.reg.mul(stream1, p1, full)
                        stream2 = pl.reg.load(source, offset=2 * D + offset, lanes=64)
                        x2 = pl.reg.mul(stream2, p2, full)
                        stream3 = pl.reg.load(source, offset=3 * D + offset, lanes=64)
                        x3 = pl.reg.mul(stream3, p3, full)
                        if outputs == _NORM_COLLAPSED_AND_INV_RMS:
                            sq0 = pl.reg.mul(stream0, stream0, full)
                            sq1 = pl.reg.mul(stream1, stream1, full)
                            sq2 = pl.reg.mul(stream2, stream2, full)
                            sq3 = pl.reg.mul(stream3, stream3, full)
                            sq01 = pl.reg.add(sq0, sq1, full)
                            sq23 = pl.reg.add(sq2, sq3, full)
                            square_sum = pl.reg.add(square_sum, pl.reg.add(sq01, sq23, full), full)
                        value = pl.reg.add(pl.reg.add(pl.reg.add(x0, x1, full), x2, full), x3, full)
                        rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                        _stored = pl.reg.store(collapsed, offset=offset, value=rounded, mask=full)
                    if outputs == _NORM_COLLAPSED_AND_INV_RMS:
                        total = pl.reg.reduce_sum(square_sum, full, reassoc=True)
                        total = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
                        mean = pl.reg.muls(total, HC_DIM_INV, full)
                        variance = pl.reg.adds(mean, NORM_EPS, full)
                        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                        inverse = pl.reg.sqrt(pl.reg.div(one, variance, full), full)
                        _rms_written = pl.reg.store(rms_row, 0, inverse, full)
                if outputs == _NORM_COLLAPSED_AND_INV_RMS:
                    inverse_tile = pl.reshape(rms_row, [1, 64])
                    pl.store(pl.set_validshape(inverse_tile, 1, 1), [row, 0], inv_rms)
                collapsed = pl.reshape(collapsed, [1, D])
                if outputs != _NORM_MX:
                    if outputs != _NORM_ONLY:
                        pl.store(collapsed, [row, 0], raw_output)
                if row < active_rows:
                    normalized = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
                    normalized = pl.reshape(normalized, [1, D])
                    if outputs == _NORM_MX:
                        max_tmp = pl.create_tile([1, 256], dtype=pl.BF16)
                        max_tmp = pl.set_validshape(max_tmp, 1, D // 32)
                        scale_tmp = pl.create_tile([1, 256], dtype=pl.BF16)
                        scale_tmp = pl.set_validshape(scale_tmp, 1, D // 32)
                        payload, codes = pl.tile.quant_mx_raw(normalized, max_tmp, scale_tmp, group_axis=1)
                        pl.store(pl.reinterpret_view(payload, pl.FP8E4M3FN), [row, 0], output)
                        sf_flat = pl.reshape(sf_tile, [16 * HC_MX_SCALE_GROUPS])
                        code_row = pl.reshape(codes, [HC_MX_SCALE_GROUPS])
                        with pl.reg_scope():
                            for segment in pl.hardware_loop(HC_MX_SCALE_GROUPS // 32):
                                row_codes = pl.reg.load(code_row, segment * 32, lanes=32)
                                _sf = pl.reg.store(sf_flat, local * HC_MX_SCALE_GROUPS + segment * 32, row_codes)
                    else:
                        pl.store(normalized, [row, 0], output)
                else:
                    if outputs == _NORM_MX:
                        zero_bytes = pl.tile.full([1, D], dtype=pl.INT8, value=0)
                        pl.store(pl.reinterpret_view(zero_bytes, pl.FP8E4M3FN), [row, 0], output)
                    else:
                        zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                        pl.store(zero, [row, 0], output)
            if outputs == _NORM_MX:
                flat_codes = pl.reshape(sf_tile, [1, 16 * HC_MX_SCALE_GROUPS])
                pack_scratch = pl.create_tile([1, 64 + HC_MX_SCALE_GROUPS], dtype=pl.UINT8)
                zz = pl.tmov_x2zz(flat_codes, pack_scratch, group_axis=1, dst_rows=16, dst_cols=HC_MX_SCALE_GROUPS)
                paired = pl.reshape(pl.reinterpret_view(zz, pl.FP8E8M0), [D // 64, 32])
                band = pl.tile.slice(paired, [D // 64, 32], [0, 0], valid_shape=[D // 64, row_tile * 2])
                pl.store(band, [start // 16 * (D // 64), (start % 16) * 2], raw_output)
        if cover_padding:
            # Keep each four-row payload and scale band on the same worker.
            for start in pl.range(block * row_tile, work_rows, pl.tile.get_block_num() * row_tile):
                if start >= tokens:
                    zero_payload = pl.tile.full([row_tile, D], dtype=pl.INT8, value=0)
                    pl.store(pl.reinterpret_view(zero_payload, pl.FP8E4M3FN), [start, 0], output)
                    zero_codes = pl.tile.full([D // 64, 32], dtype=pl.UINT8, value=0)
                    scale_band = pl.set_validshape(zero_codes, D // 64, row_tile * 2)
                    pl.store(pl.reinterpret_view(scale_band, pl.FP8E8M0), [start // 16 * (D // 64), (start % 16) * 2], raw_output)
                elif start + row_tile > tokens:
                    # The active producer already zero-padded the last scale band.
                    for row in pl.range(tokens, start + row_tile):
                        zero_row = pl.tile.full([1, D], dtype=pl.INT8, value=0)
                        pl.store(pl.reinterpret_view(zero_row, pl.FP8E4M3FN), [row, 0], output)
    if outputs == _NORM_COLLAPSED_AND_INV_RMS:
        return inv_rms
    else:
        return output


@pl.jit.inline
def hc_head(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    output: pl.Tensor,
    worker_limit: pl.constexpr,
):
    """Collapse FP32 HC streams with ordered products and sums and BF16 output."""
    tokens = pl.tensor.dim(x_hc, 0)
    x_flat = pl.reshape(x_hc, [tokens, HC_DIM])
    mix_flat = pl.reshape(pre_mix, [1, tokens * HC_MULT])
    workers = pl.max(pl.min((tokens + PRE_T_TILE - 1) // PRE_T_TILE, worker_limit), 1)
    with pl.spmd(workers, name_hint="hc_collapse", allow_early_resolve=True):
        block = pl.tile.get_block_idx()
        for start in pl.range(block * PRE_T_TILE, tokens, pl.tile.get_block_num() * PRE_T_TILE):
            rows = pl.min(PRE_T_TILE, tokens - start)
            mix = pl.load(mix_flat, [0, start * HC_MULT], [1, MIX_PAD], valid_shape=[1, rows * HC_MULT], target_memory=pl.MemorySpace.Vec)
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
                        x0 = pl.reg.load(source, offset=offset, lanes=64)
                        x1 = pl.reg.load(source, offset=D + offset, lanes=64)
                        x2 = pl.reg.load(source, offset=2 * D + offset, lanes=64)
                        x3 = pl.reg.load(source, offset=3 * D + offset, lanes=64)
                        x0 = pl.reg.mul(x0, p0, full)
                        x1 = pl.reg.mul(x1, p1, full)
                        x2 = pl.reg.mul(x2, p2, full)
                        x3 = pl.reg.mul(x3, p3, full)
                        first = pl.reg.add(x0, x1, full)
                        second = pl.reg.add(first, x2, full)
                        value = pl.reg.add(second, x3, full)
                        rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                        _stored = pl.reg.store(collapsed, offset=offset, value=rounded, mask=full)
                collapsed = pl.reshape(collapsed, [1, D])
                pl.store(collapsed, [row, 0], output)
    return output


@pl.jit.inline(auto_scope=False)
def hc_head_norm_mxfp8(x_hc: pl.Tensor, pre_mix: pl.Tensor, norm_weight: pl.Tensor,
                       num_tokens: pl.Scalar[pl.INT32], row_tile: pl.constexpr):
    """Collapse and normalize once before writing the FP8 Q-A/KV input from vector memory."""
    capacity = pl.tensor.dim(x_hc, 0)
    padded_rows = (capacity + row_tile - 1) // row_tile * row_tile
    active = pl.max(0, pl.min(capacity, num_tokens))
    payload = pl.create_tensor([padded_rows, D], dtype=pl.FP8E4M3FN)
    packed = pl.create_tensor([1, padded_rows * (D // 32)], dtype=pl.FP8E8M0)
    pair_matrix = pl.reshape(packed, [padded_rows // 16 * (D // 64), 32])
    tail_tiles = (padded_rows - capacity + 15) // 16
    # Fuse a short first tile or a tail larger than the vector partition.
    if capacity < row_tile or tail_tiles > 2 * pl.system.available_cluster_count():
        _hc_collapse_rows(x_hc, pre_mix, payload, norm_weight, pair_matrix, active, 64, PRE_NORM_T_TILE,
                          outputs=_NORM_MX, cover_padding=True)
    else:
        _hc_collapse_rows(x_hc, pre_mix, payload, norm_weight, pair_matrix, active, 64, PRE_NORM_T_TILE,
                          outputs=_NORM_MX, cover_padding=False)
        if padded_rows > capacity:
            for tail in pl.spmd(tail_tiles, name_hint="qkv_quant_pad"):
                first = capacity + tail * 16
                for row in pl.range(first, pl.min(padded_rows, first + 16)):
                    zero_row = pl.tile.full([1, D], dtype=pl.INT8, value=0)
                    pl.store(pl.reinterpret_view(zero_row, pl.FP8E4M3FN), [row, 0], payload)
                aligned = (capacity + PRE_NORM_T_TILE - 1) // PRE_NORM_T_TILE * PRE_NORM_T_TILE + tail * 16
                for start in pl.range(aligned, pl.min(padded_rows, aligned + 16), PRE_NORM_T_TILE):
                    zero_codes = pl.tile.full([D // 64, 32], dtype=pl.UINT8, value=0)
                    band = pl.set_validshape(zero_codes, D // 64, PRE_NORM_T_TILE * 2)
                    pl.store(pl.reinterpret_view(band, pl.FP8E8M0), [start // 16 * (D // 64), start % 16 * 2], pair_matrix)
    return payload, packed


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
        outputs=_NORM_ONLY, cover_padding=False,
    )


@pl.jit.inline(auto_scope=False)
def prefill_hc_pre(
    hidden: pl.Tensor, incoming_pre: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    normalized: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor,
):
    """Normalize expanded HC streams and compute the shifted HC state."""
    rows = pl.tensor.dim(hidden, 0)
    with pl.spmd(32, name_hint="prefill_hc_residual"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, rows, 32):
            for stream in pl.range(HC_MULT):
                value = hidden[row:row + 1, stream:stream + 1, :]
                rounded = pl.cast(value, pl.BF16, mode="rint")
                residual[row:row + 1, stream:stream + 1, :] = rounded
                hidden[row:row + 1, stream:stream + 1, :] = pl.cast(rounded, pl.FP32)
    hc_head_norm(hidden, incoming_pre, norm_weight, normalized, worker_limit=64)
    inv_rms, partials = hc_project(hidden, function, rms_worker_limit=64)
    pre_flat = pl.reshape(pre_mix, [rows, HC_MULT])
    post_flat = pl.reshape(post_mix, [rows, HC_MULT])
    hc_sinkhorn(inv_rms, partials, scale, base, pre_flat, post_flat, residual_mix)


@pl.jit.inline(auto_scope=False)
def decode_hc_pre(
    hidden: pl.Tensor, incoming_pre: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    residual: pl.Out[pl.Tensor], pre: pl.Out[pl.Tensor],
    post: pl.Out[pl.Tensor], mix: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    """Prepare the first Attention input from an expanded HC stream."""
    rows = pl.tensor.dim(hidden, 0)
    rounded = pl.create_tensor([rows, HC_MULT, D], dtype=pl.FP32)
    workers = pl.min(rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="decode_hc_residual"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, rows, workers):
            for stream in pl.range(HC_MULT):
                value = hidden[row:row + 1, stream:stream + 1, :]
                bf16 = pl.cast(value, pl.BF16, mode="rint")
                residual[row:row + 1, stream:stream + 1, :] = bf16
                rounded[row:row + 1, stream:stream + 1, :] = pl.cast(bf16, pl.FP32)

    flat_pre = pl.reshape(pre, [rows, HC_MULT])
    flat_post = pl.reshape(post, [rows, HC_MULT])
    inv_rms, partials = hc_project(rounded, function, rms_worker_limit=64)
    hc_sinkhorn(inv_rms, partials, scale, base, flat_pre, flat_post, mix)

    hc_head_norm(rounded, incoming_pre, norm_weight, normalized, worker_limit=64)
    _hc_quantize_native(normalized, payload, scales)


@pl.jit.inline(auto_scope=False)
def finish_decode_hc(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor,
    post: pl.Tensor, mix: pl.Tensor, hidden: pl.Out[pl.Tensor],
    pre_mix: pl.Out[pl.Tensor],
):
    """Materialize the final HC residual and retain the shifted mix for the head."""
    hc_post(previous, residual, post, mix, hidden, deps=None, dep_count=0)
    rows = pl.tensor.dim(previous, 0)
    pre_rows = pl.reshape(pre, [rows, HC_MULT])
    workers = pl.min(rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="decode_hc_head_mix"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, rows, workers):
            coeff = pl.load(pre_rows, [row, 0], [1, HC_PAD], valid_shape=[1, HC_MULT])
            pl.store(coeff, [row, 0], pre_mix)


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
        worker_limit, PRE_NORM_STORE_T_TILE, outputs=_NORM_AND_COLLAPSED, cover_padding=False,
    )


@pl.jit.inline(auto_scope=False)
def hc_pre_moe(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, norm_weight: pl.Tensor, output: pl.Tensor,
    collapsed: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], function: pl.Tensor,
    collapse_row_tile: pl.constexpr = PRE_NORM_STORE_T_TILE,
):
    """Collapse HC streams for routing and project their normalized coefficients."""
    tokens = pl.tensor.dim(x_hc, 0)
    active = pl.max(pl.min(pl.cast(num_tokens, pl.INDEX), tokens), 0)
    inv_rms = _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, collapsed, active, 64, collapse_row_tile,
        outputs=_NORM_COLLAPSED_AND_INV_RMS, cover_padding=False,
    )
    partials = hc_linear(x_hc, function, MOE_LINEAR_T_TILE, MOE_LINEAR_K_TILE)
    return inv_rms, partials


@pl.jit.inline
def zero_bf16_padding(x: pl.Tensor, valid_rows: pl.Scalar[pl.INT32]):
    """Zero padding rows beyond the local active token count."""
    tokens = pl.tensor.dim(x, 0)
    if tokens > 0 and valid_rows < tokens:
        for row in pl.spmd(tokens, name_hint="zero_bf16_padding"):
            if row >= valid_rows:
                x[row : row + 1, 0:D] = pl.full([1, D], dtype=pl.BF16, value=0.0)


@pl.jit.inline(auto_scope=False)
def _hc_post_block(
    sublayer: pl.Tensor,
    residual_rows: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix_flat: pl.Tensor,
    output_rows: pl.Tensor,
    block: pl.Scalar[pl.INDEX],
    stream_tile: pl.constexpr,
):
    """Mix a hidden-width tile using register accumulators."""
    pair_block = block // (D // D_TILE)
    t = pair_block // (HC_MULT // stream_tile)
    out_base = (pair_block % (HC_MULT // stream_tile)) * stream_tile
    d0 = (block % (D // D_TILE)) * D_TILE
    row = t * HC_MULT
    x_tile = pl.tile.load(sublayer, [t, d0], [1, D_TILE], target_memory=pl.Mem.Vec)
    x_tile = pl.tile.reshape(x_tile, [D_TILE])
    post = pl.tile.load(post_mix, [t, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
    post = pl.tile.reshape(post, [8])
    mix = pl.tile.load(residual_mix_flat, [t, 0], [1, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec)
    mix = pl.tile.reshape(mix, [HC_MULT * HC_MULT])
    residual = pl.tile.load(residual_rows, [row, d0], [HC_MULT, D_TILE], target_memory=pl.Mem.Vec)
    residual = pl.tile.reshape(residual, [HC_MULT * D_TILE])
    output = pl.tile.create([stream_tile * D_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    # Register loads read input tiles and stores write a separate output tile.
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=64)
        for segment in pl.hardware_loop(D_TILE // 64):
            offset = segment * 64
            x = pl.reg.convert(pl.reg.load(x_tile, offset, lanes=64), dtype=pl.FP32)
            r0_value = pl.reg.load(residual, offset, lanes=64)
            r0 = pl.reg.convert(r0_value, dtype=pl.FP32)
            r1_value = pl.reg.load(residual, D_TILE + offset, lanes=64)
            r1 = pl.reg.convert(r1_value, dtype=pl.FP32)
            r2_value = pl.reg.load(residual, 2 * D_TILE + offset, lanes=64)
            r2 = pl.reg.convert(r2_value, dtype=pl.FP32)
            r3_value = pl.reg.load(residual, 3 * D_TILE + offset, lanes=64)
            r3 = pl.reg.convert(r3_value, dtype=pl.FP32)
            for stream in pl.unroll(stream_tile):
                h = out_base + stream
                c0 = pl.reg.broadcast(pl.reg.load(post, h, lanes=1), lanes=64, dtype=pl.FP32)
                c1 = pl.reg.broadcast(pl.reg.load(mix, h, lanes=1), lanes=64, dtype=pl.FP32)
                c2 = pl.reg.broadcast(pl.reg.load(mix, HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                c3 = pl.reg.broadcast(pl.reg.load(mix, 2 * HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                c4 = pl.reg.broadcast(pl.reg.load(mix, 3 * HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                value = pl.reg.mul(x, c0, mask)
                value = pl.reg.mula(value, r0, c1, mask)
                value = pl.reg.mula(value, r1, c2, mask)
                value = pl.reg.mula(value, r2, c3, mask)
                value = pl.reg.mula(value, r3, c4, mask)
                written = pl.reg.store(output, stream * D_TILE + offset, value)
    output = pl.tile.reshape(output, [stream_tile, D_TILE])
    pl.tile.store(output, [row + out_base, d0], output_rows)
    return output_rows


@pl.jit.inline
def hc_post(
    sublayer: pl.Tensor,
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    output: pl.Tensor,
    deps: pl.Array[2, pl.TASK_ID],
    dep_count: pl.constexpr,
):
    """Mix all four residual streams with optional producer dependencies."""
    t_dim = pl.tensor.dim(sublayer, 0)
    sublayer_rows = pl.reshape(sublayer, [t_dim, D])
    post_rows = pl.reshape(post_mix, [t_dim, HC_MULT])
    residual_rows = pl.reshape(residual, [t_dim * HC_MULT, D])
    residual_mix_flat = pl.reshape(residual_mix, [t_dim, HC_MULT * HC_MULT])
    output_rows = pl.reshape(output, [t_dim * HC_MULT, D])
    total_work = t_dim * (D // D_TILE)
    full_work = total_work // POST_WORKER_TILE * POST_WORKER_TILE
    tail_work = (total_work - full_work) * HC_MULT
    workers = pl.min(total_work * HC_MULT, POST_WORKER_TILE)
    with pl.spmd(workers, name_hint="hc_post", deps=[deps[i] for i in range(dep_count)]):
        worker = pl.tile.get_block_idx()
        if dep_count == 0:
            for block in pl.pipeline(worker, full_work, POST_WORKER_TILE, stage=2):
                _hc_post_block(sublayer_rows, residual_rows, post_rows, residual_mix_flat, output_rows, block, HC_MULT)
        else:
            for block in pl.pipeline(worker, full_work, POST_WORKER_TILE, stage=1):
                _hc_post_block(sublayer_rows, residual_rows, post_rows, residual_mix_flat, output_rows, block, HC_MULT)
        for tail in pl.range(worker, tail_work, POST_WORKER_TILE):
            tail_chunk = full_work + tail // HC_MULT
            tail_stream = (tail_chunk // (D // D_TILE)) * HC_MULT + tail % HC_MULT
            tail_block = tail_stream * (D // D_TILE) + tail_chunk % (D // D_TILE)
            _hc_post_block(sublayer_rows, residual_rows, post_rows, residual_mix_flat, output_rows, tail_block, 1)
    return output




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
    """Mix and retain residual state in FP32 with fused multiply-add."""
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


def golden_decode_attention_hc(tensors, reference_fn, *, swa_outputs=False):
    """Materialize the incoming post, compute the next mixes, and check the BF16 projection."""
    residual = golden_hc_post(
        tensors["previous"], tensors["residual"], tensors["prev_post_mix"].squeeze(-1), tensors["prev_residual_mix"],
    )
    tensors["next_residual"].copy_(residual)
    pre, post, comb = golden_hc_mixes(
        residual, tensors["hc_attn_fn"], tensors["hc_attn_scale"], tensors["hc_attn_base"],
    )
    tensors["next_pre_mix"].copy_(pre.unsqueeze(-1))
    tensors["next_post_mix"].copy_(post.unsqueeze(-1))
    tensors["next_residual_mix"].copy_(comb)
    reference = dict(tensors)
    reference["x_hc"] = residual.float()
    reference["pre_mix"] = tensors["pre_mix"].squeeze(-1)
    reference["output"] = torch.empty_like(reference["x_hc"])
    reference["next_pre_mix"] = torch.empty_like(pre)
    if swa_outputs:
        reference["incoming_pre_mix"] = reference["pre_mix"]
        reference["attention_hidden"] = reference["output"]
        reference["attention_pre_mix"] = reference["next_pre_mix"]
    reference_fn(reference)
    tensors["output"].copy_(reference["attention_output"])


def build_prefill_hc_specs(specs, param_names, seed, *, residual_name="hc_input", pre_mix_name="hc_pre_mix"):
    """Prepare rank-local lazy HC inputs for the standalone prefill entry."""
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


def golden_prefill_hc(tensors, weights):
    """Materialize the incoming post and validate the next rank-local HC state."""
    residual = golden_hc_post(
        tensors["previous"], tensors["residual"], tensors["prev_post_mix"].squeeze(-1),
        tensors["prev_residual_mix"],
    )
    tensors["next_residual"].copy_(residual)
    for rank, rows in enumerate(residual):
        pre, post, mix = golden_hc_mixes(rows, *(tensors[name][rank] for name in weights))
        tensors["next_pre_mix"][rank].copy_(pre.unsqueeze(-1))
        tensors["next_post_mix"][rank].copy_(post.unsqueeze(-1))
        tensors["next_residual_mix"][rank].copy_(mix)
    return residual


def golden_prefill_attention_hc(tensors, reference_fn):
    residual = golden_prefill_hc(tensors, ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"))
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
    collapsed = golden_hc_collapse(tensors["x_hc"], tensors["incoming_pre_mix"])
    tensors["output"][:] = collapsed.to(torch.bfloat16)


def golden_l2_hc_post(tensors):
    """Fill FP32 residual state after fused accumulation."""
    tensors["output"][:] = golden_hc_post(
        tensors["sublayer"], tensors["residual"], tensors["post_mix"], tensors["residual_mix"],
    )


def golden_l2_hc_head(tensors):
    """Fill the expected collapsed stream output."""
    tensors["output"][:] = golden_hc_collapse(tensors["x_hc"], tensors["pre_mix"]).to(torch.bfloat16)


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


@pl.jit
def l2_hc_pre(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    incoming_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    function: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    scale: pl.Tensor[[3], pl.FP32],
    base: pl.Tensor[[MIX_HC], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
) -> None:
    """Validate the shared HcPre computation."""
    x_hc.bind_dynamic(0, T_DYN)
    incoming_pre_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    post_mix.bind_dynamic(0, T_DYN)
    residual_mix.bind_dynamic(0, T_DYN)
    inv_rms, partials = hc_project(x_hc, function, rms_worker_limit=64)
    hc_sinkhorn(inv_rms, partials, scale, base, pre_mix, post_mix, residual_mix)
    hc_head(x_hc, incoming_pre_mix, output, worker_limit=64)


def build_l2_hc_pre_specs(batch: int = 33, sequence: int = 1):
    """Build coefficient and independent incoming-mix fixtures."""
    from golden import TensorSpec

    tokens = batch * sequence
    inputs = make_hc_inputs(tokens, seed=3, case="normal")
    return [
        TensorSpec("x_hc", [tokens, HC_MULT, D], torch.float32, init_value=inputs["x_hc"]),
        TensorSpec("incoming_pre_mix", [tokens, HC_MULT], torch.float32, init_value=inputs["pre_mix"]),
        TensorSpec("function", [MIX_HC, HC_DIM], torch.float32, init_value=inputs["hc_attn_fn"]),
        TensorSpec("scale", [3], torch.float32, init_value=inputs["hc_attn_scale"]),
        TensorSpec("base", [MIX_HC], torch.float32, init_value=inputs["hc_attn_base"]),
        TensorSpec("output", [tokens, D], torch.bfloat16),
        TensorSpec("pre_mix", [tokens, HC_MULT], torch.float32),
        TensorSpec("post_mix", [tokens, HC_MULT], torch.float32),
        TensorSpec("residual_mix", [tokens, HC_MULT, HC_MULT], torch.float32),
    ]


@pl.jit
def l2_hc_post(
    sublayer: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
):
    """Validate HC post mapping and residual mixing."""
    sublayer.bind_dynamic(0, T_DYN)
    residual.bind_dynamic(0, T_DYN)
    post_mix.bind_dynamic(0, T_DYN)
    residual_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    hc_post(sublayer, residual, post_mix, residual_mix, output, deps=None, dep_count=0)
    return output


def build_l2_hc_post_specs(batch: int = 33, sequence: int = 1):
    """Build BF16-valued residual streams and nonsymmetric mixing coefficients."""
    from golden import TensorSpec

    tokens = batch * sequence
    generator = torch.Generator().manual_seed(7)

    def init_sublayer():
        return torch.randn(tokens, D, generator=generator).bfloat16()

    def init_residual():
        return torch.randn(tokens, HC_MULT, D, generator=generator)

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
        TensorSpec("residual", [tokens, HC_MULT, D], torch.float32, init_value=init_residual),
        TensorSpec("post_mix", [tokens, HC_MULT], torch.float32, init_value=init_post_mix),
        TensorSpec("residual_mix", [tokens, HC_MULT, HC_MULT], torch.float32, init_value=init_residual_mix),
        TensorSpec("output", [tokens, HC_MULT, D], torch.float32),
    ]


@pl.jit
def l2_hc_head(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
):
    """Validate the final HC stream collapse."""
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    hc_head(x_hc, pre_mix, output, worker_limit=64)
    return output


def build_l2_hc_head_specs(batch: int = 33, sequence: int = 1):
    """Build deterministic inputs and output for stream-collapse validation."""
    from golden import TensorSpec

    tokens = batch * sequence
    generator = torch.Generator().manual_seed(3)

    def init_x_hc():
        return torch.randn(tokens, HC_MULT, D, generator=generator)

    def init_pre_mix():
        return torch.rand(tokens, HC_MULT, generator=generator)

    return [
        TensorSpec("x_hc", [tokens, HC_MULT, D], torch.float32, init_value=init_x_hc),
        TensorSpec("pre_mix", [tokens, HC_MULT], torch.float32, init_value=init_pre_mix),
        TensorSpec("output", [tokens, D], torch.bfloat16),
    ]


if __name__ == "__main__":
    import argparse

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 HC pre, post, and head validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--sequence", type=int, default=None)
    parser.add_argument("--op", choices=["pre", "post", "head", "all"], default="all")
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
        ("pre", l2_hc_pre, build_l2_hc_pre_specs, golden_l2_hc_pre),
        ("post", l2_hc_post, build_l2_hc_post_specs, golden_l2_hc_post),
        ("head", l2_hc_head, build_l2_hc_head_specs, golden_l2_hc_head),
    ]
    failures = []
    for name, fn, build_specs, golden_fn in cases:
        if args.op != "all" and args.op != name:
            continue
        print(f"[HC] {name}", flush=True)
        if name == "pre":
            compare_fn = {
                "pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            }
            compare_fn["output"] = ratio_allclose(atol=1e-4, rtol=1.0 / 128)
        elif name == "post":
            compare_fn = {"output": ratio_allclose(atol=1e-6, rtol=1e-5)}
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
