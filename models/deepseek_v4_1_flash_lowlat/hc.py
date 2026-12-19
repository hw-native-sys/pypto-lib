# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 HC coefficient generation, stream collapse, residual expansion, and final collapse."""

from __future__ import annotations

import pypto.language as pl
import torch
import torch.nn.functional as F

from .config import FLASH as M
from .config import HAS_CLUSTER_LEASE, MOE_TOKENS, T_PAD
from .rmsnorm import _rms_norm_rows, golden_rms_norm

# model config
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
HC_DIM_INV = 1.0 / HC_DIM
HC_SINKHORN_ITER = M.hc_sinkhorn_iters
HC_EPS = M.hc_eps
NORM_EPS = M.rms_norm_eps
ZERO_INV_RMS = NORM_EPS**-0.5

# tiling
MIX_PAD = 32
T_TILE = 8
LINEAR_T_TILE = 16
HF32_LINEAR_T_TILE = LINEAR_T_TILE
HF32_LINEAR_K_L1_TILE = 512
HF32_LINEAR_K_L0_TILE = 256
SINKHORN_T_TILE = 6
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
PRE_NORM_STORE_T_TILE = 2
HC_COL_TILE = 256
HC_PARTIAL_STRIDE = 16
HC_PARTIAL_ROW = D // HC_COL_TILE * HC_PARTIAL_STRIDE
HC_STRIPS_FP32 = float(D // HC_COL_TILE)


@pl.jit.inline(auto_scope=False)
def hc_sinkhorn_rows(
    inv_rms: pl.Tensor, partials: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, comb_flat: pl.Tensor,
    start: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
):
    """Normalize up to six projected HC coefficient rows."""
    padded_rows = pl.tensor.dim(inv_rms, 0)
    inverse_flat = pl.tensor.view(inv_rms, [1, padded_rows], layout=pl.ND)
    scale_flat = pl.tensor.view(scale, [1, 3], layout=pl.ND)
    bias_flat = pl.tensor.view(base, [1, MIX_HC], layout=pl.ND)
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


@pl.jit.inline
def hc_sinkhorn(
    inv_rms: pl.Tensor, partials: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
):
    """Normalize six HC matrices per worker, keeping all four rows in registers."""
    tokens = pl.tensor.dim(pre_mix, 0)
    comb_flat = pl.reshape(residual_mix, [tokens, HC_MULT * HC_MULT])
    blocks = (tokens + SINKHORN_T_TILE - 1) // SINKHORN_T_TILE
    workers = pl.min(blocks, SINKHORN_WORKER_TILE)
    with pl.spmd(workers, name_hint="mhc_sinkhorn", allow_early_resolve=True) as ready:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, blocks, workers):
            start = block * SINKHORN_T_TILE
            rows = pl.min(SINKHORN_T_TILE, tokens - start)
            hc_sinkhorn_rows(inv_rms, partials, scale, base, pre_mix, post_mix, comb_flat, start, rows)
    return ready


@pl.jit.inline
def hc_rms(x_hc: pl.Tensor, inv_rms: pl.Tensor, rms_worker_limit: pl.constexpr):
    """Compute FP32 inverse RMS across the residual streams."""
    t_dim = pl.tensor.dim(x_hc, 0)
    x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])

    rms_blocks = (t_dim + T_TILE - 1) // T_TILE
    rms_workers = pl.max(pl.min(rms_blocks, rms_worker_limit), 1)
    for worker in pl.spmd(rms_workers, name_hint="hc_rms", allow_early_resolve=True):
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

    return inv_rms


@pl.jit.inline
def _hc_linear_body(
    x_flat: pl.Tensor, function: pl.Tensor, mixes_partials: pl.Tensor,
    t_dim: pl.Scalar[pl.INDEX], t_linear: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr, k_tile: pl.constexpr, tasks: pl.Scalar[pl.INDEX],
):
    worker = pl.tile.get_block_idx()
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
    with pl.spmd(workers, name_hint="hc_linear", allow_early_resolve=True):
        _hc_linear_body(x_flat, function, mixes_partials, t_dim, t_linear, row_tile, k_tile, tasks)
    return mixes_partials



if HAS_CLUSTER_LEASE:
    @pl.jit.inline
    def hc_linear_ffn_partition(
        x_hc: pl.Tensor, function: pl.Tensor, row_tile: pl.constexpr,
        k_tile: pl.constexpr, partition: pl.Scalar[pl.BOOL],
    ):
        """Project HC coefficients in FP32 split-K tiles."""
        t_dim = pl.tensor.dim(x_hc, 0)
        t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
        x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])
        mixes_partials = pl.create_tensor([LINEAR_OK * t_linear, MIX_PAD], dtype=pl.FP32)
        tasks = ((t_dim + row_tile - 1) // row_tile) * LINEAR_OK
        workers = pl.min(tasks, pl.system.available_cluster_count())
        with pl.spmd(workers, name_hint="hc_linear", allow_early_resolve=True) as hc_tid:
            _hc_linear_body(x_flat, function, mixes_partials, t_dim, t_linear, row_tile, k_tile, tasks)
        if partition:
            # Gate uses clusters 0-11 and Shared uses 16-31.
            pl.system.set_task_cluster_pin(hc_tid, 12)
        return mixes_partials

    @pl.jit.inline
    def hc_linear_pinned(
        x_hc: pl.Tensor, function: pl.Tensor, row_tile: pl.constexpr,
        k_tile: pl.constexpr, cluster_base: pl.constexpr,
    ):
        """Project HC coefficients with cluster pinning on 32-cluster devices."""
        t_dim = pl.tensor.dim(x_hc, 0)
        t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
        x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])
        mixes_partials = pl.create_tensor([LINEAR_OK * t_linear, MIX_PAD], dtype=pl.FP32)
        tasks = ((t_dim + row_tile - 1) // row_tile) * LINEAR_OK
        clusters = pl.system.available_cluster_count()
        workers = pl.min(tasks, clusters)
        with pl.spmd(workers, name_hint="hc_linear", allow_early_resolve=True) as hc_tid:
            _hc_linear_body(x_flat, function, mixes_partials, t_dim, t_linear, row_tile, k_tile, tasks)
        if clusters >= 32:
            pl.system.set_task_cluster_pin(hc_tid, cluster_base)
        return mixes_partials
else:
    @pl.jit.inline
    def hc_linear_ffn_partition(
        x_hc: pl.Tensor, function: pl.Tensor, row_tile: pl.constexpr,
        k_tile: pl.constexpr, partition: pl.Scalar[pl.BOOL],
    ):
        """Project HC coefficients in FP32 split-K tiles."""
        return hc_linear(x_hc, function, row_tile, k_tile)

    @pl.jit.inline
    def hc_linear_pinned(
        x_hc: pl.Tensor, function: pl.Tensor, row_tile: pl.constexpr,
        k_tile: pl.constexpr, cluster_base: pl.constexpr,
    ):
        """Project HC coefficients in FP32 split-K tiles."""
        return hc_linear(x_hc, function, row_tile, k_tile)


@pl.jit.inline
def hc_linear_after(
    x_hc: pl.Tensor, function: pl.Tensor, row_tile: pl.constexpr,
    k_tile: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
):
    """Project HC coefficients after an explicit dependency task completes."""
    t_dim = pl.tensor.dim(x_hc, 0)
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])
    mixes_partials = pl.create_tensor([LINEAR_OK * t_linear, MIX_PAD], dtype=pl.FP32)
    tasks = ((t_dim + row_tile - 1) // row_tile) * LINEAR_OK
    workers = pl.min(tasks, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="hc_linear", allow_early_resolve=True, deps=[ready]):
        _hc_linear_body(x_flat, function, mixes_partials, t_dim, t_linear, row_tile, k_tile, tasks)
    return mixes_partials


_NORM_ONLY = 1
_NORM_AND_COLLAPSED = 2
_NORM_AND_INV_RMS = 3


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
    outputs: pl.constexpr, active_only: pl.constexpr,
    head_indices: pl.Tensor = None, pad_head: pl.constexpr = False,
):
    """Normalize the BF16 collapse and optionally emit the raw collapse and the FP32 input inverse RMS."""
    tokens = pl.tensor.dim(x_hc, 0)
    if outputs == _NORM_AND_INV_RMS:
        padded = (tokens + LINEAR_T_TILE - 1) // LINEAR_T_TILE * LINEAR_T_TILE
        inv_rms = raw_output
        inverse_flat = pl.reshape(inv_rms, [1, padded])
    x_flat = pl.reshape(x_hc, [tokens, HC_DIM])
    mix_flat = pl.reshape(pre_mix, [1, tokens * HC_MULT])
    work_rows = tokens
    if active_only:
        work_rows = active_rows
    work_blocks = pl.max(pl.min((work_rows + row_tile - 1) // row_tile, worker_limit), 1)
    launch_blocks = work_blocks
    if pad_head:
        launch_blocks = work_blocks + pl.tensor.dim(output, 0) - work_rows
    with pl.spmd(
        launch_blocks,
        name_hint="hc_collapse_norm",
        allow_early_resolve=True,
    ):
        block = pl.tile.get_block_idx()
        block_stride = pl.tile.get_block_num()
        if pad_head:
            block_stride = work_blocks
        if not pad_head or block < work_blocks:
            gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
            for start in pl.range(block * row_tile, work_rows, block_stride * row_tile):
                rows = pl.min(row_tile, work_rows - start)
                mix = pl.load(
                    mix_flat, [0, start * HC_MULT], [1, MIX_PAD],
                    valid_shape=[1, rows * HC_MULT], target_memory=pl.MemorySpace.Vec,
                )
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
                            if outputs == _NORM_AND_INV_RMS:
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
                        if outputs == _NORM_AND_INV_RMS:
                            total = pl.reg.reduce_sum(square_sum, full, reassoc=True)
                            total = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
                            mean = pl.reg.muls(total, HC_DIM_INV, full)
                            variance = pl.reg.adds(mean, NORM_EPS, full)
                            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                            inverse = pl.reg.sqrt(pl.reg.div(one, variance, full), full)
                            _rms_written = pl.reg.store(rms_row, 0, inverse, full)
                    if outputs == _NORM_AND_INV_RMS:
                        inverse_tile = pl.reshape(rms_row, [1, 64])
                        pl.store(pl.set_validshape(inverse_tile, 1, 1), [row, 0], inv_rms)
                    collapsed = pl.reshape(collapsed, [1, D])
                    if outputs == _NORM_AND_COLLAPSED:
                        pl.store(collapsed, [row, 0], raw_output)
                    selected = row < active_rows
                    if pad_head:
                        selected = selected and pl.read(head_indices, [row]) == row
                    if selected:
                        normalized_flat = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
                        normalized = pl.reshape(normalized_flat, [1, D])
                    else:
                        normalized = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                    pl.store(normalized, [row, 0], output)
            if outputs == _NORM_AND_INV_RMS:
                # Decode initializes the residual tail to zero. Sinkhorn reads its inverse RMS.
                if active_only and block == 0 and active_rows < tokens:
                    tail = pl.tile.full([1, T_PAD], dtype=pl.FP32, value=ZERO_INV_RMS)
                    pl.store(pl.set_validshape(tail, 1, tokens - active_rows), [0, active_rows], inverse_flat)
        else:
            row = work_rows + block - work_blocks
            zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
            pl.store(zero, [row, 0], output)
    if outputs == _NORM_AND_INV_RMS:
        return inv_rms
    else:
        return output


@pl.jit.inline(auto_scope=False)
def hc_head_norm(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    worker_limit: pl.constexpr,
):
    """Collapse and normalize the active HC rows."""
    active_rows = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), pl.tensor.dim(x_hc, 0)))
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, output, active_rows, worker_limit, 1,
        outputs=_NORM_ONLY, active_only=True,
        head_indices=output, pad_head=False,
    )


@pl.jit.inline(auto_scope=False)
def hc_head_norm_padded(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    worker_limit: pl.constexpr, head_indices: pl.Tensor,
):
    """Collapse and normalize the active HC rows."""
    active_rows = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), pl.tensor.dim(x_hc, 0)))
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, output, active_rows, worker_limit, 1,
        outputs=_NORM_ONLY, active_only=True,
        head_indices=head_indices, pad_head=True,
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
        worker_limit, PRE_NORM_STORE_T_TILE, outputs=_NORM_AND_COLLAPSED, active_only=False,
        head_indices=output, pad_head=False,
    )


@pl.jit.inline(auto_scope=False)
def hc_head_norm_store_padded(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor,
    output: pl.Tensor,
    collapsed: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    worker_limit: pl.constexpr, head_indices: pl.Tensor,
):
    """Collapse all rows, normalize active rows, and zero normalized padding."""
    tokens = pl.tensor.dim(x_hc, 0)
    active_rows = pl.max(pl.min(pl.cast(num_tokens, pl.INDEX), tokens), 0)
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, collapsed, active_rows,
        worker_limit, PRE_NORM_STORE_T_TILE, outputs=_NORM_AND_COLLAPSED, active_only=False,
        head_indices=head_indices, pad_head=True,
    )


@pl.jit.inline(auto_scope=False)
def hc_moe_norm(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, norm_weight: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    output: pl.Tensor, inv_rms: pl.Tensor, active_only: pl.constexpr,
):
    """Store normalized router inputs and return the residual inverse RMS for Sinkhorn."""
    active = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), T_PAD))
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, inv_rms, active, 64, 1,
        outputs=_NORM_AND_INV_RMS, active_only=active_only, head_indices=output, pad_head=False,
    )


@pl.jit.inline
def clear_hc_padding(output: pl.Tensor, rows: pl.constexpr):
    """Initialize the persistent attention scratch rows skipped by the mesh."""
    flat = pl.reshape(output, [T_PAD * HC_MULT, D])
    for block in pl.spmd((T_PAD - rows) * HC_MULT, name_hint="clear_hc_padding"):
        zero = pl.tile.full([1, D], dtype=pl.FP32, value=0.0)
        pl.store(zero, [rows * HC_MULT + block, 0], flat)


@pl.jit.inline(auto_scope=False)
def hc_post_tile_collapse(
    x_tile: pl.Tile[[tile_rows, width], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    local_row: pl.Scalar[pl.INDEX],
    residual_rows: pl.Tensor, post_mix: pl.Tensor, residual_mix_flat: pl.Tensor,
    pre_mix: pl.Tensor, collapsed: pl.Tensor, sq_partials: pl.Tensor, collapse: pl.constexpr,
    output_rows: pl.Tensor, t: pl.Scalar[pl.INDEX], d0: pl.Scalar[pl.INDEX], tile_rows: pl.constexpr, width: pl.constexpr,
    draft_hidden: pl.Tensor = None, draft_column: pl.Scalar[pl.INDEX] = 0,
    draft_rows: pl.Scalar[pl.INDEX] = 0, emit_draft: pl.constexpr = False,
):
    """Mix one row of the reduced BF16 tile into all four FP32 residual streams."""
    x_flat = pl.reshape(x_tile, [tile_rows * width])
    row = t * HC_MULT
    post = pl.tile.load(post_mix, [t, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
    post_flat = pl.tile.reshape(pl.set_validshape(post, 1, 8), [8])
    mix = pl.tile.load(residual_mix_flat, [t, 0], [1, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec)
    mix_flat = pl.tile.reshape(mix, [HC_MULT * HC_MULT])
    residual = pl.tile.load(residual_rows, [row, d0], [HC_MULT, width], target_memory=pl.Mem.Vec)
    residual_flat = pl.tile.reshape(residual, [HC_MULT * width])
    if collapse:
        pre = pl.load(pre_mix, [t, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
        pre_flat = pl.reshape(pl.set_validshape(pre, 1, 8), [8])
    else:
        pre_flat = post_flat
    return hc_post_preloaded_collapse(
        x_flat, residual_flat, post_flat, mix_flat, pre_flat,
        local_row, 0, collapsed, sq_partials, collapse,
        output_rows, t, d0, tile_rows, 1, width,
        draft_hidden, draft_column, draft_rows, emit_draft,
    )



@pl.jit.inline(auto_scope=False)
def hc_post_preloaded_collapse(
    x_flat: pl.Tile[[tile_rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    residual_flat: pl.Tile[[panel_rows * HC_MULT * width], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    post_flat: pl.Tile[[panel_rows * 8], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    mix_flat: pl.Tile[[panel_rows * HC_MULT * HC_MULT], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    pre_flat: pl.Tile[[panel_rows * 8], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    local_row: pl.Scalar[pl.INDEX], panel_row: pl.Scalar[pl.INDEX],
    collapsed: pl.Tensor, sq_partials: pl.Tensor, collapse: pl.constexpr,
    output_rows: pl.Tensor, t: pl.Scalar[pl.INDEX], d0: pl.Scalar[pl.INDEX],
    tile_rows: pl.constexpr, panel_rows: pl.constexpr, width: pl.constexpr,
    draft_hidden: pl.Tensor = None, draft_column: pl.Scalar[pl.INDEX] = 0,
    draft_rows: pl.Scalar[pl.INDEX] = 0, emit_draft: pl.constexpr = False,
):
    """Mix one reduced BF16 row into preloaded FP32 residual streams and store."""
    row = t * HC_MULT
    output = pl.tile.create([HC_MULT * width], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if collapse:
        rounded_tile = pl.create_tile([width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        partial_tile = pl.tile.full([HC_PARTIAL_STRIDE], dtype=pl.FP32, value=0.0)
        partial_tile = pl.tile.move(partial_tile, target_memory=pl.Mem.Vec)
    res_base = panel_row * HC_MULT * width
    post_base = panel_row * 8
    mix_base = panel_row * (HC_MULT * HC_MULT)
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=64)
        if collapse:
            col_sq = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            hc_sq = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for segment in pl.hardware_loop(width // 64):
            offset = segment * 64
            x = pl.reg.convert(pl.reg.load(x_flat, local_row * width + offset, lanes=64), dtype=pl.FP32)
            r0 = pl.reg.load(residual_flat, res_base + offset, lanes=64)
            r1 = pl.reg.load(residual_flat, res_base + width + offset, lanes=64)
            r2 = pl.reg.load(residual_flat, res_base + 2 * width + offset, lanes=64)
            r3 = pl.reg.load(residual_flat, res_base + 3 * width + offset, lanes=64)
            if collapse:
                combined = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for stream in pl.unroll(HC_MULT):
                h = stream
                c0 = pl.reg.broadcast(pl.reg.load(post_flat, post_base + h, lanes=1), lanes=64, dtype=pl.FP32)
                c1 = pl.reg.broadcast(pl.reg.load(mix_flat, mix_base + h, lanes=1), lanes=64, dtype=pl.FP32)
                c2 = pl.reg.broadcast(pl.reg.load(mix_flat, mix_base + HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                c3 = pl.reg.broadcast(pl.reg.load(mix_flat, mix_base + 2 * HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                c4 = pl.reg.broadcast(pl.reg.load(mix_flat, mix_base + 3 * HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                value = pl.reg.mul(x, c0, mask)
                value = pl.reg.mula(value, r0, c1, mask)
                value = pl.reg.mula(value, r1, c2, mask)
                value = pl.reg.mula(value, r2, c3, mask)
                value = pl.reg.mula(value, r3, c4, mask)
                _written = pl.reg.store(output, stream * width + offset, value)
                if collapse:
                    coefficient = pl.reg.broadcast(pl.reg.load(pre_flat, post_base + h, lanes=1), lanes=64, dtype=pl.FP32)
                    combined = pl.reg.add(combined, pl.reg.mul(value, coefficient, mask), mask)
                    hc_sq = pl.reg.add(hc_sq, pl.reg.mul(value, value, mask), mask)
            if collapse:
                rounded = pl.reg.convert(combined, dtype=pl.BF16, rounding="R", saturate=False)
                _collapsed = pl.reg.store(rounded_tile, offset, rounded, mask)
                widened = pl.reg.convert(rounded, dtype=pl.FP32)
                col_sq = pl.reg.add(col_sq, pl.reg.mul(widened, widened, mask), mask)
        if collapse:
            _col_sum = pl.reg.store(partial_tile, 0, pl.reg.reduce_sum(col_sq, mask, reassoc=True))
            _hc_sum = pl.reg.store(partial_tile, 1, pl.reg.reduce_sum(hc_sq, mask, reassoc=True))
    if collapse:
        pl.store(pl.reshape(rounded_tile, [1, width]), [t, d0], collapsed)
        line = pl.reshape(partial_tile, [1, 1, HC_PARTIAL_STRIDE])
        pl.store(line, [t, d0 // width, 0], sq_partials)
    output = pl.tile.reshape(output, [HC_MULT, width])
    pl.tile.store(output, [row, d0], output_rows)
    if emit_draft:
        if t < draft_rows:
            mean = pl.mul(pl.col_sum(output), 1.0 / HC_MULT)
            pl.store(pl.cast(mean, pl.BF16, mode="rint"), [t, draft_column + d0], draft_hidden)
    return output_rows


@pl.jit.inline(auto_scope=False)
def hc_norm_quant_from_collapsed(
    collapsed: pl.Tensor, sq_partials: pl.Tensor, norm_weight: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    x_norm: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, hc_inv_rms: pl.Tensor,
    write_bf16: pl.constexpr, emit_hc_inv_rms: pl.constexpr,
):
    return hc_norm_quant_with_gate_counter(
        collapsed, sq_partials, norm_weight, num_tokens, x_norm, payload, scales, hc_inv_rms,
        write_bf16, emit_hc_inv_rms, False, x_norm,
    )


@pl.jit.inline(auto_scope=False)
def hc_norm_quant_with_gate_counter(
    collapsed: pl.Tensor, sq_partials: pl.Tensor, norm_weight: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    x_norm: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, hc_inv_rms: pl.Tensor,
    write_bf16: pl.constexpr, emit_hc_inv_rms: pl.constexpr,
    init_gate_counter: pl.constexpr, gate_counter: pl.Tensor,
):
    strips = D // HC_COL_TILE
    partial_rows = pl.reshape(sq_partials, [T_PAD, HC_PARTIAL_ROW])
    active = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), T_PAD))
    for block in pl.spmd(strips, name_hint="hc_norm_quant", allow_early_resolve=True):
        d0 = block * HC_COL_TILE
        source = pl.load(collapsed, [0, d0], [T_PAD, HC_COL_TILE], valid_shape=[active, HC_COL_TILE], target_memory=pl.Mem.Vec)
        source = pl.reshape(pl.set_validshape(source, T_PAD, HC_COL_TILE), [T_PAD * HC_COL_TILE])
        sums = pl.load(partial_rows, [0, 0], [T_PAD, HC_PARTIAL_ROW], valid_shape=[active, HC_PARTIAL_ROW], target_memory=pl.Mem.Vec)
        sums = pl.reshape(pl.set_validshape(sums, T_PAD, HC_PARTIAL_ROW), [T_PAD * HC_PARTIAL_ROW])
        gamma = pl.load(norm_weight, [d0], [HC_COL_TILE], target_memory=pl.Mem.Vec)
        normalized = pl.tile.full([T_PAD * HC_COL_TILE], dtype=pl.BF16, value=0.0)
        normalized = pl.tile.move(normalized, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=64)
            used = pl.reg.active_mask(strips, lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            offsets = pl.reg.muls(lane, HC_PARTIAL_STRIDE, mask)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            strip_count = pl.reg.broadcast(HC_STRIPS_FP32, lanes=64, dtype=pl.FP32)
            largest = pl.reg.broadcast(3.4028234663852886e38, lanes=64, dtype=pl.FP32)
            for row in pl.hardware_loop(active):
                indices = pl.reg.adds(offsets, pl.cast(row * HC_PARTIAL_ROW, pl.UINT32), used)
                values = pl.reg.gather(sums, indices, used)
                # Sum the nonnegative differences from the smallest strip in FP32.
                minimum = pl.reg.broadcast(pl.reg.reduce_min(values, used), lanes=64, dtype=pl.FP32)
                origin = pl.reg.minimum(minimum, largest, mask)
                delta = pl.reg.sub(values, origin, used)
                delta_sum = pl.reg.reduce_sum(delta, used, reassoc=True)
                remainder = pl.reg.broadcast(delta_sum, lanes=64, dtype=pl.FP32)
                total = pl.reg.mula(remainder, origin, strip_count, mask)
                variance = pl.reg.adds(pl.reg.muls(total, 1.0 / D, mask), NORM_EPS, mask)
                inverse = pl.reg.sqrt(pl.reg.div(one, variance, mask), mask)
                for chunk in pl.unroll(HC_COL_TILE // 64):
                    offset = row * HC_COL_TILE + chunk * 64
                    value = pl.reg.convert(pl.reg.load(source, offset, lanes=64), dtype=pl.FP32)
                    gain = pl.reg.convert(pl.reg.load(gamma, chunk * 64, lanes=64), dtype=pl.FP32)
                    scaled = pl.reg.mul(pl.reg.mul(value, inverse, mask), gain, mask)
                    rounded = pl.reg.convert(scaled, dtype=pl.BF16, rounding="R", saturate=False)
                    _normalized = pl.reg.store(normalized, offset, rounded, mask)
        tile = pl.reshape(normalized, [T_PAD, HC_COL_TILE])
        if write_bf16:
            pl.store(tile, [0, d0], x_norm)
        data, scale = pl.quant_mx(tile, group_axis=1, quant_scale_alg="ocp")
        pl.store(data, [0, d0], payload)
        pl.store(pl.reshape(scale, [1, HC_COL_TILE // 2]), [0, d0 // 2], scales)
        if init_gate_counter:
            if block == 0:
                pl.store(pl.tile.full([1, 16], dtype=pl.INT32, value=0), [0, 0], gate_counter)
        if emit_hc_inv_rms:
            if block == 0:
                inverse_rows = pl.tile.full([T_PAD], dtype=pl.FP32, value=ZERO_INV_RMS)
                inverse_rows = pl.tile.move(inverse_rows, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    hc_used = pl.reg.active_mask(strips, lanes=64)
                    hc_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    hc_offsets = pl.reg.muls(hc_lane, HC_PARTIAL_STRIDE, hc_used)
                    full = pl.reg.full_mask(lanes=64)
                    hc_one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                    for t in pl.hardware_loop(active):
                        hc_indices = pl.reg.adds(hc_offsets, pl.cast(t * HC_PARTIAL_ROW + 1, pl.UINT32), hc_used)
                        squares = pl.reg.gather(sums, hc_indices, hc_used)
                        hc_total = pl.reg.broadcast(pl.reg.reduce_sum(squares, hc_used, reassoc=True), lanes=64, dtype=pl.FP32)
                        hc_variance = pl.reg.adds(pl.reg.muls(hc_total, HC_DIM_INV, full), NORM_EPS, full)
                        hc_inverse = pl.reg.sqrt(pl.reg.div(hc_one, hc_variance, full), full)
                        _inverse = pl.reg.store(inverse_rows, t, pl.reg.reduce_max(hc_inverse, full))
                pl.store(pl.reshape(inverse_rows, [T_PAD, 1]), [0, 0], hc_inv_rms)
    return payload, scales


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
