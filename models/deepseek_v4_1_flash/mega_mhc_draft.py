# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Single-SPMD PyPTO draft for V4.1 MegaMHC."""

import pypto.language as pl

from hc import (
    D, HC_DIM, HC_DIM_INV, HC_EPS, HC_MULT, HC_PAD, HC_SINKHORN_ITER,
    HF32_LINEAR_K_L1_TILE, MIX_HC, MIX_PAD, NORM_EPS, SINKHORN_T_TILE,
)


MHC_PROJECT_T_TILE = 16
MHC_PROJECT_WIDE_T_TILE = 32
MHC_PROJECT_K_TILE = 128
MHC_PROJECT_SPLITS = 8
HC_MX_SCALE_GROUPS = D // 32


@pl.jit.inline(auto_scope=False)
def _hc_sinkhorn_tile(
    inverse_flat: pl.Tensor, partials: pl.Tensor, scale_flat: pl.Tensor, bias_flat: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, comb_flat: pl.Tensor,
    start: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], padded_rows: pl.Scalar[pl.INDEX], splits: pl.constexpr,
):
    """Convert split-K projections into the pre, post and residual coefficients."""
    p0 = pl.load(partials, [start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
    p1 = pl.load(partials, [padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
    p2 = pl.load(partials, [2 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
    p3 = pl.load(partials, [3 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
    if splits == 8:
        p4 = pl.load(partials, [4 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.Mem.Vec)
        p0 = pl.add(p0, p4)
        p5 = pl.load(partials, [5 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.Mem.Vec)
        p1 = pl.add(p1, p5)
        p6 = pl.load(partials, [6 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.Mem.Vec)
        p2 = pl.add(p2, p6)
        p7 = pl.load(partials, [7 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.Mem.Vec)
        p3 = pl.add(p3, p7)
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


@pl.jit.inline(auto_scope=False)
def _mega_mhc_barrier():
    """Publish GM tiles between the phases of a full-cluster MIX task."""
    pl.system.cacheinvalid()
    pl.system.fence()
    pl.system.syncall(core_type=pl.KernelType.MIX)
    pl.system.cacheinvalid()


@pl.jit.inline(auto_scope=False)
def _mega_mhc_post_row(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    expanded: pl.Tensor, collapsed: pl.Tensor, inverse: pl.Tensor, norm_inverse: pl.Tensor,
    next_residual: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
):
    """Reconstruct the four residual streams and collapse the current input."""
    prior = pl.reshape(pl.load(previous, [row, 0], [1, D], target_memory=pl.Mem.Vec), [D])
    source = pl.load(residual, [row, 0], [1, HC_DIM], target_memory=pl.Mem.Vec)
    source = pl.reshape(source, [HC_DIM])
    pre = pl.load(pre, [row, 0], [1, HC_PAD], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
    pre = pl.reshape(pre, [HC_PAD])
    post = pl.load(post, [row, 0], [1, HC_PAD], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
    post = pl.reshape(post, [HC_PAD])
    comb = pl.load(comb, [row, 0], [1, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec)
    comb = pl.reshape(comb, [HC_MULT * HC_MULT])
    residual_fp32 = pl.create_tile([HC_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    residual_bf16 = pl.create_tile([HC_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    collapsed_bf16 = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    inverse_tile = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    norm_inverse_tile = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        square_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        norm_square_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for chunk in pl.hardware_loop(D // 64):
            offset = chunk * 64
            x = pl.reg.convert(pl.reg.load(prior, offset, lanes=64), dtype=pl.FP32)
            r0 = pl.reg.convert(pl.reg.load(source, offset, lanes=64), dtype=pl.FP32)
            r1 = pl.reg.convert(pl.reg.load(source, D + offset, lanes=64), dtype=pl.FP32)
            r2 = pl.reg.convert(pl.reg.load(source, 2 * D + offset, lanes=64), dtype=pl.FP32)
            r3 = pl.reg.convert(pl.reg.load(source, 3 * D + offset, lanes=64), dtype=pl.FP32)
            accum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for stream in pl.unroll(HC_MULT):
                c0 = pl.reg.broadcast(pl.reg.load(post, stream, lanes=1), lanes=64, dtype=pl.FP32)
                c1 = pl.reg.broadcast(pl.reg.load(comb, stream, lanes=1), lanes=64, dtype=pl.FP32)
                c2 = pl.reg.broadcast(pl.reg.load(comb, HC_MULT + stream, lanes=1), lanes=64, dtype=pl.FP32)
                c3 = pl.reg.broadcast(pl.reg.load(comb, 2 * HC_MULT + stream, lanes=1), lanes=64, dtype=pl.FP32)
                c4 = pl.reg.broadcast(pl.reg.load(comb, 3 * HC_MULT + stream, lanes=1), lanes=64, dtype=pl.FP32)
                value = pl.reg.mul(x, c0, full)
                value = pl.reg.mula(value, r0, c1, full)
                value = pl.reg.mula(value, r1, c2, full)
                value = pl.reg.mula(value, r2, c3, full)
                value = pl.reg.mula(value, r3, c4, full)
                rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                wide = pl.reg.convert(rounded, dtype=pl.FP32)
                dest = stream * D + offset
                _stored_bf16 = pl.reg.store(residual_bf16, dest, rounded)
                _stored_fp32 = pl.reg.store(residual_fp32, dest, wide, full)
                square_sum = pl.reg.mula(square_sum, wide, wide, full)
                c = pl.reg.broadcast(pl.reg.load(pre, stream, lanes=1), lanes=64, dtype=pl.FP32)
                if stream == 0:
                    accum = pl.reg.mul(wide, c, full)
                else:
                    accum = pl.reg.mula(accum, wide, c, full)
            rounded = pl.reg.convert(accum, dtype=pl.BF16, rounding="R", saturate=False)
            _collapsed = pl.reg.store(collapsed_bf16, offset, rounded)
            rounded_fp32 = pl.reg.convert(rounded, dtype=pl.FP32)
            norm_square_sum = pl.reg.mula(norm_square_sum, rounded_fp32, rounded_fp32, full)
        total = pl.reg.reduce_sum(square_sum, full, reassoc=True)
        total = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
        mean = pl.reg.muls(total, HC_DIM_INV, full)
        variance = pl.reg.adds(mean, NORM_EPS, full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        inv = pl.reg.sqrt(pl.reg.div(one, variance, full), full)
        _inverse = pl.reg.store(inverse_tile, 0, inv, full)
        norm_total = pl.reg.reduce_sum(norm_square_sum, full, reassoc=True)
        norm_total = pl.reg.broadcast(norm_total, lanes=64, dtype=pl.FP32)
        norm_mean = pl.reg.muls(norm_total, 1.0 / D, full)
        norm_variance = pl.reg.adds(norm_mean, NORM_EPS, full)
        norm_rsqrt = pl.reg.sqrt(pl.reg.div(one, norm_variance, full), full)
        _norm_inverse = pl.reg.store(norm_inverse_tile, 0, norm_rsqrt, full)
    pl.store(pl.reshape(residual_fp32, [1, HC_DIM]), [row, 0], expanded)
    pl.store(pl.reshape(residual_bf16, [1, HC_DIM]), [row, 0], next_residual)
    pl.store(pl.reshape(collapsed_bf16, [1, D]), [row, 0], collapsed)
    inverse_row = pl.reshape(inverse_tile, [1, 64])
    pl.store(pl.set_validshape(inverse_row, 1, 1), [0, row], inverse)
    norm_inverse_row = pl.reshape(norm_inverse_tile, [1, 64])
    pl.store(pl.set_validshape(norm_inverse_row, 1, 1), [0, row], norm_inverse)


@pl.jit.inline(auto_scope=False)
def _mega_mhc_quantize_band(
    collapsed: pl.Tensor, norm_inverse: pl.Tensor, gamma: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
    payload: pl.Tensor, normalized: pl.Tensor, scales: pl.Tensor,
    start: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
):
    """Normalize a band and store the transposed pairs of MXFP8 exponents."""
    sf = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
    flat_sf = pl.reshape(sf, [16 * HC_MX_SCALE_GROUPS])
    for local in pl.range(rows):
        row = start + local
        source = pl.load(collapsed, [row, 0], [1, D], target_memory=pl.Mem.Vec)
        source = pl.reshape(source, [D])
        norm = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        inv_tile = pl.load(norm_inverse, [0, row], [1, 8], valid_shape=[1, 1], target_memory=pl.Mem.Vec)
        inv_tile = pl.reshape(inv_tile, [8])
        with pl.reg_scope():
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

        quant = pl.create_tile([D // 4], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            full = pl.reg.full_mask(lanes=64)
            wide = pl.reg.full_mask(lanes=256)
            groups = pl.reg.full_mask(lanes=8)
            lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            group_lanes = pl.reg.bitwise_and(lanes, pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32))
            group_lanes = pl.reg.shift_lefts(group_lanes, 3, full)
            group_slot = pl.reg.shift_rights(lanes, 3, full)
            for panel in pl.hardware_loop(D // 1024):
                codes = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
                for chunk in pl.hardware_loop(4):
                    offset = panel * 1024 + chunk * 256
                    value = pl.reg.convert(pl.reg.load(norm, offset, lanes=256), dtype=pl.FP32)
                    magnitude = pl.reg.abs(value, wide)
                    maximum = pl.reg.reduce_max(magnitude, wide, group_size=32)
                    maximum = pl.reg.maximums(maximum, 1.0e-4, groups)
                    scale = pl.reg.muls(maximum, 1.0 / 448.0, groups)
                    scale_bits = pl.reg.interpret_cast(scale, dtype=pl.INT32)
                    exponent = pl.reg.shift_rights(pl.reg.adds(scale_bits, 8388607, groups), 23, groups)
                    bias = pl.reg.broadcast(254, lanes=8, dtype=pl.INT32)
                    inv_code = pl.reg.sub(bias, exponent, groups)
                    inv_bits = pl.reg.shift_lefts(inv_code, 23, groups)
                    inv_scale = pl.reg.interpret_cast(inv_bits, dtype=pl.FP32)
                    inverse = pl.reg.group_broadcast(inv_scale, lanes=256)
                    quantized = pl.reg.mul(value, inverse, wide)
                    quantized = pl.reg.minimums(pl.reg.maximums(quantized, -448.0, wide), 448.0, wide)
                    fp8 = pl.reg.convert(quantized, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                    words = pl.reg.interpret_cast(fp8, dtype=pl.UINT32)
                    _payload = pl.reg.store(quant, panel * 256 + chunk * 64, words)
                    exp_u32 = pl.reg.interpret_cast(exponent, dtype=pl.UINT32)
                    spread = pl.reg.group_broadcast(exp_u32, lanes=64)
                    packed = pl.reg.gather_lanes(spread, group_lanes)
                    slot = pl.reg.compares(group_slot, pl.cast(chunk, pl.UINT32), full, predicate="eq")
                    codes = pl.reg.select(slot, packed, codes)
                code_bytes = pl.reg.convert(codes, dtype=pl.UINT8, saturate=False)
                _scale = pl.reg.store(flat_sf, local * HC_MX_SCALE_GROUPS + panel * 32,
                                     code_bytes, pl.reg.active_mask(32, lanes=64))
        carrier = pl.reinterpret_view(quant, pl.INT8, shape=[1, D])
        data = pl.reinterpret_view(carrier, pl.FP8E4M3FN)
        pl.store(data, [row, 0], payload)
        pl.store(pl.reshape(norm, [1, D]), [row, 0], normalized)
    pairs = pl.reinterpret_view(sf, pl.INT16, shape=[16, D // 64])
    columns = pl.transpose(pairs, 0, 1)
    band = pl.set_validshape(columns, D // 64, rows)
    pl.store(band, [0, start], scales)



@pl.jit.inline(auto_scope=False)
def _mega_mhc_project(
    expanded: pl.Tensor, function: pl.Tensor, partials: pl.Tensor, row_tile: pl.constexpr,
):
    """Project a split of the flattened residual with HF32 operand rounding."""
    rows = pl.tensor.dim(expanded, 0)
    block = pl.tile.get_block_idx()
    blocks = pl.tile.get_block_num()
    row_tiles = (rows + row_tile - 1) // row_tile
    for task in pl.range(block, MHC_PROJECT_SPLITS * row_tiles, blocks):
        first = task // MHC_PROJECT_SPLITS * row_tile
        split = task % MHC_PROJECT_SPLITS
        k_base = split * (HC_DIM // MHC_PROJECT_SPLITS)
        valid = pl.min(row_tile, rows - first)
        acc = pl.tile.create([row_tile, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
        acc = pl.set_validshape(acc, valid, MIX_HC)
        for panel in pl.pipeline(HC_DIM // (MHC_PROJECT_SPLITS * HF32_LINEAR_K_L1_TILE), stage=2):
            k = k_base + panel * HF32_LINEAR_K_L1_TILE
            a = pl.load(expanded, [first, k], [row_tile, HF32_LINEAR_K_L1_TILE],
                        valid_shape=[valid, HF32_LINEAR_K_L1_TILE], target_memory=pl.Mem.Mat)
            b = pl.load(function, [0, k], [MIX_PAD, HF32_LINEAR_K_L1_TILE],
                        valid_shape=[MIX_HC, HF32_LINEAR_K_L1_TILE], target_memory=pl.Mem.Mat)
            bt = pl.tile.transpose_view(b)
            for inner in pl.pipeline(HF32_LINEAR_K_L1_TILE // MHC_PROJECT_K_TILE, stage=2):
                k0 = inner * MHC_PROJECT_K_TILE
                left = pl.tile.extract(a, 0, k0, [row_tile, MHC_PROJECT_K_TILE], target_memory=pl.Mem.Left)
                right = pl.tile.extract(bt, k0, 0, [MHC_PROJECT_K_TILE, MIX_PAD], target_memory=pl.Mem.Right)
                init = panel * (HF32_LINEAR_K_L1_TILE // MHC_PROJECT_K_TILE) + inner == 0
                acc = pl.tile.matmul_acc(acc, left, right, init_cond=init, tf32_mode="round_away")
        partials = pl.store(acc, [split * rows + first, 0], partials)
    return partials


@pl.jit.incore(level=pl.Level.AIC)
def _mega_mhc_cube(expanded: pl.Tensor, function: pl.Tensor, partials: pl.Out[pl.Tensor]):
    """Project the local row tiles between the mixed-core barriers."""
    rows = pl.tensor.dim(expanded, 0)
    _mega_mhc_barrier()
    if rows > 64:
        partials = _mega_mhc_project(expanded, function, partials, MHC_PROJECT_WIDE_T_TILE)
    else:
        partials = _mega_mhc_project(expanded, function, partials, MHC_PROJECT_T_TILE)
    _mega_mhc_barrier()
    return partials


@pl.jit.incore(level=pl.Level.AIV)
def _mega_mhc_vector(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor, partials: pl.Tensor,
    expanded: pl.Out[pl.Tensor], collapsed: pl.Out[pl.Tensor], inverse: pl.Out[pl.Tensor], norm_inverse: pl.Out[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor],
    next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    """Use both vector lanes for residual, quantization, and coefficient tiles."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    rows = pl.tensor.dim(previous, 0)
    worker = 2 * pl.tile.get_block_idx() + pl.tile.get_subblock_idx()
    workers = 2 * pl.tile.get_block_num()
    band_rows = pl.max(1, pl.min((rows + workers - 1) // workers, 2))
    bands = (rows + band_rows - 1) // band_rows
    for band in pl.range(worker, bands, workers):
        first = band * band_rows
        for row in pl.range(first, pl.min(first + band_rows, rows)):
            _mega_mhc_post_row(previous, residual, pre, post, comb, expanded, collapsed, inverse, norm_inverse, next_residual, row)
    _mega_mhc_barrier()
    gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
    for band in pl.range(worker, bands, workers):
        first = band * band_rows
        active = pl.min(band_rows, rows - first)
        _mega_mhc_quantize_band(collapsed, norm_inverse, gamma, payload, normalized, scales, first, active)
    _mega_mhc_barrier()
    groups = (rows + SINKHORN_T_TILE - 1) // SINKHORN_T_TILE
    for group in pl.range(worker, groups, workers):
        first = group * SINKHORN_T_TILE
        active = pl.min(SINKHORN_T_TILE, rows - first)
        _hc_sinkhorn_tile(inverse, partials, scale, base, next_pre, next_post, next_comb,
                          first, active, rows, MHC_PROJECT_SPLITS)
    return expanded, collapsed, inverse, norm_inverse, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mega_mhc_group(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, comb: pl.Tensor,
    function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    expanded: pl.InOut[pl.Tensor], partials: pl.InOut[pl.Tensor],
    collapsed: pl.Out[pl.Tensor], inverse: pl.Out[pl.Tensor], norm_inverse: pl.Out[pl.Tensor], next_residual: pl.Out[pl.Tensor],
    next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor], next_comb: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
):
    """Bind Cube and Vector kernels to one synchronization domain."""
    partials = _mega_mhc_cube(expanded, function, partials)
    expanded, collapsed, inverse, norm_inverse, next_residual, next_pre, next_post, next_comb, payload, normalized, scales = _mega_mhc_vector(
        previous, residual, pre, post, comb, scale, base, norm_weight, partials,
        expanded, collapsed, inverse, norm_inverse, next_residual, next_pre, next_post, next_comb, payload, normalized, scales,
    )
    return expanded, partials, collapsed, inverse, norm_inverse, next_residual, next_pre, next_post, next_comb, payload, normalized, scales


@pl.jit.inline(auto_scope=False)
def mega_mhc(
    previous: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor,
    post_mix: pl.Tensor, residual_mix: pl.Tensor, function: pl.Tensor,
    scale: pl.Tensor, base: pl.Tensor, norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor], next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor], next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
) -> None:
    """Run HC post, coefficient projection, and MXFP8 pre-normalization as one MIX task."""
    rows = pl.tensor.dim(previous, 0)
    expanded = pl.create_tensor([rows, HC_DIM], dtype=pl.FP32)
    partials = pl.create_tensor([MHC_PROJECT_SPLITS * rows, MIX_PAD], dtype=pl.FP32)
    collapsed = pl.create_tensor([rows, D], dtype=pl.BF16)
    inverse = pl.create_tensor([1, rows], dtype=pl.FP32)
    norm_inverse = pl.create_tensor([1, rows], dtype=pl.FP32)
    residual_flat = pl.reshape(residual, [rows, HC_DIM])
    next_flat = pl.reshape(next_residual, [rows, HC_DIM])
    pre = pl.reshape(pre_mix, [rows, HC_MULT])
    post = pl.reshape(post_mix, [rows, HC_MULT])
    comb = pl.reshape(residual_mix, [rows, HC_MULT * HC_MULT])
    next_pre = pl.reshape(next_pre_mix, [rows, HC_MULT])
    next_post = pl.reshape(next_post_mix, [rows, HC_MULT])
    next_comb = pl.reshape(next_residual_mix, [rows, HC_MULT * HC_MULT])
    scale_row = pl.reshape(scale, [1, 3])
    base_row = pl.reshape(base, [1, MIX_HC])
    with pl.spmd(pl.system.available_cluster_count(), name_hint="mega_mhc", sync_start=True):
        _mega_mhc_group(
            previous, residual_flat, pre, post, comb, function, scale_row, base_row, norm_weight,
            expanded, partials, collapsed, inverse, norm_inverse,
            next_flat, next_pre, next_post, next_comb, payload, normalized, scales,
        )
