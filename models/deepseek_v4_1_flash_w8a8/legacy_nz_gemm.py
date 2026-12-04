# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Matmul helpers for routed expert weights stored in NZ layout."""

import pypto.language as pl
from quant import quantize_projection_activation
from gemm import PREFILL_EXPERT_DOWN_N_TILE, PREFILL_EXPERT_LARGE_M_TILE, gemm_int8_tiled_nz, make_gemm_int8_tiled_nz


decode_gemm_int8_tiled_nz = make_gemm_int8_tiled_nz(k_stages=1, pipe_slots=2)


@pl.jit.inline(auto_scope=False)
def gemm_int8(
    payload: pl.Tensor,
    activation_scale: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.constexpr,
    output_width: pl.constexpr,
    name_hint: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    output_major: pl.constexpr,
):
    """Use larger Cube panels for densely populated projections."""
    if num_tokens >= 32:
        decode_gemm_int8_tiled_nz(payload, activation_scale, weight, weight_scale, output, num_tokens, width, output_width, name_hint, n_tile, k_tile, 32)
    else:
        decode_gemm_int8_tiled_nz(payload, activation_scale, weight, weight_scale, output, num_tokens, width, output_width, name_hint, n_tile, k_tile, 16)
    return output


@pl.jit.inline(auto_scope=False)
def expert_swiglu_tiled(
    x: pl.Tensor, factor: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor,
    w3: pl.Tensor, s3: pl.Tensor, route: pl.Tensor, hidden: pl.Tensor,
    count: pl.Scalar[pl.INT32], width: pl.constexpr, intermediate: pl.constexpr,
    n_tile: pl.constexpr, k_tile: pl.constexpr, limit: pl.constexpr,
    weighted: pl.constexpr, hint: pl.constexpr, output_major: pl.constexpr, row_tile: pl.constexpr,
    k_stages: pl.constexpr,
):
    """Share the activation panel between the two INT8 expert projections."""
    panels = intermediate // n_tile
    blocks = (count + row_tile - 1) // row_tile * panels
    workers = pl.max(1, pl.min(blocks, pl.system.available_cluster_count()))
    for worker in pl.spmd(workers, name_hint=hint, optimizations=[pl.cross_core_slot(slot_num=1)]):
        row_blocks = (count + row_tile - 1) // row_tile
        for panel in pl.range(0, panels):
            col = panel * n_tile
            first_row = (worker + workers - (panel * row_blocks) % workers) % workers
            for tile in pl.range(first_row, row_blocks, workers):
                row = tile * row_tile
                rows = pl.min(row_tile, count - row)
                gate_seed = pl.tile.create([row_tile, n_tile], dtype=pl.INT32, target_memory=pl.MemorySpace.Acc, compact=True)
                gate_acc = pl.set_validshape(gate_seed, rows, n_tile)
                up_seed = pl.tile.create([row_tile, n_tile], dtype=pl.INT32, target_memory=pl.MemorySpace.Acc, compact=True)
                up_acc = pl.set_validshape(up_seed, rows, n_tile)
                if k_stages > 1:
                    for k in pl.pipeline(0, width, k_tile, stage=k_stages):
                        source = pl.load(x, [row, k], [row_tile, k_tile], valid_shape=[rows, k_tile])
                        if output_major:
                            gate_nk = pl.load(w1, [col, k], [n_tile, k_tile], target_memory=pl.MemorySpace.Mat)
                            gate_t = pl.tile.transpose_view(gate_nk)
                            up_nk = pl.load(w3, [col, k], [n_tile, k_tile], target_memory=pl.MemorySpace.Mat)
                            up_t = pl.tile.transpose_view(up_nk)
                            gate_acc = pl.matmul_acc(gate_acc, source, gate_t, init_cond=(k == 0))
                            up_acc = pl.matmul_acc(up_acc, source, up_t, init_cond=(k == 0))
                        else:
                            gate_weights = pl.load(w1, [k, pl.max(0, col)], [k_tile, n_tile], target_memory=pl.Mem.Mat)
                            up_weights = pl.load(w3, [k, pl.max(0, col)], [k_tile, n_tile], target_memory=pl.Mem.Mat)
                            gate_acc = pl.matmul_acc(gate_acc, source, gate_weights, init_cond=(k == 0))
                            up_acc = pl.matmul_acc(up_acc, source, up_weights, init_cond=(k == 0))
                else:
                    for k in pl.range(0, width, k_tile):
                        source = pl.load(x, [row, k], [row_tile, k_tile], valid_shape=[rows, k_tile])
                        if output_major:
                            gate_nk = pl.load(w1, [col, k], [n_tile, k_tile], target_memory=pl.MemorySpace.Mat)
                            gate_t = pl.tile.transpose_view(gate_nk)
                            up_nk = pl.load(w3, [col, k], [n_tile, k_tile], target_memory=pl.MemorySpace.Mat)
                            up_t = pl.tile.transpose_view(up_nk)
                            gate_acc = pl.matmul_acc(gate_acc, source, gate_t, init_cond=(k == 0))
                            up_acc = pl.matmul_acc(up_acc, source, up_t, init_cond=(k == 0))
                        else:
                            gate_weights = pl.load(w1, [k, pl.max(0, col)], [k_tile, n_tile], target_memory=pl.Mem.Mat)
                            up_weights = pl.load(w3, [k, pl.max(0, col)], [k_tile, n_tile], target_memory=pl.Mem.Mat)
                            gate_acc = pl.matmul_acc(gate_acc, source, gate_weights, init_cond=(k == 0))
                            up_acc = pl.matmul_acc(up_acc, source, up_weights, init_cond=(k == 0))
                scale = pl.load(factor, [row, 0], [row_tile, 1], valid_shape=[rows, 1])
                gate_scale = pl.load(s1, [0, col], [1, n_tile])
                up_scale = pl.load(s3, [0, col], [1, n_tile])
                gate_fp = pl.col_expand_mul(pl.row_expand_mul(pl.cast(gate_acc, pl.FP32), scale), gate_scale)
                up_fp = pl.col_expand_mul(pl.row_expand_mul(pl.cast(up_acc, pl.FP32), scale), up_scale)
                gate = pl.minimum(pl.cast(pl.cast(gate_fp, pl.BF16, mode="rint"), pl.FP32), limit)
                up = pl.cast(pl.cast(up_fp, pl.BF16, mode="rint"), pl.FP32)
                up = pl.minimum(pl.maximum(up, -limit), limit)
                sigma = pl.recip(pl.add(pl.exp(pl.neg(gate)), 1.0))
                value = pl.mul(pl.mul(gate, sigma), up)
                if weighted:
                    coefficients = pl.load(route, [0, row], [1, row_tile], valid_shape=[1, rows])
                    value = pl.row_expand_mul(value, pl.reshape(coefficients, [row_tile, 1]))
                result = pl.cast(value, pl.BF16, mode="rint")
                pl.store(pl.set_validshape(result, rows, n_tile), [row, col], hidden)
    return hidden


@pl.jit.inline(auto_scope=False)
def expert_swiglu(
    x: pl.Tensor, factor: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor,
    w3: pl.Tensor, s3: pl.Tensor, route: pl.Tensor, hidden: pl.Tensor,
    count: pl.Scalar[pl.INT32], width: pl.constexpr, intermediate: pl.constexpr,
    n_tile: pl.constexpr, k_tile: pl.constexpr, limit: pl.constexpr,
    weighted: pl.constexpr, hint: pl.constexpr, output_major: pl.constexpr, prefill: pl.constexpr,
    large_row_tile: pl.constexpr, large_n_tile: pl.constexpr,
):
    """Select a row tile for the number of tokens assigned to this expert."""
    if prefill:
        if weighted and output_major and count >= 2048:
            # A3 routed 5120 -> 2304 gate/up, when enough rows amortize the
            # smaller K panels. Small and shared experts keep their own tiles.
            expert_swiglu_tiled(
                x, factor, w1, s1, w3, s3, route, hidden, count, width, intermediate,
                large_n_tile, 256, limit, weighted, hint, output_major, large_row_tile, 2,
            )
        elif count > PREFILL_EXPERT_LARGE_M_TILE:
            expert_swiglu_tiled(
                x, factor, w1, s1, w3, s3, route, hidden, count, width, intermediate,
                large_n_tile, k_tile, limit, weighted, hint, output_major, large_row_tile, 2,
            )
        elif count >= 17:
            expert_swiglu_tiled(
                x, factor, w1, s1, w3, s3, route, hidden, count, width, intermediate,
                128, k_tile, limit, weighted, hint, output_major, 32, 2,
            )
        else:
            expert_swiglu_tiled(
                x, factor, w1, s1, w3, s3, route, hidden, count, width, intermediate,
                n_tile, k_tile, limit, weighted, hint, output_major, 16, 2,
            )
    elif count >= 32:
        expert_swiglu_tiled(
            x, factor, w1, s1, w3, s3, route, hidden, count, width, intermediate,
            128, k_tile, limit, weighted, hint, output_major, 32, 1,
        )
    else:
        expert_swiglu_tiled(
            x, factor, w1, s1, w3, s3, route, hidden, count, width, intermediate,
            n_tile, k_tile, limit, weighted, hint, output_major, 16, 1,
        )
    return hidden


@pl.jit.inline(auto_scope=False)
def expert_down(
    hidden: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    width: pl.constexpr,
    output_width: pl.constexpr,
    hint: pl.constexpr,
    output_major: pl.constexpr,
    prefill: pl.constexpr,
    large_row_tile: pl.constexpr,
):
    """Quantize the expert activation and project it back to the model width."""
    payload, scale = quantize_projection_activation(hidden, count, width, True, prefill)
    if prefill:
        if count > PREFILL_EXPERT_LARGE_M_TILE:
            gemm_int8_tiled_nz(
                payload, scale, weight, weight_scale, output, count, width, output_width,
                hint, 128, 256, large_row_tile,
            )
        elif count > 16:
            gemm_int8_tiled_nz(
                payload, scale, weight, weight_scale, output, count, width, output_width,
                hint, PREFILL_EXPERT_DOWN_N_TILE, 256, 32,
            )
        else:
            gemm_int8_tiled_nz(
                payload, scale, weight, weight_scale, output, count, width, output_width,
                hint, PREFILL_EXPERT_DOWN_N_TILE, 256, 16,
            )
    elif width == 2304 and output_width == 5120 and count == 1:
        gemm_int8_tiled_nz(
            payload, scale, weight, weight_scale, output, count, width, output_width,
            hint, 256, 256, 16,
        )
    else:
        gemm_int8(payload, scale, weight, weight_scale, output, count, width, output_width, hint, 128, 256, output_major)
    return output










