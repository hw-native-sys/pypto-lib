# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compute routed W8A8 experts from transposed NZ weight banks."""

import pypto.language as pl

from config import TP_SIZE, FLASH as M
from gemm import (
    EXPERT_K_TILE, EXPERT_N_TILE, PREFILL_EXPERT_DOWN_N_TILE, PREFILL_EXPERT_LARGE_M_TILE, gemm_int8_tiled_nz,
    make_gemm_int8_tiled_nz,
)
from quant import VEC_M_TILE, _prefill_quant_params, quantize_projection_activation

EXPERT_ROWS_DYN = pl.dynamic("A3_EXPERT_ROWS_DYN")

D = M.hidden_size
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit

PREFILL_GATE_UP_N_TILE = 128
PREFILL_GATE_UP_K_TILE = 512
PREFILL_ACT_TILE = 256
PREFILL_QUANT_TILE = 768
PREFILL_DOWN_N_TILE = 256
PREFILL_DOWN_K_TILE = 256
PREFILL_DOWN_ACT_TILE = 512
PREFILL_ROW_TILE = 16
PREFILL_FUSED_MAX_ROWS = 128
PREFILL_WIDE_GATE_N_TILE = 256
PREFILL_WIDE_GATE_K_TILE = 256
PREFILL_WIDE_GATE_CHUNK_TILE = 2048
# These tile choices describe the NZ fallback used by the TP2/TP4 packed graphs.
PREFILL_ROUTED_DOWN_ROW_TILE = 128
PREFILL_ROUTED_GATE_ROW_TILE = 128
PREFILL_ROUTED_GATE_N_TILE = 64
PREFILL_PAIRED_MAX_ROWS = 192
PREFILL_PAIRED_TAIL = PREFILL_PAIRED_MAX_ROWS - PREFILL_FUSED_MAX_ROWS
PREFILL_WIDE_GATE_MIN_ROWS = 4096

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
    x: pl.Tensor,
    factor: pl.Tensor,
    w1: pl.Tensor,
    s1: pl.Tensor,
    w3: pl.Tensor,
    s3: pl.Tensor,
    route: pl.Tensor,
    hidden: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    width: pl.constexpr,
    intermediate: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    limit: pl.constexpr,
    weighted: pl.constexpr,
    hint: pl.constexpr,
    output_major: pl.constexpr,
    row_tile: pl.constexpr,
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
    x: pl.Tensor,
    factor: pl.Tensor,
    w1: pl.Tensor,
    s1: pl.Tensor,
    w3: pl.Tensor,
    s3: pl.Tensor,
    route: pl.Tensor,
    hidden: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    width: pl.constexpr,
    intermediate: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    limit: pl.constexpr,
    weighted: pl.constexpr,
    hint: pl.constexpr,
    output_major: pl.constexpr,
    prefill: pl.constexpr,
    large_row_tile: pl.constexpr,
    large_n_tile: pl.constexpr,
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


@pl.jit.inline(auto_scope=False)
def _prefill_gate_up_quant_tile(
    source: pl.Tensor,
    source_scale: pl.Tensor,
    route: pl.Tensor,
    routed_w1: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32],
    payload: pl.Tensor,
    scale: pl.Tensor,
    w13: pl.Tensor,
    tile_row_start: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    weighted: pl.constexpr,
    multi_tile: pl.constexpr,
):
    """Project gate/up into the chunk scratch, then encode weighted SwiGLU rows."""
    column_tiles = 2 * MOE_INTER // n_tile
    gate_up_tiles = column_tiles
    if multi_tile:
        gate_up_tiles = (valid_rows + row_tile - 1) // row_tile * column_tiles
    gate_up_workers = pl.max(1, pl.min(gate_up_tiles, pl.system.available_cluster_count()))
    with pl.spmd(gate_up_workers,
                 name_hint="prefill_expert_gate_up") as mm_ready:
        gate_up_worker = pl.tile.get_block_idx()
        row_blocks = 1
        if multi_tile:
            row_blocks = (valid_rows + row_tile - 1) // row_tile
        for projection in pl.range(0, 2):
            for projection_panel in pl.range(0, MOE_INTER // n_tile):
                matrix_col = projection_panel * n_tile
                col = projection * MOE_INTER + matrix_col
                index = projection * (MOE_INTER // n_tile) + projection_panel
                first_row = (gate_up_worker + gate_up_workers - (index * row_blocks) % gate_up_workers) % gate_up_workers
                for block in pl.range(first_row, row_blocks, gate_up_workers):
                    row = block * row_tile
                    live = row_tile
                    if multi_tile:
                        live = pl.min(row_tile, valid_rows - row)
                    acc_seed = pl.tile.create(
                        [row_tile, n_tile],
                        dtype=pl.INT32,
                        target_memory=pl.MemorySpace.Acc,
                        compact=True,
                    )
                    acc = pl.set_validshape(acc_seed, live, n_tile)
                    if projection == 0:
                        for k in pl.pipeline(0, D, k_tile, stage=2):
                            source_tile = pl.load(
                                source, [tile_row_start + row, k], [row_tile, k_tile], valid_shape=[live, k_tile],
                            )
                            weight_tile = pl.load(
                                routed_w1, [k, matrix_col], [k_tile, n_tile],
                                target_memory=pl.MemorySpace.Mat,
                            )
                            acc = pl.matmul_acc(
                                acc, source_tile, weight_tile, init_cond=(k == 0),
                            )
                    else:
                        for k in pl.pipeline(0, D, k_tile, stage=2):
                            source_tile = pl.load(
                                source, [tile_row_start + row, k], [row_tile, k_tile], valid_shape=[live, k_tile],
                            )
                            weight_tile = pl.load(
                                routed_w3, [k, matrix_col], [k_tile, n_tile],
                                target_memory=pl.MemorySpace.Mat,
                            )
                            acc = pl.matmul_acc(
                                acc, source_tile, weight_tile, init_cond=(k == 0),
                            )
                    w13 = pl.store(acc, [row, col], w13)

    gate_quant_tiles = row_tile // VEC_M_TILE
    if multi_tile:
        gate_quant_tiles = (valid_rows + VEC_M_TILE - 1) // VEC_M_TILE
    gate_quant_workers = pl.max(1, pl.min(gate_quant_tiles, pl.system.available_aiv_count()))
    with pl.spmd(gate_quant_workers,
                 name_hint="prefill_expert_gate_up_quant", deps=[mm_ready]):
        gate_quant_worker = pl.tile.get_block_idx()
        for gate_quant_tile in pl.range(gate_quant_worker, gate_quant_tiles, gate_quant_workers):
            row = gate_quant_tile * VEC_M_TILE
            valid = pl.max(0, pl.min(VEC_M_TILE, valid_rows - row))
            x_scale = pl.load(source_scale, [tile_row_start + row, 0], [VEC_M_TILE, 1])
            if weighted:
                route_row = pl.load(route, [0, tile_row_start + row], [1, VEC_M_TILE])
                route_weight = pl.reshape(route_row, [VEC_M_TILE, 1])
            cached = pl.create_tile([VEC_M_TILE, MOE_INTER], dtype=pl.BF16)
            row_amax = pl.tile.full([1, VEC_M_TILE], dtype=pl.FP32, value=1e-30)
            row_max_scratch = pl.create_tile([VEC_M_TILE, PREFILL_ACT_TILE], dtype=pl.FP32)
            for inter in pl.range(0, MOE_INTER, PREFILL_ACT_TILE):
                gate_i32 = pl.load(w13, [row, inter], [VEC_M_TILE, PREFILL_ACT_TILE])
                up_i32 = pl.load(w13, [row, MOE_INTER + inter], [VEC_M_TILE, PREFILL_ACT_TILE])
                gate_scale = pl.load(routed_w1_scale, [0, inter], [1, PREFILL_ACT_TILE])
                up_scale = pl.load(routed_w3_scale, [0, inter], [1, PREFILL_ACT_TILE])
                gate_fp32 = pl.cast(gate_i32, pl.FP32)
                gate_fp32 = pl.row_expand_mul(gate_fp32, x_scale)
                gate_fp32 = pl.col_expand_mul(gate_fp32, gate_scale)
                up_fp32 = pl.cast(up_i32, pl.FP32)
                up_fp32 = pl.row_expand_mul(up_fp32, x_scale)
                up_fp32 = pl.col_expand_mul(up_fp32, up_scale)
                gate_bf16 = pl.cast(gate_fp32, pl.BF16, mode="rint")
                gate_value = pl.minimum(pl.cast(gate_bf16, pl.FP32), SWIGLU_LIMIT)
                up_bf16 = pl.cast(up_fp32, pl.BF16, mode="rint")
                up_value = pl.maximum(pl.cast(up_bf16, pl.FP32), -SWIGLU_LIMIT)
                up_value = pl.minimum(up_value, SWIGLU_LIMIT)
                neg_gate = pl.neg(gate_value)
                sigmoid = pl.recip(pl.add(pl.exp(neg_gate), 1.0))
                silu = pl.mul(gate_value, sigmoid)
                value = pl.mul(silu, up_value)
                if weighted:
                    value = pl.row_expand_mul(value, route_weight)
                value_bf16 = pl.cast(value, pl.BF16, mode="rint")
                cached[:, inter : inter + PREFILL_ACT_TILE] = value_bf16
                magnitude = pl.abs(pl.cast(value_bf16, pl.FP32))
                panel_max = pl.row_max(magnitude, tmp_tile=row_max_scratch)
                row_amax = pl.maximum(row_amax, pl.reshape(panel_max, [1, VEC_M_TILE]))
            factor, inverse = _prefill_quant_params(pl.reshape(row_amax, [VEC_M_TILE, 1]))
            pl.store(pl.set_validshape(factor, valid, 1), [tile_row_start + row, 0], scale)
            for inter in pl.range(0, MOE_INTER, PREFILL_QUANT_TILE):
                panel = pl.tile.slice(cached, [VEC_M_TILE, PREFILL_QUANT_TILE], [0, inter])
                quant_value = pl.row_expand_mul(pl.cast(panel, pl.FP32), inverse)
                integer = pl.cast(quant_value, pl.INT16, mode="rint")
                exact_fp16 = pl.cast(integer, pl.FP16, mode="rint")
                codes = pl.cast(exact_fp16, pl.INT8, mode="trunc")
                pl.store(pl.set_validshape(codes, valid, PREFILL_QUANT_TILE), [tile_row_start + row, inter], payload)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _prefill_down_proj_tile(
    payload: pl.Tensor,
    activation_scale: pl.Tensor,
    weight: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    weight_scale: pl.Tensor[[1, D], pl.FP32],
    output: pl.Tensor,
    tile_row_start: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
):
    """Project one quantized activation tile back to the hidden width."""
    y_i32 = pl.create_tensor([row_tile, D], dtype=pl.INT32)
    down_tiles = D // PREFILL_DOWN_N_TILE
    down_workers = pl.max(1, pl.min(down_tiles, pl.system.available_cluster_count()))
    with pl.spmd(down_workers,
                 name_hint="prefill_expert_down", allow_early_resolve=True) as down_tid:
        down_worker = pl.tile.get_block_idx()
        for down_tile in pl.range(0, down_tiles):
            if down_tile % down_workers == down_worker:
                d_base = down_tile * PREFILL_DOWN_N_TILE
                y_seed = pl.tile.create(
                    [row_tile, PREFILL_DOWN_N_TILE],
                    dtype=pl.INT32,
                    target_memory=pl.MemorySpace.Acc,
                    compact=True,
                )
                y_acc = pl.set_validshape(y_seed, row_tile, PREFILL_DOWN_N_TILE)
                for k in pl.pipeline(0, MOE_INTER, PREFILL_DOWN_K_TILE, stage=2):
                    h_tile = pl.load(
                        payload, [tile_row_start, k], [row_tile, PREFILL_DOWN_K_TILE],
                    )
                    w_tile = pl.load(
                        weight, [k, d_base], [PREFILL_DOWN_K_TILE, PREFILL_DOWN_N_TILE],
                        target_memory=pl.MemorySpace.Mat,
                    )
                    y_acc = pl.matmul_acc(
                        y_acc, h_tile, w_tile, init_cond=(k == 0),
                    )
                y_i32 = pl.store(y_acc, [0, d_base], y_i32)
    blocks = D // PREFILL_DOWN_ACT_TILE
    down_scale_tiles = row_tile // PREFILL_ROW_TILE * blocks
    down_scale_workers = pl.max(1, pl.min(down_scale_tiles, pl.system.available_aiv_count()))
    with pl.spmd(down_scale_workers,
                 name_hint="prefill_expert_down_scale", deps=[down_tid]):
        down_scale_worker = pl.tile.get_block_idx()
        for block in pl.range(down_scale_worker, down_scale_tiles, down_scale_workers):
            row = block // blocks * PREFILL_ROW_TILE
            d_base = block % blocks * PREFILL_DOWN_ACT_TILE
            valid = pl.max(0, pl.min(PREFILL_ROW_TILE, valid_rows - row))
            value = pl.cast(
                pl.load(
                    y_i32, [row, d_base], [PREFILL_ROW_TILE, PREFILL_DOWN_ACT_TILE],
                ),
                pl.FP32,
            )
            value = pl.row_expand_mul(
                value,
                pl.load(
                    activation_scale, [tile_row_start + row, 0], [PREFILL_ROW_TILE, 1],
                    valid_shape=[valid, 1],
                ),
            )
            value = pl.col_expand_mul(
                value,
                pl.load(weight_scale, [0, d_base], [1, PREFILL_DOWN_ACT_TILE]),
            )
            value = pl.cast(value, pl.BF16, mode="rint")
            pl.store(
                pl.set_validshape(value, valid, PREFILL_DOWN_ACT_TILE),
                [tile_row_start + row, d_base], output,
            )
    return output


@pl.jit.inline(auto_scope=False)
def _prefill_expert_single_tile(
    source: pl.Tensor,
    source_scale: pl.Tensor,
    route_weights: pl.Tensor,
    w1: pl.Tensor,
    scale1: pl.Tensor,
    w3: pl.Tensor,
    scale3: pl.Tensor,
    w2: pl.Tensor,
    scale2: pl.Tensor,
    output: pl.Tensor,
    valid_rows: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    weighted: pl.constexpr,
):
    """Project and quantize a Prefill expert with one aligned row tile."""
    hidden = pl.create_tensor([row_tile, MOE_INTER], dtype=pl.INT8)
    # The payload and the scale are written by the same tile task.
    hidden_scale = pl.create_tensor([row_tile, 1], dtype=pl.FP32, manual_dep=True)
    w13 = pl.create_tensor([row_tile, 2 * MOE_INTER], dtype=pl.INT32)
    _prefill_gate_up_quant_tile(
        source, source_scale, route_weights,
        w1, scale1, w3, scale3,
        hidden, hidden_scale, w13,
        0, valid_rows, row_tile, PREFILL_GATE_UP_N_TILE, PREFILL_GATE_UP_K_TILE, weighted, False,
    )
    _prefill_down_proj_tile(hidden, hidden_scale, w2, scale2, output, 0, valid_rows, row_tile)
    return output


@pl.jit.inline(auto_scope=False)
def prefill_wide_routed_activation(
    source: pl.Tensor,
    source_scale: pl.Tensor,
    route: pl.Tensor,
    w1: pl.Tensor,
    scale1: pl.Tensor,
    w3: pl.Tensor,
    scale3: pl.Tensor,
    count: pl.Scalar[pl.INT32],
):
    """Encode one bounded chunk of routed expert rows from its Cube INT32 results."""
    padded = (count + 15) // 16 * 16
    payload = pl.create_tensor([padded, MOE_INTER], dtype=pl.INT8)
    scales = pl.create_tensor([padded, 1], dtype=pl.FP32)
    w13 = pl.create_tensor([padded, 2 * MOE_INTER], dtype=pl.INT32)
    _prefill_gate_up_quant_tile(
        source, source_scale, route, w1, scale1, w3, scale3,
        payload, scales, w13, 0, count, PREFILL_FUSED_MAX_ROWS,
        PREFILL_WIDE_GATE_N_TILE, PREFILL_WIDE_GATE_K_TILE, True, True,
    )
    return payload, scales


@pl.jit.inline(auto_scope=False)
def prefill_expert_tile_dispatch(
    source: pl.Tensor,
    source_scale: pl.Tensor,
    route_weights: pl.Tensor,
    w1: pl.Tensor,
    scale1: pl.Tensor,
    w3: pl.Tensor,
    scale3: pl.Tensor,
    w2: pl.Tensor,
    scale2: pl.Tensor,
    output: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    weighted: pl.constexpr,
    max_partial_rows: pl.constexpr,
):
    """Dispatch a full 128-row tile or a nonempty tail of at most max_partial_rows."""
    valid_rows = pl.cast(count, pl.INDEX)
    if count <= PREFILL_ROW_TILE:
        _prefill_expert_single_tile(
            source, source_scale, route_weights,
            w1, scale1, w3, scale3, w2, scale2,
            output, valid_rows, PREFILL_ROW_TILE, weighted,
        )
    elif count <= 32:
        _prefill_expert_single_tile(
            source, source_scale, route_weights,
            w1, scale1, w3, scale3, w2, scale2,
            output, valid_rows, 32, weighted,
        )
    elif count <= 48:
        _prefill_expert_single_tile(
            source, source_scale, route_weights,
            w1, scale1, w3, scale3, w2, scale2,
            output, valid_rows, 48, weighted,
        )
    elif count <= 64:
        _prefill_expert_single_tile(
            source, source_scale, route_weights,
            w1, scale1, w3, scale3, w2, scale2,
            output, valid_rows, 64, weighted,
        )
    elif max_partial_rows > 64 and count <= 80:
        _prefill_expert_single_tile(
            source, source_scale, route_weights,
            w1, scale1, w3, scale3, w2, scale2,
            output, valid_rows, 80, weighted,
        )
    elif max_partial_rows > 80 and count <= 96:
        _prefill_expert_single_tile(
            source, source_scale, route_weights,
            w1, scale1, w3, scale3, w2, scale2,
            output, valid_rows, 96, weighted,
        )
    elif max_partial_rows > 96 and count <= 112:
        _prefill_expert_single_tile(
            source, source_scale, route_weights,
            w1, scale1, w3, scale3, w2, scale2,
            output, valid_rows, 112, weighted,
        )
    else:
        _prefill_expert_single_tile(
            source, source_scale, route_weights,
            w1, scale1, w3, scale3, w2, scale2,
            output, valid_rows, PREFILL_FUSED_MAX_ROWS, weighted,
        )
    return output


@pl.jit.inline(auto_scope=False)
def prefill_expert_compute(
    source: pl.Tensor,
    source_scale: pl.Tensor,
    route_weights: pl.Tensor,
    w1: pl.Tensor,
    scale1: pl.Tensor,
    w3: pl.Tensor,
    scale3: pl.Tensor,
    w2: pl.Tensor,
    scale2: pl.Tensor,
    output: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    weighted: pl.constexpr,
):
    """Dispatch a nonempty Prefill expert of at most 128 rows."""
    return prefill_expert_tile_dispatch(
        source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
        output, count, weighted, PREFILL_FUSED_MAX_ROWS,
    )


@pl.jit.inline(auto_scope=False)
def expert_routed_compute(
    source: pl.Tensor[[EXPERT_ROWS_DYN, D], pl.INT8],
    source_scale: pl.Tensor[[EXPERT_ROWS_DYN, 1], pl.FP32],
    route_weights: pl.Tensor[[1, EXPERT_ROWS_DYN], pl.FP32],
    w1: pl.Tensor,
    scale1: pl.Tensor[[1, MOE_INTER], pl.FP32],
    w3: pl.Tensor,
    scale3: pl.Tensor[[1, MOE_INTER], pl.FP32],
    w2: pl.Tensor,
    scale2: pl.Tensor[[1, D], pl.FP32],
    output: pl.Tensor[[EXPERT_ROWS_DYN, D], pl.BF16],
    count: pl.Scalar[pl.INT32],
    prefill: pl.constexpr,
):
    """Apply a routed W8A8 expert with route weighting before hidden quantization."""
    if prefill and count <= PREFILL_FUSED_MAX_ROWS:
        prefill_expert_compute(
            source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
            output, count, True,
        )
    elif prefill and count <= PREFILL_PAIRED_MAX_ROWS:
        # Each tile owns whole rows through gate/up, quantization, and down.
        # Keep the smaller tail aligned for Cube and store only its live rows.
        for tile in pl.parallel((count + PREFILL_FUSED_MAX_ROWS - 1) // PREFILL_FUSED_MAX_ROWS):
            begin = tile * PREFILL_FUSED_MAX_ROWS
            live = pl.min(PREFILL_FUSED_MAX_ROWS, count - begin)
            padded = (live + 15) // 16 * 16
            prefill_expert_tile_dispatch(
                pl.slice(source, [padded, D], [begin, 0]),
                pl.slice(source_scale, [padded, 1], [begin, 0]),
                pl.slice(route_weights, [1, padded], [0, begin]),
                w1, scale1, w3, scale3, w2, scale2,
                pl.slice(output, [padded, D], [begin, 0]), live, True, PREFILL_PAIRED_TAIL,
            )
    elif prefill and count >= PREFILL_WIDE_GATE_MIN_ROWS:
        # Each parallel chunk owns its accumulator, quantized rows and scales
        # until its down projection finishes, including the partial last chunk.
        chunks = (count + PREFILL_WIDE_GATE_CHUNK_TILE - 1) // PREFILL_WIDE_GATE_CHUNK_TILE
        # Balance on Cube row-tile boundaries so a chunk boundary plus one row
        # does not issue a separate gate, quantization and down for just that row.
        tiles = (count + PREFILL_FUSED_MAX_ROWS - 1) // PREFILL_FUSED_MAX_ROWS
        for chunk in pl.parallel(chunks):
            begin = (chunk * tiles // chunks) * PREFILL_FUSED_MAX_ROWS
            end = pl.min(count, ((chunk + 1) * tiles // chunks) * PREFILL_FUSED_MAX_ROWS)
            active_rows = end - begin
            chunk_rows = (active_rows + 15) // 16 * 16
            chunk_x = pl.slice(source, [chunk_rows, D], [begin, 0])
            chunk_scale = pl.slice(source_scale, [chunk_rows, 1], [begin, 0])
            chunk_route = pl.slice(route_weights, [1, chunk_rows], [0, begin])
            chunk_dest = pl.slice(output, [chunk_rows, D], [begin, 0])
            # Retire each chunk's gate accumulators and quantized activation
            # after its consumers finish. A full EP wave can route many such
            # chunks to one receiver while the surrounding MoE scope is open.
            with pl.scope():
                payload, scale = prefill_wide_routed_activation(
                    chunk_x, chunk_scale, chunk_route, w1, scale1, w3, scale3, active_rows,
                )
                gemm_int8_tiled_nz(
                    payload, scale, w2, scale2, chunk_dest, active_rows, MOE_INTER, D,
                    "routed_down", 128, 256, PREFILL_ROUTED_DOWN_ROW_TILE,
                )
    elif not prefill and TP_SIZE == 4 and count > 1 and count <= 16:
        _prefill_expert_single_tile(
            source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
            output, pl.cast(count, pl.INDEX), 16, True,
        )
    else:
        capacity = pl.max(16, (count + 15) // 16 * 16)
        hidden = pl.create_tensor([capacity, MOE_INTER], dtype=pl.BF16)
        expert_swiglu(
            source, source_scale, w1, scale1, w3, scale3, route_weights, hidden, count,
            D, MOE_INTER, EXPERT_N_TILE, EXPERT_K_TILE, SWIGLU_LIMIT, True, "routed_swiglu", False, prefill,
            PREFILL_ROUTED_GATE_ROW_TILE, PREFILL_ROUTED_GATE_N_TILE,
        )
        expert_down(
            hidden, w2, scale2, output, count, MOE_INTER, D, "routed_down", False, prefill, PREFILL_ROUTED_DOWN_ROW_TILE,
        )
    return output
