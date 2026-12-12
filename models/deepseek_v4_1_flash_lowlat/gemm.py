# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""BF16, MXFP8 and routed MXFP4 GEMM kernels and Torch references."""

import pypto.language as pl
import torch

from .quant import (
    MX_GROUP,
    QUANT_K_TILE,
    _quantize_mxfp8_activation,
    decode_e8m0,
    unpack_mx_b_scale,
)

# tiling
MX_M_TILE = 16
MX_K_TILE = QUANT_K_TILE


@pl.jit.inline(auto_scope=False)
def _gemm_bf16_to_bf16(
    source: pl.Tensor,
    weight: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.constexpr,
    output_width: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    workers: pl.constexpr,
    name_hint: pl.constexpr,
    route: pl.Tensor,
    guarded: pl.constexpr,
):
    """Project ND activations with NZ weights and store BF16 through Fixpipe."""
    blocks = (num_tokens + 16 - 1) // 16 * (output_width // n_tile)
    task_workers = pl.max(pl.min(blocks, workers), 1)
    with pl.spmd(task_workers, name_hint=name_hint):
        worker = pl.tile.get_block_idx()
        active_blocks = blocks
        if guarded:
            if pl.read(route, [0]) == 0:
                active_blocks = pl.cast(0, pl.INDEX)
        for block in pl.range(worker, active_blocks, task_workers):
            row = block // (output_width // n_tile) * 16
            col = block % (output_width // n_tile) * n_tile
            rows = pl.min(16, num_tokens - row)
            acc = pl.tile.create([16, n_tile], dtype=pl.FP32)
            for k in pl.range(0, width, k_tile):
                a = pl.load(source, [row, k], [16, k_tile], valid_shape=[rows, k_tile])
                w = pl.load(weight, [k, col], [k_tile, n_tile], target_memory=pl.MemorySpace.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                acc = pl.matmul_acc(acc, a, w, init_cond=(k == 0))
            value = pl.set_validshape(acc, rows, n_tile)
            output = pl.store(value, [row, col], output)
    return output


@pl.jit.inline(auto_scope=False)
def gemm_bf16_to_bf16(
    source: pl.Tensor,
    weight: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.constexpr,
    output_width: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    workers: pl.constexpr,
    name_hint: pl.constexpr,
):
    """Project ND activations with NZ weights and store BF16 through Fixpipe."""
    return _gemm_bf16_to_bf16(
        source, weight, output, num_tokens, width, output_width, n_tile, k_tile,
        workers, name_hint, route=source, guarded=False,
    )


def golden_mxfp8_linear_grouped_sum(
    x: torch.Tensor,
    weight: torch.Tensor,
    packed_weight_scale: torch.Tensor | None,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Evaluate a linear projection with an optional explicit output dtype."""
    if packed_weight_scale is None:
        if output_dtype is not None:
            return torch.matmul(x.float(), weight.float()).to(output_dtype)
        return torch.matmul(x, weight)
    activation, activation_scale = _quantize_mxfp8_activation(x, scale_alg=0)
    logical_scale = unpack_mx_b_scale(packed_weight_scale)
    weight_scale = decode_e8m0(logical_scale)
    weight_groups = weight.float().unflatten(0, (-1, MX_GROUP))
    partials = torch.einsum("...gk,gkn->...gn", activation.float(), weight_groups)
    partials = partials * activation_scale.unsqueeze(-1) * weight_scale
    return partials.sum(dim=-2).to(output_dtype or x.dtype)


@pl.jit.inline
def _mx_projection_tile(
    payload: pl.Tensor, scales_a: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], scales_b: pl.Tensor,
    row: pl.Scalar[pl.INDEX], bank: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
    width: pl.constexpr, k_tile: pl.constexpr, n_tile: pl.constexpr,
    banks: pl.constexpr, batched_nz: pl.constexpr, scale_slot: pl.Scalar[pl.INDEX],
    stream_weight: pl.constexpr,
):
    """Project one tile with NZ weights and rank-local packed MX scales."""
    raw_a = pl.tensor.view(scales_a, [scales_a.shape[0] * scales_a.shape[1]], layout=pl.ND)
    scale_band = pl.tensor.view(raw_a, [16 * (width // MX_GROUP)], offsets=[row * (width // MX_GROUP)])
    scales_zz = pl.tensor.view(scale_band, [16, width // MX_GROUP], layout=pl.MX_A_ZZ)
    # Each routed expert owns an entire MX_B_NN matrix in one scales_b row.
    raw_b = pl.tensor.view(scales_b, [scales_b.shape[0] * scales_b.shape[1]], layout=pl.ND)
    if batched_nz:
        groups = width // MX_GROUP
        offset = scale_slot * scales_b.shape[1] + col * groups
    else:
        groups = banks * (width // MX_GROUP)
        offset = col * groups
    column_panel = pl.tensor.view(raw_b, [groups * n_tile], offsets=[offset])
    scales_nn = pl.tensor.view(column_panel, [groups, n_tile], layout=pl.MX_B_NN)
    bank_k = bank * width
    acc = pl.tile.create([16, n_tile], pl.FP32, target_memory=pl.Mem.Acc)
    for k in pl.pipeline(0, width, k_tile, stage=2):
        weight_k = bank_k + k
        x = pl.load(payload, [row, k], [16, k_tile], target_memory=pl.Mem.Mat)
        sx = pl.load(scales_zz, [0, k // MX_GROUP], [16, k_tile // MX_GROUP], target_memory=pl.Mem.Mat)
        if batched_nz:
            panel = pl.load(weight, [bank, k, col], [1, k_tile, n_tile], target_memory=pl.Mem.Mat)
            w = pl.reshape(panel, [k_tile, n_tile])
        elif stream_weight:
            w = pl.load(weight, [weight_k, col], [k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        else:
            w = pl.load(weight, [weight_k, col], [k_tile, n_tile], target_memory=pl.Mem.Mat)
        scale_k = weight_k
        if batched_nz:
            scale_k = k
        sw = pl.load(scales_nn, [scale_k // MX_GROUP, 0], [k_tile // MX_GROUP, n_tile], target_memory=pl.Mem.Mat)
        if k == 0:
            acc = pl.matmul_mx(x, sx, w, sw)
        else:
            acc = pl.matmul_mx_acc(acc, x, sx, w, sw)
    return acc


@pl.jit.inline
def mx_projection_tile(
    payload: pl.Tensor, scales_a: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], scales_b: pl.Tensor,
    row: pl.Scalar[pl.INDEX], bank: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
    width: pl.constexpr, k_tile: pl.constexpr, n_tile: pl.constexpr,
    banks: pl.constexpr, batched_nz: pl.constexpr, scale_slot: pl.Scalar[pl.INDEX],
):
    return _mx_projection_tile(payload, scales_a, weight, scales_b, row, bank, col, width, k_tile, n_tile,
                               banks, batched_nz, scale_slot, stream_weight=False)
