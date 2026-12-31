# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""BF16 checkpoint projections and residual MLP for 16- and 32-row activation tiles."""
import pypto.language as pl

# model config
HIDDEN = 1024
INTERMEDIATE = 3584
PACKED_MLP = 2 * INTERMEDIATE

# tiling
ROW_TILE = 16
MAX_ROWS = 32
RMS_TILE = 8
MLP_TILE = 256


def projection(width, columns):
    if width not in (1024, 2048, 3584) or columns <= 0 or columns % 32:
        raise ValueError("Unsupported Qwen3.5 projection dimensions")

    tile_n = 64 if columns % 64 == 0 else 32
    tile_k = 256
    blocks = columns // tile_n

    @pl.jit.inline
    def project(
        x: pl.Tensor,
        weight: pl.Tensor[[columns, width], pl.BF16],
        out: pl.Tensor,
    ):
        rows = pl.tensor.dim(x, 0)
        # Keep the FP32 accumulator on the cube. Its writeback rounds to BF16.
        for worker in pl.spmd(24, name_hint="linear"):
            # Each worker streams disjoint panels of immutable checkpoint weights.
            pl.set_cache_policy(weight, pl.CachePolicy.BYPASS)
            lhs = pl.tile.load(
                x, [0, 0], [MAX_ROWS, width], valid_shape=[rows, width], target_memory=pl.Mem.Mat,
            )
            for block in pl.range(worker, blocks, 24):
                col = block * tile_n
                acc = pl.tile.create([MAX_ROWS, tile_n], pl.FP32, target_memory=pl.Mem.Acc)
                for step in pl.pipeline(width // tile_k, stage=2):
                    k = step * tile_k
                    rhs = pl.tile.load(weight, [col, k], [tile_n, tile_k], target_memory=pl.Mem.Mat)
                    left = pl.tile.extract(lhs, 0, k, [MAX_ROWS, tile_k], target_memory=pl.Mem.Left)
                    right = pl.tile.move(pl.tile.transpose_view(rhs), pl.Mem.Right)
                    acc = pl.tile.matmul_acc(acc, left, right, init_cond=(step == 0))
                active = pl.tile.set_validshape(acc, rows, tile_n)
                out = pl.tile.store(active, [0, col], out)
        return out

    return project


gate_up_projection = projection(HIDDEN, PACKED_MLP)
down_projection = projection(INTERMEDIATE, HIDDEN)


@pl.jit.inline
def normalize(
    x: pl.Tensor,
    gamma: pl.Tensor,
    out: pl.Tensor,
):
    rows = pl.tensor.dim(x, 0)
    for half in pl.spmd(rows // RMS_TILE, name_hint="rms"):
        r = half * RMS_TILE
        xf = pl.cast(x[r:r + RMS_TILE, :], target_type=pl.FP32)
        norm = pl.add(pl.mul(pl.row_sum(pl.mul(xf, xf)), 1.0 / HIDDEN), 1e-6)
        inv = pl.rsqrt(norm, high_precision=True)
        y = pl.col_expand_mul(pl.row_expand_mul(xf, inv), gamma[:, :])
        out[r:r + RMS_TILE, :] = pl.cast(y, target_type=pl.BF16, mode="rint")
    return out


@pl.jit.inline
def mlp(
    x: pl.Tensor,
    normed: pl.Tensor,
    gate_up: pl.Tensor,
    down: pl.Tensor,
    out: pl.Tensor,
):
    rows = pl.tensor.dim(x, 0)
    packed = pl.create_tensor([rows, PACKED_MLP], dtype=pl.BF16)
    packed = gate_up_projection(normed, gate_up, packed)

    activated = pl.create_tensor([rows, INTERMEDIATE], dtype=pl.BF16)
    for worker in pl.spmd(rows // ROW_TILE * (INTERMEDIATE // MLP_TILE), name_hint="swiglu"):
        r = worker // (INTERMEDIATE // MLP_TILE) * ROW_TILE
        col = worker % (INTERMEDIATE // MLP_TILE) * MLP_TILE
        gate = pl.cast(packed[r:r + ROW_TILE, col:col + MLP_TILE], target_type=pl.FP32)
        up = pl.cast(packed[r:r + ROW_TILE, INTERMEDIATE + col:INTERMEDIATE + col + MLP_TILE], target_type=pl.FP32)
        silu = pl.div(gate, pl.add(pl.exp(pl.neg(gate)), 1.0))
        silu_bf = pl.cast(silu, target_type=pl.BF16, mode="rint")
        product = pl.mul(pl.cast(silu_bf, target_type=pl.FP32), up)
        activated[r:r + ROW_TILE, col:col + MLP_TILE] = pl.cast(product, target_type=pl.BF16, mode="rint")

    branch = pl.create_tensor([rows, HIDDEN], dtype=pl.BF16)
    branch = down_projection(activated, down, branch)
    for half in pl.spmd(rows // RMS_TILE, name_hint="residual"):
        r = half * RMS_TILE
        residual = pl.cast(x[r:r + RMS_TILE, :], target_type=pl.FP32)
        value = pl.cast(branch[r:r + RMS_TILE, :], target_type=pl.FP32)
        out[r:r + RMS_TILE, :] = pl.cast(pl.add(residual, value), target_type=pl.BF16, mode="rint")
    return out
