# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""BF16 checkpoint projections and residual MLP for 16- and 32-row activation tiles."""
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

# model config
HIDDEN = 1024
INTERMEDIATE = 3584
PACKED_MLP = 2 * INTERMEDIATE

# tiling
ROW_TILE = 16
MAX_ROWS = 32
RMS_TILE = 8
MLP_TILE = 256


@pl.jit.extern(
    core_type="aic", aic_source=Path(__file__).parent / "native/projection.cpp",
    include_dirs=(pto_isa_include_dir(),),
)
def cube_projection(
    x: pl.Tensor,
    weight: pl.Tensor,
    out: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INDEX],
    columns: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor: ...


def projection(width, columns):
    if width not in (1024, 2048, 3584) or columns <= 0 or columns % 32:
        raise ValueError("Unsupported Qwen3.5 projection dimensions")

    @pl.jit.inline
    def project(
        x: pl.Tensor,
        weight: pl.Tensor[[columns, width], pl.BF16],
        out: pl.Tensor,
    ):
        rows = pl.tensor.dim(x, 0)
        with pl.spmd(24, name_hint="linear"):
            out = cube_projection(x, weight, out, width, columns, rows)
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
