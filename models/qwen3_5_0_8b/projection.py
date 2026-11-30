# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""BF16 checkpoint projections and residual MLP for a 16-row activation tile."""
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

ROWS = 16
HIDDEN = 1024
INTERMEDIATE = 3584


@pl.jit.extern(
    core_type="aic", aic_source=Path(__file__).parent / "native/projection.cpp",
    include_dirs=(pto_isa_include_dir(),),
)
def cube_projection(x: pl.Tensor, weight: pl.Tensor, out: pl.Out[pl.Tensor],
                    width: pl.Scalar[pl.INDEX], columns: pl.Scalar[pl.INDEX]) -> pl.Tensor: ...


def projection(width, columns):
    if width not in (1024, 2048, 3584) or columns <= 0 or columns % 32:
        raise ValueError("Unsupported Qwen3.5 projection dimensions")

    @pl.jit.inline
    def project(x: pl.Tensor[[ROWS, width], pl.BF16], weight: pl.Tensor[[columns, width], pl.BF16],
                out: pl.Out[pl.Tensor[[ROWS, columns], pl.BF16]]):
        with pl.spmd(24, name_hint="linear"):
            out = cube_projection(x, weight, out, width, columns)
        return out

    return project


gate_up_projection = projection(HIDDEN, 2 * INTERMEDIATE)
down_projection = projection(INTERMEDIATE, HIDDEN)


@pl.jit.inline
def normalize(x: pl.Tensor, gamma: pl.Tensor, out: pl.Out[pl.Tensor]):
    for half in pl.spmd(2, name_hint="rms"):
        r = half * 8
        xf = pl.cast(x[r:r + 8, :], target_type=pl.FP32)
        norm = pl.add(pl.mul(pl.row_sum(pl.mul(xf, xf)), 1.0 / HIDDEN), 1e-6)
        inv = pl.rsqrt(norm, high_precision=True)
        y = pl.col_expand_mul(pl.row_expand_mul(xf, inv), gamma[:, :])
        out[r:r + 8, :] = pl.cast(y, target_type=pl.BF16, mode="rint")
    return out


@pl.jit.inline
def mlp(x: pl.Tensor, gamma: pl.Tensor, gate_up: pl.Tensor, down: pl.Tensor, out: pl.Out[pl.Tensor]):
    normed = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
    normed = normalize(x, gamma, normed)
    packed = pl.create_tensor([ROWS, 2 * INTERMEDIATE], dtype=pl.BF16)
    packed = gate_up_projection(normed, gate_up, packed)
    activated = pl.create_tensor([ROWS, INTERMEDIATE], dtype=pl.BF16)
    for worker in pl.spmd(14, name_hint="swiglu"):
        col = worker * 256
        gate = pl.cast(packed[:, col:col + 256], target_type=pl.FP32)
        up = pl.cast(packed[:, INTERMEDIATE + col:INTERMEDIATE + col + 256], target_type=pl.FP32)
        silu = pl.div(gate, pl.add(pl.exp(pl.neg(gate)), 1.0))
        silu_bf = pl.cast(silu, target_type=pl.BF16, mode="rint")
        product = pl.mul(pl.cast(silu_bf, target_type=pl.FP32), up)
        activated[:, col:col + 256] = pl.cast(product, target_type=pl.BF16, mode="rint")
    branch = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
    branch = down_projection(activated, down, branch)
    for half in pl.spmd(2, name_hint="residual"):
        r = half * 8
        residual = pl.cast(x[r:r + 8, :], target_type=pl.FP32)
        value = pl.cast(branch[r:r + 8, :], target_type=pl.FP32)
        out[r:r + 8, :] = pl.cast(pl.add(residual, value), target_type=pl.BF16, mode="rint")
    return out
