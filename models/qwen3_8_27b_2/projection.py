# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dynamic row quantization, packed integer projections and residual MLP."""
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

HIDDEN = 5120
INTERMEDIATE = 17408
ROW_TILE = 16
RMS_TILE = 1
MLP_TILE = 256
PACKED_MLP = 2 * INTERMEDIATE


@pl.jit.extern(core_type="aic", aic_source=Path(__file__).parent / "native/projection.cpp",
               include_dirs=(pto_isa_include_dir(),))
def cube_dot(x: pl.Tensor, weight: pl.Tensor, out: pl.Out[pl.Tensor],
                width: pl.Scalar[pl.INDEX], columns: pl.Scalar[pl.INDEX], bf16: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX]) -> pl.Tensor: ...


def projection(width, columns, rows=ROW_TILE):
    @pl.jit.inline
    def project(x: pl.Tensor, weight: pl.Tensor, out: pl.Tensor):
        with pl.spmd(24, name_hint="bf16_dot"):
            out = cube_dot(x, weight, out, width, columns, 1, rows)
        return out

    return project


def quantized_projection(width, columns, rows=ROW_TILE):
    # All callers provide whole 1024-wide K panels and whole 128-column N panels.
    chunk = 256

    @pl.jit.inline
    def project(x: pl.Tensor, weight: pl.Tensor, scales: pl.Tensor, out: pl.Tensor):
        quantized = pl.create_tensor([rows, width], dtype=pl.INT8)
        row_scales = pl.create_tensor([1, rows], dtype=pl.FP32)
        for half in pl.spmd(rows // 8, name_hint="quantize_row"):
            r = half * 8
            first = pl.cast(x[r:r+8, 0:chunk], target_type=pl.FP32)
            peak0 = pl.maximum(pl.row_max(pl.abs(first)), 1e-4)
            for cb, (peak,) in pl.range(1, width // chunk, init_values=(peak0,)):
                c = cb * chunk
                values = pl.cast(x[r:r+8, c:c+chunk], target_type=pl.FP32)
                maximum, = pl.yield_(pl.maximum(peak, pl.row_max(pl.abs(values))))
            row_scales[:, r:r+8] = pl.reshape(pl.mul(maximum, 1.0 / 127), [1, 8])
            for cb in pl.range(width // chunk):
                c = cb * chunk
                values = pl.cast(x[r:r+8, c:c+chunk], target_type=pl.FP32)
                scaled = pl.row_expand_div(pl.mul(values, 127.0), maximum)
                rounded = pl.cast(scaled, target_type=pl.INT32, mode="rint")
                quantized[r:r+8, c:c+chunk] = pl.cast(rounded, target_type=pl.INT8, mode="trunc")
        acc = pl.create_tensor([rows, columns], dtype=pl.INT32)
        with pl.spmd(24, name_hint="integer_dot"):
            acc = cube_dot(quantized, weight, acc, width, columns, 0, rows)
        for worker in pl.spmd(32, name_hint="dequant"):
            for tile in pl.range(worker, (rows // 16) * (columns // 128), 32):
                r = tile // (columns // 128) * 16
                c = tile % (columns // 128) * 128
                value = pl.cast(acc[r:r+16, c:c+128], target_type=pl.FP32)
                channel = pl.col_expand_mul(value, scales[:, c:c+128])
                result = pl.row_expand_mul(channel, pl.reshape(row_scales[:, r:r+16], [16, 1]))
                out[r:r+16, c:c+128] = pl.cast(result, target_type=pl.BF16, mode="rint")
        return out

    return project


def build_norm(rows):
    @pl.jit.inline
    def normalize(
        x: pl.Tensor,
        gamma: pl.Tensor,
        out: pl.Tensor,
    ):
        for half in pl.spmd(rows // 8, name_hint="rms"):
            r = half * 8
            first = pl.cast(x[r:r+8, :640], target_type=pl.FP32)
            start = pl.row_sum(pl.mul(first, first))
            for cb, (total,) in pl.range(1, HIDDEN // 640, init_values=(start,)):
                c = cb * 640
                xf = pl.cast(x[r:r+8, c:c+640], target_type=pl.FP32)
                ss, = pl.yield_(pl.add(total, pl.row_sum(pl.mul(xf, xf))))
            inv = pl.rsqrt(pl.add(pl.mul(ss, 1.0 / HIDDEN), 1e-6), high_precision=True)
            for cb in pl.range(HIDDEN // 640):
                c = cb * 640
                xf = pl.cast(x[r:r+8, c:c+640], target_type=pl.FP32)
                y = pl.col_expand_mul(pl.row_expand_mul(xf, inv), gamma[:, c:c+640])
                out[r:r+8, c:c+640] = pl.cast(y, target_type=pl.BF16, mode="rint")
        return out


    return normalize


def build_mlp(rows, normalize):
    gate_up_projection = quantized_projection(HIDDEN, PACKED_MLP, rows)
    down_projection = quantized_projection(INTERMEDIATE, HIDDEN, rows)

    @pl.jit.inline
    def mlp(
        x: pl.Tensor,
        gamma: pl.Tensor,
        gate_up: pl.Tensor,
        gate_scales: pl.Tensor,
        down: pl.Tensor,
        down_scales: pl.Tensor,
        out: pl.Tensor,
    ):
        normed = pl.create_tensor([rows, HIDDEN], dtype=pl.BF16)
        normed = normalize(x, gamma, normed)

        packed = pl.create_tensor([rows, PACKED_MLP], dtype=pl.BF16)
        packed = gate_up_projection(normed, gate_up, gate_scales, packed)

        activated = pl.create_tensor([rows, INTERMEDIATE], dtype=pl.BF16)
        for worker in pl.spmd(32, name_hint="swiglu"):
            for tile in pl.range(worker, rows // 16 * (INTERMEDIATE // MLP_TILE), 32):
                r = tile // (INTERMEDIATE // MLP_TILE) * 16
                col = tile % (INTERMEDIATE // MLP_TILE) * MLP_TILE
                gate = pl.cast(packed[r:r+16, col:col + MLP_TILE], target_type=pl.FP32)
                up = pl.cast(packed[r:r+16, INTERMEDIATE + col:INTERMEDIATE + col + MLP_TILE], target_type=pl.FP32)
                silu = pl.div(gate, pl.add(pl.exp(pl.neg(gate)), 1.0))
                silu_bf = pl.cast(silu, target_type=pl.BF16, mode="rint")
                product = pl.mul(pl.cast(silu_bf, target_type=pl.FP32), up)
                activated[r:r+16, col:col + MLP_TILE] = pl.cast(product, target_type=pl.BF16, mode="rint")

        branch = pl.create_tensor([rows, HIDDEN], dtype=pl.BF16)
        branch = down_projection(activated, down, down_scales, branch)
        for half in pl.spmd(rows // RMS_TILE, name_hint="residual"):
            r = half * RMS_TILE
            residual = pl.cast(x[r:r + RMS_TILE, :], target_type=pl.FP32)
            value = pl.cast(branch[r:r + RMS_TILE, :], target_type=pl.FP32)
            out[r:r + RMS_TILE, :] = pl.cast(pl.add(residual, value), target_type=pl.BF16, mode="rint")
        return out

    return mlp
