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

HIDDEN = 5120
INTERMEDIATE = 17408
ROW_TILE = 16
DECODE_TILE = 32
RMS_TILE = 1
MLP_TILE = 256
PACKED_MLP = 2 * INTERMEDIATE


@pl.jit.extern(core_type="aic", aic_source=Path(__file__).parent / "native/projection.cpp")
def cube_dot(
    x: pl.Tensor,
    weight: pl.Tensor,
    out: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INDEX],
    columns: pl.Scalar[pl.INDEX],
    bf16: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor: ...


def projection(width, columns, rows=ROW_TILE):
    @pl.jit.inline
    def project(x: pl.Tensor, weight: pl.Tensor, out: pl.Tensor):
        with pl.spmd(24, name_hint="bf16_dot"):
            out = cube_dot(x, weight, out, width, columns, 1, rows)
        return out

    return project


def build_norm_row(post):
    @pl.jit.inline
    def normalize(x: pl.Tensor, branch: pl.Tensor, gamma: pl.Tensor, out: pl.Tensor, r: pl.Scalar[pl.INDEX]):
        vals = pl.cast(x[r : r + 1, :], target_type=pl.FP32)
        if post:
            residual = pl.cast(branch[r : r + 1, :], target_type=pl.FP32)
            skip = pl.cast(pl.add(vals, residual), target_type=pl.BF16, mode="rint")
            out[r : r + 1, :] = skip
            vals = pl.cast(skip, target_type=pl.FP32)

        # Match the eight 640-wide reductions in the batched RMSNorm, including
        # their FP32 addition order. A scalar reduction tile is not DMA aligned.
        squares = pl.reshape(pl.mul(vals, vals), [8, 640])
        sums = pl.reshape(pl.row_sum(squares), [1, 8])
        ss = pl.read(sums, [0, 0])
        for lane in pl.unroll(1, 8):
            ss = ss + pl.read(sums, [0, lane])
        total = pl.mul(pl.full([1, 8], dtype=pl.FP32, value=1.0), ss)
        inv = pl.rsqrt(pl.add(pl.mul(total, 1.0 / HIDDEN), 1e-6), high_precision=True)
        weighted = pl.mul(pl.mul(vals, pl.read(inv, [0, 0])), gamma[:, :])
        normed = pl.cast(weighted, target_type=pl.BF16, mode="rint")
        if not post:
            out[r : r + 1, :] = normed
        return out, normed

    return normalize


def build_quantize(width, rows, *, normalize=False, post=False):
    """Quantize one row per vector core, optionally fusing input or residual RMSNorm."""
    # Keep both halves of a wide MLP row resident while sharing a single scale.
    panels = 2 if width == INTERMEDIATE else 1
    panel = width // panels
    strip = panel // 8
    normalize_row = build_norm_row(post)

    @pl.jit.inline
    def quantize(x: pl.Tensor, branch: pl.Tensor, gamma: pl.Tensor, out: pl.Tensor, q: pl.Tensor, scales: pl.Tensor):
        for r in pl.spmd(rows, name_hint="quantize_row"):
            if normalize:
                out, source = normalize_row(x, branch, gamma, out, r)
            else:
                source = x[r : r + 1, :panel]
            left = pl.reshape(pl.cast(source, target_type=pl.FP32), [8, strip])
            partial = pl.row_max(pl.abs(left))
            if panels == 2:
                right = pl.reshape(pl.cast(x[r : r + 1, panel:], target_type=pl.FP32), [8, strip])
                partial = pl.maximum(partial, pl.row_max(pl.abs(right)))

            # Broadcast the eight strip maxima before the final reduction. This
            # keeps the scale vector aligned and gives both panels the same peak.
            ones = pl.full([8, 8], dtype=pl.FP32, value=1.0)
            peaks = pl.col_expand_mul(ones, pl.reshape(partial, [1, 8]))
            peak = pl.maximum(pl.row_max(peaks), 1e-4)
            scales[r : r + 1, :] = pl.mul(pl.reshape(peak, [1, 8]), 1.0 / 127)
            scaled = pl.row_expand_div(pl.mul(left, 127.0), peak)
            rounded = pl.cast(scaled, target_type=pl.INT32, mode="rint")
            q[r : r + 1, :panel] = pl.reshape(pl.cast(rounded, target_type=pl.INT8, mode="trunc"), [1, panel])
            if panels == 2:
                scaled = pl.row_expand_div(pl.mul(right, 127.0), peak)
                rounded = pl.cast(scaled, target_type=pl.INT32, mode="rint")
                q[r : r + 1, panel:] = pl.reshape(pl.cast(rounded, target_type=pl.INT8, mode="trunc"), [1, panel])
        return out, q, scales

    if normalize:
        return quantize

    @pl.jit.inline
    def from_bf16(x: pl.Tensor, q: pl.Tensor, scales: pl.Tensor):
        # The normalization arguments disappear at specialization time.
        _, q, scales = quantize(x, x, x, x, q, scales)
        return q, scales

    return from_bf16


def build_quantized_projection(width, columns, rows, add_residual=False):
    # All callers provide whole 1024-wide K panels and whole 128-column N panels.
    cube_rows = max(16, min(128, rows))
    # Narrow mixed kernels use 256-channel tiles and one vector core per input row.
    mixed = rows <= 128 and columns % 256 == 0 and width in (HIDDEN, 6144, INTERMEDIATE)
    # Epilogues 0, 1, and 2 apply dequantization, SwiGLU, and residual addition.
    postop = 2 if add_residual else 0
    chunk = 1024
    dequant_rows = min(16, rows)
    quantize = build_quantize(width, rows)

    @pl.jit.inline
    def project(
        x: pl.Tensor,
        weight: pl.Tensor,
        scales: pl.Tensor,
        out: pl.Tensor,
        workspace: pl.Tensor,
        residual: pl.Tensor,
    ):
        if mixed:
            int_input = pl.create_tensor([rows, width], dtype=pl.INT8)
            scales_by_row = pl.create_tensor([rows, 8], dtype=pl.FP32)
            int_input, scales_by_row = quantize(x, int_input, scales_by_row)
            scratch = pl.reshape(workspace[: 48 * cube_rows * 256], [48, cube_rows * 256])
            with pl.spmd(24, name_hint="mixed_projection"):
                paired_dot(
                    int_input, weight, scales, scales_by_row, residual, scratch, out,
                    width, columns, rows, postop,
                )
        else:
            quantized = pl.create_tensor([rows, width], dtype=pl.INT8)
            if rows == 1:
                row_scales = pl.create_tensor([1, 8], dtype=pl.FP32)
                quantized, row_scales = quantize(x, quantized, row_scales)
            else:
                row_scales = pl.create_tensor([1, rows], dtype=pl.FP32)
                for half in pl.spmd(rows // 8, name_hint="quantize_row"):
                    r = half * 8
                    first = pl.cast(x[r : r + 8, 0:chunk], target_type=pl.FP32)
                    peak0 = pl.maximum(pl.row_max(pl.abs(first)), 1e-4)
                    for cb, (peak,) in pl.range(1, width // chunk, init_values=(peak0,)):
                        c = cb * chunk
                        values = pl.cast(x[r : r + 8, c : c + chunk], target_type=pl.FP32)
                        (maximum,) = pl.yield_(pl.maximum(peak, pl.row_max(pl.abs(values))))
                    row_scales[:, r : r + 8] = pl.reshape(pl.mul(maximum, 1.0 / 127), [1, 8])
                    for cb in pl.range(width // chunk):
                        c = cb * chunk
                        values = pl.cast(x[r : r + 8, c : c + chunk], target_type=pl.FP32)
                        scaled = pl.row_expand_div(pl.mul(values, 127.0), maximum)
                        rounded_int = pl.cast(scaled, target_type=pl.INT32, mode="rint")
                        quantized[r : r + 8, c : c + chunk] = pl.cast(
                            rounded_int, target_type=pl.INT8, mode="trunc"
                        )
            if rows > 128:
                acc = pl.reshape(workspace[: rows * columns], [rows, columns])
            else:
                acc = pl.create_tensor([rows, columns], dtype=pl.INT32)
            with pl.spmd(24, name_hint="integer_dot"):
                acc = cube_dot(quantized, weight, acc, width, columns, 0, rows)
            if rows == 1:
                for worker in pl.spmd(32, name_hint="dequant_single"):
                    for block in pl.range(worker, columns // 128, 32):
                        c = block * 128
                        value = pl.cast(acc[:, c : c + 128], target_type=pl.FP32)
                        channel = pl.mul(value, scales[:, c : c + 128])
                        result = pl.mul(channel, pl.read(row_scales, [0, 0]))
                        rounded = pl.cast(result, target_type=pl.BF16, mode="rint")
                        if add_residual:
                            out[:, c : c + 128] = pl.cast(
                                pl.add(
                                    pl.cast(residual[:, c : c + 128], target_type=pl.FP32),
                                    pl.cast(rounded, target_type=pl.FP32),
                                ),
                                target_type=pl.BF16,
                                mode="rint",
                            )
                        else:
                            out[:, c : c + 128] = rounded
            else:
                for worker in pl.spmd(32, name_hint="dequant"):
                    for tile in pl.range(worker, (rows // dequant_rows) * (columns // 128), 32):
                        r = tile // (columns // 128) * dequant_rows
                        c = tile % (columns // 128) * 128
                        value = pl.cast(acc[r : r + dequant_rows, c : c + 128], target_type=pl.FP32)
                        channel = pl.col_expand_mul(value, scales[:, c : c + 128])
                        result = pl.row_expand_mul(
                            channel, pl.reshape(row_scales[:, r : r + dequant_rows], [dequant_rows, 1])
                        )
                        rounded = pl.cast(result, target_type=pl.BF16, mode="rint")
                        if add_residual:
                            out[r : r + dequant_rows, c : c + 128] = pl.cast(
                                pl.add(
                                    pl.cast(residual[r : r + dequant_rows, c : c + 128], target_type=pl.FP32),
                                    pl.cast(rounded, target_type=pl.FP32),
                                ),
                                target_type=pl.BF16,
                                mode="rint",
                            )
                        else:
                            out[r:r + dequant_rows, c:c + 128] = rounded
        return out

    if add_residual:
        return project

    @pl.jit.inline
    def linear(x: pl.Tensor, weight: pl.Tensor, scales: pl.Tensor, out: pl.Tensor, workspace: pl.Tensor):
        out = project(x, weight, scales, out, workspace, x)
        return out

    return linear


def quantized_projection(width, columns, rows=ROW_TILE):
    scratch_words = max(rows * columns, 48 * max(16, min(128, rows)) * 256)
    project = build_quantized_projection(width, columns, rows)

    @pl.jit.inline
    def standalone(x: pl.Tensor, weight: pl.Tensor, scales: pl.Tensor, out: pl.Tensor):
        workspace = pl.create_tensor([scratch_words], dtype=pl.INT32)
        out = project(x, weight, scales, out, workspace)
        return out

    return standalone


def build_norm(rows):
    normalize_row = build_norm_row(False)

    @pl.jit.inline
    def normalize(
        x: pl.Tensor,
        gamma: pl.Tensor,
        out: pl.Tensor,
    ):
        if rows == 1:
            for r in pl.spmd(1, name_hint="rms"):
                out, _ = normalize_row(x, x, gamma, out, r)
        else:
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


@pl.jit.extern(
    core_type="mixed",
    aic_source=Path(__file__).parent / "native/gate_dot.cpp",
    aiv_source=Path(__file__).parent / "native/gate_activation.cpp",
    dual_aiv_dispatch=True,
)
def paired_dot(
    activations: pl.Tensor,
    weight: pl.Tensor,
    channel_scales: pl.Tensor,
    row_scales: pl.Tensor,
    residual: pl.Tensor,
    scratch: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INDEX],
    columns: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    postop: pl.Scalar[pl.INDEX],
) -> None: ...


def build_norm_projection(columns, rows):
    """Project the INT8 rows already produced by the input RMSNorm."""
    cube_rows = max(16, min(128, rows))

    @pl.jit.inline
    def project(
        quantized: pl.Tensor,
        row_scales: pl.Tensor,
        weight: pl.Tensor,
        channel_scales: pl.Tensor,
        out: pl.Tensor,
        workspace: pl.Tensor,
    ):
        scratch = pl.reshape(workspace[: 48 * cube_rows * 256], [48, cube_rows * 256])
        with pl.spmd(24, name_hint="norm_projection"):
            paired_dot(
                quantized,
                weight,
                channel_scales,
                row_scales,
                quantized,
                scratch,
                out,
                HIDDEN,
                columns,
                rows,
                0,
            )
        return out

    return project


def build_quantized_mlp(rows):
    """Project paired gate/up channels and add the rounded down-projection residual."""
    cube_rows = max(16, min(rows, 128))
    down_projection = build_quantized_projection(INTERMEDIATE, HIDDEN, rows, True)

    @pl.jit.inline
    def mlp(
        x: pl.Tensor,
        quantized: pl.Tensor,
        row_scales: pl.Tensor,
        gate_up: pl.Tensor,
        gate_scales: pl.Tensor,
        down: pl.Tensor,
        down_scales: pl.Tensor,
        out: pl.Tensor,
        workspace: pl.Tensor,
    ):
        activated = pl.create_tensor([rows, INTERMEDIATE], dtype=pl.BF16)
        scratch = pl.reshape(workspace[: 48 * cube_rows * 256], [48, cube_rows * 256])
        with pl.spmd(24, name_hint="gate_projection_swiglu"):
            paired_dot(
                quantized,
                gate_up,
                gate_scales,
                row_scales,
                quantized,
                scratch,
                activated,
                HIDDEN,
                PACKED_MLP,
                rows,
                1,
            )
        out = down_projection(activated, down, down_scales, out, workspace, x)
        return out

    return mlp


def build_mlp(rows, normalize, *, prenormalized=False):
    """Run the MLP with a normalized activation or the caller's RMSNorm weights."""
    quantized_mlp = build_quantized_mlp(rows)
    quantize = build_quantize(HIDDEN, rows)

    @pl.jit.inline
    def from_normalized(
        skip: pl.Tensor,
        normed: pl.Tensor,
        gate_up: pl.Tensor,
        gate_scales: pl.Tensor,
        down: pl.Tensor,
        down_scales: pl.Tensor,
        out: pl.Tensor,
        workspace: pl.Tensor,
    ):
        quantized = pl.create_tensor([rows, HIDDEN], dtype=pl.INT8)
        row_scales = pl.create_tensor([rows, 8], dtype=pl.FP32)
        quantized, row_scales = quantize(normed, quantized, row_scales)
        out = quantized_mlp(
            skip, quantized, row_scales, gate_up, gate_scales, down, down_scales, out, workspace
        )
        return out

    if prenormalized:
        return from_normalized
    scratch_words = max(48 * max(16, min(128, rows)) * 256, rows * PACKED_MLP)

    @pl.jit.inline
    def standalone(
        x: pl.Tensor,
        gamma: pl.Tensor,
        gate_up: pl.Tensor,
        gate_scales: pl.Tensor,
        down: pl.Tensor,
        down_scales: pl.Tensor,
        out: pl.Tensor,
        workspace: pl.Tensor,
    ):
        normed = pl.create_tensor([rows, HIDDEN], dtype=pl.BF16)
        normed = normalize(x, gamma, normed)
        local_scratch = pl.create_tensor([scratch_words], dtype=pl.INT32)
        out = from_normalized(x, normed, gate_up, gate_scales, down, down_scales, out, local_scratch)
        return out

    return standalone
