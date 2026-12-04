# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""M16 MXFP8 projection and activation quantization dispatch."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import RMS_EPS
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, MX_GROUP

KERNELS = Path(__file__).parent / "kernels"
MX_TILE = 64


@pl.jit.extern(core_type="aic", source=KERNELS / "mxfp8_projection_m16.cpp", include_dirs=(pto_isa_include_dir(),))
def _project(
    payload: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scales: pl.Tensor,
    out: pl.Out[pl.Tensor],
    k: pl.Scalar[pl.INDEX],
    n: pl.Scalar[pl.INDEX],
    batches: pl.Scalar[pl.INDEX],
    fp32: pl.Scalar[pl.INDEX],
    n_tile: pl.Scalar[pl.INDEX],
    start: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    splits: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.extern(core_type="aiv", source=KERNELS / "activation_mxfp8_m16.cpp", include_dirs=(pto_isa_include_dir(),))
def _activation(
    gate: pl.Tensor,
    up: pl.Tensor,
    weights: pl.Tensor,
    counts: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INDEX],
    valid: pl.Scalar[pl.INDEX],
    batches: pl.Scalar[pl.INDEX],
    swiglu: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return payload, scales


@pl.jit.inline(auto_scope=False)
def project(
    a: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor, codes: pl.Tensor,
    out: pl.Tensor, k: pl.constexpr, n: pl.constexpr, batches: pl.constexpr = 1,
    fp32: pl.constexpr = 0, n_tile: pl.constexpr = 64, dep: pl.Scalar[pl.TASK_ID] = None,
):
    """Project one or more physical M16 activation matrices."""
    tiles = batches * (n // n_tile)
    workers = pl.min(tiles, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="mx_projection", deps=[dep], allow_early_resolve=True) as ready:
        out = _project(a, scales, weight, codes, out, k, n, batches, fp32, n_tile, 0, n, 1)
    return out, ready


@pl.jit.inline(auto_scope=False)
def quantize(
    x: pl.Tensor, weights: pl.Tensor, counts: pl.Tensor, width: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID] = None,
):
    """Pack OCP E4M3 activation and paired E8M0 scales."""
    payload = pl.create_tensor([M_TILE, width], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, M_TILE * width // MX_GROUP], dtype=pl.UINT8)
    workers = pl.min(width // MX_TILE, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="mx_activation", deps=[ready]) as quantized:
        payload, scales = _activation(x, x, weights, counts, payload, scales, width, width, 1, 0)
    return payload, scales, quantized


@pl.jit.extern(core_type="aiv", source=KERNELS / "hc_collapse_rms_quant.cpp",
               include_dirs=(pto_isa_include_dir(),))
def _rms_quant(
    source: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, counts: pl.Tensor,
    normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], collapse: pl.Scalar[pl.INDEX],
    emit: pl.Scalar[pl.INDEX], eps: pl.Scalar[pl.FP32],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor]:
    return normalized, payload, scales


@pl.jit.extern(core_type="aiv", source=KERNELS / "qnorm_quant.cpp", include_dirs=(pto_isa_include_dir(),))
def _qnorm_quant(
    source: pl.Tensor, norm: pl.Tensor, counts: pl.Tensor,
    normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], eps: pl.Scalar[pl.FP32],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor]:
    return normalized, payload, scales


@pl.jit.extern(core_type="aiv", source=KERNELS / "hc_rms_norm_quant_fast.cpp", include_dirs=(pto_isa_include_dir(),))
def _rms_norm_quant_fast(
    collapsed: pl.Tensor, squares: pl.Tensor, norm: pl.Tensor, counts: pl.Tensor,
    normalized: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], emit: pl.Scalar[pl.INDEX], eps: pl.Scalar[pl.FP32],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor]:
    return normalized, payload, scales


@pl.jit.inline(auto_scope=False)
def rms_input_buffers(rows: pl.constexpr, width: pl.constexpr):
    collapsed = pl.create_tensor([rows, width], dtype=pl.FP32)
    squares = pl.create_tensor([rows, 32], dtype=pl.FP32)
    return collapsed, squares


@pl.jit.inline(auto_scope=False)
def rms_quant(
    source: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, counts: pl.Tensor,
    normalized: pl.Tensor, width: pl.constexpr, rows: pl.constexpr, collapse: pl.constexpr,
    emit: pl.constexpr, dep: pl.Scalar[pl.TASK_ID],
):
    """Normalize rows and optionally emit the paired E8M0 scales."""
    payload = pl.create_tensor([M_TILE, width], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, M_TILE * width // MX_GROUP], dtype=pl.UINT8)
    if collapse:
        with pl.spmd(M_TILE, name_hint="rms_quant", deps=[dep], allow_early_resolve=True) as collapsed:
            normalized, payload, scales = _rms_quant(
                source, incoming, norm, counts, normalized, payload, scales, width, rows, collapse, emit, RMS_EPS)
        ready = collapsed
    else:
        workers = pl.min(rows * (width // 256) + 2, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="qnorm_quant", deps=[dep], allow_early_resolve=True) as quantized:
            normalized, payload, scales = _qnorm_quant(source, norm, counts, normalized, payload, scales, rows, RMS_EPS)
        ready = quantized
    return normalized, payload, scales, ready


@pl.jit.inline(auto_scope=False)
def rms_quant_prepared(
    source: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, counts: pl.Tensor, normalized: pl.Tensor,
    prepared: pl.Tensor, squares: pl.Tensor, width: pl.constexpr, rows: pl.constexpr, emit: pl.constexpr,
    use_prepared: pl.Scalar[pl.INDEX],
):
    """Consume receive-side RMS partials when the preceding sublayer produced them."""
    if use_prepared != 0:
        payload = pl.create_tensor([M_TILE, width], dtype=pl.FP8E4M3FN)
        scales = pl.create_tensor([1, M_TILE * width // MX_GROUP], dtype=pl.UINT8)
        with pl.spmd(32, name_hint="rms_norm_quant_fast", allow_early_resolve=True) as ready:
            normalized, payload, scales = _rms_norm_quant_fast(
                prepared, squares, norm, counts, normalized, payload, scales, rows, emit, RMS_EPS)
    else:
        start = pl.system.task_invalid()
        normalized, payload, scales, ready = rms_quant(
            source, incoming, norm, counts, normalized, width, rows, 1, emit, start)
    return normalized, payload, scales, ready


@pl.jit.inline(auto_scope=False)
def activate(
    gate: pl.Tensor, up: pl.Tensor, weights: pl.Tensor, counts: pl.Tensor,
    width: pl.constexpr, valid: pl.constexpr, batches: pl.constexpr,
    gate_ready: pl.Scalar[pl.TASK_ID], up_ready: pl.Scalar[pl.TASK_ID],
):
    """Apply clamped, weighted SwiGLU followed by upward MXFP8 quantization."""
    payload = pl.create_tensor([batches, M_TILE, width], dtype=pl.FP8E4M3FN)
    codes = pl.create_tensor([batches, 1, M_TILE * width // MX_GROUP], dtype=pl.UINT8)
    workers = pl.min(batches * (width // MX_TILE), 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="expert_swiglu", deps=[gate_ready, up_ready]) as ready:
        payload, codes = _activation(gate, up, weights, counts, payload, codes, width, valid, batches, 1)
    return payload, codes, ready


@pl.jit.inline(auto_scope=False)
def project_band(
    payload: pl.Tensor, scales: pl.Tensor, w: pl.Tensor, ws: pl.Tensor, out: pl.Tensor,
    k: pl.constexpr, n: pl.constexpr, width: pl.constexpr, n_tile: pl.constexpr,
    begin: pl.Scalar[pl.INDEX], dep: pl.Scalar[pl.TASK_ID],
):
    """Publish one independent FP32 output-column band."""
    workers = pl.min(width // n_tile, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="mx_projection_band", deps=[dep], allow_early_resolve=True) as ready:
        out = _project(payload, scales, w, ws, out, k, n, 1, 1, n_tile, begin, width, 1)
    return out, ready
