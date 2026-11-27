# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Independent M16 query and shared KV branches with rotary cache publication."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import D, HEAD_DIM, Q_LORA, RMS_EPS
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS, _project, quantize, rms_quant
from models.deepseek_v4_1_flash_lowlat.utils import (
    FP8, activation_values, quantize_activation, rms_norm, rope, weight_fixture, weight_values,
)
from models.deepseek_v4_1_flash_lowlat.validation import validate

WINDOW_BYTES = 544


@pl.jit.extern(core_type="aiv", source=KERNELS / "rope_heads.cpp", include_dirs=(pto_isa_include_dir(),))
def _rope(
    x: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, out: pl.Out[pl.Tensor],
    heads: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], inverse: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.extern(core_type="aiv", source=KERNELS / "window_publish.cpp", include_dirs=(pto_isa_include_dir(),))
def _publish(
    x: pl.Tensor, weight: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor], rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return cache


@pl.jit.inline(auto_scope=False)
def rotate_heads(
    x: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, output: pl.Tensor,
    heads: pl.constexpr, rows: pl.constexpr, inverse: pl.constexpr, dep: pl.Scalar[pl.TASK_ID],
):
    workers = pl.min(M_TILE * heads, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="head_rope", deps=[dep], allow_early_resolve=True) as ready:
        output = _rope(x, cos, sin, output, heads, rows, inverse)
    return output, ready


@pl.jit.extern(core_type="aic", source=KERNELS / "qkv_a_fused_m16.cpp", include_dirs=(pto_isa_include_dir(),))
def _qkv_a(
    payload: pl.Tensor, scales: pl.Tensor, qa: pl.Tensor, qa_scales: pl.Tensor,
    kv: pl.Tensor, kv_scales: pl.Tensor, query: pl.Out[pl.Tensor], cache: pl.Out[pl.Tensor],
    hidden: pl.Scalar[pl.INDEX], query_width: pl.Scalar[pl.INDEX], kv_width: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return query, cache


@pl.jit.inline(auto_scope=False)
def project_unrotated_query(
    a: pl.Tensor, sa: pl.Tensor, counts: pl.Tensor,
    qa: pl.Tensor, ascale: pl.Tensor, qb: pl.Tensor, bscale: pl.Tensor, kv: pl.Tensor, kvscale: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor,
    query: pl.Tensor, cache: pl.Tensor, rows: pl.constexpr, heads: pl.constexpr, q_width: pl.constexpr,
    dep: pl.Scalar[pl.TASK_ID],
):
    """Launch Q-A and WKV from the same input without a branch-order dependency."""
    raw_q = pl.create_tensor([M_TILE, Q_LORA], dtype=pl.BF16)
    raw_kv = pl.create_tensor([M_TILE, HEAD_DIM], dtype=pl.BF16)
    workers = pl.min((Q_LORA + HEAD_DIM) // 64, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="qkv_a", deps=[dep], allow_early_resolve=True) as projected:
        raw_q, raw_kv = _qkv_a(a, sa, qa, ascale, kv, kvscale, raw_q, raw_kv, D, Q_LORA, HEAD_DIM)
    with pl.spmd(rows, name_hint="window_publish", deps=[projected]) as published:
        cache = _publish(raw_kv, kvnorm, cos, sin, slots, cache, rows)
    latent = pl.create_tensor([M_TILE, Q_LORA], dtype=pl.BF16)
    latent, q, q_scale, q_quant = rms_quant(raw_q, raw_q, qnorm, counts, latent, Q_LORA, rows, 0, 1, projected)
    qb_workers = pl.min(q_width // 128, pl.system.available_cluster_count())
    with pl.spmd(qb_workers, name_hint="q_b", deps=[q_quant, published], allow_early_resolve=True) as ready:
        query = _project(q, q_scale, qb, bscale, query, Q_LORA, q_width, 1, 0, 128, 0, q_width, 1)
    return query, cache, ready, published, latent, q_quant, q, q_scale


@pl.jit.inline(auto_scope=False)
def qkv_project(
    a: pl.Tensor, sa: pl.Tensor, counts: pl.Tensor,
    qa: pl.Tensor, ascale: pl.Tensor, qb: pl.Tensor, bscale: pl.Tensor, kv: pl.Tensor, kvscale: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor,
    query: pl.Tensor, cache: pl.Tensor, rows: pl.constexpr, heads: pl.constexpr, q_width: pl.constexpr,
    dep: pl.Scalar[pl.TASK_ID],
):
    unrotated = pl.create_tensor([M_TILE, q_width], dtype=pl.BF16)
    unrotated, cache, qb_ready, published, latent, q_quant, _payload, _codes = project_unrotated_query(
        a, sa, counts, qa, ascale, qb, bscale, kv, kvscale, qnorm, kvnorm, cos, sin, slots,
        unrotated, cache, rows, heads, q_width, dep,
    )
    query, ready = rotate_heads(unrotated, cos, sin, query, heads, rows, 0, qb_ready)
    return query, cache, ready, published, latent, q_quant


def golden_qkv(x, qa, qb, kv, qnorm, kvnorm, cos, sin):
    a, s = quantize_activation(x)
    a = activation_values(a, s)
    qr = rms_norm((a @ qa).bfloat16(), qnorm, RMS_EPS)
    q, s = quantize_activation(qr)
    query = (activation_values(q, s) @ qb).bfloat16().unflatten(-1, (-1, HEAD_DIM))
    key_value = rms_norm((a @ kv).bfloat16(), kvnorm, RMS_EPS)
    return rope(query, cos, sin), rope(key_value, cos, sin)


def golden_window(cache, rows, slots):
    result = cache.clone()
    payload, codes = quantize_activation(rows, upward=True)
    scale = torch.ldexp(torch.ones_like(codes, dtype=torch.float32), codes.int() - 127).bfloat16()
    packed = torch.cat((payload.view(torch.uint8), scale.contiguous().view(torch.uint8)), dim=-1)
    target = result.reshape(-1, WINDOW_BYTES)
    for i, slot in enumerate(slots.tolist()):
        if slot >= 0:
            target[slot] = packed[i]
    return result


@pl.jit(auto_scope=False)
def qkv_entry(
    x: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor,
    out: pl.Out[pl.Tensor], cache: pl.InOut[pl.Tensor], rows: pl.constexpr, heads: pl.constexpr, q_width: pl.constexpr,
):
    """Compile the replicated K/V projection and the rank-local Q projection."""
    start = pl.system.task_invalid()
    a, code, quantized = quantize(x, ones, counts, D, start)
    out, cache, _, _, _latent, _latent_ready = qkv_project(a, code, counts, qa, sa, qb, sb, kv, skv,
                                   qnorm, kvnorm, cos, sin, slots, out, cache, rows, heads, q_width, quantized)
    return out, cache


def build(g):
    n = g.local_h * HEAD_DIM
    return [
        TensorSpec("x", [M_TILE, D], torch.bfloat16),
        TensorSpec("ones", [1, M_TILE], torch.float32),
        TensorSpec("counts", [1, 8], torch.int32),
        TensorSpec("qa", [D, Q_LORA], FP8),
        TensorSpec("sa", [D // 32, Q_LORA], torch.uint8),
        TensorSpec("qb", [Q_LORA, n], FP8),
        TensorSpec("sb", [Q_LORA // 32, n], torch.uint8),
        TensorSpec("kv", [D, HEAD_DIM], FP8),
        TensorSpec("skv", [D // 32, HEAD_DIM], torch.uint8),
        TensorSpec("qnorm", [1, Q_LORA], torch.bfloat16),
        TensorSpec("kvnorm", [1, HEAD_DIM], torch.bfloat16),
        TensorSpec("cos", [M_TILE, 32], torch.float32),
        TensorSpec("sin", [M_TILE, 32], torch.float32),
        TensorSpec("slots", [1, M_TILE], torch.int64),
        TensorSpec("out", [M_TILE, n], torch.bfloat16),
        TensorSpec("cache", [2, 128, WINDOW_BYTES], torch.uint8),
        ScalarSpec("rows", torch.int32, g.rows),
        ScalarSpec("heads", torch.int32, g.local_h),
        ScalarSpec("q_width", torch.int32, n),
    ]


def check(g):
    rng = torch.Generator().manual_seed(41)
    x = torch.randn(g.rows, 64, generator=rng).bfloat16()
    qa = weight_values(weight_fixture(64, 64, rng))
    qb = weight_values(weight_fixture(64, g.tp * HEAD_DIM, rng))
    kv = weight_values(weight_fixture(64, HEAD_DIM, rng))
    angles = torch.randn(g.rows, 32, generator=rng)
    cos, sin = angles.cos(), angles.sin()
    reference, v = golden_qkv(x, qa, qb, kv, torch.ones(64), torch.ones(HEAD_DIM), cos, sin)
    shards = [golden_qkv(x, qa, b, kv, torch.ones(64), torch.ones(HEAD_DIM), cos, sin) for b in qb.chunk(g.tp, -1)]
    torch.testing.assert_close(torch.cat([item[0] for item in shards], dim=-2), reference)
    for _, replicated in shards:
        torch.testing.assert_close(replicated, v)
    cache = torch.full((2, 128, WINDOW_BYTES), 0x5A, dtype=torch.uint8)
    slots = torch.arange(126, 126 + g.rows)
    output = golden_window(cache, v, slots)
    untouched = torch.ones(256, dtype=torch.bool)
    untouched[slots] = False
    torch.testing.assert_close(output.flatten(0, 1)[untouched], cache.flatten(0, 1)[untouched])


if __name__ == "__main__":
    validate(qkv_entry, build, check)
