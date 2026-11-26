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
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS, project, quantize
from models.deepseek_v4_1_flash_lowlat.utils import (
    FP8, activation_values, quantize_activation, rms_norm, rope, weight_fixture, weight_values,
)
from models.deepseek_v4_1_flash_lowlat.validation import validate

WINDOW_BYTES = 544
Q_INV = 1.0 / Q_LORA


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
    workers = pl.min(rows * heads, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="head_rope", deps=[dep]) as ready:
        output = _rope(x, cos, sin, output, heads, rows, inverse)
    return output, ready


@pl.jit.inline(auto_scope=False)
def qkv_project(
    x: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    qa: pl.Tensor, ascale: pl.Tensor, qb: pl.Tensor, bscale: pl.Tensor, kv: pl.Tensor, kvscale: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor,
    query: pl.Tensor, cache: pl.Tensor, rows: pl.constexpr, heads: pl.constexpr, q_width: pl.constexpr,
    dep: pl.Scalar[pl.TASK_ID],
):
    """Launch Q-A and WKV from the same input without a branch-order dependency."""
    a, sa, quantized = quantize(x, ones, counts, D, dep)
    raw_q = pl.create_tensor([M_TILE, Q_LORA], dtype=pl.BF16)
    raw_kv = pl.create_tensor([M_TILE, HEAD_DIM], dtype=pl.BF16)
    raw_q, qa_ready = project(a, sa, qa, ascale, raw_q, D, Q_LORA, 1, 0, 64, quantized)
    raw_kv, kv_ready = project(a, sa, kv, kvscale, raw_kv, D, HEAD_DIM, 1, 0, 64, quantized)
    with pl.spmd(rows, name_hint="window_publish", deps=[kv_ready]) as published:
        cache = _publish(raw_kv, kvnorm, cos, sin, slots, cache, rows)
    latent = pl.create_tensor([M_TILE, Q_LORA], dtype=pl.BF16)
    with pl.spmd(rows, name_hint="q_lora_rms", deps=[qa_ready]) as normalized:
        row = pl.tile.get_block_idx()
        value = pl.cast(raw_q[row : row + 1, :], pl.FP32)
        sq = pl.mul(value, value)
        folded = pl.reshape(sq, [Q_LORA // 8, 8])
        lanes = pl.col_sum(folded)
        sum_sq = pl.cast(0.0, pl.FP32)
        for lane in pl.unroll(8):
            sum_sq = sum_sq + pl.read(lanes, [0, lane])
        mean = sum_sq * Q_INV
        inv_input = pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), mean + RMS_EPS)
        inverse = pl.read(pl.rsqrt(inv_input), [0, 0])
        normalized_q = pl.mul(pl.mul(value, inverse), pl.cast(qnorm[:, :], pl.FP32))
        latent[row : row + 1, :] = pl.cast(normalized_q, pl.BF16, mode="rint")
    q, q_scale, q_quant = quantize(latent, ones, counts, Q_LORA, normalized)
    unrotated = pl.create_tensor([M_TILE, q_width], dtype=pl.BF16)
    unrotated, qb_ready = project(q, q_scale, qb, bscale, unrotated, Q_LORA, q_width, 1, 0, 128, q_quant)
    query, rotated = rotate_heads(unrotated, cos, sin, query, heads, rows, 0, qb_ready)
    return query, cache, rotated, published, latent, normalized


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
    out, cache, _, _, _latent, _latent_ready = qkv_project(x, ones, counts, qa, sa, qb, sb, kv, skv,
                                   qnorm, kvnorm, cos, sin, slots, out, cache, rows, heads, q_width, start)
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
