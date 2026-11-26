# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Grouped inverse-RoPE O projection with independently schedulable D bands."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.collectives import allgather_publish, publish_band, reduce_owner, wait_band
from models.deepseek_v4_1_flash_lowlat.config import D, HEADS, HEAD_DIM, O_GROUPS, O_LORA
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.hc import hc_post_band
from models.deepseek_v4_1_flash_lowlat.projection import project, project_band, quantize
from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import rotate_heads
from models.deepseek_v4_1_flash_lowlat.utils import (
    FP8, activation_values, quantize_activation, rope, weight_fixture, weight_values,
)
from models.deepseek_v4_1_flash_lowlat.validation import validate

GROUP_WIDTH = HEADS * HEAD_DIM // O_GROUPS
O_B_TILE = 160
O_COMM_TILE = 128


@pl.jit.inline(auto_scope=False)
def o_latent(
    attended: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    wa: pl.Tensor, sa: pl.Tensor, rows: pl.constexpr, heads: pl.constexpr,
    groups: pl.constexpr, head_width: pl.constexpr, latent_width: pl.constexpr,
    dep: pl.Scalar[pl.TASK_ID],
):
    """Build the rank-local normalized input for every O-B band."""
    rotated = pl.create_tensor([M_TILE, head_width], dtype=pl.BF16)
    rotated, rotated_tid = rotate_heads(attended, cos, sin, rotated, heads, rows, 1, dep)
    latent = pl.create_tensor([M_TILE, latent_width], dtype=pl.BF16)
    for group in pl.range(groups):
        col = group * GROUP_WIDTH
        x = rotated[:, col : col + GROUP_WIDTH]
        x_data, x_scale, quantized = quantize(x, ones, counts, GROUP_WIDTH, rotated_tid)
        tmp = pl.create_tensor([M_TILE, O_LORA], dtype=pl.BF16)
        tmp, projected = project(x_data, x_scale, wa[group], sa[group], tmp, GROUP_WIDTH, O_LORA, 1, 0, 64, quantized)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="o_latent_group", deps=[projected]):
            latent[:, group * O_LORA : (group + 1) * O_LORA] = tmp[:, :]
    group_complete = pl.system.task_invalid()
    return quantize(latent, ones, counts, latent_width, group_complete)


@pl.jit.inline(auto_scope=False)
def o_project_rsag(
    a: pl.Tensor, s: pl.Tensor, weight: pl.Tensor, weight_scale: pl.Tensor,
    x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, output: pl.Tensor,
    rs: pld.DistributedTensor, rs_signal: pld.DistributedTensor,
    ag: pld.DistributedTensor, ag_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr,
    o_width: pl.constexpr, ready: pl.Scalar[pl.TASK_ID], mixes: pl.Scalar[pl.TASK_ID],
):
    """Publish remote O-B bands first and apply mHC directly to received bands."""
    local_sent = pl.system.task_invalid()
    for step in pl.range(1, tp + 1):
        owner = pl.cast((rank + step) % tp, pl.INT32)
        col = owner * width
        band = pl.create_tensor([M_TILE, width], dtype=pl.FP32)
        band, produced = project_band(a, s, weight, weight_scale, band, o_width, D, width, O_B_TILE, col, ready)
        local_sent = publish_band(band, rs, rs_signal, rank, owner, 1, rows, width, produced)
    reduced = pl.create_tensor([rows, width], dtype=pl.BF16)
    reduced, reduced_tid = reduce_owner(rs, rs_signal, reduced, rank, 1, tp, rows, width, local_sent)
    allgather_publish(reduced, ag, ag_signal, rank, 1, tp, rows, width, O_COMM_TILE, reduced_tid)
    for owner in pl.range(tp):
        received = wait_band(ag_signal, owner, 1)
        hc_post_band(ag, x, post, comb, output, rows, width, owner * rows, owner * width, received, mixes)


@pl.jit(auto_scope=False)
def o_proj_entry(
    attended: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    wa: pl.Tensor, sa: pl.Tensor, wb: pl.Tensor, sb: pl.Tensor, band: pl.Out[pl.Tensor],
    rows: pl.constexpr, heads: pl.constexpr, groups: pl.constexpr,
    head_width: pl.constexpr, latent_width: pl.constexpr, width: pl.constexpr,
):
    """Compile a grouped attention projection and its first output band."""
    start = pl.system.task_invalid()
    data, scale, ready = o_latent(attended, cos, sin, ones, counts, wa, sa,
                                  rows, heads, groups, head_width, latent_width, start)
    band, _ = project_band(data, scale, wb, sb, band, latent_width, D, width, O_B_TILE, 0, ready)
    return band


def golden_o_project(attended, cos, sin, wo_a, wo_b):
    values = rope(attended, cos, sin, inverse=True).flatten(-2)
    group_input = values.chunk(len(wo_a), dim=-1)
    latents = []
    for value, weight in zip(group_input, wo_a, strict=True):
        data, scales = quantize_activation(value)
        latents.append((activation_values(data, scales) @ weight).bfloat16())
    out = torch.cat(latents, dim=-1)
    data, scales = quantize_activation(out)
    return activation_values(data, scales) @ wo_b


def build(g):
    groups = g.local_o_groups
    local_q = g.local_h * HEAD_DIM
    local_o = groups * O_LORA
    return [
        TensorSpec("attended", [M_TILE, local_q], torch.bfloat16),
        TensorSpec("cos", [M_TILE, 32], torch.float32),
        TensorSpec("sin", [M_TILE, 32], torch.float32),
        TensorSpec("ones", [1, M_TILE], torch.float32),
        TensorSpec("counts", [1, 8], torch.int32),
        TensorSpec("wa", [groups, GROUP_WIDTH, O_LORA], FP8),
        TensorSpec("sa", [groups, GROUP_WIDTH // 32, O_LORA], torch.uint8),
        TensorSpec("wb", [local_o, D], FP8),
        TensorSpec("sb", [local_o // 32, D], torch.uint8),
        TensorSpec("band", [M_TILE, g.local_d], torch.float32),
        ScalarSpec("rows", torch.int32, g.rows),
        ScalarSpec("heads", torch.int32, g.local_h),
        ScalarSpec("groups", torch.int32, groups),
        ScalarSpec("head_width", torch.int32, local_q),
        ScalarSpec("latent_width", torch.int32, local_o),
        ScalarSpec("width", torch.int32, g.local_d),
    ]


def check(g):
    from models.deepseek_v4_1_flash_lowlat.collectives import rank_sum

    rng = torch.Generator().manual_seed(12)
    values = torch.randn(g.rows, O_GROUPS, HEAD_DIM, generator=rng).bfloat16()
    cos = torch.ones(g.rows, 32)
    sin = torch.zeros_like(cos)
    wa = torch.stack([weight_values(weight_fixture(HEAD_DIM, 64, rng)) for _ in range(O_GROUPS)])
    wb = weight_values(weight_fixture(O_GROUPS * 64, D, rng))
    expected = golden_o_project(values, cos, sin, wa, wb)
    parts = zip(values.chunk(g.tp, 1), wa.chunk(g.tp), wb.chunk(g.tp), strict=True)
    partials = [golden_o_project(v, cos, sin, w1, w2) for v, w1, w2 in parts]
    torch.testing.assert_close(rank_sum(partials), expected, rtol=2e-5, atol=2e-6)
    banded = torch.cat([rank_sum(band) for band in zip(*(p.chunk(g.tp, -1) for p in partials))], dim=-1)
    torch.testing.assert_close(banded, rank_sum(partials), rtol=0, atol=0)


if __name__ == "__main__":
    validate(o_proj_entry, build, check)
