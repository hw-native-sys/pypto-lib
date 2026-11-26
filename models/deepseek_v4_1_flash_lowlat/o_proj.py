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

from models.deepseek_v4_1_flash_lowlat.collectives import COMM_MODES, LANES, golden_bands, mesh_band, publish_band, release_lane, wait_reuse_after
from models.deepseek_v4_1_flash_lowlat.config import D, HC_MULT, HEADS, HEAD_DIM, O_GROUPS, O_LORA
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.hc import hc_post_band, rsag_post
from models.deepseek_v4_1_flash_lowlat.projection import project, project_band, quantize
from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import rotate_heads
from models.deepseek_v4_1_flash_lowlat.utils import (
    FP8, activation_values, quantize_activation, rope, weight_fixture, weight_values,
)
from models.deepseek_v4_1_flash_lowlat.validation import validate

GROUP_WIDTH = HEADS * HEAD_DIM // O_GROUPS
O_B_TILE = 160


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
def o_project(
    a: pl.Tensor, s: pl.Tensor, weight: pl.Tensor, weight_scale: pl.Tensor,
    x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, output: pl.Tensor,
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, o_width: pl.constexpr, comm_mode: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID], mixes: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Project O-B bands and apply the selected rank-ordered collective."""
    stride = tp * (tp + 2)
    ack_slot = tp * (tp + 1)
    reusable = wait_reuse_after(signal, rank, epoch_state, tp, ack_slot, stride, epoch_offset, ready)
    consumed = pl.system.task_invalid()
    if comm_mode == "mesh":
        for owner in pl.range(tp):
            col = owner * width
            band = pl.create_tensor([M_TILE, width], dtype=pl.FP32)
            band, produced = project_band(a, s, weight, weight_scale, band, o_width, D, width, O_B_TILE, col, ready)
            reduced = pl.create_tensor([rows, width], dtype=pl.BF16)
            reduced, received = mesh_band(band, rs, signal, reduced, rank, epoch_state, owner,
                                          tp, rows, width, produced, reusable, epoch_offset)
            used = hc_post_band(reduced, x, post, comb, output, rows, width, 0, col, received, mixes, epoch_state, 0, epoch_offset)
            consumed = pl.system.task_dummy(deps=[consumed, used])
    else:
        outbound = pl.system.task_invalid()
        for step in pl.range(1, tp):
            owner = pl.cast((rank + step) % tp, pl.INT32)
            col = owner * width
            band = pl.create_tensor([M_TILE, width], dtype=pl.FP32)
            band, produced = project_band(a, s, weight, weight_scale, band, o_width, D, width, O_B_TILE, col, ready)
            sent = publish_band(band, rs, signal, rank, owner, epoch_state, owner * tp,
                         tp, rows, width, produced, reusable, epoch_offset)
            outbound = pl.system.task_dummy(deps=[outbound, sent])
        local = pl.create_tensor([M_TILE, width], dtype=pl.FP32)
        local_col = rank * width
        local, produced = project_band(a, s, weight, weight_scale, local, o_width, D, width, O_B_TILE, local_col, ready)
        consumed = rsag_post(local, x, post, comb, output, rs, ag, signal,
                             rank, epoch_state, tp, rows, width, produced, mixes, reusable, epoch_offset, outbound)
    release_lane(signal, rank, epoch_state, tp, ack_slot, stride, consumed, epoch_offset)


@pl.jit(auto_scope=False)
def o_proj_rank(
    attended: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    wa: pl.Tensor, sa: pl.Tensor, wb: pl.Tensor, sb: pl.Tensor,
    x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, output: pl.Out[pl.Tensor],
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, heads: pl.constexpr, groups: pl.constexpr,
    head_width: pl.constexpr, latent_width: pl.constexpr, width: pl.constexpr, comm_mode: pl.constexpr,
):
    start = pl.system.task_invalid()
    data, scale, ready = o_latent(attended, cos, sin, ones, counts, wa, sa,
                                  rows, heads, groups, head_width, latent_width, start)
    o_project(data, scale, wb, sb, x, post, comb, output, rs, ag, signal,
              rank, epoch_state, tp, rows, width, latent_width, comm_mode, ready, start, 0)
    return output


@pl.jit.host
def o_proj_entry(
    attended: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    wa: pl.Tensor, sa: pl.Tensor, wb: pl.Tensor, sb: pl.Tensor,
    x: pl.Tensor, post: pl.Tensor, comb: pl.Tensor, output: pl.Out[pl.Tensor], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, heads: pl.constexpr, groups: pl.constexpr,
    head_width: pl.constexpr, latent_width: pl.constexpr, width: pl.constexpr,
    comm_mode: pl.constexpr,
):
    """Compile O projection and banded HC on every rank."""
    rs_rows = LANES * tp * rows
    if comm_mode == "mesh":
        rs_rows = LANES * tp * tp * rows
    ag_rows = LANES * tp * rows
    sig_rows = LANES * tp * (tp + 2)
    rs_handle = pld.alloc_window_buffer([rs_rows, width], dtype=pl.FP32)
    ag_handle = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    sig_handle = pld.alloc_window_buffer([sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        rs = pld.window(rs_handle, [rs_rows, width], dtype=pl.FP32)
        ag = pld.window(ag_handle, [ag_rows, width], dtype=pl.BF16)
        signal = pld.window(sig_handle, [sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
        o_proj_rank(
            attended[rank], cos[rank], sin[rank], ones[rank], counts[rank],
            wa[rank], sa[rank], wb[rank], sb[rank], x[rank], post[rank], comb[rank], output[rank],
            rs, ag, signal, rank, epoch_state[rank], tp, rows, heads, groups, head_width, latent_width, width, comm_mode,
            device=rank,
        )
    return output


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
    tensors = [
        TensorSpec("attended", [M_TILE, local_q], torch.bfloat16),
        TensorSpec("cos", [M_TILE, 32], torch.float32),
        TensorSpec("sin", [M_TILE, 32], torch.float32),
        TensorSpec("ones", [1, M_TILE], torch.float32),
        TensorSpec("counts", [1, 8], torch.int32),
        TensorSpec("wa", [groups, GROUP_WIDTH, O_LORA], FP8),
        TensorSpec("sa", [groups, GROUP_WIDTH // 32, O_LORA], torch.uint8),
        TensorSpec("wb", [local_o, D], FP8),
        TensorSpec("sb", [local_o // 32, D], torch.uint8),
        TensorSpec("x", [M_TILE, HC_MULT, D], torch.float32),
        TensorSpec("post", [g.rows, HC_MULT], torch.float32),
        TensorSpec("comb", [g.rows, HC_MULT * HC_MULT], torch.float32),
        TensorSpec("output", [M_TILE, HC_MULT, D], torch.float32),
    ]
    return [
        *(TensorSpec(spec.name, [g.tp, *spec.shape], spec.dtype) for spec in tensors),
        TensorSpec("epoch_state", [g.tp, 1], torch.int32, init_value=torch.ones),
        ScalarSpec("tp", torch.int32, g.tp),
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
    reference = rank_sum(partials).bfloat16().expand(g.tp, -1, -1)
    for mode in COMM_MODES:
        torch.testing.assert_close(golden_bands(torch.stack(partials), mode), reference, rtol=0, atol=0)


if __name__ == "__main__":
    validate(o_proj_entry, build, check, distributed=True, comm_modes=COMM_MODES)
