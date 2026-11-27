# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Grouped inverse-RoPE output projection with a full-width TP reduction."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.collectives import (
    COMM_MODES, LANES, MESH_DIRECT_BF16, MESH_LOCAL_WORDS, golden_bands,
)
from models.deepseek_v4_1_flash_lowlat.config import D, HC_MULT, HEADS, HEAD_DIM, O_GROUPS, O_LORA
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, MX_GROUP, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.hc import collective_post
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS, MX_TILE, _project, project
from models.deepseek_v4_1_flash_lowlat.utils import (
    FP8, activation_values, quantize_activation, rope, weight_fixture, weight_values,
)
from models.deepseek_v4_1_flash_lowlat.validation import validate

GROUP_WIDTH = HEADS * HEAD_DIM // O_GROUPS
O_B_TILE = 160


@pl.jit.extern(core_type="aiv", source=KERNELS / "o_latent_quant.cpp", include_dirs=(pto_isa_include_dir(),))
def _o_latent_quant(
    x: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, active: pl.Tensor,
    payload: pl.Out[pl.Tensor], codes: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INDEX], group_width: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return payload, codes


O_LATENT_PROJECT = KERNELS / "o_latent_project.cpp"


@pl.jit.extern(core_type="mixed", aic_source=O_LATENT_PROJECT, aiv_source=O_LATENT_PROJECT,
               include_dirs=(pto_isa_include_dir(),))
def _o_latent_project(
    payload: pl.Tensor, codes: pl.Tensor, wa: pl.Tensor, sa: pl.Tensor, active: pl.Tensor,
    out: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    k: pl.Scalar[pl.INDEX], n: pl.Scalar[pl.INDEX], groups: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return out, scales


@pl.jit.extern(core_type="aiv", source=KERNELS / "o_latent_finish.cpp", include_dirs=(pto_isa_include_dir(),))
def _o_latent_finish(
    partials: pl.Tensor, active: pl.Tensor, payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    n: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return payload, scales


@pl.jit.inline(auto_scope=False)
def o_latent_project(
    data: pl.Tensor, codes: pl.Tensor, wa: pl.Tensor, sa: pl.Tensor, counts: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor, groups: pl.constexpr, latent_width: pl.constexpr,
    quantized: pl.Scalar[pl.TASK_ID],
):
    """Project and quantize output latents, distributing K when one head group is local."""
    workers = pl.system.available_cluster_count()
    ready = pl.system.task_invalid()
    if groups == 1:
        partials = pl.create_tensor([2, M_TILE, O_LORA], dtype=pl.FP32)
        proj_workers = pl.min(2 * O_LORA // MX_TILE, workers)
        with pl.spmd(proj_workers, name_hint="o_latent_split", deps=[quantized], allow_early_resolve=True) as projected:
            partials = _project(data, codes, wa, sa, partials, GROUP_WIDTH, O_LORA, 1, 1, MX_TILE, 0, O_LORA, 2)
        vecs = pl.min(O_LORA // MX_TILE, 2 * workers)
        with pl.spmd(vecs, name_hint="o_latent_finish", deps=[projected], allow_early_resolve=True) as finished:
            payload, scales = _o_latent_finish(partials, counts, payload, scales, O_LORA)
        ready = finished
    else:
        proj_workers = pl.min(latent_width // MX_TILE, workers)
        with pl.spmd(proj_workers, name_hint="o_latent_project", deps=[quantized], allow_early_resolve=True) as fused:
            payload, scales = _o_latent_project(data, codes, wa, sa, counts, payload, scales, GROUP_WIDTH, O_LORA, groups)
        ready = fused
    return payload, scales, ready


@pl.jit.inline(auto_scope=False)
def o_latent(
    attended: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, counts: pl.Tensor,
    wa: pl.Tensor, sa: pl.Tensor, groups: pl.constexpr, head_width: pl.constexpr,
    latent_width: pl.constexpr, dep: pl.Scalar[pl.TASK_ID],
):
    """Pack inverse-RoPE head groups and emit the O-B input from the O-A epilogue."""
    data = pl.create_tensor([groups, M_TILE, GROUP_WIDTH], dtype=pl.FP8E4M3FN)
    codes = pl.create_tensor([groups, 1, M_TILE * GROUP_WIDTH // MX_GROUP], dtype=pl.UINT8)
    quant_workers = pl.min(head_width // MX_TILE, 2 * pl.system.available_cluster_count())
    with pl.spmd(quant_workers, name_hint="o_latent_quant", deps=[dep], allow_early_resolve=True) as quantized:
        data, codes = _o_latent_quant(attended, cos, sin, counts, data, codes, head_width, GROUP_WIDTH)
    payload = pl.create_tensor([M_TILE, latent_width], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, M_TILE * latent_width // MX_GROUP], dtype=pl.UINT8)
    payload, scales, ready = o_latent_project(
        data, codes, wa, sa, counts, payload, scales, groups, latent_width, quantized,
    )
    return payload, scales, ready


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
    """Project all O-B columns in one launch and apply the collective HC post."""
    if comm_mode == "mesh":
        if MESH_DIRECT_BF16 and tp > 1:
            wire = pl.create_tensor([M_TILE, MESH_LOCAL_WORDS], dtype=pl.FP32)
            wire, produced = project(a, s, weight, weight_scale, wire, o_width, D, 1, 0, O_B_TILE, ready)
            collective_post(wire, x, post, comb, output, rs, ag, signal, rank, epoch_state,
                            tp, rows, width, comm_mode, produced, mixes, epoch_offset)
        else:
            local_mesh = pl.create_tensor([M_TILE, D], dtype=pl.FP32)
            local_mesh, produced_mesh = project(a, s, weight, weight_scale, local_mesh, o_width, D, 1, 1, O_B_TILE, ready)
            collective_post(local_mesh, x, post, comb, output, rs, ag, signal, rank, epoch_state,
                            tp, rows, width, comm_mode, produced_mesh, mixes, epoch_offset)
    else:
        local = pl.create_tensor([M_TILE, D], dtype=pl.FP32)
        local, produced = project(a, s, weight, weight_scale, local, o_width, D, 1, 1, O_B_TILE, ready)
        collective_post(local, x, post, comb, output, rs, ag, signal, rank, epoch_state,
                        tp, rows, width, comm_mode, produced, mixes, epoch_offset)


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
    data, scale, ready = o_latent(attended, cos, sin, counts, wa, sa, groups, head_width, latent_width, start)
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
    rs_width = width
    if comm_mode == "mesh":
        rs_width = D
    ag_rows = LANES * tp * rows
    sig_rows = LANES * 3 * tp
    rs_handle = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    ag_handle = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    sig_handle = pld.alloc_window_buffer([sig_rows, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        rs = pld.window(rs_handle, [rs_rows, rs_width], dtype=pl.FP32)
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
