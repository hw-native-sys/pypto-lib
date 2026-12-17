# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Attention, inverse RoPE and the two TP8 output projections."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from ..config import LOCAL_O_GROUPS, LOCAL_O_WIDTH, T_PAD
from ..o_proj_tp import O_GROUP_IN, D
from . import INCLUDES, KERNELS
from .comm_mesh import mesh_post


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "output_chain.hpp",
    aiv_source=KERNELS / "output_chain.hpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def both_outputs(
    x: pl.Tensor,
    s: pl.Tensor,
    w: pl.Tensor,
    sw: pl.Tensor,
    v: pl.Tensor,
    sv: pl.Tensor,
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    out: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "mx_rotate.cpp", include_dirs=INCLUDES)
def up_rotate(
    x: pl.Tensor,
    c: pl.Tensor,
    s: pl.Tensor,
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    count: pl.Scalar[pl.INT32],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "indexed_out.cpp",
    aiv_source=KERNELS / "indexed_out.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def indexed_output(
    pool: pl.Tensor,
    x: pl.Tensor,
    sx: pl.Tensor,
    qb: pl.Tensor,
    sqb: pl.Tensor,
    win: pl.Tensor,
    wi: pl.Tensor,
    ci: pl.Tensor,
    sink: pl.Tensor,
    co: pl.Tensor,
    sn: pl.Tensor,
    wa: pl.Tensor,
    sa: pl.Tensor,
    wb: pl.Tensor,
    sb: pl.Tensor,
    q: pl.Out[pl.Tensor],
    keys: pl.Out[pl.Tensor],
    maxima: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
    mx: pl.Out[pl.Tensor],
    sf: pl.Out[pl.Tensor],
    bx: pl.Out[pl.Tensor],
    bs: pl.Out[pl.Tensor],
    out: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "attn_out.hpp",
    aiv_source=KERNELS / "attn_out.hpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def attn_output(
    q: pl.Tensor,
    win: pl.Tensor,
    keys: pl.Tensor,
    wi: pl.Tensor,
    ci: pl.Tensor,
    sink: pl.Tensor,
    co: pl.Tensor,
    sn: pl.Tensor,
    wa: pl.Tensor,
    sa: pl.Tensor,
    wb: pl.Tensor,
    sb: pl.Tensor,
    maxima: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
    mx: pl.Out[pl.Tensor],
    sf: pl.Out[pl.Tensor],
    bx: pl.Out[pl.Tensor],
    bs: pl.Out[pl.Tensor],
    out: pl.Out[pl.Tensor],
): ...


@pl.jit.inline(auto_scope=False)
def _inverse_rope_quant(
    attended: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    payload: pl.Tensor,
    scales: pl.Tensor,
):
    with pl.spmd(64, name_hint="reverse_then_quant", allow_early_resolve=True):
        up_rotate(attended, cosine, sine, payload, scales, num_tokens)


@pl.jit.inline(auto_scope=False)
def o_proj_hc_post(
    attended: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
    pre_mix: pl.Tensor,
    collapsed: pl.Tensor,
    sq_partials: pl.Tensor,
    active_only: pl.constexpr,
):
    payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
    _inverse_rope_quant(attended, cosine, sine, num_tokens, payload, scales)
    return _project_hc_post(
        payload,
        scales,
        wo_a,
        wo_a_scale,
        wo_b,
        wo_b_scale,
        residual,
        post_mix,
        residual_mix,
        output,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        rows,
        pre_mix,
        collapsed,
        sq_partials,
        active_only,
    )


@pl.jit.inline(auto_scope=False)
def _project_hc_post(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    output: pl.Tensor,
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
    pre_mix: pl.Tensor,
    collapsed: pl.Tensor,
    sq_partials: pl.Tensor,
    active_only: pl.constexpr,
):
    quant = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
    scales_b = pl.create_tensor([1, T_PAD * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
    partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    with pl.spmd(32, name_hint="both_output_projections", sync_start=True, allow_early_resolve=True):
        both_outputs(payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale, quant, scales_b, partial)
    mesh_post(
        partial,
        residual,
        post_mix,
        residual_mix,
        output,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        rows,
        pre_mix,
        collapsed,
        sq_partials,
        active_only,
        collapse=active_only,
    )
    return output, scales_b
