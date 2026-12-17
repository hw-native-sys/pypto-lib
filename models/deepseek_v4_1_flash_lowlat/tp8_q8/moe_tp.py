# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compact active experts and evaluate intermediate-sharded MXFP4 routed and MXFP8 shared projections."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..config import T_PAD, W2_K, D
from ..hc import MOE_LINEAR_K_TILE, MOE_LINEAR_T_TILE, hc_moe_norm, hc_sinkhorn
from ..moe_tp import HC_MULT, INTER_TILE
from ..quant import MX_GROUP
from .active import one_ffn
from .checkpoint import up_shared
from .gate import route_and_compact
from .hc import hc_linear, hc_norm_quant_from_collapsed
from .mesh import mesh_post
from .qkv_proj_rope import qkv_quant_into
from .route import SHARED_BLOCKS, shared_columns


@pl.jit.inline(auto_scope=False)
def shared_expert_activations(
    x: pl.Tensor,
    x_scale: pl.Tensor,
    w1: pl.Tensor,
    s1: pl.Tensor,
    w3: pl.Tensor,
    s3: pl.Tensor,
):
    columns = W2_K // INTER_TILE
    workers = pl.min(32, 2 * columns)
    shared_g = pl.create_tensor([T_PAD, W2_K], dtype=pl.BF16)
    shared_u = pl.create_tensor([T_PAD, W2_K], dtype=pl.BF16)
    with pl.spmd(SHARED_BLOCKS, name_hint="shared_w13", allow_early_resolve=True):
        shared_columns(x, x_scale, w1, s1, w3, s3, shared_g, shared_u)

    payload = pl.create_tensor([T_PAD, W2_K], dtype=pl.FP8E4M3FN)
    backing = pl.create_tensor([1, T_PAD * (W2_K // 32)], dtype=pl.FP8E8M0)
    with pl.spmd(5, name_hint="shared_swiglu", allow_early_resolve=True):
        up_shared(shared_g, shared_u, payload, backing)
    return payload, backing


@pl.jit.inline(auto_scope=False)
def moe_tp(
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_s1: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_s2: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_s3: pl.Tensor,
    next_mix: pl.Tensor,
    output: pl.Tensor,
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
    experts: pl.constexpr,
    topk: pl.constexpr,
    rows: pl.constexpr,
    slots: pl.constexpr,
    collapsed: pl.Tensor,
    sq_partials: pl.Tensor,
    next_collapsed: pl.Tensor,
    next_sq: pl.Tensor,
    emit_collapse: pl.Scalar[pl.BOOL],
    active_only: pl.constexpr,
):
    normalized = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    x = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
    backing = pl.create_tensor([1, T_PAD * (D // 32)], dtype=pl.FP8E8M0)
    inv_rms = pl.create_tensor([T_PAD, 1], dtype=pl.FP32)
    if active_only:
        hc_norm_quant_from_collapsed(
            collapsed,
            sq_partials,
            norm,
            tokens,
            normalized,
            x,
            backing,
            inv_rms,
            write_bf16=True,
            emit_hc_inv_rms=True,
        )
    else:
        hc_moe_norm(residual, pre_mix, norm, tokens, normalized, inv_rms, active_only=active_only)
        qkv_quant_into(normalized, tokens, x, backing)
    shared_payload, shared_backing = shared_expert_activations(
        x,
        backing,
        shared_w1,
        shared_s1,
        shared_w3,
        shared_s3,
    )
    active_experts = pl.create_tensor([1, slots], dtype=pl.INT32)
    coefficients = pl.create_tensor([slots, T_PAD], dtype=pl.FP32)
    count = pl.create_tensor([1], dtype=pl.INT32)
    route_and_compact(
        normalized, gate_w, bias, tokens, active_experts, coefficients, count, slots, experts, topk
    )
    mixes = hc_linear(residual, function, MOE_LINEAR_T_TILE, MOE_LINEAR_K_TILE)
    post = pl.create_tensor([T_PAD, HC_MULT], dtype=pl.FP32)
    comb = pl.create_tensor([T_PAD, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, mixes, scale, base, next_mix, post, comb)

    payload = pl.create_tensor([slots * T_PAD, W2_K], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([slots, T_PAD * (W2_K // MX_GROUP)], dtype=pl.FP8E8M0)
    partial_bf16 = pl.create_tensor([T_PAD, D], dtype=pl.BF16)

    one_ffn(
        x,
        backing,
        w13,
        s13,
        w2,
        s2,
        active_experts,
        count,
        coefficients,
        shared_payload,
        shared_backing,
        shared_w2,
        shared_s2,
        payload,
        scales,
        partial_bf16,
    )
    if emit_collapse:
        mesh_done = mesh_post(
            partial_bf16,
            residual,
            post,
            comb,
            output,
            mesh_window,
            mesh_signal,
            rank,
            epoch,
            rows,
            next_mix,
            next_collapsed,
            next_sq,
            active_only,
            collapse=True,
        )
    else:
        mesh_done = mesh_post(
            partial_bf16,
            residual,
            post,
            comb,
            output,
            mesh_window,
            mesh_signal,
            rank,
            epoch,
            rows,
            next_mix,
            next_collapsed,
            next_sq,
            active_only,
            collapse=False,
        )
    return output, active_experts, coefficients, count, shared_backing, scales, mesh_done
