# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DSpark context KV publication and sliding-window attention with HC pre/post processing."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from ..config import (
    DRAFT_T,
    DSPARK_SWA_INDEX_WIDTH,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MOE_TOKENS,
    ORI_BLOCKS_DYN,
    WINDOW_CACHE_BYTES,
)
from ..dspark_attn import HC_DIM, HC_MULT, HEAD_DIM, MIX_HC, O_GROUP_IN, O_LORA, Q_LORA, ROPE_DIM, D
from ..hc import HF32_LINEAR_K_L0_TILE, HF32_LINEAR_T_TILE, hc_sinkhorn
from .hc import hc_linear
from .mesh import mesh_post
from .qkv_proj_rope import attention_norm_quant, kv_proj, project_combined, window_publish
from .spark_ops import spark_out, spark_window


@pl.jit.inline(auto_scope=False)
def dspark_context_kv(
    kv_input_payload: pl.Tensor,
    kv_input_scales: pl.Tensor,
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    context_slots: pl.Tensor,
    window_cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Project shared quantized context inputs through one layer's own weights."""
    tokens = pl.tensor.dim(context_slots, 0)
    projected = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    kv_proj(
        kv_input_payload,
        kv_input_scales,
        wkv,
        wkv_scale,
        projected,
        num_tokens,
    )
    window_publish(
        projected,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        context_slots,
        window_cache,
        num_tokens,
    )
    return window_cache


@pl.jit.inline(auto_scope=False)
def dspark_attn(
    x_hc: pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32],
    incoming_pre_mix: pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 32, D], pl.FP8E8M0],
    rope_cos: pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[MOE_TOKENS], pl.INT64],
    window_indices: pl.Tensor[[MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    attention_pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    attention_hidden: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor,
    sq_partials: pl.Tensor,
    use_collapsed: pl.Scalar[pl.BOOL],
    moe_collapsed: pl.Tensor,
    moe_sq: pl.Tensor,
):
    """Run HC pre-mix, query attention, output projection, and HC post."""
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    x_norm = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc,
        incoming_pre_mix,
        attn_norm_weight,
        x_norm,
        num_tokens,
        collapsed,
        sq_partials,
        use_collapsed,
        False,
    )
    qr = pl.create_tensor([MOE_TOKENS, Q_LORA], dtype=pl.BF16)
    q = pl.create_tensor([MOE_TOKENS, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([MOE_TOKENS, HEAD_DIM], dtype=pl.BF16)
    project_combined(
        proj_payload,
        proj_scales,
        wq_a,
        wq_a_scale,
        q_norm_weight,
        wq_b,
        wq_b_scale,
        rope_cos,
        rope_sin,
        qr,
        q,
        num_tokens,
        wkv,
        wkv_scale,
        kv_projection,
        defer_query=False,
    )
    with pl.spmd(7, name_hint="draft_window", allow_early_resolve=True):
        spark_window(kv_projection, kv_norm_weight, rope_cos, rope_sin, window_slots, window_cache)
    staging = pl.create_tensor([192, 512], dtype=pl.BF16)
    mx = pl.create_tensor([16, 4096], dtype=pl.FP8E4M3FN)
    sf = pl.create_tensor([1, 2048], dtype=pl.FP8E8M0)
    hidden_o = pl.create_tensor([16, 1024], dtype=pl.FP8E4M3FN)
    hidden_sf = pl.create_tensor([1, 512], dtype=pl.FP8E8M0)
    partial = pl.create_tensor([16, 5120], dtype=pl.BF16)
    with pl.spmd(32, name_hint="seven_attn_output", sync_start=True, allow_early_resolve=True):
        spark_out(
            q,
            window_cache,
            window_indices,
            attn_sink,
            rope_cos,
            rope_sin,
            wo_a,
            wo_a_scale,
            wo_b,
            wo_b_scale,
            staging,
            mx,
            sf,
            hidden_o,
            hidden_sf,
            partial,
        )

    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)

    post_mix = pl.create_tensor([MOE_TOKENS, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([MOE_TOKENS, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, attention_pre_mix, post_mix, residual_mix)
    mesh_post(
        partial,
        x_hc,
        post_mix,
        residual_mix,
        attention_hidden,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        DRAFT_T,
        attention_pre_mix,
        moe_collapsed,
        moe_sq,
        active_only=True,
        collapse=True,
    )

    return attention_hidden, attention_pre_mix, window_cache
