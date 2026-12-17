# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DSpark context KV, sliding-window attention and the three draft layers."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from .. import config as C
from ..config import (
    B_DYN,
    BLOCK_SIZE,
    DRAFT_T,
    DRAFT_WEIGHT_BANK_SIZE,
    DSPARK_DRAFT_LAYERS,
    DSPARK_QUERY_WIDTH,
    DSPARK_SWA_INDEX_WIDTH,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MOE_TOKENS,
    ORI_BLOCKS_DYN,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W13_PANELS,
    T_PAD,
    TABLE_DYN,
    VOCAB_PER_TP,
    W2_K,
    WINDOW_CACHE_BYTES,
)
from ..config import DRAFT_EXPERTS as N_EXPERTS
from ..config import MOE_INTER_LOCAL as MOE_INTER
from ..dspark_attn import HC_DIM, HC_MULT, HEAD_DIM, MIX_HC, O_GROUP_IN, O_LORA, Q_LORA, ROPE_DIM, D
from ..dspark_drafter import DSPARK_QUERY_T_DYN, MAIN_IN, MX_GROUP, T_DYN, TOPK, dspark_metadata
from ..gemm import _mx_projection_tile
from ..hc import (
    HC_COL_TILE,
    HC_PARTIAL_STRIDE,
    HF32_LINEAR_K_L0_TILE,
    HF32_LINEAR_T_TILE,
    clear_hc_padding,
    hc_sinkhorn,
)
from ..rmsnorm import rms_norm
from . import INCLUDES, KERNELS
from .comm_mesh import hc_linear, mesh_post, tp_embedding
from .moe_tp import moe_tp
from .qkv_proj_rope import (
    attention_norm_quant,
    kv_proj,
    project_combined,
    qkv_quant,
    up_input,
    window_publish,
)


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "spark_out.cpp",
    aiv_source=KERNELS / "spark_out.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def spark_out(
    q: pl.Tensor,
    cache: pl.Tensor,
    indices: pl.Tensor,
    sink: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    wa: pl.Tensor,
    sa: pl.Tensor,
    wb: pl.Tensor,
    sb: pl.Tensor,
    staging: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scale: pl.Out[pl.Tensor],
    latent: pl.Out[pl.Tensor],
    sf: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "kv_live.hpp", include_dirs=INCLUDES)
def spark_window(
    key: pl.Tensor,
    gain: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
): ...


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


@pl.jit.inline(auto_scope=False)
def dspark_proj(
    target_hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    projected: pl.Tensor[[T_PAD, D], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
):
    payload = pl.create_tensor([16, MAIN_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 16 * (MAIN_IN // 32)], dtype=pl.FP8E8M0)
    with pl.spmd(64, name_hint="draft_quant", allow_early_resolve=True):
        up_input(target_hidden, payload, scales, pl.cast(MAIN_IN, pl.INT32), num_tokens)
    weight_nz: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN, pl.NZ] = main_proj_weight[:, :]
    for block in pl.spmd(D // 160, name_hint="dspark_proj"):
        acc = _mx_projection_tile(
            payload,
            scales,
            weight_nz,
            main_proj_scale,
            0,
            0,
            block * 160,
            MAIN_IN,
            384,
            160,
            banks=1,
            batched_nz=False,
            scale_slot=0,
            stream_weight=True,
        )
        pl.store(acc, [0, block * 160], projected)
    return projected


@pl.jit.inline(auto_scope=False)
def dspark_drafter(
    target_hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    num_sampled: pl.Tensor[[B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    anchor_ids: pl.Tensor[[B_DYN], pl.INT64],
    first_query_positions: pl.Tensor[[B_DYN], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    query_rope_cos: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    query_rope_sin: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    embedding_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    hc_attn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    hc_attn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    wq_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // MX_GROUP, O_LORA], pl.FP8E8M0
    ],
    wo_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0],
    window_cache: pl.InOut[
        pl.Tensor[[DSPARK_DRAFT_LAYERS, C.ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]
    ],
    hc_ffn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    gate_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
    ],
    routed_w13_scale: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0
    ],
    routed_w2: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    routed_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, W2_K // MX_GROUP, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    draft_x_hc: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32]],
    draft_pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
):
    """Compose three draft layers and publish their final HC state and coefficients."""
    target_hidden.bind_dynamic(0, T_DYN)
    context_slots.bind_dynamic(1, T_DYN)
    context_rope_cos.bind_dynamic(0, T_DYN)
    context_rope_sin.bind_dynamic(0, T_DYN)
    query_rope_cos.bind_dynamic(0, DSPARK_QUERY_T_DYN)
    query_rope_sin.bind_dynamic(0, DSPARK_QUERY_T_DYN)
    num_sampled.bind_dynamic(0, B_DYN)
    last_sampled.bind_dynamic(0, B_DYN)
    next_prefill_tokens.bind_dynamic(0, B_DYN)
    anchor_ids.bind_dynamic(0, B_DYN)
    first_query_positions.bind_dynamic(0, B_DYN)
    block_tables.bind_dynamic(1, B_DYN)
    block_tables.bind_dynamic(2, TABLE_DYN)
    window_cache.bind_dynamic(1, C.ORI_BLOCKS_DYN)
    context_tokens = pl.tensor.dim(target_hidden, 0)
    main_x = pl.create_tensor([context_tokens, D], dtype=pl.BF16)
    projected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    dspark_proj(target_hidden, main_proj_weight, main_proj_scale, projected, context_tokens)
    rms_norm(projected, main_norm_weight, main_x, context_tokens, width=D, zero_tail=False)

    context_payload, context_scales = qkv_quant(main_x, context_tokens)
    for layer in pl.range(DSPARK_DRAFT_LAYERS):
        weight_layer = layer % DRAFT_WEIGHT_BANK_SIZE
        layer_wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0] = wkv_scale[weight_layer]
        dspark_context_kv(
            context_payload,
            context_scales,
            wkv[weight_layer],
            layer_wkv_scale,
            kv_norm_weight[weight_layer],
            context_rope_cos,
            context_rope_sin,
            context_slots[layer],
            window_cache[layer],
            context_tokens,
        )

    # MOE_TOKENS must cover batch * DSPARK_QUERY_WIDTH query rows.
    padded_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT64)
    padded_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS], dtype=pl.INT64)
    padded_indices = pl.create_tensor(
        [DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32
    )
    rope_cos = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    rope_sin = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    pre_mix = pl.reshape(draft_pre_mix, [MOE_TOKENS, HC_MULT])
    dspark_metadata(
        anchor_ids,
        first_query_positions,
        block_tables,
        query_rope_cos,
        query_rope_sin,
        padded_ids,
        padded_slots,
        padded_indices,
        rope_cos,
        rope_sin,
    )
    x_hc = pl.reshape(draft_x_hc, [MOE_TOKENS, HC_MULT, D])
    tp_embedding(padded_ids, embedding_weight, x_hc, pre_mix, mesh_window, mesh_signal, rank, 2, DRAFT_T)

    batch = pl.tensor.dim(num_sampled, 0)
    attention_hidden = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.FP32)
    clear_hc_padding(attention_hidden, DRAFT_T)
    attn_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    attn_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    moe_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    moe_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    query_tokens = batch * DSPARK_QUERY_WIDTH
    for layer in pl.range(DSPARK_DRAFT_LAYERS):
        weight_layer = layer % DRAFT_WEIGHT_BANK_SIZE
        layer_wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0] = wq_a_scale[weight_layer]
        layer_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0] = wq_b_scale[
            weight_layer
        ]
        layer_wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0] = wkv_scale[weight_layer]
        layer_wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0] = wo_b_scale[weight_layer]
        expert_base = weight_layer * N_EXPERTS
        layer_routed_w13 = pl.slice(
            routed_w13,
            [N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES],
            [expert_base, 0, 0, 0, 0],
        )
        layer_routed_w13_scale: pl.Tensor[[N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0] = (
            routed_w13_scale[expert_base : expert_base + N_EXPERTS, :]
        )
        layer_routed_w2_scale: pl.Tensor[[N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0] = routed_w2_scale[
            expert_base : expert_base + N_EXPERTS, :
        ]
        layer_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = shared_w1_scale[
            weight_layer
        ]
        layer_shared_w2_scale: pl.Tensor[[W2_K // MX_GROUP, D], pl.FP8E8M0] = shared_w2_scale[weight_layer]
        layer_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = shared_w3_scale[
            weight_layer
        ]
        attention_pre_mix = pl.create_tensor([MOE_TOKENS, HC_MULT], dtype=pl.FP32)
        dspark_attn(
            x_hc,
            pre_mix,
            hc_attn_fn[weight_layer],
            hc_attn_scale[weight_layer],
            hc_attn_base[weight_layer],
            attn_norm_weight[weight_layer],
            wq_a[weight_layer],
            layer_wq_a_scale,
            q_norm_weight[weight_layer],
            wq_b[weight_layer],
            layer_wq_b_scale,
            wkv[weight_layer],
            layer_wkv_scale,
            kv_norm_weight[weight_layer],
            attn_sink[weight_layer],
            wo_a[weight_layer],
            wo_a_scale[weight_layer],
            wo_b[weight_layer],
            layer_wo_b_scale,
            rope_cos,
            rope_sin,
            padded_slots[layer],
            padded_indices[layer],
            window_cache[layer],
            attention_pre_mix,
            attention_hidden,
            query_tokens,
            mesh_window,
            mesh_signal,
            rank,
            83 + 2 * layer,
            attn_collapsed,
            attn_sq,
            layer > 0,
            moe_collapsed,
            moe_sq,
        )

        moe_tp(
            attention_hidden,
            attention_pre_mix,
            hc_ffn_fn[weight_layer],
            hc_ffn_scale[weight_layer],
            hc_ffn_base[weight_layer],
            ffn_norm_weight[weight_layer],
            gate_weight[weight_layer],
            correction_bias[weight_layer],
            layer_routed_w13,
            layer_routed_w13_scale,
            routed_w2[weight_layer],
            layer_routed_w2_scale,
            shared_w1[weight_layer],
            layer_shared_w1_scale,
            shared_w2[weight_layer],
            layer_shared_w2_scale,
            shared_w3[weight_layer],
            layer_shared_w3_scale,
            pre_mix,
            x_hc,
            mesh_window,
            mesh_signal,
            rank,
            84 + 2 * layer,
            query_tokens,
            N_EXPERTS,
            TOPK,
            DRAFT_T,
            24,
            moe_collapsed,
            moe_sq,
            attn_collapsed,
            attn_sq,
            layer + 1 < DSPARK_DRAFT_LAYERS,
            active_only=True,
        )
