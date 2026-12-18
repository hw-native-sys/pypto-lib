# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tensor-parallel SWA, C2A, and C1A decode attention."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..compressor import (
    C1A_PROJ_M_TILE,
    C1A_PROJ_N_TILE,
    STATE_WIDTH,
    c1a_compressor_project,
    c2a_compressor_project,
)
from ..config import (
    B_DYN,
    BLOCK_SIZE,
    CACHE_ROWS_DYN,
    CMP_BLOCKS_DYN,
    COMPRESSED_CACHE_BYTES,
    INDEX_BLOCKS_DYN,
    INDEX_CACHE_GROUP,
    INDEX_POOL_BLOCKS_DYN,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    ORI_BLOCKS_DYN,
    Q_START_DYN,
    STATE_BLOCKS_DYN,
    STATE_CAPACITY,
    T_DYN,
    TABLE_DYN,
    WINDOW_CACHE_BYTES,
    T,
)
from ..decode_attn_tp import (
    CANDIDATE_BLOCK_SIZE,
    HC_DIM,
    HC_MULT,
    HEAD_DIM,
    INDEX_DIM,
    INDEX_H,
    INDEX_TOPK,
    MIX_HC,
    MX_GROUP,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROPE_DIM,
    D,
)
from ..decode_indexer import (
    plan_reindex_pool_into,
    project_index_weights,
    select_qli,
)
from ..hc import HF32_LINEAR_K_L0_TILE, HF32_LINEAR_T_TILE, hc_sinkhorn
from ..lightning_indexer import prepare_score_metadata
from . import INCLUDES, KERNELS
from .comm_mesh import hc_linear, mesh_post
from .o_proj_tp import attn_output, indexed_output, swa_out
from .qkv_proj_rope import attention_norm_quant, project_combined, seed_project, window_publish


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "reindex.cpp",
    aiv_source=KERNELS / "reindex.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def _idx_score_topk(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    index_cache: pl.Tensor,
    index_cache_scale: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    runs: pl.Tensor,
    pool_block_ids: pl.Tensor,
    pool_block_counts: pl.Tensor,
    output: pl.InOut[pl.Tensor],
    candidate_keys: pl.InOut[pl.Tensor],
    candidate_indices: pl.InOut[pl.Tensor],
    gathered: pl.InOut[pl.Tensor],
    width: pl.Scalar[pl.INDEX],
    run_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    gathered_rows: pl.Scalar[pl.INDEX],
    emit_scores: pl.Scalar[pl.INT32],
    shards: pl.Scalar[pl.INDEX],
    short_history_limit: pl.Scalar[pl.INT32],
    layer: pl.Scalar[pl.INDEX],
):
    """Fill the sparse key panels at layer 24 and rescore them for each query."""
    ...


# Both entry points publish a compressed row and its index key. Each
# of the four Cube blocks handles the two rows of its Vector siblings.
@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "pool_eight.cpp",
    aiv_source=KERNELS / "pool_eight.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def pool_eight(
    source: pl.Tensor[[T_DYN, HEAD_DIM], pl.FP32],
    gamma: pl.Tensor,
    slots: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_gain: pl.Tensor,
    score: pl.Tensor,
    positions: pl.Tensor,
    blocks: pl.Tensor,
    state: pl.InOut[pl.Tensor],
    cache: pl.InOut[pl.Tensor],
    index_cache: pl.InOut[pl.Tensor],
    index_scale: pl.InOut[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "pool_eight.cpp",
    aiv_source=KERNELS / "pool_eight.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def pool_single(
    source: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    gamma: pl.Tensor,
    slots: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_gain: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
    index_cache: pl.InOut[pl.Tensor],
    index_scale: pl.InOut[pl.Tensor],
): ...


@pl.jit.inline(auto_scope=False)
def decode_swa(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    incoming_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    attention_hidden: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    attention_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    """Run one SWA attention sublayer and emit the staggered mix for the next sublayer."""
    tokens = pl.tensor.dim(x_hc, 0)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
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

    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    q = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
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
    window_publish(
        kv_projection,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        window_slots,
        window_cache,
        num_tokens,
    )
    payload = pl.create_tensor([16, 4096], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 2048], dtype=pl.FP8E8M0)
    latent_o = pl.create_tensor([16, 1024], dtype=pl.FP8E4M3FN)
    latent_s = pl.create_tensor([1, 512], dtype=pl.FP8E8M0)
    partial_out = pl.create_tensor([16, 5120], dtype=pl.BF16)
    with pl.spmd(32, name_hint="swa_output", sync_start=True, allow_early_resolve=True):
        swa_out(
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
            payload,
            scales,
            latent_o,
            latent_s,
            partial_out,
        )
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, attention_pre_mix, post_mix, residual_mix)
    mesh_post(
        partial_out,
        x_hc,
        post_mix,
        residual_mix,
        attention_hidden,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        T,
        attention_pre_mix,
        moe_collapsed,
        moe_sq,
        active_only=True,
        collapse=True,
    )
    return attention_hidden, attention_pre_mix


@pl.jit.inline(auto_scope=False)
def decode_c2a_full(
    memory_rows: pl.Tensor,
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor[
        [INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
    ],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    tokens = pl.tensor.dim(x_hc, 0)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc,
        pre_mix,
        attn_norm_weight,
        x_norm,
        num_tokens,
        collapsed,
        sq_partials,
        use_collapsed,
        True,
    )
    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    seed_bytes = pl.create_tensor([tokens, 2048], dtype=pl.UINT8)
    seed_scales = pl.create_tensor([tokens, 128], dtype=pl.FP8E8M0)
    qb_payload, qb_scales = seed_project(
        proj_payload,
        proj_scales,
        wq_a,
        wq_a_scale,
        q_norm_weight,
        index_wq_b,
        index_wq_b_scale,
        rope_cos,
        rope_sin,
        qr,
        wkv,
        wkv_scale,
        kv_projection,
        seed_bytes,
        seed_scales,
    )
    window_publish(
        kv_projection,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        window_slots,
        window_cache,
        num_tokens,
    )
    metadata = prepare_score_metadata(token_to_req_indices, compressed_lens, num_tokens)

    compressor_kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.FP32)
    compressor_score = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.FP32)
    c2a_compressor_project(
        x_norm,
        compressor_wkv,
        compressor_wgate,
        compressor_kv,
        compressor_score,
        num_tokens,
        n_tile=32,
        weight_cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    with pl.spmd(4, name_hint="paired_keys", allow_early_resolve=True):
        pool_eight(
            compressor_kv,
            compressor_norm_weight,
            compressed_slots,
            compressed_rope_cos,
            compressed_rope_sin,
            index_wk,
            index_norm_weight,
            compressor_score,
            position_ids,
            state_block_table,
            state_cache,
            compressed_cache,
            index_cache,
            index_cache_scale,
        )
    raw_weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    project_index_weights(x_norm, index_weights_proj, raw_weights, num_tokens)
    select_qli(
        seed_bytes,
        seed_scales,
        raw_weights,
        index_cache,
        index_cache_scale,
        index_block_table,
        token_to_req_indices,
        compressed_lens,
        metadata,
        topk_indices,
        compressed_lens,
        compressed_lens,
        num_tokens,
        False,
        False,
    )

    payload = pl.create_tensor([16, 4096], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 2048], dtype=pl.FP8E8M0)
    peaks = pl.create_tensor([8, 64], dtype=pl.FP32)
    pv = pl.create_tensor([40, 4224], dtype=pl.FP32)
    latent_o = pl.create_tensor([16, 1024], dtype=pl.FP8E4M3FN)
    latent_s = pl.create_tensor([1, 512], dtype=pl.FP8E8M0)
    partial_out = pl.create_tensor([16, 5120], dtype=pl.BF16)
    with pl.spmd(32, name_hint="indexed_attention_output", sync_start=True, allow_early_resolve=True):
        indexed_output(
            compressed_cache,
            qb_payload,
            qb_scales,
            wq_b,
            wq_b_scale,
            window_cache,
            window_indices,
            topk_indices,
            attn_sink,
            rope_cos,
            rope_sin,
            wo_a,
            wo_a_scale,
            wo_b,
            wo_b_scale,
            query,
            memory_rows,
            peaks,
            pv,
            payload,
            scales,
            latent_o,
            latent_s,
            partial_out,
        )
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    mesh_post(
        partial_out,
        x_hc,
        post_mix,
        residual_mix,
        output,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        T,
        next_pre_mix,
        moe_collapsed,
        moe_sq,
        active_only=True,
        collapse=True,
    )
    return output, next_pre_mix


@pl.jit.inline(auto_scope=False)
def decode_c2a_reuse(
    memory_rows: pl.Tensor,
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    tokens = pl.tensor.dim(x_hc, 0)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc,
        pre_mix,
        attn_norm_weight,
        x_norm,
        num_tokens,
        collapsed,
        sq_partials,
        use_collapsed,
        False,
    )

    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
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
        query,
        num_tokens,
        wkv,
        wkv_scale,
        kv_projection,
        defer_query=False,
    )
    window_publish(
        kv_projection,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        window_slots,
        window_cache,
        num_tokens,
    )

    payload = pl.create_tensor([16, 4096], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 2048], dtype=pl.FP8E8M0)
    peaks = pl.create_tensor([8, 64], dtype=pl.FP32)
    pv = pl.create_tensor([40, 4224], dtype=pl.FP32)
    latent_o = pl.create_tensor([16, 1024], dtype=pl.FP8E4M3FN)
    latent_s = pl.create_tensor([1, 512], dtype=pl.FP8E8M0)
    partial_out = pl.create_tensor([16, 5120], dtype=pl.BF16)
    with pl.spmd(32, name_hint="attention_and_output", sync_start=True, allow_early_resolve=True):
        attn_output(
            query,
            window_cache,
            memory_rows,
            window_indices,
            compressed_indices,
            attn_sink,
            rope_cos,
            rope_sin,
            wo_a,
            wo_a_scale,
            wo_b,
            wo_b_scale,
            peaks,
            pv,
            payload,
            scales,
            latent_o,
            latent_s,
            partial_out,
        )
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    mesh_post(
        partial_out,
        x_hc,
        post_mix,
        residual_mix,
        output,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        T,
        next_pre_mix,
        moe_collapsed,
        moe_sq,
        active_only=True,
        collapse=True,
    )
    return output, next_pre_mix


@pl.jit.inline(auto_scope=False)
def decode_c1a_full(
    memory_rows: pl.Tensor,
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor[
        [INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
    ],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    runs: pl.Tensor,
    output: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    tokens = pl.tensor.dim(x_hc, 0)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc,
        pre_mix,
        attn_norm_weight,
        x_norm,
        num_tokens,
        collapsed,
        sq_partials,
        use_collapsed,
        True,
    )
    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    seed_bytes = pl.create_tensor([tokens, 2048], dtype=pl.UINT8)
    seed_scales = pl.create_tensor([tokens, 128], dtype=pl.FP8E8M0)
    qb_payload, qb_scales = seed_project(
        proj_payload,
        proj_scales,
        wq_a,
        wq_a_scale,
        q_norm_weight,
        index_wq_b,
        index_wq_b_scale,
        rope_cos,
        rope_sin,
        qr,
        wkv,
        wkv_scale,
        kv_projection,
        seed_bytes,
        seed_scales,
    )
    window_publish(
        kv_projection,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        window_slots,
        window_cache,
        num_tokens,
    )
    metadata = prepare_score_metadata(request_ids, compressed_lens, num_tokens)
    projected = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    c1a_compressor_project(
        x_norm,
        compressor_wkv,
        projected,
        num_tokens,
        m_tile=C1A_PROJ_M_TILE,
        n_tile=C1A_PROJ_N_TILE,
        weight_cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    with pl.spmd(4, name_hint="single_keys", allow_early_resolve=True):
        pool_single(
            projected,
            compressor_norm_weight,
            compressed_slots,
            compressed_rope_cos,
            compressed_rope_sin,
            index_wk,
            index_norm_weight,
            compressed_cache,
            index_cache,
            index_cache_scale,
        )
    # Index query projection and selection.
    index_weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    project_index_weights(x_norm, index_weights_proj, index_weights, num_tokens)
    select_qli(
        seed_bytes,
        seed_scales,
        index_weights,
        index_cache,
        index_cache_scale,
        index_block_table,
        request_ids,
        compressed_lens,
        metadata,
        topk_indices,
        pool_block_ids,
        pool_block_counts,
        num_tokens,
        True,
        False,
    )
    # The pool is immutable through layers 24, 28, 32 and 36.
    # All four refreshes use the same page table and visible lengths.
    pool_width = pl.tensor.dim(pool_block_ids, 1) * CANDIDATE_BLOCK_SIZE
    plan_reindex_pool_into(
        index_cache,
        index_block_table,
        request_ids,
        compressed_lens,
        pool_block_ids,
        pool_block_counts,
        pool_width,
        num_tokens,
        runs,
    )
    payload = pl.create_tensor([16, 4096], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 2048], dtype=pl.FP8E8M0)
    peaks = pl.create_tensor([8, 64], dtype=pl.FP32)
    pv = pl.create_tensor([40, 4224], dtype=pl.FP32)
    latent_o = pl.create_tensor([16, 1024], dtype=pl.FP8E4M3FN)
    latent_s = pl.create_tensor([1, 512], dtype=pl.FP8E8M0)
    partial_out = pl.create_tensor([16, 5120], dtype=pl.BF16)
    with pl.spmd(32, name_hint="indexed_attention_output", sync_start=True, allow_early_resolve=True):
        indexed_output(
            compressed_cache,
            qb_payload,
            qb_scales,
            wq_b,
            wq_b_scale,
            window_cache,
            window_indices,
            topk_indices,
            attn_sink,
            rope_cos,
            rope_sin,
            wo_a,
            wo_a_scale,
            wo_b,
            wo_b_scale,
            query,
            memory_rows,
            peaks,
            pv,
            payload,
            scales,
            latent_o,
            latent_s,
            partial_out,
        )
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    mesh_post(
        partial_out,
        x_hc,
        post_mix,
        residual_mix,
        output,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        T,
        next_pre_mix,
        moe_collapsed,
        moe_sq,
        active_only=True,
        collapse=True,
    )
    return output


@pl.jit.inline(auto_scope=False)
def decode_c1a_reindex(
    memory_rows: pl.Tensor,
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor[
        [INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
    ],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    runs: pl.Tensor,
    gathered: pl.Tensor,
    layer: pl.Scalar[pl.INDEX],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    tokens = pl.tensor.dim(x_hc, 0)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc,
        pre_mix,
        attn_norm_weight,
        x_norm,
        num_tokens,
        collapsed,
        sq_partials,
        use_collapsed,
        True,
    )
    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    seed_bytes = pl.create_tensor([tokens, 2048], dtype=pl.UINT8)
    seed_scales = pl.create_tensor([tokens, 128], dtype=pl.FP8E8M0)
    qb_payload, qb_scales = seed_project(
        proj_payload,
        proj_scales,
        wq_a,
        wq_a_scale,
        q_norm_weight,
        index_wq_b,
        index_wq_b_scale,
        rope_cos,
        rope_sin,
        qr,
        wkv,
        wkv_scale,
        kv_projection,
        seed_bytes,
        seed_scales,
    )
    window_publish(
        kv_projection,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        window_slots,
        window_cache,
        num_tokens,
    )
    table_width = pl.tensor.dim(index_block_table, 1)
    pool_width = pl.tensor.dim(pool_block_ids, 1) * CANDIDATE_BLOCK_SIZE
    dense_width = pl.min(pool_width, table_width * BLOCK_SIZE)
    index_weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    project_index_weights(x_norm, index_weights_proj, index_weights, num_tokens)
    # One set of 32 workers covers the entire 16K pool. Only the
    # active shards of these intermediate arrays are overwritten.
    stride = pl.tensor.dim(runs, 1)
    candidate_keys = pl.create_tensor([tokens, 32 * INDEX_TOPK], dtype=pl.UINT16)
    candidate_indices = pl.create_tensor([tokens, 32 * INDEX_TOPK], dtype=pl.INT32)
    with pl.spmd(32, name_hint="idx_reindex_score_topk", sync_start=True):
        _idx_score_topk(
            seed_bytes,
            seed_scales,
            index_weights,
            index_cache,
            index_cache_scale,
            index_block_table,
            request_ids,
            compressed_lens,
            runs,
            pool_block_ids,
            pool_block_counts,
            topk_indices,
            candidate_keys,
            candidate_indices,
            gathered,
            dense_width,
            stride,
            table_width,
            num_tokens,
            -1,
            pl.cast(0, pl.INT32),
            32,
            pl.cast(0, pl.INT32),
            layer,
        )
    payload = pl.create_tensor([16, 4096], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 2048], dtype=pl.FP8E8M0)
    peaks = pl.create_tensor([8, 64], dtype=pl.FP32)
    pv = pl.create_tensor([40, 4224], dtype=pl.FP32)
    latent_o = pl.create_tensor([16, 1024], dtype=pl.FP8E4M3FN)
    latent_s = pl.create_tensor([1, 512], dtype=pl.FP8E8M0)
    partial_out = pl.create_tensor([16, 5120], dtype=pl.BF16)
    with pl.spmd(32, name_hint="indexed_attention_output", sync_start=True, allow_early_resolve=True):
        indexed_output(
            compressed_cache,
            qb_payload,
            qb_scales,
            wq_b,
            wq_b_scale,
            window_cache,
            window_indices,
            topk_indices,
            attn_sink,
            rope_cos,
            rope_sin,
            wo_a,
            wo_a_scale,
            wo_b,
            wo_b_scale,
            query,
            memory_rows,
            peaks,
            pv,
            payload,
            scales,
            latent_o,
            latent_s,
            partial_out,
        )
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    mesh_post(
        partial_out,
        x_hc,
        post_mix,
        residual_mix,
        output,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        T,
        next_pre_mix,
        moe_collapsed,
        moe_sq,
        active_only=True,
        collapse=True,
    )
    return output


@pl.jit.inline(auto_scope=False)
def decode_c1a_reuse(
    memory_rows: pl.Tensor,
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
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
    tokens = pl.tensor.dim(x_hc, 0)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc,
        pre_mix,
        attn_norm_weight,
        x_norm,
        num_tokens,
        collapsed,
        sq_partials,
        use_collapsed,
        False,
    )

    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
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
        query,
        num_tokens,
        wkv,
        wkv_scale,
        kv_projection,
        defer_query=False,
    )
    window_publish(
        kv_projection,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        window_slots,
        window_cache,
        num_tokens,
    )
    payload = pl.create_tensor([16, 4096], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 2048], dtype=pl.FP8E8M0)
    peaks = pl.create_tensor([8, 64], dtype=pl.FP32)
    pv = pl.create_tensor([40, 4224], dtype=pl.FP32)
    latent_o = pl.create_tensor([16, 1024], dtype=pl.FP8E4M3FN)
    latent_s = pl.create_tensor([1, 512], dtype=pl.FP8E8M0)
    partial_out = pl.create_tensor([16, 5120], dtype=pl.BF16)
    with pl.spmd(32, name_hint="attention_and_output", sync_start=True, allow_early_resolve=True):
        attn_output(
            query,
            window_cache,
            memory_rows,
            window_indices,
            compressed_indices,
            attn_sink,
            rope_cos,
            rope_sin,
            wo_a,
            wo_a_scale,
            wo_b,
            wo_b_scale,
            peaks,
            pv,
            payload,
            scales,
            latent_o,
            latent_s,
            partial_out,
        )
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    mesh_post(
        partial_out,
        x_hc,
        post_mix,
        residual_mix,
        output,
        mesh_window,
        mesh_signal,
        rank,
        epoch,
        T,
        next_pre_mix,
        moe_collapsed,
        moe_sq,
        active_only=True,
        collapse=True,
    )
    return output
