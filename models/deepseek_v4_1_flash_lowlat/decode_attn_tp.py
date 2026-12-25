# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tensor-parallel SWA, C2A, and C1A decode attention."""

from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

from .comm_mesh import MESH_DIRECT, mesh_local_buffers
from .compressor import (
    C1A_PROJ_M_TILE,
    C1A_PROJ_N_TILE,
    STATE_WIDTH,
    c1a_compressor_project,
    c1a_compressor_publish,
    c2a_compressor_project,
    c2a_compressor_publish,
)
from .config import (
    B_DYN,
    CACHE_ROWS_DYN,
    CMP_BLOCKS_DYN,
    COMPRESSED_CACHE_BYTES,
    DSPARK_INCLUDE_DIR,
    FUSE_QB_TOPK,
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
    T_PAD,
    TABLE_DYN,
    WINDOW_CACHE_BYTES,
    T,
)
from .config import (
    FLASH as M,
)
from .decode_indexer import (
    c1a_index,
    decode_c2a_indexer,
    project_index_key,
    publish_index_rows,
    score_reindex_pool,
    select_qli,
)
from .hc import HF32_LINEAR_K_L0_TILE, HF32_LINEAR_T_TILE, hc_linear, hc_sinkhorn
from .lightning_indexer import prepare_score_metadata
from .o_proj_tp import (
    MESH_REUSE_WORKSPACE_BYTES, mega_mesh_reuse_attn_tp8, mega_sparse_attn_o_proj_hc_post, o_proj_hc_post,
)
from .qkv_proj_rope import attention_norm_quant, qkv_proj_rope, query_proj_rope, query_topk
from .sparse_attention import gather_sparse_attention

# model config
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk


MX_GROUP = M.weight_block_size[0]


_SWA_ATTN_SOURCE = Path(__file__).parent / "kernels" / "mega_swa_attn_tp8.cpp"
SWA_ATTN_WORKSPACE_BYTES = 705024


@pl.jit.extern(core_type="mixed", aic_source=_SWA_ATTN_SOURCE, aiv_source=_SWA_ATTN_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_swa_attn_tp8(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    attn_norm_weight: pl.Tensor,
    hc_attn_fn: pl.Tensor,
    hc_attn_scale: pl.Tensor,
    hc_attn_base: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    attn_sink: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    window_slots: pl.Tensor,
    window_indices: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor],
    out_partial: pl.Out[pl.Tensor],
    attn_hc_mix: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    tokens: pl.Scalar[pl.INT32],
):
    """Run fresh TP8 128-key causal SWA attention through the O-B partial."""
    ...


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
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor, sq_partials: pl.Tensor, use_collapsed: pl.Scalar[pl.BOOL],
    moe_collapsed: pl.Tensor, moe_sq: pl.Tensor,
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
    fuse_swa: pl.constexpr = False,
    attn_hc_mix: pl.Tensor = None,
):
    """Run one SWA attention sublayer and emit the staggered mix for the next sublayer."""
    if fuse_swa:
        workspace = pl.create_tensor([SWA_ATTN_WORKSPACE_BYTES], dtype=pl.UINT8)
        with pl.spmd(32, name_hint="mega_swa_attn_tp8", sync_start=True, allow_early_resolve=True):
            mega_swa_attn_tp8(
                x_hc, incoming_pre_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
                attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
                rope_cos, rope_sin, window_slots, window_indices, window_cache,
                out_partial, attn_hc_mix, workspace, num_tokens,
            )
        return attention_hidden, attention_pre_mix
    tokens = pl.tensor.dim(x_hc, 0)
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc, incoming_pre_mix, attn_norm_weight, x_norm, num_tokens, collapsed, sq_partials, use_collapsed, False,
    )

    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    q = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    qkv_proj_rope(
        proj_payload, proj_scales,
        wq_a, wq_a_scale, q_norm_weight,
        wq_b, wq_b_scale, wkv, wkv_scale,
        rope_cos, rope_sin,
        qr, q,
        kv_projection, num_tokens, kv_norm_weight, window_slots, window_cache,
        proj_after=pl.system.task_invalid(), reuse=False, defer_query=False,
    )
    attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    gather_sparse_attention(
        q, window_indices, window_cache, window_indices, window_cache,
        attn_sink, attn_out, num_tokens, compressed_keys=0,
    )
    if skip_mesh:
        post_mix = out_post_mix
        residual_mix = out_residual_mix
    else:
        post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
        residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, attention_pre_mix, post_mix, residual_mix)
    o_proj_hc_post(
        attn_out, wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
        x_hc, post_mix, residual_mix, attention_hidden, num_tokens,
        mesh_window, mesh_signal, rank, epoch, T,
        attention_pre_mix, moe_collapsed, moe_sq, active_only=True,
        skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
    )
    return attention_hidden, attention_pre_mix


@pl.jit.inline(auto_scope=False)
def decode_c2a_full(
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
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0],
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
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor, sq_partials: pl.Tensor, use_collapsed: pl.Scalar[pl.BOOL],
    moe_collapsed: pl.Tensor, moe_sq: pl.Tensor,
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
    fuse_source: pl.constexpr = False,
    fuse_moe_mesh: pl.constexpr = False,
    moe_hc_mix: pl.Tensor = None,
    attn_hc_mix: pl.Tensor = None,
    precomputed_metadata: pl.Tensor = None,
    has_precomputed_metadata: pl.constexpr = False,
    rope_cs: pl.Tensor = None,
):
    tokens = pl.tensor.dim(x_hc, 0)
    if fuse_source:
        if fuse_moe_mesh:
            src_query, src_iq, src_iq_scale, src_iw, prolog_ws = _fused_source_prolog(
                output, moe_hc_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
                index_wq_b, index_wq_b_scale, index_weights_proj, rope_cs, window_slots,
                compressor_wkv, compressor_wgate, window_cache,
                mesh_window, mesh_signal, out_partial, x_hc, attn_hc_mix, rank, epoch, num_tokens,
                do_mesh=True, source_mode=2,
            )
        else:
            src_query, src_iq, src_iq_scale, src_iw, prolog_ws = _fused_source_prolog(
                x_hc, pre_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
                index_wq_b, index_wq_b_scale, index_weights_proj, rope_cs, window_slots,
                compressor_wkv, compressor_wgate, window_cache,
                mesh_window, mesh_signal, out_partial, x_hc, attn_hc_mix, rank, epoch, num_tokens,
                do_mesh=False, source_mode=2,
            )
        _source_compress_index(
            prolog_ws, compressor_wkv, compressor_wgate, compressor_norm_weight,
            index_wk, index_norm_weight, compressed_rope_cos, compressed_rope_sin,
            compressed_slots, query_start_loc, position_ids, token_to_req_indices,
            state_block_table, compressed_cache, state_cache, index_cache, index_cache_scale,
            num_tokens, mode=3,
        )
        if has_precomputed_metadata:
            src_metadata = precomputed_metadata
        else:
            src_metadata = prepare_score_metadata(token_to_req_indices, compressed_lens, num_tokens)
        select_qli(
            src_iq, src_iq_scale, src_iw,
            index_cache, index_cache_scale, index_block_table, token_to_req_indices, compressed_lens, src_metadata,
            topk_indices, topk_indices, compressed_lens,
            num_tokens, False, False, force_select=True,
        )
        if not MESH_DIRECT:
            src_attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
            mega_sparse_attn_o_proj_hc_post(
                src_query, window_indices, window_cache, topk_indices, compressed_cache, attn_sink, src_attn_out,
                wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
                x_hc, out_post_mix, out_residual_mix, output, num_tokens,
                mesh_window, mesh_signal, rank, epoch, T,
                next_pre_mix, moe_collapsed, moe_sq, active_only=True, compressed_keys=INDEX_TOPK,
                skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
            )
        return output, next_pre_mix
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc, pre_mix, attn_norm_weight, x_norm, num_tokens, collapsed, sq_partials, use_collapsed, True,
    )
    compressor_kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.FP32)
    compressor_score = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.FP32)
    cmp_done = c2a_compressor_project(
        x_norm, compressor_wkv, compressor_wgate, compressor_kv, compressor_score, num_tokens,
        n_tile=32, weight_cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    latent = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    c2a_compressor_publish(
        compressor_kv, compressor_score, query_start_loc, position_ids, token_to_req_indices,
        state_block_table, state_cache, compressor_norm_weight, latent, num_tokens,
        compressed_rope_cos, compressed_rope_sin, compressed_slots, compressed_cache, partition="request",
    )

    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    qb_payload, qb_scales = qkv_proj_rope(
        proj_payload, proj_scales,
        wq_a, wq_a_scale, q_norm_weight,
        wq_b, wq_b_scale, wkv, wkv_scale,
        rope_cos, rope_sin,
        qr, query,
        kv_projection, num_tokens, kv_norm_weight, window_slots, window_cache,
        proj_after=cmp_done, reuse=False, defer_query=True,
    )
    metadata = prepare_score_metadata(token_to_req_indices, compressed_lens, num_tokens)

    scores, score_done = decode_c2a_indexer(
        x_norm, qb_payload, qb_scales, latent, index_wk, index_norm_weight, index_wq_b, index_wq_b_scale,
        index_weights_proj, rope_cos, rope_sin, compressed_rope_cos, compressed_rope_sin,
        compressed_slots, index_cache, index_cache_scale, index_block_table, token_to_req_indices,
        compressed_lens, metadata, topk_indices, num_tokens, proj_after=cmp_done,
    )
    if FUSE_QB_TOPK:
        query_topk(
            qb_payload, qb_scales, wq_b, wq_b_scale, rope_cos, rope_sin,
            scores, compressed_lens, index_block_table, token_to_req_indices, 6, num_tokens, topk_indices, query,
        )
    else:
        query_proj_rope(
            qb_payload, qb_scales, wq_b, wq_b_scale, rope_cos, rope_sin,
            query, num_tokens, score_done, qb_workers=16,
        )

    if skip_mesh:
        post_mix = out_post_mix
        residual_mix = out_residual_mix
    else:
        post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
        residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    mega_sparse_attn_o_proj_hc_post(
        query, window_indices, window_cache, topk_indices, compressed_cache, attn_sink, attn_out,
        wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
        x_hc, post_mix, residual_mix, output, num_tokens,
        mesh_window, mesh_signal, rank, epoch, T,
        next_pre_mix, moe_collapsed, moe_sq, active_only=True, compressed_keys=INDEX_TOPK,
        skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
    )
    return output, next_pre_mix


@pl.jit.inline(auto_scope=False)
def decode_c1a_full(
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
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0],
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
    output: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor, sq_partials: pl.Tensor, use_collapsed: pl.Scalar[pl.BOOL],
    moe_collapsed: pl.Tensor, moe_sq: pl.Tensor,
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
    fuse_source: pl.constexpr = False,
    fuse_moe_mesh: pl.constexpr = False,
    moe_hc_mix: pl.Tensor = None,
    attn_hc_mix: pl.Tensor = None,
    precomputed_metadata: pl.Tensor = None,
    has_precomputed_metadata: pl.constexpr = False,
    rope_cs: pl.Tensor = None,
):
    tokens = pl.tensor.dim(x_hc, 0)
    if fuse_source:
        dummy_state = pl.create_tensor([1, STATE_CAPACITY, STATE_WIDTH], dtype=pl.FP32)
        if fuse_moe_mesh:
            src_query, src_iq, src_iq_scale, src_iw, prolog_ws = _fused_source_prolog(
                output, moe_hc_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
                index_wq_b, index_wq_b_scale, index_weights_proj, rope_cs, window_slots,
                compressor_wkv, compressor_wkv, window_cache,
                mesh_window, mesh_signal, out_partial, x_hc, attn_hc_mix, rank, epoch, num_tokens,
                do_mesh=True, source_mode=1,
            )
        else:
            src_query, src_iq, src_iq_scale, src_iw, prolog_ws = _fused_source_prolog(
                x_hc, pre_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
                index_wq_b, index_wq_b_scale, index_weights_proj, rope_cs, window_slots,
                compressor_wkv, compressor_wkv, window_cache,
                mesh_window, mesh_signal, out_partial, x_hc, attn_hc_mix, rank, epoch, num_tokens,
                do_mesh=False, source_mode=1,
            )
        _source_compress_index(
            prolog_ws, compressor_wkv, compressor_wkv, compressor_norm_weight,
            index_wk, index_norm_weight, compressed_rope_cos, compressed_rope_sin,
            compressed_slots, request_ids, request_ids, request_ids,
            request_ids, compressed_cache, dummy_state, index_cache, index_cache_scale,
            num_tokens, mode=2,
        )
        if has_precomputed_metadata:
            src_metadata = precomputed_metadata
        else:
            src_metadata = prepare_score_metadata(request_ids, compressed_lens, num_tokens)
        select_qli(
            src_iq, src_iq_scale, src_iw,
            index_cache, index_cache_scale, index_block_table, request_ids, compressed_lens, src_metadata,
            topk_indices, pool_block_ids, pool_block_counts,
            num_tokens, True, False, force_select=True,
        )
        if not MESH_DIRECT:
            src_attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
            mega_sparse_attn_o_proj_hc_post(
                src_query, window_indices, window_cache, topk_indices, compressed_cache, attn_sink, src_attn_out,
                wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
                x_hc, out_post_mix, out_residual_mix, output, num_tokens,
                mesh_window, mesh_signal, rank, epoch, T,
                next_pre_mix, moe_collapsed, moe_sq, active_only=True, compressed_keys=INDEX_TOPK,
                skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
            )
        return output
    partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc, pre_mix, attn_norm_weight, x_norm, num_tokens, collapsed, sq_partials, use_collapsed, True,
    )
    projected = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    cmp_done = c1a_compressor_project(
        x_norm, compressor_wkv, projected, num_tokens,
        m_tile=C1A_PROJ_M_TILE, n_tile=C1A_PROJ_N_TILE,
        weight_cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    latent = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    c1a_compressor_publish(
        projected, compressor_norm_weight, latent, compressed_rope_cos, compressed_rope_sin,
        compressed_slots, compressed_cache,
        num_tokens,
    )

    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    qb_payload, qb_scales = qkv_proj_rope(
        proj_payload, proj_scales,
        wq_a, wq_a_scale, q_norm_weight,
        wq_b, wq_b_scale, wkv, wkv_scale,
        rope_cos, rope_sin,
        qr, query,
        kv_projection, num_tokens, kv_norm_weight, window_slots, window_cache,
        proj_after=cmp_done, reuse=False, defer_query=True,
    )
    metadata = prepare_score_metadata(request_ids, compressed_lens, num_tokens)

    projected_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    project_index_key(latent, index_wk, projected_key, num_tokens, max_workers=8)
    publish_index_rows(
        projected_key, index_norm_weight, compressed_rope_cos, compressed_rope_sin, compressed_slots,
        index_cache, index_cache_scale, num_tokens,
    )
    # Index query projection and selection.
    index_query, index_query_scale, index_weights = c1a_index(
        x_norm, index_wq_b, index_wq_b_scale, index_weights_proj, rope_cos, rope_sin,
        num_tokens,
        qb_payload, qb_scales, proj_after=cmp_done,
    )
    scores, score_done = select_qli(
        index_query, index_query_scale, index_weights,
        index_cache, index_cache_scale, index_block_table, request_ids, compressed_lens, metadata,
        topk_indices, pool_block_ids, pool_block_counts,
        num_tokens, True, False, force_select=False,
    )
    if FUSE_QB_TOPK:
        query_topk(
            qb_payload, qb_scales, wq_b, wq_b_scale, rope_cos, rope_sin,
            scores, compressed_lens, index_block_table, request_ids, 7, num_tokens, topk_indices, query,
        )
    else:
        query_proj_rope(
            qb_payload, qb_scales, wq_b, wq_b_scale, rope_cos, rope_sin,
            query, num_tokens, score_done, qb_workers=16,
        )

    if skip_mesh:
        post_mix = out_post_mix
        residual_mix = out_residual_mix
    else:
        post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
        residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    mega_sparse_attn_o_proj_hc_post(
        query, window_indices, window_cache, topk_indices, compressed_cache, attn_sink, attn_out,
        wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
        x_hc, post_mix, residual_mix, output, num_tokens,
        mesh_window, mesh_signal, rank, epoch, T,
        next_pre_mix, moe_collapsed, moe_sq, active_only=True, compressed_keys=INDEX_TOPK,
        skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
    )
    return output


_MESH_INDEX_SOURCE = Path(__file__).parent / "kernels" / "mega_mesh_index_prolog_tp8.cpp"
MESH_INDEX_WORKSPACE_BYTES = 587776
_SOURCE_COMPRESS_SOURCE = Path(__file__).parent / "kernels" / "mega_source_compress_index_tp8.cpp"
SOURCE_COMPRESS_WORKSPACE_BYTES = 87040


@pl.jit.extern(core_type="mixed", aic_source=_SOURCE_COMPRESS_SOURCE, aiv_source=_SOURCE_COMPRESS_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_source_compress_index_tp8(
    x_norm: pl.Tensor,
    compressor_wkv: pl.Tensor,
    compressor_wgate: pl.Tensor,
    compressor_norm_weight: pl.Tensor,
    index_wk: pl.Tensor,
    index_norm_weight: pl.Tensor,
    compressed_rope_cos: pl.Tensor,
    compressed_rope_sin: pl.Tensor,
    compressed_slots: pl.Tensor,
    query_start_loc: pl.Tensor,
    position_ids: pl.Tensor,
    request_ids: pl.Tensor,
    state_block_table: pl.Tensor,
    compressed_cache: pl.InOut[pl.Tensor],
    state_cache: pl.InOut[pl.Tensor],
    index_cache: pl.InOut[pl.Tensor],
    index_cache_scale: pl.InOut[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    tokens: pl.Scalar[pl.INT32],
    state_blocks: pl.Scalar[pl.INT32],
    is_c2a: pl.Scalar[pl.INT32],
):
    """Run fused source compressor projection, cache publish, and index key projection/publish."""
    ...


@pl.jit.inline(auto_scope=False)
def _source_compress_index(
    x_norm: pl.Tensor,
    compressor_wkv: pl.Tensor,
    compressor_wgate: pl.Tensor,
    compressor_norm_weight: pl.Tensor,
    index_wk: pl.Tensor,
    index_norm_weight: pl.Tensor,
    compressed_rope_cos: pl.Tensor,
    compressed_rope_sin: pl.Tensor,
    compressed_slots: pl.Tensor,
    query_start_loc: pl.Tensor,
    position_ids: pl.Tensor,
    request_ids: pl.Tensor,
    state_block_table: pl.Tensor,
    compressed_cache: pl.Tensor,
    state_cache: pl.Tensor,
    index_cache: pl.Tensor,
    index_cache_scale: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    mode: pl.constexpr = 1,
):
    workspace = pl.create_tensor([SOURCE_COMPRESS_WORKSPACE_BYTES], dtype=pl.UINT8)
    if (mode & 1) != 0:
        state_blocks = pl.cast(pl.tensor.dim(state_cache, 0), pl.INT32)
    else:
        state_blocks = pl.cast(0, pl.INT32)
    with pl.spmd(32, name_hint="mega_source_compress_index_tp8", sync_start=True, allow_early_resolve=True):
        mega_source_compress_index_tp8(
            x_norm, compressor_wkv, compressor_wgate, compressor_norm_weight,
            index_wk, index_norm_weight, compressed_rope_cos, compressed_rope_sin,
            compressed_slots, query_start_loc, position_ids, request_ids,
            state_block_table, compressed_cache, state_cache, index_cache, index_cache_scale,
            workspace, num_tokens, state_blocks, pl.cast(mode, pl.INT32),
        )


@pl.jit.extern(core_type="mixed", aic_source=_MESH_INDEX_SOURCE, aiv_source=_MESH_INDEX_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_mesh_index_prolog_tp8(
    attention_hidden: pl.Tensor,
    moe_hc_mix: pl.Tensor,
    attn_norm_weight: pl.Tensor,
    hc_attn_fn: pl.Tensor,
    hc_attn_scale: pl.Tensor,
    hc_attn_base: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    index_wq_b: pl.Tensor,
    index_wq_b_scale: pl.Tensor,
    index_weights_proj: pl.Tensor,
    rope_cs: pl.Tensor,
    window_slots: pl.Tensor,
    compressor_wkv: pl.Tensor,
    compressor_wgate: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor],
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    out_partial: pl.InOut[pl.Tensor],
    x_hc: pl.InOut[pl.Tensor],
    query: pl.Out[pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16]],
    index_query: pl.Out[pl.Tensor],
    index_query_scale: pl.Out[pl.Tensor],
    index_weights: pl.Out[pl.Tensor],
    attn_hc_mix: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
    do_mesh: pl.Scalar[pl.INT32],
    source_mode: pl.Scalar[pl.INT32],
    rope_sin_row: pl.Scalar[pl.INT32],
):
    """Reduce the previous MoE partial, project attention/index queries, and optionally run source CMP GEMMs."""
    ...


@pl.jit.inline(auto_scope=False)
def _fused_source_prolog(
    attention_hidden: pl.Tensor, moe_hc_mix: pl.Tensor, attn_norm_weight: pl.Tensor,
    hc_attn_fn: pl.Tensor, hc_attn_scale: pl.Tensor, hc_attn_base: pl.Tensor,
    wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor, wq_b_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor, kv_norm_weight: pl.Tensor,
    index_wq_b: pl.Tensor, index_wq_b_scale: pl.Tensor, index_weights_proj: pl.Tensor,
    rope_cs: pl.Tensor, window_slots: pl.Tensor,
    compressor_wkv: pl.Tensor, compressor_wgate: pl.Tensor, window_cache: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    out_partial: pl.Tensor, x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32], attn_hc_mix: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], num_tokens: pl.Scalar[pl.INT32],
    do_mesh: pl.constexpr = True,
    source_mode: pl.constexpr = 2,
) -> tuple[
    pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16],
    pl.Tensor[[T_DYN, INDEX_H * INDEX_DIM // 2], pl.UINT8],
    pl.Tensor[[T_DYN, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], pl.FP8E8M0],
    pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
    pl.Tensor[[MESH_INDEX_WORKSPACE_BYTES], pl.UINT8],
]:
    tokens = pl.tensor.dim(x_hc, 0)
    rope_sin_row = pl.cast(pl.tensor.dim(rope_cs, 0) // 2, pl.INT32)
    if MESH_DIRECT:
        # W2 is in its own ring slot. Keep Q in the partial across the index tasks.
        query_buffer = pl.reshape(out_partial, [T_PAD * D // (LOCAL_H * HEAD_DIM), LOCAL_H * HEAD_DIM])
        query: pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16] = pl.slice(query_buffer, [tokens, LOCAL_H * HEAD_DIM], [0, 0])
    else:
        query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    index_query = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    index_query_scale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
    index_weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    workspace = pl.create_tensor([MESH_INDEX_WORKSPACE_BYTES], dtype=pl.UINT8)
    win_ctx = pld.get_comm_ctx(mesh_window)
    sig_ctx = pld.get_comm_ctx(mesh_signal)
    local_window, local_signal = mesh_local_buffers(mesh_window, mesh_signal)
    moe_epoch = pl.cast(epoch - 1, pl.INT32)
    if do_mesh:
        do_mesh_i32 = pl.cast(1, pl.INT32)
    else:
        do_mesh_i32 = pl.cast(0, pl.INT32)
    with pl.spmd(32, name_hint="mega_mesh_index_prolog_tp8", sync_start=True, allow_early_resolve=True):
        mega_mesh_index_prolog_tp8(
            attention_hidden, moe_hc_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
            wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
            index_wq_b, index_wq_b_scale, index_weights_proj, rope_cs, window_slots,
            compressor_wkv, compressor_wgate,
            window_cache, local_window, local_signal, out_partial, x_hc,
            query, index_query, index_query_scale, index_weights, attn_hc_mix, workspace,
            win_ctx, sig_ctx, rank, moe_epoch, num_tokens, do_mesh_i32, pl.cast(source_mode, pl.INT32), rope_sin_row,
        )
    return query, index_query, index_query_scale, index_weights, workspace


@pl.jit.inline(auto_scope=False)
def _reindex_prolog(
    attention_hidden: pl.Tensor, moe_hc_mix: pl.Tensor, attn_norm_weight: pl.Tensor,
    hc_attn_fn: pl.Tensor, hc_attn_scale: pl.Tensor, hc_attn_base: pl.Tensor,
    wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor, wq_b_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor, kv_norm_weight: pl.Tensor,
    index_wq_b: pl.Tensor, index_wq_b_scale: pl.Tensor, index_weights_proj: pl.Tensor,
    rope_cs: pl.Tensor, window_slots: pl.Tensor, window_cache: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    out_partial: pl.Tensor, x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32], attn_hc_mix: pl.Tensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32], num_tokens: pl.Scalar[pl.INT32],
    do_mesh: pl.constexpr = True,
) -> tuple[
    pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16],
    pl.Tensor[[T_DYN, INDEX_H * INDEX_DIM // 2], pl.UINT8],
    pl.Tensor[[T_DYN, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], pl.FP8E8M0],
    pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
]:
    tokens = pl.tensor.dim(x_hc, 0)
    rope_sin_row = pl.cast(pl.tensor.dim(rope_cs, 0) // 2, pl.INT32)
    if MESH_DIRECT:
        # W2 is in its own ring slot. Keep Q in the partial across the index tasks.
        query_buffer = pl.reshape(out_partial, [T_PAD * D // (LOCAL_H * HEAD_DIM), LOCAL_H * HEAD_DIM])
        query: pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16] = pl.slice(query_buffer, [tokens, LOCAL_H * HEAD_DIM], [0, 0])
    else:
        query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    index_query = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    index_query_scale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
    index_weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    workspace = pl.create_tensor([MESH_INDEX_WORKSPACE_BYTES], dtype=pl.UINT8)
    win_ctx = pld.get_comm_ctx(mesh_window)
    sig_ctx = pld.get_comm_ctx(mesh_signal)
    local_window, local_signal = mesh_local_buffers(mesh_window, mesh_signal)
    moe_epoch = pl.cast(epoch - 1, pl.INT32)
    if do_mesh:
        do_mesh_i32 = pl.cast(1, pl.INT32)
    else:
        do_mesh_i32 = pl.cast(0, pl.INT32)
    dummy_bf = pl.create_tensor([1], dtype=pl.BF16)
    with pl.spmd(32, name_hint="mega_mesh_index_prolog_tp8", sync_start=True, allow_early_resolve=True):
        mega_mesh_index_prolog_tp8(
            attention_hidden, moe_hc_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
            wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
            index_wq_b, index_wq_b_scale, index_weights_proj, rope_cs, window_slots,
            dummy_bf, dummy_bf,
            window_cache, local_window, local_signal, out_partial, x_hc,
            query, index_query, index_query_scale, index_weights, attn_hc_mix, workspace,
            win_ctx, sig_ctx, rank, moe_epoch, num_tokens, do_mesh_i32, pl.cast(0, pl.INT32), rope_sin_row,
        )
    return query, index_query, index_query_scale, index_weights


@pl.jit.inline(auto_scope=False)
def decode_c1a_reindex(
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
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    pool_runs: pl.Tensor,
    pool_dense_width: pl.Scalar[pl.INDEX],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor, sq_partials: pl.Tensor, use_collapsed: pl.Scalar[pl.BOOL],
    moe_collapsed: pl.Tensor, moe_sq: pl.Tensor,
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
    fuse_moe_mesh: pl.constexpr = False,
    moe_hc_mix: pl.Tensor = None,
    attn_hc_mix: pl.Tensor = None,
    rope_cs: pl.Tensor = None,
):
    tokens = pl.tensor.dim(x_hc, 0)
    if not fuse_moe_mesh:
        partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
        x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
        proj_payload, proj_scales, inv_rms = attention_norm_quant(
            x_hc, pre_mix, attn_norm_weight, x_norm, num_tokens, collapsed, sq_partials, use_collapsed, True,
        )
        qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
        query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
        kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
        qb_payload, qb_scales = qkv_proj_rope(
            proj_payload, proj_scales,
            wq_a, wq_a_scale, q_norm_weight,
            wq_b, wq_b_scale, wkv, wkv_scale,
            rope_cos, rope_sin,
            qr, query,
            kv_projection, num_tokens, kv_norm_weight, window_slots, window_cache,
            proj_after=pl.system.task_invalid(), reuse=False, defer_query=False,
        )

    if fuse_moe_mesh:
        query, index_query, index_query_scale, index_weights = _reindex_prolog(
            output, moe_hc_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
            wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
            index_wq_b, index_wq_b_scale, index_weights_proj, rope_cs, window_slots, window_cache,
            mesh_window, mesh_signal, out_partial, x_hc, attn_hc_mix, rank, epoch, num_tokens,
            do_mesh=True,
        )
        post_mix = out_post_mix
        residual_mix = out_residual_mix
    else:
        index_query, index_query_scale, index_weights = c1a_index(
            x_norm, index_wq_b, index_wq_b_scale, index_weights_proj, rope_cos, rope_sin,
            num_tokens,
            qb_payload, qb_scales, proj_after=pl.system.task_invalid(),
        )
    score_reindex_pool(
        index_query, index_query_scale, index_weights, index_cache, index_cache_scale,
        index_block_table, request_ids, compressed_lens, pool_block_ids, pool_block_counts,
        pool_runs, pool_dense_width, topk_indices, num_tokens,
    )

    if not fuse_moe_mesh:
        if skip_mesh:
            post_mix = out_post_mix
            residual_mix = out_residual_mix
        else:
            post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
            residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
        hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    if not MESH_DIRECT:
        attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
        mega_sparse_attn_o_proj_hc_post(
            query, window_indices, window_cache, topk_indices, compressed_cache, attn_sink, attn_out,
            wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
            x_hc, post_mix, residual_mix, output, num_tokens,
            mesh_window, mesh_signal, rank, epoch, T,
            next_pre_mix, moe_collapsed, moe_sq, active_only=True, compressed_keys=INDEX_TOPK,
            skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
        )
    return output


@pl.jit.inline(auto_scope=False)
def decode_c1a_reuse(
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
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor, sq_partials: pl.Tensor, use_collapsed: pl.Scalar[pl.BOOL],
    moe_collapsed: pl.Tensor, moe_sq: pl.Tensor,
    skip_mesh: pl.constexpr = False,
    out_partial: pl.Tensor = None,
    out_post_mix: pl.Tensor = None,
    out_residual_mix: pl.Tensor = None,
    fuse_moe_mesh: pl.constexpr = False,
    moe_hc_mix: pl.Tensor = None,
    attn_hc_mix: pl.Tensor = None,
):
    if fuse_moe_mesh:
        workspace = pl.create_tensor([MESH_REUSE_WORKSPACE_BYTES], dtype=pl.UINT8)
        win_ctx = pld.get_comm_ctx(mesh_window)
        sig_ctx = pld.get_comm_ctx(mesh_signal)
        local_window, local_signal = mesh_local_buffers(mesh_window, mesh_signal)
        moe_epoch = pl.cast(epoch - 1, pl.INT32)
        with pl.spmd(32, name_hint="mega_mesh_reuse_attn_tp8", sync_start=True, allow_early_resolve=True):
            mega_mesh_reuse_attn_tp8(
                output, moe_hc_mix, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
                attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
                rope_cos, rope_sin, window_slots, window_indices, compressed_indices,
                compressed_cache, window_cache, local_window, local_signal,
                x_hc, out_partial, attn_hc_mix, workspace,
                win_ctx, sig_ctx, rank, moe_epoch, num_tokens,
            )
    else:
        tokens = pl.tensor.dim(x_hc, 0)
        partials = hc_linear(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
        x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
        proj_payload, proj_scales, inv_rms = attention_norm_quant(
            x_hc, pre_mix, attn_norm_weight, x_norm, num_tokens, collapsed, sq_partials, use_collapsed, False,
        )

        qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
        query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
        kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
        qkv_proj_rope(
            proj_payload, proj_scales,
            wq_a, wq_a_scale, q_norm_weight,
            wq_b, wq_b_scale, wkv, wkv_scale,
            rope_cos, rope_sin,
            qr, query,
            kv_projection, num_tokens, kv_norm_weight, window_slots, window_cache,
            proj_after=pl.system.task_invalid(), reuse=True, defer_query=False,
        )

        if skip_mesh:
            post_mix = out_post_mix
            residual_mix = out_residual_mix
        else:
            post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
            residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
        hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
        attn_out = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
        mega_sparse_attn_o_proj_hc_post(
            query, window_indices, window_cache, compressed_indices, compressed_cache, attn_sink, attn_out,
            wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
            x_hc, post_mix, residual_mix, output, num_tokens,
            mesh_window, mesh_signal, rank, epoch, T,
            next_pre_mix, moe_collapsed, moe_sq, active_only=True, compressed_keys=INDEX_TOPK,
            skip_mesh=skip_mesh, out_partial=out_partial, out_post_mix=out_post_mix, out_residual_mix=out_residual_mix,
        )
    return output


# Both families read the last producer's compressed cache and top-k indices.
decode_c2a_reuse = decode_c1a_reuse
