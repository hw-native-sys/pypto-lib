# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""C1A full decode attention with HC."""

from quant import decode_window_cache_compare, packed_cache_compare

import pypto.language as pl

from quant import pack_quantized_cache, unpack_quantized_cache

from qkv_proj_rope import (
    DECODE_ROPE_ROWS_DYN, INDEX_QUERY_WIDTH, NATIVE_INDEXED_WEIGHT_BYTES,
    decode_qkv_fixture_names, prepare_decode_qkv_specs, qkv_proj,
)
from decode_indexer import (
    golden_select_qli, prepare_score_metadata, project_index_key, project_index_weights,
    publish_index_rows, select_qli,
)
from lightning_indexer import pack_projected_index_query
from full_index import select_qli as native_select_qli
from flashmla import decode_mla
from models.deepseek_v4_1_flash.o_proj import o_proj
from hc import (
    build_decode_attention_hc_specs, decode_attention_fixture_inputs, golden_decode_attention_hc, mega_mhc,
)
from config import (
    CACHE_ROWS_DYN,
    INDEX_CACHE_GROUP, FLASH as M, B_DYN, CMP_BLOCKS_DYN, INDEX_BLOCKS_DYN,
    INDEX_POOL_BLOCKS_DYN, ORI_BLOCKS_DYN, TABLE_DYN, T_DYN, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES,
)
from compressor import C1A_PROJ_M_TILE, C1A_PROJ_N_TILE, c1a_compressor_project, c1a_compressor_publish

# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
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



@pl.jit.inline(auto_scope=False)
def decode_c1a_full(
    x_norm: pl.Tensor[[T_DYN, D], pl.BF16],
    payload: pl.Tensor[[T_DYN, D], pl.FP8E4M3FN],
    scales: pl.Tensor,
    wqkv: pl.Tensor[[NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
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
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    native_pages: pl.constexpr,
    native_raw: pl.Tensor,
    native_history: pl.Tensor,
    native_complete: pl.Tensor,
):
    """Run native QKV, sparse attention and O projection."""
    metadata = prepare_score_metadata(request_ids, compressed_lens, num_tokens)
    tokens = pl.tensor.dim(payload, 0)
    index_query = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    index_query_scale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // 32)], dtype=pl.FP8E8M0)
    index_weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    projected_query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM + INDEX_QUERY_WIDTH], dtype=pl.BF16)
    qkv_proj(
        payload, scales, kv_norm_weight, wqkv, qkv_rope_table, qkv_positions,
        window_slots, window_cache, tokens, projected_query,
    )
    pack_projected_index_query(
        projected_query, rope_cos, rope_sin, index_query, index_query_scale, num_tokens,
    )
    project_index_weights(x_norm, index_weights_proj, index_weights, num_tokens)

    projected = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    c1a_compressor_project(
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
    projected_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    project_index_key(latent, index_wk, projected_key, num_tokens, max_workers=8)
    publish_index_rows(
        projected_key, index_norm_weight, compressed_rope_cos, compressed_rope_sin, compressed_slots,
        index_cache, index_cache_scale, num_tokens,
    )

    if native_pages:
        native_select_qli(
            index_query, index_query_scale, index_weights,
            index_cache, index_cache_scale, index_block_table, request_ids, compressed_lens, metadata, native_raw, native_history, native_complete,
            topk_indices, pool_block_ids, pool_block_counts,
            num_tokens, True, False,
        )
    else:
        select_qli(
            index_query, index_query_scale, index_weights,
            index_cache, index_cache_scale, index_block_table, request_ids, compressed_lens, metadata,
            topk_indices, pool_block_ids, pool_block_counts,
            num_tokens, True, False,
        )

    attn_payload, attn_scales = decode_mla(
        projected_query, window_indices, window_cache, topk_indices, compressed_cache,
        attn_sink, qkv_rope_table, qkv_positions, num_tokens, INDEX_TOPK,
    )
    o_proj(
        attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, num_tokens, prefill=False,
    )
    return output


@pl.jit
def l2_decode_c1a_full(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
    topk_indices: pl.Out[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    pool_block_ids: pl.Out[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    pool_block_counts: pl.Out[pl.Tensor[[T_DYN], pl.INT32]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    previous.bind_dynamic(0, T_DYN)
    qkv_rope_table.bind_dynamic(0, DECODE_ROPE_ROWS_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache_scale.bind_dynamic(1, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(0, B_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    pool_block_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    mhc_rows = pl.tensor.dim(previous, 0)
    bucket = pl.cast(mhc_rows, pl.UINT64) * pl.cast(1315423911, pl.UINT64) + pl.cast(num_tokens, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(index_block_table, 1), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(pool_block_ids, 1), pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    x_norm = pl.create_tensor([mhc_rows, D], dtype=pl.BF16)
    payload = pl.create_tensor([mhc_rows, D], dtype=pl.FP8E4M3FN)
    mhc_scale_pitch = (mhc_rows + 3) // 4 * 4
    scales = pl.create_tensor([D // 64, mhc_scale_pitch], dtype=pl.INT16)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        x_norm, payload, scales,
    )
    # PyPTO specializes all tensor parameters before pruning the native branch.
    # Bind the existing private buffers for this fixture without allocating native pages.
    decode_c1a_full(
        x_norm, payload, scales, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
        rope_cos, rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices, window_cache,
        compressed_cache, request_ids, compressed_lens, index_cache, index_cache_scale, index_block_table,
        compressed_rope_cos, compressed_rope_sin, compressor_wkv, compressor_norm_weight,
        compressed_slots, index_wk, index_norm_weight, index_weights_proj, topk_indices, pool_block_ids,
        pool_block_counts, output, num_tokens,
        native_pages=False, native_raw=index_cache, native_history=index_block_table,
        native_complete=compressed_lens,
    )


@pl.jit.host
def l3_decode_c1a_full(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
    topk_indices: pl.Out[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    pool_block_ids: pl.Out[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    pool_block_counts: pl.Out[pl.Tensor[[T_DYN], pl.INT32]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    previous.bind_dynamic(0, T_DYN)
    qkv_rope_table.bind_dynamic(0, DECODE_ROPE_ROWS_DYN)
    rope_cos.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache_scale.bind_dynamic(1, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(0, B_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    pool_block_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    l2_decode_c1a_full(
        previous, residual, prev_post_mix, prev_residual_mix, pre_mix, hc_attn_fn, hc_attn_scale,
        hc_attn_base, attn_norm_weight, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b,
        wo_b_scale, rope_cos, rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices,
        request_ids, compressed_lens, index_block_table, compressed_rope_cos, compressed_rope_sin, compressor_wkv,
        compressor_norm_weight, compressed_slots, index_wk, index_norm_weight,
        index_weights_proj, window_cache, compressed_cache, index_cache, index_cache_scale,
        topk_indices, pool_block_ids, pool_block_counts, output, next_residual, next_post_mix,
        next_residual_mix, next_pre_mix, num_tokens, device=0,
    )


def golden_c1a(tensors, mode="full", *, qa_scale_alg=0, input_scale_alg=0):
    """Compute HC pre, C1A attention, cache updates, and HC post."""
    import torch

    from compressor import golden_c1a_compressor
    from qkv_proj_rope import golden_qkv_proj_rope, golden_rope_tail
    from models.deepseek_v4_1_flash.o_proj import golden_o_proj
    from decode_indexer import (
        golden_index_key, golden_c1a_index_scores,
        golden_pool_index_scores, golden_c1a_index_topk,
    )
    from flashmla import golden_gather_sparse_attention
    from quant import quantize_mxfp4_cache, quantize_mxfp8_cache
    from quant import _publish_quantized_cache

    from models.deepseek_v4_1_flash.hc import golden_hc_mixes, golden_mega_hc_collapse, golden_hc_norm, golden_hc_post

    a = dict(tensors)
    a["window_cache"], a["window_cache_scale"] = unpack_quantized_cache(tensors["window_cache"], False, head_dim=tensors["kv_norm_weight"].numel())
    a["compressed_cache"], a["compressed_cache_scale"] = unpack_quantized_cache(tensors["compressed_cache"], True, head_dim=tensors["kv_norm_weight"].numel())
    x_hc = a["x_hc"]
    next_pre_mix, post_mix, residual_mix = golden_hc_mixes(
        x_hc, a["hc_attn_fn"], a["hc_attn_scale"], a["hc_attn_base"],
    )
    attention_input = golden_mega_hc_collapse(x_hc, a["pre_mix"])
    x = golden_hc_norm(attention_input, a["attn_norm_weight"])
    a["x"] = x
    q, kv, qr = golden_qkv_proj_rope(
        x, a["wq_a"], a["wq_a_scale"], a["q_norm_weight"], a["wq_b"], a["wq_b_scale"],
        a["wkv"], a["wkv_scale"], a["kv_norm_weight"], a["rope_cos"], a["rope_sin"],
        sequential_query=True, align_query_latent=mode != "reuse",
        qa_scale_alg=qa_scale_alg, input_scale_alg=input_scale_alg,
    )
    window, window_scale = _publish_quantized_cache(
        a["window_cache"], a["window_cache_scale"], kv, a["window_slots"], quantize_mxfp8_cache,
    )
    compressed = a["compressed_cache"].view(torch.uint8).clone()
    compressed_scale = a["compressed_cache_scale"].clone()
    index = a.get("index_cache") if mode != "reuse" else None
    index_scale = a.get("index_cache_scale") if mode != "reuse" else None
    if index is not None:
        index = index.view(torch.uint8).clone()
        index_scale = index_scale.view(torch.uint8).clone()
    if mode == "full":
        latent = golden_c1a_compressor(x, a["compressor_wkv"], a["compressor_norm_weight"])
        key = golden_index_key(
            latent, a["index_wk"], a["index_norm_weight"], a["compressed_rope_cos"], a["compressed_rope_sin"],
        )
        index, index_scale = _publish_quantized_cache(
            index, index_scale, key, a["compressed_slots"],
            lambda value: quantize_mxfp4_cache(value, 32, "e8m0", round_to_even=True),
        )
        rotated = golden_rope_tail(latent, a["compressed_rope_cos"], a["compressed_rope_sin"])
        compressed, compressed_scale = _publish_quantized_cache(
            compressed, compressed_scale, rotated, a["compressed_slots"],
            lambda value: quantize_mxfp4_cache(value, 16, "e4m3", round_to_even=True),
        )
    pool_block_ids = a.get("pool_block_ids") if mode == "reindex" else None
    pool_block_counts = a.get("pool_block_counts") if mode == "reindex" else None
    topk = a.get("compressed_indices")
    if mode != "reuse":
        lengths = a["compressed_lens"]
        scores, physical = golden_c1a_index_scores(a, qr, index, index_scale, qa_scale_alg=qa_scale_alg)
        if mode == "reindex":
            if pool_block_ids is None or pool_block_counts is None:
                raise ValueError("C1A Reindex requires compact block-pool metadata")
            scores, physical = golden_pool_index_scores(scores, physical, pool_block_ids, pool_block_counts)
        if mode == "full":
            topk, pool_block_ids, pool_block_counts = golden_select_qli(
                scores, physical, lengths, pool_capacity=a["pool_block_ids"].shape[1], num_tokens=a.get("num_tokens"),
            )
        else:
            topk = golden_c1a_index_topk(scores, physical, lengths, pool_block_counts)
    packed_window = pack_quantized_cache(window, window_scale)
    packed_compressed = pack_quantized_cache(compressed, compressed_scale)
    attn_out = golden_gather_sparse_attention(
        q, a["window_indices"], packed_window, topk, packed_compressed, a["attn_sink"],
        compressed_keys=INDEX_TOPK,
    )
    output = golden_o_proj(
        attn_out, a["rope_cos"], a["rope_sin"], a["wo_a"], a["wo_b"], a["wo_b_scale"],
        wo_a_scale=a["wo_a_scale"], sequential_projection=True,
    )
    hidden = golden_hc_post(output.to(torch.bfloat16), x_hc, post_mix, residual_mix)
    tensors["next_pre_mix"].copy_(next_pre_mix)
    for name, value in (
        ("window_cache", packed_window),
        ("compressed_cache", packed_compressed),
        ("index_cache", index), ("index_cache_scale", index_scale),
        ("state_cache", None), ("topk_indices", topk), ("candidate_mask", None),
        ("pool_block_ids", pool_block_ids), ("pool_block_counts", pool_block_counts),
    ):
        if value is None:
            tensors[name] = None
        elif name in tensors and isinstance(tensors[name], torch.Tensor):
            tensors[name].view(torch.uint8).copy_(value.contiguous().view(torch.uint8))
        else:
            tensors[name] = value
    tensors["output"].copy_(hidden)
    tensors["attention_output"] = output
    tensors["attention_input"] = attention_input


def compare_c1a_topk(actual, expected, *, inputs, actual_outputs, reindex=False, **kwargs):
    """Validate causal members and apply the expected ordering for each selector."""
    import torch

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, "Top-K shape or dtype mismatch"
    page_rows = actual_outputs["index_cache"].shape[1]
    missed = total = 0
    for row, (observed, reference) in enumerate(zip(actual, expected)):
        selected = observed[observed >= 0].long()
        wanted = reference[reference >= 0].long()
        if selected.numel() != wanted.numel() or not bool((observed[selected.numel():] == -1).all()):
            return False, f"row {row}: invalid Top-K count or padding"
        total += wanted.numel()
        if torch.equal(selected, wanted):
            continue
        request = int(inputs["request_ids"][row])
        length = int(inputs["compressed_lens"][row])
        table = inputs["index_block_table"][request, :(length + page_rows - 1) // page_rows].tolist()
        inverse = {page: logical for logical, page in enumerate(table)}
        logical = [inverse.get(slot // page_rows, -1) * page_rows + slot % page_rows for slot in selected.tolist()]
        if any(position < 0 or position >= length for position in logical):
            return False, f"row {row}: noncausal Top-K member"
        if len(set(logical)) != len(logical):
            return False, f"row {row}: duplicate Top-K member"
        if reindex and any(a > b for a, b in zip(logical, logical[1:])):
            return False, f"row {row}: misordered reindex Top-K member"
        if reindex:
            count = int(actual_outputs["pool_block_counts"][row])
            pool = set(actual_outputs["pool_block_ids"][row, :count].tolist())
            if any(position // M.candidate_block_size not in pool for position in logical):
                return False, f"row {row}: Top-K member outside the reindex candidate pool"
        missed += int((~torch.isin(wanted, selected)).sum())
    if reindex:
        from golden import ratio_allclose

        positional = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.02)
        return positional(actual, expected, inputs=inputs, actual_outputs=actual_outputs, **kwargs)
    rate = missed / max(1, total)
    return rate <= 0.02, f"Top-K members changed: {missed}/{total} ({rate:.3%})"


def build_c1a_specs(
    mode, tokens, pages, requests=1, seed=17, case="random", start_pos=None, query_lens=None, *, param_names=None,
):
    """Build C1A HC, attention, cache, and runtime tensor specifications."""
    import torch

    from functools import partial
    from golden import ScalarSpec, TensorSpec
    from decode_indexer import index_pool_block_capacity
    from quant import generate_quantized_cache, quantize_o_projection_weight, quantize_mxfp4_cache, quantize_mxfp8_cache
    from models.deepseek_v4_1_flash.utils import compact_window_table, packed_query_lengths
    from rope_tables import precompute_rope_tables
    import math

    TOKENS, PAGES, REQUESTS = tokens, pages, requests
    from quant import pack_bf16_nz, pack_fp8_nz, pack_mx_b_scale, pack_o_projection_weight

    cache_pages = PAGES * REQUESTS if start_pos is not None else PAGES
    torch.manual_seed(seed)
    # Packed token-to-request split.
    lengths = packed_query_lengths(TOKENS, REQUESTS, query_lens)
    token_to_req = torch.repeat_interleave(torch.arange(REQUESTS), torch.tensor(lengths)).to(torch.int32)
    values = {}
    shapes = {
        "wq_a": (D, Q_LORA),
        "wq_b": (Q_LORA, LOCAL_H * HEAD_DIM),
        "wkv": (D, HEAD_DIM),
        "wo_b": (LOCAL_O_WIDTH, D),
    }
    for name, (k, n) in shapes.items():
        exponent = round(127 - math.log2(k) / 2)
        if name == "wo_b":
            values[name], values[name + "_scale"] = pack_o_projection_weight(
                torch.randn(k, n).T.to(torch.float8_e4m3fn), torch.full((n, k // 32), exponent, dtype=torch.uint8)
            )
        else:
            values[name] = pack_fp8_nz(torch.randn(k, n).to(torch.float8_e4m3fn))
            codes = torch.full((k // 32, n), exponent, dtype=torch.uint8)
            values[name + "_scale"] = pack_mx_b_scale(codes).view(torch.float8_e8m0fnu)
    values["x"] = torch.randn(TOKENS, D, dtype=torch.bfloat16)
    values["q_norm_weight"] = torch.ones(Q_LORA, dtype=torch.bfloat16)
    values["kv_norm_weight"] = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    values["attn_sink"] = torch.randn(LOCAL_H)
    values["wo_a"] = (torch.randn(LOCAL_O_GROUPS, O_LORA, O_GROUP_IN) / math.sqrt(O_GROUP_IN)).to(torch.bfloat16)
    values["wo_a"], values["wo_a_scale"] = quantize_o_projection_weight(values["wo_a"])
    positions = torch.arange(PAGES * 128 - 1, PAGES * 128 - TOKENS - 1, -1)
    if start_pos is not None:
        positions = torch.cat([torch.arange(pos, pos + length) for pos, length in zip(start_pos, lengths)])
    freqs_cos, freqs_sin = precompute_rope_tables(PAGES * 128, compressed_attention=True)
    values["rope_cos"] = freqs_cos[positions]
    values["rope_sin"] = freqs_sin[positions]
    if param_names is not None and "qkv_rope_table" in param_names:
        values["qkv_rope_table"] = torch.cat((freqs_cos, freqs_sin), dim=1)
        values["qkv_positions"] = positions.int()
    values["window_slots"] = torch.arange(TOKENS, dtype=torch.int64)
    values["window_indices"] = torch.arange(128, dtype=torch.int32).view(1, 128).expand(TOKENS, -1).contiguous()
    values["compressed_indices"] = torch.full((TOKENS, INDEX_TOPK), -1, dtype=torch.int32)
    values["compressed_indices"][:, :128] = torch.arange(128, dtype=torch.int32)
    window_pages = cache_pages
    if start_pos is not None:
        window_table, window_pages = compact_window_table(start_pos, lengths)
    wc, ws = generate_quantized_cache((window_pages, 128, 1, HEAD_DIM), quantize_mxfp8_cache)
    quantize_compressed = partial(quantize_mxfp4_cache, group_size=16, scale_format="e4m3")
    cc, cs = generate_quantized_cache((cache_pages, 128, 1, HEAD_DIM), quantize_compressed)
    values["window_cache"], values["window_cache_scale"] = wc, ws
    values["compressed_cache"], values["compressed_cache_scale"] = cc, cs
    values["output"] = torch.zeros(TOKENS, D, dtype=torch.bfloat16)
    values["index_wq_b"] = pack_fp8_nz(torch.randn(Q_LORA, INDEX_H * INDEX_DIM).to(torch.float8_e4m3fn))
    index_weight_scale_codes = torch.full((Q_LORA // 32, INDEX_H * INDEX_DIM), 122, dtype=torch.uint8)
    values["index_wq_b_scale"] = pack_mx_b_scale(index_weight_scale_codes).view(torch.float8_e8m0fnu)
    # Non-negative index head weights.
    values["index_weights_proj"] = pack_bf16_nz((torch.rand(D, INDEX_H) / math.sqrt(D)).to(torch.bfloat16))
    values["request_ids"] = token_to_req
    values["compressed_lens"] = torch.tensor([PAGES * 128 - t for t in range(TOKENS)], dtype=torch.int32)
    values["index_block_table"] = torch.randperm(PAGES).int().view(1, PAGES).expand(REQUESTS, -1).contiguous()
    if start_pos is not None:
        from models.deepseek_v4_1_flash.utils import window_metadata

        table = torch.arange(cache_pages, dtype=torch.int32).reshape(REQUESTS, PAGES)
        slots, indices, _ = window_metadata(positions, token_to_req, window_table)
        values["window_slots"] = slots
        values["window_indices"] = indices
        values["compressed_lens"] = (positions + 1).int()
        values["index_block_table"] = table
        selected = torch.arange(INDEX_TOPK).expand(TOKENS, -1)
        valid = selected < values["compressed_lens"][:, None]
        physical = token_to_req[:, None] * PAGES * 128 + selected
        values["compressed_indices"] = physical.masked_fill(~valid, -1).int()
        values["compressed_indices"] = values["compressed_indices"]

    if mode != "reuse":
        # Page-level index-key magnitude ladder.
        quiet_page = torch.arange(cache_pages).remainder(PAGES) >= PAGES // 2
        page_gain = torch.where(quiet_page, torch.full((cache_pages,), 2.0**-10), torch.ones(cache_pages))
        quantize_index = partial(quantize_mxfp4_cache, group_size=32, scale_format="e8m0", round_to_even=True)
        ic, ics = generate_quantized_cache(
            (cache_pages, 128, 1, INDEX_DIM), quantize_index, input_dtype=torch.bfloat16, page_gain=page_gain,
        )
        values["index_cache"], values["index_cache_scale"] = (ic, ics.view(torch.float8_e8m0fnu))
        values["topk_indices"] = torch.zeros(TOKENS, INDEX_TOPK, dtype=torch.int32)
    if mode == "full":
        values["compressed_rope_cos"] = values["rope_cos"].clone()
        values["compressed_rope_sin"] = values["rope_sin"].clone()
        values["compressor_wkv"] = pack_bf16_nz((torch.randn(D, HEAD_DIM) / math.sqrt(D)).to(torch.bfloat16))
        values["compressor_norm_weight"] = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
        values["index_wk"] = pack_bf16_nz((torch.randn(HEAD_DIM, INDEX_DIM) / math.sqrt(HEAD_DIM)).to(torch.bfloat16))
        # Quiet published index keys.
        values["index_norm_weight"] = torch.full((INDEX_DIM,), 2.0**-10, dtype=torch.bfloat16)
        positions = values["compressed_lens"].long() - 1
        request_rows = values["request_ids"][:, None].long().expand(-1, PAGES)
        token_tables = values["index_block_table"].gather(0, request_rows)
        physical_pages = token_tables.gather(1, (positions // 128)[:, None]).squeeze(-1).long()
        values["compressed_slots"] = physical_pages * 128 + positions % 128
    if case == "ragged":
        for t in range(TOKENS):
            length = (PAGES * 128, 0, 7, 129)[t % 4]
            values["compressed_lens"][t] = min(length, PAGES * 128)
            values["window_indices"][t, (0 if t % 4 == 1 else 17) :] = -1
            values["compressed_indices"][t, (0 if t % 4 == 1 else 31) :] = -1
            if t % 4 == 1:
                values["window_slots"][t] = -1
        if mode == "full":
            positions = values["compressed_lens"].long() - 1
            safe = positions.clamp_min(0)
            request_rows = values["request_ids"][:, None].long().expand(-1, PAGES)
            token_tables = values["index_block_table"].gather(0, request_rows)
            physical_pages = token_tables.gather(1, (safe // 128)[:, None]).squeeze(-1).long()
            values["compressed_slots"] = physical_pages * 128 + safe % 128
            values["compressed_slots"][positions < 0] = -1
    elif case == "masked":
        values["window_indices"].fill_(-1)
        values["compressed_indices"].fill_(-1)
        values["compressed_lens"].zero_()
        if mode == "full":
            values["compressed_slots"].fill_(-1)
    elif case == "sink":
        values["attn_sink"].fill_(10000)
    elif case == "pool":
        # Two repeated key magnitudes create ties across the candidate cutoff.
        values["index_cache"].fill_(0x22)
        values["index_cache"][::PAGES].fill_(0x44)
        values["index_cache"][PAGES - 2::PAGES].fill_(0x44)
        values["index_cache_scale"].view(torch.uint8).fill_(127)

    # Build sorted complete-block fixtures with the newest causal block.
    pool_capacity = index_pool_block_capacity(PAGES * 128)
    pool_ids = torch.full((TOKENS, pool_capacity), -1, dtype=torch.int32)
    pool_counts = torch.zeros((TOKENS), dtype=torch.int32)
    for token in range(TOKENS):
        visible = max(0, min(int(values["compressed_lens"][token]), PAGES * 128))
        block_count = (visible + M.candidate_block_size - 1) // M.candidate_block_size
        selected = min(block_count, pool_capacity)
        if selected == 0:
            continue
        if selected == block_count:
            chosen = torch.arange(selected, dtype=torch.int32)
        else:
            previous_blocks = torch.arange(selected - 1, dtype=torch.int32)
            newest_block = torch.tensor([block_count - 1], dtype=torch.int32)
            chosen = torch.cat((previous_blocks, newest_block))
        pool_ids[token, :selected] = chosen
        pool_counts[token] = selected
    values["pool_block_ids"] = pool_ids
    values["pool_block_counts"] = pool_counts
    del values["x"]
    generator = torch.Generator().manual_seed(seed)
    local_tokens = tokens
    values["x_hc"] = torch.randn(local_tokens, HC_MULT, D, generator=generator)
    # Incoming staggered HC mix.
    values["pre_mix"] = torch.sigmoid(torch.randn(local_tokens, HC_MULT, generator=generator))
    values["hc_attn_fn"] = torch.randn(MIX_HC, HC_DIM, generator=generator) / math.sqrt(HC_DIM)
    values["hc_attn_scale"] = torch.randn(3, generator=generator)
    values["hc_attn_base"] = torch.randn(MIX_HC, generator=generator)
    # Attention RMSNorm weights.
    values["attn_norm_weight"] = (torch.randn(D, generator=generator) * 0.1 + 1.0).to(torch.bfloat16)
    values["output"] = torch.zeros(local_tokens, HC_MULT, D, dtype=torch.float32)
    values["next_pre_mix"] = torch.zeros(local_tokens, HC_MULT, dtype=torch.float32)
    values["window_cache"] = pack_quantized_cache(values["window_cache"], values.pop("window_cache_scale"))
    values["compressed_cache"] = pack_quantized_cache(values["compressed_cache"], values.pop("compressed_cache_scale"))
    fixture_names = None
    if param_names is None:
        fixture_names = decode_qkv_fixture_names(l3_decode_c1a_full.param_names, indexed=True)
        param_names = decode_attention_fixture_inputs(fixture_names)
    specs = [
        TensorSpec(name, list(values[name].shape), values[name].dtype, init_value=partial(torch.clone, values[name]))
        for name in param_names if name != "num_tokens"
    ]
    specs.append(ScalarSpec("num_tokens", torch.int32, tokens))
    if fixture_names is not None:
        return build_decode_attention_hc_specs(specs, fixture_names, seed)
    return specs


if __name__ == "__main__":
    from functools import partial
    from golden import mapped_pool_ratio_allclose, ratio_allclose, run
    from config import BLOCK_SIZE, DECODE_BATCH, DECODE_SEQ

    from decode_indexer import mapped_fp4_cache_compare
    from models.deepseek_v4_1_flash.utils import DECODE_FIXTURE_PREFIX

    import argparse
    import os

    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="A5 HC C1A full validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "--start-pos", "--startpos", dest="startpos",
        type=lambda value: [int(part) for part in value.split(",")],
        help="comma-separated prefix lengths per request (default depends on --case)",
    )
    parser.add_argument(
        "--query-lens", type=lambda value: [int(part) for part in value.split(",")],
        help="comma-separated query lengths per request (default: config.DECODE_SEQ each)",
    )
    parser.add_argument("--seed", type=int, default=17)
    case_help = "fixture; omitted: random plus a small tied candidate-pool correctness case"
    parser.add_argument("--case", choices=["random", "ragged", "masked", "sink", "pool"], help=case_help)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()
    explicit_case = args.startpos is not None or args.query_lens is not None or args.case is not None
    benchmark = os.environ.get("PYPTO_BENCH", "").strip() not in ("", "0", "false", "False")
    args.case = args.case or "random"
    if args.startpos is None:
        if args.case == "pool":
            args.startpos = [16513]
            if args.query_lens is None:
                args.query_lens = [2]
        else:
            args.startpos = [DECODE_FIXTURE_PREFIX] * DECODE_BATCH
    cases = [args]
    if not explicit_case and not benchmark and not args.golden_data and not args.runtime_dir:
        pool_case = argparse.Namespace(**vars(args))
        pool_case.case = "pool"
        pool_case.startpos = [16513]
        pool_case.query_lens = [2]
        cases.append(pool_case)
    for args in cases:
        args.requests = len(args.startpos)
        if args.query_lens is None:
            args.query_lens = [DECODE_SEQ] * args.requests
        if len(args.query_lens) != args.requests:
            parser.error("--query-lens must contain one length per --start-pos value")
        if any(length <= 0 for length in args.query_lens):
            parser.error("--query-lens must contain positive lengths")
        ends = [pos + length for pos, length in zip(args.startpos, args.query_lens)]
        if min(args.startpos) < 0 or max(ends) > M.max_position_embeddings:
            parser.error("query blocks must fit the model position range")
        args.tokens = sum(args.query_lens)
        args.pages = (max(ends) + BLOCK_SIZE - 1) // BLOCK_SIZE
        print(f"[C1A full] case={args.case} tokens={args.tokens} pages={args.pages}", flush=True)
        host = l3_decode_c1a_full
        fixture_names = decode_qkv_fixture_names(host.param_names, indexed=True)
        specs = build_c1a_specs(
            "full", args.tokens, args.pages, args.requests, args.seed, args.case,
            start_pos=args.startpos, query_lens=args.query_lens, param_names=decode_attention_fixture_inputs(fixture_names),
        )
        specs = build_decode_attention_hc_specs(specs, fixture_names, args.seed)

        pool_error_ratio = 0.0 if args.case == "pool" else 0.0225
        specs, replay, replay_dir, reference = prepare_decode_qkv_specs(
            specs, args, host.param_names,
            lambda tensors: golden_decode_attention_hc(
                tensors, partial(golden_c1a, mode="full", qa_scale_alg=1, input_scale_alg=1),
            ), indexed=True,
        )
        result = run(
            a5_default_runtime="host_build_graph",
            fn=host,
            specs=specs,
            golden_fn=reference,
            compile_only=args.compile_only,
            save_data=args.save_data,
            golden_data=replay,
            runtime_dir=args.runtime_dir,
            config=dict(
                backend_type=args.backend_type,
                execution_mode=args.execution_mode,
                dump_passes=args.dump_passes,
                enable_chip_swimlane=args.enable_chip_swimlane,
                distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0),
            ),
            rtol=1e-3,
            atol=1e-3,
            compare_fn={
                "topk_indices": compare_c1a_topk,
                "pool_block_ids": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=pool_error_ratio),
                "pool_block_counts": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
                "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
                "output": ratio_allclose(atol=1e-2, rtol=1e-2, max_error_ratio=0.01),
                "window_cache": decode_window_cache_compare(args.tokens),
                "compressed_cache": packed_cache_compare(
                    mapped_fp4_cache_compare(
                        "compressed_slots", pool_name="compressed_cache",
                        mapping_shape=(args.tokens,),
                        block_size=BLOCK_SIZE, leading_rank_axis=False,
                        max_error_ratio=0.005,
                    ),
                    mapped_pool_ratio_allclose(
                        "compressed_slots", pool_name="compressed_cache_scale",
                        mapping_shape=(args.tokens,),
                        block_size=BLOCK_SIZE, leading_rank_axis=False,
                        atol=0.0, rtol=2 ** -6, max_error_ratio=0.0,
                    ),
                    fp4=True,
                ),
                "index_cache": mapped_fp4_cache_compare(
                    "compressed_slots", pool_name="index_cache",
                    mapping_shape=(args.tokens,),
                    block_size=BLOCK_SIZE, leading_rank_axis=False,
                    max_error_ratio=0.005, allow_signed_zero=True,
                ),
                "index_cache_scale": mapped_pool_ratio_allclose(
                    "compressed_slots", pool_name="index_cache_scale",
                    mapping_shape=(args.tokens,),
                    block_size=BLOCK_SIZE, leading_rank_axis=False,
                    atol=0.0, rtol=0.0, max_error_ratio=0.0,
                ),
            },
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
