# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""C2A full decode attention with HC."""


from quant import decode_window_cache_compare, packed_cache_compare

import pypto.language as pl

from quant import (
    fused_index_cache_compare, pack_fused_index_cache, pack_quantized_cache,
    unpack_fused_index_cache, unpack_quantized_cache,
)


from config import (
    CACHE_ROWS_DYN,
    FLASH as M, T_DYN, ORI_BLOCKS_DYN, CMP_BLOCKS_DYN, INDEX_BLOCKS_DYN, B_DYN, TABLE_DYN,
    Q_START_DYN, STATE_BLOCKS_DYN, COMPRESSED_CACHE_GROUP, INDEX_CACHE_GROUP, STATE_CAPACITY,
    WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES,
)
from compressor import STATE_WIDTH, c2a_compressor_project
from compressor import c2a_compressor_publish
from hc import (
    build_decode_attention_hc_specs, decode_attention_fixture_inputs, golden_decode_attention_hc, mega_mhc,
)
from qkv_proj_rope import (
    DECODE_ROPE_ROWS_DYN, INDEX_QUERY_WIDTH, NATIVE_INDEXED_WEIGHT_BYTES,
    decode_qkv_fixture_names, prepare_decode_qkv_specs, qkv_proj,
)
from indexer_ops import score_dense_native
from indexer_ops import (
    INDEX_PROJECTION_CORES,
    index_k_projection, index_k_publish,
    index_q_postprocess, index_weights_projection,
)
from flashmla import decode_mla
from o_proj import mx_o_projection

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
MX_GROUP = M.weight_block_size[0]

IDX_GROUP = INDEX_CACHE_GROUP
CMP_GROUP = COMPRESSED_CACHE_GROUP
RATIO = 2



@pl.jit.inline(auto_scope=False)
def decode_c2a_full(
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
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8],
    index_block_table: pl.Tensor[[T_DYN, TABLE_DYN], pl.INT32],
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
    index_wk: pl.Tensor[[INDEX_DIM, HEAD_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_H, D], pl.BF16],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    # Table pitches are evaluated by the caller outside the graph scope: a live tensor.dim inside a Spmd
    # wrapper is not traceable as a Group argument.
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
):
    """Run native QKV, sparse attention and O projection."""
    tokens = pl.tensor.dim(payload, 0)
    index_query = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    index_query_scale = pl.create_tensor([2 * tokens * INDEX_H, 2], dtype=pl.FP8E8M0)
    index_weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    projected_query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM + INDEX_QUERY_WIDTH], dtype=pl.BF16)
    qkv_proj(
        payload, scales, kv_norm_weight, wqkv, qkv_rope_table, qkv_positions,
        window_slots, window_cache, tokens, projected_query,
    )
    index_q_b = pl.slice(projected_query, [tokens, INDEX_H * INDEX_DIM], [0, LOCAL_H * HEAD_DIM])
    index_q_postprocess(index_q_b, rope_cos, rope_sin, index_query, index_query_scale, num_tokens, LOCAL_H * HEAD_DIM + INDEX_QUERY_WIDTH)
    with pl.spmd(INDEX_PROJECTION_CORES, name_hint="index_weights_projection"):
        index_weights_projection(x_norm, index_weights_proj, index_weights, num_tokens)

    compressor_kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.FP32)
    compressor_score = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.FP32)
    c2a_compressor_project(
        x_norm, compressor_wkv, compressor_wgate, compressor_kv, compressor_score, num_tokens,
        n_tile=64, weight_cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    latent = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    c2a_compressor_publish(
        compressor_kv, compressor_score, query_start_loc, position_ids, token_to_req_indices,
        state_block_table, state_cache, compressor_norm_weight, latent, num_tokens,
        compressed_rope_cos, compressed_rope_sin, compressed_slots, compressed_cache, partition="request",
    )

    projected_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    with pl.spmd(INDEX_PROJECTION_CORES, name_hint="index_k_projection"):
        index_k_projection(latent, index_wk, projected_key, num_tokens)
    cache_publish_view = pl.reshape(
        index_cache, [pl.tensor.dim(index_cache, 0) * pl.tensor.dim(index_cache, 1) * (INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP)],
    )
    index_k_publish(
        projected_key, index_norm_weight, compressed_rope_cos, compressed_rope_sin,
        compressed_slots, cache_publish_view, num_tokens, pl.tensor.dim(index_cache, 1),
    )
    # Flat extern operands: created here (the graph body) so the stride pass proves packed storage once;
    # the kernels take the pitches as explicit scalars.
    score_cache_view = pl.reshape(
        index_cache,
        [pl.tensor.dim(index_cache, 0) * pl.tensor.dim(index_cache, 1) * (INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP)],
    )
    score_table_view = pl.reshape(
        index_block_table, [pl.tensor.dim(index_block_table, 0) * pl.tensor.dim(index_block_table, 1)],
    )
    selected_indices, selected_pool_ids = score_dense_native(
        index_query, index_query_scale, index_weights, score_cache_view,
        score_table_view, token_to_req_indices, compressed_lens, topk_indices,
        topk_indices, num_tokens, pl.tensor.dim(index_cache, 1), table_stride, table_width, False,
    )

    attn_payload, attn_scales = decode_mla(
        projected_query, window_indices, window_cache, selected_indices, compressed_cache,
        attn_sink, rope_cos, rope_sin, num_tokens, INDEX_TOPK,
    )
    mx_o_projection(
        attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, num_tokens, prefill=False,
    )
    return output


@pl.jit
def l2_decode_c2a_full(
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
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_block_table: pl.Tensor[[T_DYN, TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_DIM, HEAD_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_H, D], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]],
    state_cache: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    topk_indices: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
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
    index_block_table.bind_dynamic(0, T_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    query_start_loc.bind_dynamic(0, Q_START_DYN)
    state_cache.bind_dynamic(0, STATE_BLOCKS_DYN)
    mhc_rows = pl.tensor.dim(previous, 0)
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
    decode_c2a_full(
        x_norm, payload, scales, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
        rope_cos, rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices, window_cache,
        compressed_cache, token_to_req_indices, compressed_lens, index_cache,
        index_block_table, position_ids, compressed_rope_cos, compressed_rope_sin, compressor_wkv,
        compressor_wgate, query_start_loc, state_block_table, state_cache, compressor_norm_weight,
        compressed_slots, index_wk, index_norm_weight, index_weights_proj, topk_indices, output,
        num_tokens, pl.tensor.dim(index_block_table, 1), pl.tensor.dim(index_block_table, 1),
    )


@pl.jit.host
def l3_decode_c2a_full(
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
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_block_table: pl.Tensor[[T_DYN, TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_DIM, HEAD_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[INDEX_H, D], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]],
    state_cache: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    topk_indices: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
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
    index_block_table.bind_dynamic(0, T_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    query_start_loc.bind_dynamic(0, Q_START_DYN)
    state_cache.bind_dynamic(0, STATE_BLOCKS_DYN)
    l2_decode_c2a_full(
        previous, residual, prev_post_mix, prev_residual_mix, pre_mix, hc_attn_fn, hc_attn_scale,
        hc_attn_base, attn_norm_weight, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b,
        wo_b_scale, rope_cos, rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices,
        token_to_req_indices, compressed_lens, index_block_table, position_ids, compressed_rope_cos,
        compressed_rope_sin, compressor_wkv, compressor_wgate, query_start_loc, state_block_table,
        compressor_norm_weight, compressed_slots, index_wk, index_norm_weight, index_weights_proj,
        window_cache, compressed_cache, index_cache, state_cache,
        topk_indices, output, next_residual, next_post_mix, next_residual_mix, next_pre_mix, num_tokens,
        device=0,
    )


def _golden_c2a_publish(t, x, qr, *, qa_scale_alg=0):
    """Publish ratio-2 compressed KV and index keys, then select the compressed rows."""
    import torch
    from functools import partial
    from compressor import golden_c2a_compressor
    from qkv_proj_rope import golden_rope_tail
    from rmsnorm import golden_rms_norm
    from decode_indexer import golden_c2a_index
    from quant import _publish_quantized_cache, quantize_mxfp4_cache

    # Ratio-2 compressor and ring-state update.
    state_cache = t["state_cache"].clone()
    latent, publish = golden_c2a_compressor(
        x, t["query_start_loc"], t["position_ids"], t["token_to_req_indices"],
        t["state_block_table"], state_cache, t["compressor_wkv"], t["compressor_wgate"],
        t["compressor_norm_weight"],
    )
    # Compressed KV publication.
    rotated = golden_rope_tail(latent, t["compressed_rope_cos"], t["compressed_rope_sin"])
    compressed_slots = t["compressed_slots"].masked_fill(~publish, -1)
    compressed_quantize = partial(quantize_mxfp4_cache, group_size=CMP_GROUP, scale_format="e4m3")
    compressed_cache, compressed_cache_scale = _publish_quantized_cache(
        t["compressed_cache"], t["compressed_cache_scale"], rotated, compressed_slots, compressed_quantize,
    )

    # Publish RNE E2M1 index keys with group-32 E8M0 scales.
    index_projection = latent.float() @ t["index_wk"].float().T
    index_projection = index_projection.to(torch.bfloat16)
    index_key = golden_rms_norm(index_projection, t["index_norm_weight"])
    index_key = golden_rope_tail(index_key, t["compressed_rope_cos"], t["compressed_rope_sin"])
    index_quantize = partial(quantize_mxfp4_cache, group_size=IDX_GROUP, scale_format="e8m0", round_to_even=True)
    index_cache, index_cache_scale = _publish_quantized_cache(
        t["index_cache"], t["index_cache_scale"], index_key, compressed_slots, index_quantize,
    )

    # Score FP4 queries in original coordinate order with the shared BF16 epilogue.
    topk_indices = golden_c2a_index(t, qr, index_cache, index_cache_scale, qa_scale_alg=qa_scale_alg)
    return compressed_cache, compressed_cache_scale, index_cache, index_cache_scale, state_cache, topk_indices


def golden_c2a(tensors, mode="full", *, qa_scale_alg=0, input_scale_alg=0):
    """Compute HC pre, C2A attention, cache updates, and HC post."""
    import torch
    from hc import golden_hc_mixes, golden_mega_hc_collapse, golden_hc_norm, golden_hc_post
    from qkv_proj_rope import golden_qkv_proj_rope
    from flashmla import golden_gather_sparse_attention
    from o_proj import golden_o_proj
    from quant import quantize_mxfp8_cache
    from quant import _publish_quantized_cache

    t = dict(tensors)
    t["window_cache"], t["window_cache_scale"] = unpack_quantized_cache(tensors["window_cache"], False, head_dim=tensors["kv_norm_weight"].numel())
    t["compressed_cache"], t["compressed_cache_scale"] = unpack_quantized_cache(tensors["compressed_cache"], True, head_dim=tensors["kv_norm_weight"].numel())
    if "x_hc" in t:
        x_hc = t["x_hc"]
        next_pre_mix, post_mix, residual_mix = golden_hc_mixes(
            x_hc, t["hc_attn_fn"], t["hc_attn_scale"], t["hc_attn_base"],
        )
        attention_input = golden_mega_hc_collapse(x_hc, t["pre_mix"])
        x = golden_hc_norm(attention_input, t["attn_norm_weight"])
    else:
        x = t["x"]
    t["x"] = x

    # Query/KV projection and rotary embedding.
    q, kv, qr = golden_qkv_proj_rope(
        x, t["wq_a"], t["wq_a_scale"], t["q_norm_weight"], t["wq_b"], t["wq_b_scale"],
        t["wkv"], t["wkv_scale"], t["kv_norm_weight"], t["rope_cos"], t["rope_sin"],
        sequential_query=True, qa_scale_alg=qa_scale_alg, input_scale_alg=input_scale_alg,
    )

    # Sliding-window cache publication.
    window_cache, window_cache_scale = _publish_quantized_cache(
        t["window_cache"], t["window_cache_scale"], kv, t["window_slots"], quantize_mxfp8_cache,
    )

    # A reuse fixture seeds the caches from a source layer and does not carry the fused
    # index cache as a spec, so only the full path unpacks it.
    if "index_cache" in t:
        t["index_cache"], t["index_cache_scale"] = unpack_fused_index_cache(t["index_cache"])
    if mode == "full":
        published = _golden_c2a_publish(t, x, qr, qa_scale_alg=qa_scale_alg)
        compressed_cache, compressed_cache_scale, index_cache, index_cache_scale, state_cache, topk_indices = published

    else:
        compressed_cache = t["compressed_cache"]
        compressed_cache_scale = t["compressed_cache_scale"]
        index_cache = index_cache_scale = state_cache = None
        topk_indices = t["compressed_indices"]
    if index_cache is not None:
        index_cache = pack_fused_index_cache(index_cache, index_cache_scale)

    # Sparse attention over window and compressed rows.
    packed_window = pack_quantized_cache(window_cache, window_cache_scale)
    packed_compressed = pack_quantized_cache(compressed_cache, compressed_cache_scale)
    attn_out = golden_gather_sparse_attention(
        q, t["window_indices"], packed_window, topk_indices, packed_compressed, t["attn_sink"],
        compressed_keys=INDEX_TOPK,
    )

    # Inverse RoPE and output projection.
    output = golden_o_proj(
        attn_out, t["rope_cos"], t["rope_sin"], t["wo_a"], t["wo_b"], t["wo_b_scale"],
        wo_a_scale=t["wo_a_scale"], sequential_projection=True,
    )

    for name, value in (
        ("window_cache", packed_window),
        ("compressed_cache", packed_compressed),
        ("index_cache", index_cache),
        ("state_cache", state_cache), ("topk_indices", topk_indices), ("candidate_mask", None),
        ("pool_block_ids", None),
    ):
        if value is None:
            tensors[name] = None
        elif name in tensors and isinstance(tensors[name], torch.Tensor):
            tensors[name].view(torch.uint8).copy_(value.contiguous().view(torch.uint8))
        else:
            tensors[name] = value
    if "x_hc" in t:
        hidden = golden_hc_post(output.bfloat16(), x_hc, post_mix, residual_mix)
        tensors["output"].copy_(hidden)
        tensors["next_pre_mix"].copy_(next_pre_mix)
        tensors["attention_input"] = attention_input
    else:
        tensors["output"] = output
    tensors["attention_output"] = output


def build_c2a_specs(
    mode, tokens=24, requests=6, seed=17, case="mixed", start_pos=None, query_lens=None, *, param_names=None,
):
    """Build C2A HC, attention, cache, and runtime specifications."""
    import torch
    import math
    from config import BLOCK_SIZE
    from utils import compact_window_table, expand_decode_index_table, packed_query_lengths, paged_slots, window_metadata
    from quant import (
        generate_quantized_cache, pack_bf16_nz, pack_fp8_nz,
        quantize_o_projection_weight, quantize_mxfp4_cache, quantize_mxfp8_cache,
        quantize_mxfp8_upward_reference, pack_mx_b_scale, pack_o_projection_weight,
    )
    from rope_tables import precompute_rope_tables

    from functools import partial
    from golden import ScalarSpec, TensorSpec

    if case not in ("mixed", "long", "masked", "zero"):
        raise ValueError(f"unsupported case {case!r}")
    if not 1 <= requests <= tokens:
        raise ValueError("requests must be in [1, tokens]")
    gen = torch.Generator().manual_seed(seed)

    lengths = [tokens // requests + (index < tokens % requests) for index in range(requests)]
    prefix_pattern = (1, 63, 128, 255, 0, 511, 129, 256)
    if case == "long":
        prefix_pattern = (1024, 1027, 1290, 63, 1535, 128, 2048, 255)
    prefixes = [prefix_pattern[index % len(prefix_pattern)] for index in range(requests)]
    if query_lens is not None:
        lengths = packed_query_lengths(tokens, requests, query_lens)
    if start_pos is not None:
        if len(start_pos) != requests:
            raise ValueError("start_pos must contain one prefix per request")
        prefixes = list(start_pos)
    token_to_req_indices = torch.repeat_interleave(torch.arange(requests), torch.tensor(lengths))
    positions = torch.cat([torch.arange(prefix, prefix + length) for prefix, length in zip(prefixes, lengths)])
    maximum = int(positions.max())
    storage_rows = BLOCK_SIZE // RATIO
    compressed_columns = max(4, (maximum // RATIO) // storage_rows + 1)

    # One unmapped control page per cache.
    window_table, window_pages = compact_window_table(prefixes, lengths)
    compressed_pages = requests * compressed_columns + 1
    index_rows = torch.randperm(compressed_pages, generator=gen)[: requests * compressed_columns]
    request_table = index_rows.reshape(requests, compressed_columns).to(torch.int32)

    window_slots, window_indices, _ = window_metadata(positions, token_to_req_indices, window_table)
    compressed_slots = paged_slots(positions, token_to_req_indices, request_table, storage_rows, RATIO, True)
    index_block_table = expand_decode_index_table(request_table, token_to_req_indices)
    compressed_lens = torch.div(positions + 1, RATIO, rounding_mode="floor").to(torch.int32)

    # Token-local rotary tables.
    table_rows = int(positions.max()) + 1
    freqs_cos, freqs_sin = precompute_rope_tables(table_rows, compressed_attention=True)
    compressed_freqs_cos, compressed_freqs_sin = freqs_cos, freqs_sin
    rope_cos, rope_sin = freqs_cos[positions], freqs_sin[positions]
    complete = (positions + 1).remainder(RATIO) == 0
    pair_start = torch.where(complete, positions + 1 - RATIO, torch.full_like(positions, -1))
    compressed_rope_cos = compressed_freqs_cos[pair_start.clamp_min(0)].masked_fill(~complete[:, None], 1.0)
    compressed_rope_sin = compressed_freqs_sin[pair_start.clamp_min(0)].masked_fill(~complete[:, None], 0.0)

    weights = {}
    shapes = {
        "wq_a": (D, Q_LORA),
        "wq_b": (Q_LORA, LOCAL_H * HEAD_DIM),
        "wkv": (D, HEAD_DIM),
        "wo_b": (LOCAL_O_WIDTH, D),
        "index_wq_b": (Q_LORA, INDEX_H * INDEX_DIM),
    }
    for name, (k, n) in shapes.items():
        weight = torch.randn(n, k, generator=gen) / math.sqrt(k)
        payload, codes = quantize_mxfp8_upward_reference(weight)
        if name == "wo_b":
            weights[name], weights[name + "_scale"] = pack_o_projection_weight(payload, codes)
        else:
            weights[name] = pack_fp8_nz(payload.T.contiguous())
            weights[name + "_scale"] = pack_mx_b_scale(codes.T.contiguous()).view(torch.float8_e8m0fnu)

    compressor_wkv = (torch.randn(D, HEAD_DIM, generator=gen) / math.sqrt(D)).bfloat16()
    compressor_wgate = (torch.randn(D, HEAD_DIM, generator=gen) / math.sqrt(D)).bfloat16()
    wo_a_values = torch.randn(LOCAL_O_GROUPS, O_LORA, O_GROUP_IN, generator=gen)
    # Predecessor projections in each request's ring block.
    pending = torch.randn(requests, D, generator=gen).bfloat16().float()
    state_cache = torch.zeros(requests + 1, STATE_CAPACITY, STATE_WIDTH)
    state_block_table = torch.arange(requests - 1, -1, -1, dtype=torch.int32).unsqueeze(1) + 1
    for request, prefix in enumerate(prefixes):
        if prefix:
            block = int(state_block_table[request, 0])
            slot = (prefix - 1) % STATE_CAPACITY
            state_cache[block, slot, :HEAD_DIM] = pending[request] @ compressor_wkv.float()
            state_cache[block, slot, HEAD_DIM:] = pending[request] @ compressor_wgate.float()
    query_start_loc = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)

    window_cache, window_cache_scales = generate_quantized_cache(
        (window_pages, BLOCK_SIZE, 1, HEAD_DIM), quantize_mxfp8_cache,
        generator=gen, input_dtype=torch.bfloat16,
    )
    quantize_compressed = partial(quantize_mxfp4_cache, group_size=CMP_GROUP, scale_format="e4m3")
    compressed_cache, compressed_cache_scale = generate_quantized_cache(
        (compressed_pages, storage_rows, 1, HEAD_DIM), quantize_compressed,
        generator=gen, input_dtype=torch.bfloat16,
    )
    quantize_index = partial(quantize_mxfp4_cache, group_size=IDX_GROUP, scale_format="e8m0")
    index_cache, index_cache_codes = generate_quantized_cache(
        (compressed_pages, storage_rows, 1, INDEX_DIM), quantize_index,
        generator=gen, input_dtype=torch.bfloat16,
    )

    values = {
        "x": torch.randn(tokens, D, generator=gen).bfloat16(),
        "wq_a": weights["wq_a"],
        "wq_a_scale": weights["wq_a_scale"],
        "q_norm_weight": (torch.randn(Q_LORA, generator=gen) * 0.1 + 1).bfloat16(),
        "wq_b": weights["wq_b"],
        "wq_b_scale": weights["wq_b_scale"],
        "wkv": weights["wkv"],
        "wkv_scale": weights["wkv_scale"],
        "kv_norm_weight": (torch.randn(HEAD_DIM, generator=gen) * 0.1 + 1).bfloat16(),
        "attn_sink": torch.randn(LOCAL_H, generator=gen) * 2,
        "wo_a": (wo_a_values / math.sqrt(O_GROUP_IN)).bfloat16(),
        "wo_b": weights["wo_b"],
        "wo_b_scale": weights["wo_b_scale"],
        "rope_cos": rope_cos,
        "rope_sin": rope_sin,
        "window_slots": window_slots,
        "window_indices": window_indices,
        "window_cache": window_cache,
        "window_cache_scale": window_cache_scales,
        "compressed_cache": compressed_cache,
        "compressed_cache_scale": compressed_cache_scale,
        "token_to_req_indices": token_to_req_indices.to(torch.int32),
        "compressed_lens": compressed_lens,
        # One fused index cache: each page is [page DATA | page SF] (DeepGEMM MQA page layout).
        "index_cache": pack_fused_index_cache(index_cache.view(torch.uint8), index_cache_codes.view(torch.uint8)),
        "index_block_table": index_block_table,
        "position_ids": positions.to(torch.int32),
        "compressed_rope_cos": compressed_rope_cos,
        "compressed_rope_sin": compressed_rope_sin,
        "compressor_wkv": pack_bf16_nz(compressor_wkv),
        "compressor_wgate": pack_bf16_nz(compressor_wgate),
        "query_start_loc": query_start_loc,
        "state_block_table": state_block_table,
        "state_cache": state_cache,
        "compressor_norm_weight": (torch.randn(HEAD_DIM, generator=gen) * 0.1 + 1).bfloat16(),
        "compressed_slots": compressed_slots,
        # DeepInfer weight layout: raw torch [out, in] BF16 (bf16_gemm_nt consumes K-major ND operands).
        "index_wk": (torch.randn(INDEX_DIM, HEAD_DIM, generator=gen) / math.sqrt(HEAD_DIM)).bfloat16(),
        "index_norm_weight": (torch.randn(INDEX_DIM, generator=gen) * 0.1 + 1).bfloat16(),
        "index_wq_b": weights["index_wq_b"],
        "index_wq_b_scale": weights["index_wq_b_scale"],
        "index_weights_proj": (torch.randn(INDEX_H, D, generator=gen) / math.sqrt(D)).bfloat16(),
    }

    values["wo_a"], values["wo_a_scale"] = quantize_o_projection_weight(values["wo_a"])

    if case == "masked":
        values["window_slots"] = torch.full_like(window_slots, -1)
        values["window_indices"] = torch.full_like(window_indices, -1)
        values["compressed_slots"] = torch.full_like(compressed_slots, -1)
        values["compressed_lens"] = torch.zeros_like(compressed_lens)
        values["state_block_table"] = torch.full_like(state_block_table, -1)
    if case == "zero":
        values["x"] = torch.zeros_like(values["x"])
        values["window_cache"] = torch.zeros_like(window_cache.view(torch.uint8)).view(window_cache.dtype)
        values["compressed_cache"] = torch.zeros_like(compressed_cache)
        values["index_cache"] = torch.zeros_like(index_cache)
        values["state_cache"] = torch.zeros_like(state_cache)

    print(
        f"[FIXTURE] c2a tokens={tokens} requests={requests} case={case} "
        f"lengths={lengths} prefixes={prefixes} "
        f"max_compressed_len={int(values['compressed_lens'].max())} "
        f"window_pages={window_pages} compressed_pages={compressed_pages} "
        f"index_block_table={tuple(index_block_table.shape)}"
    )
    values["window_cache"] = pack_quantized_cache(values["window_cache"], values.pop("window_cache_scale"))
    values["compressed_cache"] = pack_quantized_cache(values["compressed_cache"], values.pop("compressed_cache_scale"))
    if mode == "reuse":
        source = values
        from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential
        from rmsnorm import golden_rms_norm
        from quant import unpack_fp8_nz

        published = dict(source)
        cache = unpack_quantized_cache(source["compressed_cache"], True)
        published["compressed_cache"], published["compressed_cache_scale"] = cache
        published["index_cache"], published["index_cache_scale"] = unpack_fused_index_cache(source["index_cache"])
        projected = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
            source["x"], unpack_fp8_nz(source["wq_a"]), source["wq_a_scale"],
        )
        qr = golden_rms_norm(projected, source["q_norm_weight"])
        compressed, scales, _, _, _, topk = _golden_c2a_publish(published, source["x"], qr)
        values["compressed_cache"] = pack_quantized_cache(compressed, scales)
        values["compressed_indices"] = topk
        reachable = int((topk >= 0).sum())
        print(
            f"[FIXTURE] c2a reuse tokens={tokens} requests={requests} case={case} "
            f"selected_rows={reachable} source_published_rows="
            f"{int((source['compressed_slots'] >= 0).sum())}"
        )
    del values["x"]
    generator = torch.Generator().manual_seed(seed + 1000)
    shapes = {
        "x_hc": [tokens, HC_MULT, D],
        "pre_mix": [tokens, HC_MULT],
        "hc_attn_fn": [MIX_HC, HC_DIM],
        "hc_attn_scale": [3],
        "hc_attn_base": [MIX_HC],
        "attn_norm_weight": [D],
    }
    for name, shape in shapes.items():
        value = torch.randn(shape, generator=generator)
        if name == "hc_attn_fn":
            value /= HC_DIM**0.5
        elif name == "attn_norm_weight":
            value = torch.ones(shape, dtype=torch.bfloat16)
        if name in ("x_hc", "pre_mix"):
            value = torch.randn(shape, generator=generator)
            if name == "pre_mix":
                value = torch.softmax(value, dim=-1)
        values[name] = value
    if mode == "full":
        values["topk_indices"] = torch.full((tokens, INDEX_TOPK), -1, dtype=torch.int32)
    values["output"] = torch.zeros(tokens, HC_MULT, D)
    values["next_pre_mix"] = torch.zeros(tokens, HC_MULT)
    fixture_names = None
    if param_names is None:
        fixture_names = decode_qkv_fixture_names(l3_decode_c2a_full.param_names, indexed=True)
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
    from config import BLOCK_SIZE, DECODE_BATCH, DECODE_SEQ

    from golden import ratio_allclose, mapped_pool_ratio_allclose, run

    from quant import mapped_fp4_cache_compare
    from utils import DECODE_FIXTURE_PREFIX

    import argparse
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="A5 HC C2A full validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "--start-pos", "--startpos", dest="startpos",
        type=lambda value: [int(part) for part in value.split(",")],
        default=[DECODE_FIXTURE_PREFIX] * DECODE_BATCH,
        help="comma-separated prefix lengths per request",
    )
    parser.add_argument(
        "--query-lens", type=lambda value: [int(part) for part in value.split(",")],
        help="comma-separated query lengths per request (default: config.DECODE_SEQ each)",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--case", choices=["mixed", "long", "masked", "zero"], default="mixed")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--prepare-only", action="store_true",
                        help="off-card step: compile and save inputs/golden, never dispatch to a device")
    parser.add_argument("--dump-passes", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()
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
    host = l3_decode_c2a_full
    specs = None
    if not args.golden_data:
        fixture_names = decode_qkv_fixture_names(host.param_names, indexed=True)
        specs = build_c2a_specs(
            "full", args.tokens, args.requests, args.seed, args.case,
            start_pos=args.startpos, query_lens=args.query_lens, param_names=decode_attention_fixture_inputs(fixture_names),
        )
        specs = build_decode_attention_hc_specs(specs, fixture_names, args.seed)
    specs, replay, replay_dir, reference = prepare_decode_qkv_specs(
        specs, args, host.param_names,
        lambda tensors: golden_decode_attention_hc(
            tensors, partial(golden_c2a, mode="full", qa_scale_alg=1, input_scale_alg=1),
        ), indexed=True,
    )
    result = run(
        a5_default_runtime="host_build_graph",
        fn=host,
        specs=specs,
        golden_fn=reference,
        compare_fn={
            "output": ratio_allclose(atol=1e-2, rtol=1.0 / 128),
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
            "window_cache": decode_window_cache_compare(args.tokens),
            "compressed_cache": packed_cache_compare(
                mapped_fp4_cache_compare(
                    "compressed_slots", pool_name="compressed_cache",
                    mapping_shape=(args.tokens,),
                    block_size=BLOCK_SIZE // RATIO, leading_rank_axis=False,
                    max_error_ratio=0.005,
                ),
                mapped_pool_ratio_allclose(
                    "compressed_slots", pool_name="compressed_cache_scale",
                    mapping_shape=(args.tokens,),
                    block_size=BLOCK_SIZE // RATIO, leading_rank_axis=False,
                    atol=0.0, rtol=2 ** -7, max_error_ratio=0.0,
                ),
                fp4=True,
            ),
            "index_cache": fused_index_cache_compare(
                mapped_fp4_cache_compare(
                    "compressed_slots", pool_name="index_cache",
                    mapping_shape=(args.tokens,),
                    block_size=BLOCK_SIZE // RATIO, leading_rank_axis=False,
                    max_error_ratio=0.005,
                    allow_signed_zero=True,
                ),
                mapped_pool_ratio_allclose(
                    "compressed_slots", pool_name="index_cache_scale",
                    mapping_shape=(args.tokens,),
                    block_size=BLOCK_SIZE // RATIO, leading_rank_axis=False,
                    atol=0.0, rtol=0.0, max_error_ratio=0.0,
                ),
            ),
            "state_cache": ratio_allclose(atol=1e-3, rtol=1e-3),
            "topk_indices": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.03),
        },
        compile_only=args.compile_only,
        save_data=args.save_data,
        golden_data=replay,
        runtime_dir=args.runtime_dir,
        prepare_only=args.prepare_only,
        config=dict(
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            enable_chip_swimlane=args.enable_chip_swimlane,
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0),
        ),
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
