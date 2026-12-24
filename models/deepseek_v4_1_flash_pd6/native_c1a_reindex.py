# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""C1A reindex decode attention with HC."""


import pypto.language as pl
from sparse_graph import score_sparse_reindex
LIVE_PAGES = pl.dynamic("LIVE_PAGES")


from config import (
    CACHE_ROWS_DYN,
    INDEX_CACHE_GROUP, FLASH as M, B_DYN, CMP_BLOCKS_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN,
    ORI_BLOCKS_DYN, TABLE_DYN, T_DYN, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES,
)
from decode_indexer import project_index_weights
from lightning_indexer import (
    pack_projected_index_query,
)
from qkv_proj_rope import (
    DECODE_ROPE_ROWS_DYN, INDEX_QUERY_WIDTH, NATIVE_INDEXED_WEIGHT_BYTES,
    qkv_proj,
)
from flashmla import decode_mla
from models.deepseek_v4_1_flash.o_proj import o_proj

# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
CANDIDATE_BLOCK_SIZE = M.candidate_block_size



@pl.jit.inline(auto_scope=False)
def decode_c1a_reindex(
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
    native_raw: pl.Tensor,
    native_c1a_lookup: pl.Tensor,
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    phys_starts: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    is_first: pl.constexpr = True,
):
    """Run native QKV, planned sparse reindex attention, and O projection."""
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
    score_sparse_reindex(
        index_query, index_query_scale, index_weights, index_cache, index_cache_scale,
        index_block_table, request_ids, compressed_lens, pool_block_ids, pool_block_counts,
        phys_starts, mapping, kv_splits, native_raw, native_c1a_lookup, compact, topk_indices, num_tokens, is_first,
    )

    attn_payload, attn_scales = decode_mla(
        projected_query, window_indices, window_cache, topk_indices, compressed_cache,
        attn_sink, rope_cos, rope_sin, num_tokens, INDEX_TOPK,
    )
    o_proj(
        attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, num_tokens, prefill=False,
    )
    return output


@pl.jit.inline(auto_scope=False)
def _negate_2d(
    src: pl.Tensor,
    dst: pl.Tensor,
    cols: pl.constexpr,
    tile_cols: pl.constexpr,
    is_fp32: pl.constexpr,
):
    """Negate a 2-D ND tensor row-wise to synthesize distinct warmup query/weight inputs."""
    rows = pl.tensor.dim(src, 0)
    workers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="negate_reuse_warmup"):
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        for row in pl.range(worker, rows, stride):
            for col in pl.range(0, cols, tile_cols):
                tile = pl.tile.load(src, [row, col], [1, tile_cols], target_memory=pl.MemorySpace.Vec)
                zero = pl.tile.full([1, tile_cols], dtype=pl.FP32, value=0.0)
                if is_fp32:
                    dst = pl.tile.store(pl.sub(zero, tile), [row, col], dst)
                else:
                    neg = pl.sub(zero, pl.cast(tile, pl.FP32))
                    dst = pl.tile.store(pl.cast(neg, pl.BF16), [row, col], dst)
