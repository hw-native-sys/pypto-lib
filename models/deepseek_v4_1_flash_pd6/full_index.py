# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Score native KV pages and select the C1A and C2A attention rows."""

from __future__ import annotations

from pathlib import Path

import pypto.language as pl

from config import B_DYN, CACHE_ROWS_DYN, INDEX_BLOCKS_DYN, INDEX_CACHE_GROUP, TABLE_DYN, T_DYN
from decode_indexer import (
    CANDIDATE_BLOCK_SIZE, CANDIDATE_TOPK_BLOCKS, HEAD_DIM, INDEX_DIM, INDEX_TOPK, ROPE_DIM, _publish_pool_rows,
    deepseek_select_attention, deepseek_select_pool, project_index_key, publish_index_rows,
)
from lightning_indexer import LI_INCLUDES, SCORE, SCORE_CANDIDATES, WORKERS


SPLIT = Path(__file__).parent / "kernels" / "split_score.cpp"


@pl.jit.extern(core_type="mixed", aic_source=SPLIT, aiv_source=SPLIT,
               dual_aiv_dispatch=True, include_dirs=LI_INCLUDES)
def _score(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    raw: pl.Tensor,
    history: pl.Tensor,
    complete: pl.Tensor,
    scores: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="mixed", aic_source=SPLIT, aiv_source=SPLIT,
               dual_aiv_dispatch=True, include_dirs=LI_INCLUDES)
def _score_candidates(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    raw: pl.Tensor,
    history: pl.Tensor,
    complete: pl.Tensor,
    scores: pl.Out[pl.Tensor],
    block_scores: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def score_paged(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    raw: pl.Tensor,
    history: pl.Tensor,
    complete: pl.Tensor,
    scores: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    block_scores: pl.Tensor,
    candidates: pl.constexpr = False,
):
    active_rows = pl.cast(active, pl.INT64)
    workers = pl.min(WORKERS, pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2))
    with pl.spmd(pl.max(1, workers), name_hint="qli_score"):
        if candidates:
            _score_candidates(query, query_scale, weights, key, key_scale, table, request_ids, lengths, metadata, raw, history, complete, scores, block_scores, SCORE_CANDIDATES, active_rows)
        else:
            _score(query, query_scale, weights, key, key_scale, table, request_ids, lengths, metadata, raw, history, complete, scores, SCORE, active_rows)


@pl.jit.inline(auto_scope=False)
def _select_qli_attention(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    raw_weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    raw: pl.Tensor,
    history: pl.Tensor,
    complete: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    sorted_index: pl.constexpr,
):
    tokens = pl.tensor.dim(query, 0)
    active = pl.cast(num_tokens, pl.INT32)
    page_rows = pl.tensor.dim(key, 1)
    capacity = pl.tensor.dim(table, 1) * page_rows
    width = (capacity + 255) // 256 * 256
    scores = pl.create_tensor([tokens, width], dtype=pl.BF16)
    score_paged(
        query, query_scale, raw_weights, key, key_scale, table,
        request_ids, lengths, metadata, raw, history, complete, scores, active, scores, False,
    )
    deepseek_select_attention(scores, lengths, table, request_ids, output, active, page_rows, sorted_index)


@pl.jit.inline(auto_scope=False)
def select_qli(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    raw_weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    raw: pl.Tensor,
    history: pl.Tensor,
    complete: pl.Tensor,
    output: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    candidates: pl.constexpr = False,
    sorted_index: pl.constexpr = False,
):
    if candidates:
        tokens = pl.tensor.dim(query, 0)
        active = pl.cast(num_tokens, pl.INT32)
        page_rows = pl.tensor.dim(key, 1)
        capacity = pl.tensor.dim(table, 1) * page_rows
        width = (capacity + 255) // 256 * 256
        scores = pl.create_tensor([tokens, width], dtype=pl.BF16)
        keep = pl.min(pl.tensor.dim(pool_ids, 1), CANDIDATE_TOPK_BLOCKS)
        if capacity <= keep * CANDIDATE_BLOCK_SIZE:
            _publish_pool_rows(lengths, pool_ids, pool_counts, active, False)
            score_paged(
                query, query_scale, raw_weights, key, key_scale, table,
                request_ids, lengths, metadata, raw, history, complete, scores, active, scores, False,
            )
            deepseek_select_attention(
                scores, lengths, table, request_ids, output, active, page_rows, sorted_index,
            )
        else:
            block_width = pl.max(2048, ((capacity + 7) // 8 + 511) // 512 * 512)
            block_scores = pl.create_tensor([tokens, block_width], dtype=pl.BF16)
            score_paged(
                query, query_scale, raw_weights, key, key_scale, table,
                request_ids, lengths, metadata, raw, history, complete, scores, active, block_scores, True,
            )
            deepseek_select_attention(
                scores, lengths, table, request_ids, output, active, page_rows, sorted_index,
            )
            deepseek_select_pool(
                block_scores, lengths, pool_ids, pool_counts, active,
            )
    else:
        _select_qli_attention(
            query, query_scale, raw_weights, key, key_scale, table,
            request_ids, lengths, metadata, raw, history, complete, output, num_tokens, sorted_index,
        )


@pl.jit.inline(auto_scope=False)
def decode_c2a_indexer(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    raw_weights: pl.Tensor,
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, (INDEX_DIM // 2)], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, (INDEX_DIM // INDEX_CACHE_GROUP)], pl.FP8E8M0],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    metadata: pl.Tensor,
    native_raw: pl.Tensor,
    native_history: pl.Tensor,
    native_complete: pl.Tensor,
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Publish C2A keys and select long histories through the shared MX scorer."""
    tokens = pl.tensor.dim(latent, 0)
    projected_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    project_index_key(latent, index_wk, projected_key, num_tokens, max_workers=32)
    publish_index_rows(
        projected_key, index_norm_weight, compressed_rope_cos, compressed_rope_sin, compressed_slots,
        index_cache, index_cache_scale, num_tokens,
    )
    _select_qli_attention(
        query, query_scale, raw_weights, index_cache, index_cache_scale,
        index_block_table, token_to_req_indices, compressed_lens, metadata, native_raw, native_history, native_complete,
        topk_indices, num_tokens, False,
    )
    return topk_indices
