# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared Index-Q projection and native paged lightning indexer bindings."""
from __future__ import annotations

import os
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from config import FLASH


# model config
INDEX_H = FLASH.index_n_heads
INDEX_DIM = FLASH.index_head_dim
QUERY_WIDTH = INDEX_H * INDEX_DIM
ATTENTION_QUERY_WIDTH = FLASH.num_attention_heads * FLASH.head_dim

KERNEL_DIR = Path(__file__).parent / "kernels"
LI_SOURCE = KERNEL_DIR / "lightning_indexer.cpp"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
WORKERS = 32


LI_INCLUDES = (KERNEL_DIR, pto_isa_include_dir(), CANN / "asc", CANN / "asc/include",
               CANN / "asc/include/basic_api", CANN / "include")
# Stage tags in the lightning_indexer.cpp task ABI.
(
    METADATA,
    ATTENTION,
    SCORE,
    POOL,
    SCORE_CANDIDATES,
    REINDEX_SELECT,
    INDEX_Q_ROPE_FP4,
    REINDEX_PLAN,
    REINDEX_BUILD,
    REINDEX_FIRST,
    REINDEX_REUSE,
) = range(11)
SPARSE_REINDEX_SCRATCH_WORDS = 8448 + 68 * 3 * 128 + 4096


@pl.jit.extern(core_type="aiv", aiv_source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _score_prepare(
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="mixed", aic_source=LI_SOURCE, aiv_source=LI_SOURCE,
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
    scores: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT64],
    mode: pl.Scalar[pl.INT64],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="mixed", aic_source=LI_SOURCE, aiv_source=LI_SOURCE,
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
    scores: pl.Out[pl.Tensor],
    block_scores: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def prepare_score_metadata(
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    active_rows = pl.cast(num_tokens, pl.INT64)
    metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
    with pl.spmd(1, name_hint="qli_score_metadata"):
        _score_prepare(request_ids, lengths, metadata, METADATA, active_rows)
    return metadata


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
    scores: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    block_scores: pl.Tensor,
    candidates: pl.constexpr = False,
):
    active_rows = pl.cast(active, pl.INT64)
    workers = pl.min(WORKERS, pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2))
    with pl.spmd(pl.max(1, workers), name_hint="qli_score"):
        if candidates:
            _score_candidates(query, query_scale, weights, key, key_scale, table, request_ids, lengths, metadata, scores, block_scores, SCORE_CANDIDATES, active_rows)
        else:
            _score(query, query_scale, weights, key, key_scale, table, request_ids, lengths, metadata, scores, active_rows, SCORE)




@pl.jit.extern(core_type="aiv", aiv_source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _sparse_reindex_plan(
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    lengths: pl.Tensor,
    request_ids: pl.Tensor,
    table: pl.Tensor,
    key: pl.Tensor,
    clean_pool_ids: pl.Out[pl.Tensor],
    clean_pool_counts: pl.Out[pl.Tensor],
    q_block_stats: pl.Out[pl.Tensor],
    range_costs: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT64],
    mode: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _sparse_reindex_build(
    pool_ids: pl.Tensor,
    request_ids: pl.Tensor,
    table: pl.Tensor,
    q_block_stats: pl.Tensor,
    range_costs: pl.Tensor,
    key: pl.Tensor,
    phys_starts: pl.Out[pl.Tensor],
    mapping: pl.Out[pl.Tensor],
    kv_splits: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT64],
    mode: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.extern(core_type="mixed", aic_source=LI_SOURCE, aiv_source=LI_SOURCE,
               dual_aiv_dispatch=True, include_dirs=LI_INCLUDES)
def _sparse_reindex_score_first(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    phys_starts: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Out[pl.Tensor],
    logits: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT64],
    mode: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.extern(core_type="mixed", aic_source=LI_SOURCE, aiv_source=LI_SOURCE,
               dual_aiv_dispatch=True, include_dirs=LI_INCLUDES)
def _sparse_reindex_score_reuse(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    phys_starts: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT64],
    mode: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _deepseek_reindex_select(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
    page_rows: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _index_q_rope_fp4(
    projected: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    output: pl.Out[pl.Tensor],
    output_scale: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    num_tokens: pl.Scalar[pl.INT64],
    col_offset: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def alloc_sparse_reindex_plan(
    tokens: pl.Scalar[pl.INDEX],
    pool_cap: pl.Scalar[pl.INDEX],
):
    """Allocate cross-layer sparse reindex schedule and compacted KV cache buffers."""
    phys_cap = (pool_cap + 7) // 8 * 8
    max_splits_per_q = (4 * phys_cap + 63) // 64 + 15
    num_records = 64 * ((tokens + 63) // 64) * max_splits_per_q + 32 * 16
    num_phys_blocks = (tokens * (phys_cap + 32) + 32 * 128 + 7) // 8 * 8
    clean_pool_ids = pl.create_tensor([tokens, pool_cap], dtype=pl.INT32)
    clean_pool_counts = pl.create_tensor([tokens], dtype=pl.INT32)
    phys_starts = pl.create_tensor([num_phys_blocks], dtype=pl.INT32)
    mapping = pl.create_tensor([tokens, 2048], dtype=pl.INT16)
    kv_splits = pl.create_tensor([64 * 2 + num_records * 10], dtype=pl.INT32)
    compact = pl.create_tensor([num_phys_blocks * 8 * 68], dtype=pl.UINT8)
    return clean_pool_ids, clean_pool_counts, phys_starts, mapping, kv_splits, compact


@pl.jit.inline(auto_scope=False)
def prepare_sparse_reindex_plan(
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    lengths: pl.Tensor,
    request_ids: pl.Tensor,
    table: pl.Tensor,
    key: pl.Tensor,
    clean_pool_ids: pl.Tensor,
    clean_pool_counts: pl.Tensor,
    phys_starts: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Build cross-layer deduplicated sparse reindex metadata shared by L24/28/32/36."""
    tokens = pl.tensor.dim(pool_ids, 0)
    active_rows = pl.cast(active, pl.INT64)
    aiv_workers = pl.max(1, pl.min(WORKERS * 2, pl.system.available_aiv_count()))
    q_block_stats = pl.create_tensor([tokens, 4], dtype=pl.INT32)
    range_costs = pl.create_tensor([64], dtype=pl.INT64)
    scratch = pl.create_tensor([aiv_workers * SPARSE_REINDEX_SCRATCH_WORDS], dtype=pl.INT32)
    with pl.spmd(aiv_workers, name_hint="sparse_reindex_plan"):
        _sparse_reindex_plan(
            pool_ids, pool_counts, lengths, request_ids, table, key,
            clean_pool_ids, clean_pool_counts, q_block_stats, range_costs,
            active_rows, REINDEX_PLAN,
        )
    with pl.spmd(aiv_workers, name_hint="sparse_reindex_build"):
        _sparse_reindex_build(
            clean_pool_ids, request_ids, table, q_block_stats, range_costs, key,
            phys_starts, mapping, kv_splits, scratch, active_rows, REINDEX_BUILD,
        )


@pl.jit.inline(auto_scope=False)
def score_sparse_reindex(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    phys_starts: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Tensor,
    output: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    is_first: pl.constexpr,
):
    """Score candidate pool using compacted NZ KV cache and select exact Top-512 physical rows."""
    tokens = pl.tensor.dim(query, 0)
    pool_cap = pl.tensor.dim(pool_ids, 1)
    page_rows = pl.cast(pl.tensor.dim(key, 1), pl.INT64)
    active_rows = pl.cast(active, pl.INT64)
    mixed_workers = pl.max(
        1,
        pl.min(
            WORKERS,
            pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2),
        ),
    )
    logits_cols = (pool_cap * 8 + 127) // 128 * 128
    logits = pl.create_tensor([tokens, logits_cols], dtype=pl.BF16)
    if is_first:
        with pl.spmd(mixed_workers, name_hint="sparse_reindex_score_first"):
            _sparse_reindex_score_first(
                query, query_scale, weights, key, key_scale,
                phys_starts, mapping, kv_splits, compact, logits, active_rows, REINDEX_FIRST,
            )
    else:
        with pl.spmd(mixed_workers, name_hint="sparse_reindex_score_reuse"):
            _sparse_reindex_score_reuse(
                query, query_scale, weights, key, key_scale,
                phys_starts, mapping, kv_splits, compact, logits, active_rows, REINDEX_REUSE,
            )
    select_workers = pl.max(1, pl.min(tokens, pl.system.available_aiv_count()))
    with pl.spmd(select_workers, name_hint="deepseek_reindex_select"):
        _deepseek_reindex_select(
            logits, lengths, table, request_ids, pool_ids, pool_counts,
            output, REINDEX_SELECT, active_rows, page_rows,
        )


@pl.jit.inline(auto_scope=False)
def pack_projected_index_query(
    projected: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    output: pl.Tensor, output_scale: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
):
    """Apply index RoPE and MXFP4 quantization directly to the appended BF16 Q_B slice."""
    tokens = pl.tensor.dim(output, 0)
    active_rows = pl.cast(num_tokens, pl.INT64)
    col_offset = pl.cast(ATTENTION_QUERY_WIDTH, pl.INT64)
    workers = pl.max(1, pl.min(tokens * 2, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_q_rope_fp4"):
        _index_q_rope_fp4(
            projected, cosine, sine, output, output_scale,
            INDEX_Q_ROPE_FP4, active_rows, col_offset,
        )
    return output, output_scale
