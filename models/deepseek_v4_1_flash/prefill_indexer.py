# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Gathered prefill index keys, dense and sparse scoring, and causal Top-K selection."""
from __future__ import annotations

import torch
import pypto.language as pl

from config import FLASH as M
from lightning_indexer import (
    CANDIDATE_BLOCK_SIZE, CANDIDATE_TOKENS, CANDIDATE_TOPK_BLOCKS, INDEX_DIM, INDEX_H, INDEX_TOPK,
    LI_INCLUDES, deep_select, golden_index_query_and_weights, golden_index_weighted_sum, golden_select,
    index_projection, index_q_postprocess, indexer_source, publish_index_rows,
)
from qkv_proj_rope import qb_proj
from quant import dequantize_mxfp4_cache


D = M.hidden_size
MAX_REQUEST_KEYS = M.max_position_embeddings
METADATA_ALIGNMENT = 512

C2A_QUERY = indexer_source("C2A_QUERY")
MQA_LOGITS = indexer_source("SCORE")
C1A_LOGITS = indexer_source("C1A_SCORE")
MQA_METADATA = indexer_source("METADATA")
CANDIDATE_BLOCKS = indexer_source("CANDIDATES")
GATHER = indexer_source("GATHER")


@pl.jit.extern(
    core_type="mixed", aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _prefill_dense_score(
    q: pl.Tensor,
    sf_q: pl.Tensor,
    kv: pl.Tensor,
    kv_sf: pl.Tensor,
    weights: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    num_q_tokens: pl.Scalar[pl.INT32],
    num_kv_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=C1A_LOGITS,
    aiv_source=C1A_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _prefill_dense_score_c1a(
    q: pl.Tensor,
    sf_q: pl.Tensor,
    kv: pl.Tensor,
    kv_sf: pl.Tensor,
    weights: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    num_q_tokens: pl.Scalar[pl.INT32],
    num_kv_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=MQA_METADATA, include_dirs=LI_INCLUDES)
def _prefill_sparse_prepare(
    sparse_blocks: pl.Tensor,
    ks: pl.Tensor,
    compact_lens: pl.Tensor,
    metadata: pl.InOut[pl.Tensor],
    num_q_tokens: pl.Scalar[pl.INT32],
    num_max_sparse_blocks: pl.Scalar[pl.INDEX],
    physical_offset: pl.Scalar[pl.INDEX],
    kv_split_outputs_offset: pl.Scalar[pl.INDEX],
    schedule_offset: pl.Scalar[pl.INDEX],
    metadata_cores: pl.Scalar[pl.INT32],
    schedule_cores: pl.Scalar[pl.INT32],
    num_ai_cores: pl.Scalar[pl.INT32],
    stage: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _prefill_sparse_score(
    q: pl.Tensor,
    sf_q: pl.Tensor,
    kv: pl.Tensor,
    kv_sf: pl.Tensor,
    weights: pl.Tensor,
    metadata: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    num_kv_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=GATHER, include_dirs=LI_INCLUDES)
def _gather_index_rows(
    index_scales: pl.Tensor,
    main_slots: pl.Tensor,
    key_cache: pl.Tensor,
    kv: pl.Out[pl.Tensor],
    kv_sf: pl.Out[pl.Tensor],
    total_k: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=CANDIDATE_BLOCKS, include_dirs=LI_INCLUDES)
def candidate_block_max(
    logits: pl.Tensor,
    valid_lens: pl.Tensor,
    block_scores: pl.Out[pl.Tensor],
    valid_blocks: pl.Out[pl.Tensor],
    block_size: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=CANDIDATE_BLOCKS, include_dirs=LI_INCLUDES)
def map_short_prefill(
    lengths: pl.Tensor,
    pool: pl.Tensor,
    starts: pl.Tensor,
    output: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=CANDIDATE_BLOCKS, include_dirs=LI_INCLUDES)
def restore_candidate_indices(
    compact_indices: pl.Tensor,
    candidate_blocks: pl.Tensor,
    output_idx_offset: pl.Tensor,
    restored_indices: pl.Out[pl.Tensor],
    use_offset: pl.Scalar[pl.INT32],
    block_size: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=CANDIDATE_BLOCKS, include_dirs=LI_INCLUDES)
def _prepare_candidate_blocks(
    candidate_blocks: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    klen: pl.Tensor,
    absolute_blocks: pl.Out[pl.Tensor],
    compact_lens: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    num_kv_tokens: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def publish_c1a_index_key(
    latent: pl.Tensor, weight: pl.Tensor, norm: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    slots: pl.Tensor, cache: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], capacity: pl.Scalar[pl.INDEX],
    index_scales: pl.Tensor,
    positions: pl.Tensor,
):
    """Keep the restored projection extent and return the publication task for CP scratch reuse."""
    projected = pl.create_tensor([capacity, INDEX_DIM], dtype=pl.BF16)
    index_projection(latent, weight, projected, num_tokens)
    rows = pl.tensor.dim(cache, 1)
    flat = pl.reshape(cache, [pl.tensor.dim(cache, 0) * rows * pl.tensor.dim(cache, 3)])
    workers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_k_publish") as published:
        publish_index_rows(
            projected, norm, cosine, sine, slots, positions, index_scales, flat, num_tokens, rows, 0,
        )
    return published


@pl.jit.inline(auto_scope=False)
def publish_c2a_index_key(
    latent: pl.Tensor, weight: pl.Tensor, norm: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    slots: pl.Tensor, cache: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], ready: pl.Scalar[pl.TASK_ID],
    index_scales: pl.Tensor, positions: pl.Tensor,
):
    """Project and publish the same rows as the compressed KV writer.

    Compact INT32 slots have one writer per valid slot. Token-aligned INT64
    slots retain page ownership and token order for repeated writes.
    """
    rows = pl.tensor.dim(cache, 1)
    flat = pl.reshape(cache, [pl.tensor.dim(cache, 0) * rows * pl.tensor.dim(cache, 3)])
    projection_rows = (pl.cast(num_tokens, pl.INDEX) + 63) // 64 * 64
    projection = pl.create_tensor([projection_rows, INDEX_DIM], dtype=pl.BF16)
    projected = index_projection(latent, weight, projection, num_tokens)
    workers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_k_publish", deps=[ready]) as published:
        publish_index_rows(
            projected, norm, cosine, sine, slots, positions, index_scales, flat, num_tokens, rows, 0,
        )
    return published


@pl.jit.inline(auto_scope=False)
def gather_prefill_kv(
    main_slots: pl.Tensor, index_cache: pl.Tensor, index_scales: pl.Tensor, kv: pl.Tensor, kv_sf: pl.Tensor,
):
    """Gather into caller-owned storage so the C1A source can share keys with later layers."""
    total_k = pl.tensor.dim(kv, 0)
    page_rows = pl.tensor.dim(index_cache, 1)
    key_cache = pl.reshape(index_cache, [pl.tensor.dim(index_cache, 0) * page_rows * pl.tensor.dim(index_cache, 3)])
    workers = pl.min(pl.system.available_aiv_count(), (total_k + 63) // 64)
    with pl.spmd(workers, name_hint="prefill_gather_index_rows"):
        _gather_index_rows(index_scales, main_slots, key_cache, kv, kv_sf, total_k)


@pl.jit.inline(auto_scope=False)
def load_prefill_kv_native(
    main_slots: pl.Tensor, index_cache: pl.Tensor, total_k: pl.Scalar[pl.INDEX],
    index_scales: pl.Tensor, sparse: pl.constexpr,
):
    """Gather the scorer's keys and scales only on paths that consume logits."""
    kv = pl.create_tensor([total_k, 64], dtype=pl.UINT8)
    if sparse:
        kv_sf = pl.create_tensor([total_k, 4], dtype=pl.UINT8)
    else:
        kv_sf = pl.create_tensor([2 * total_k, 2], dtype=pl.UINT8)
    if total_k > INDEX_TOPK:
        gather_prefill_kv(main_slots, index_cache, index_scales, kv, kv_sf)
    return kv, kv_sf


@pl.jit.inline(auto_scope=False)
def _prefill_sparse_workers(num_tokens: pl.Scalar[pl.INT32]):
    """Size the schedule and the mixed launch with the same two-AIV allocation."""
    available = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    return pl.min(available, pl.min(32, num_tokens))


@pl.jit.inline(auto_scope=False)
def prefill_sparse_metadata_bytes(
    tokens: pl.Scalar[pl.INDEX], max_blocks: pl.Scalar[pl.INDEX],
):
    """Aligned storage for a reusable sparse schedule, including its query chunk header."""
    split_count = tokens * ((max_blocks + 63) // 64)
    physical_offset = (METADATA_ALIGNMENT + tokens * 8 + 511) // 512 * 512
    outputs_offset = (physical_offset + tokens * max_blocks * 4 + 511) // 512 * 512
    schedule_offset = (outputs_offset + split_count * 48 + 511) // 512 * 512
    # At most 32 workers need 33 eight-byte boundaries. Align the next chunk's header.
    return schedule_offset + METADATA_ALIGNMENT


@pl.jit.extern(
    core_type="mixed", aic_source=C2A_QUERY, aiv_source=C2A_QUERY,
    dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _c2a_index_q(
    qb_payload: pl.Tensor, qb_scales: pl.Tensor, w_index_q: pl.Tensor, w_index_q_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, positions: pl.Tensor, query: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    start: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def publish_c2a_index_q(
    qb_payload: pl.Tensor, qb_scales: pl.Tensor, w_index_q: pl.Tensor, w_index_q_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, positions: pl.Tensor, query: pl.Tensor, scales: pl.Tensor,
    start: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX],
):
    """Project and publish one complete dense C2A query chunk, including both scale planes."""
    available = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    workers = pl.min(available, ((count + 127) // 128) * 2)
    with pl.spmd(workers, name_hint="c2a_index_q"):
        _c2a_index_q(
            qb_payload, qb_scales, w_index_q, w_index_q_scale, cosine, sine, positions, query, scales, start, count,
        )


@pl.jit.inline(auto_scope=False)
def allocate_prefill_index_q(active: pl.Scalar[pl.INT32]):
    rows = (active + 127) // 128 * 128
    return pl.create_tensor([rows, INDEX_H * INDEX_DIM], dtype=pl.BF16)


@pl.jit.inline(auto_scope=False)
def project_prefill_index_q(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    w_index_q: pl.Tensor,
    w_index_q_scale: pl.Tensor,
    projected: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Project the shared Q latent once for all query rows."""
    qb_proj(
        qb_payload, w_index_q, qb_scales, w_index_q_scale, projected, active, INDEX_H * INDEX_DIM, 0,
        128, 256, 128, 32, pl.system.task_invalid(),
    )


@pl.jit.inline(auto_scope=False)
def prefill_index_query(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    hidden: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    w_index_q: pl.Tensor,
    w_index_q_scale: pl.Tensor,
    w_index_score: pl.Tensor,
    query_scale: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    positions: pl.Tensor,
):
    """Project the shared Q latent and unscaled head weights. The caller chooses the scale layout."""
    projected = allocate_prefill_index_q(active)
    project_prefill_index_q(qb_payload, qb_scales, w_index_q, w_index_q_scale, projected, active)
    return pack_prefill_index_q(
        projected, hidden, cosine, sine, w_index_score, query_scale, active, positions,
    )


@pl.jit.inline(auto_scope=False)
def pack_prefill_index_q(
    projected: pl.Tensor,
    hidden: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    w_index_score: pl.Tensor,
    query_scale: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    positions: pl.Tensor,
):
    """Pack one score chunk with its own scale planes and head weights."""
    query = pl.create_tensor([active, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    active_q = pl.slice(projected, [active, INDEX_H * INDEX_DIM], [0, 0])
    index_q_postprocess(active_q, cosine, sine, query, query_scale, active, INDEX_H * INDEX_DIM, positions)
    weights = pl.create_tensor([active, INDEX_H], dtype=pl.BF16)
    # Create the view before entering the projection's SPMD scope.
    active_hidden = pl.slice(hidden, [active, D], [0, 0])
    index_projection(active_hidden, w_index_score, weights, active)
    return query, weights


@pl.jit.inline(auto_scope=False)
def dense_prefill_keys(main_slots: pl.Tensor, index_cache: pl.Tensor, index_block_table: pl.Tensor):
    """Bound one query's relative scores by its own request's page table."""
    # Sizing a row for the whole batch shrinks the query tile to 256 for
    # eight 128K requests. At 32K, the 128 projection tasks alone would
    # consume all of the following HC task's dependency slots.
    per_request = pl.tensor.dim(index_block_table, 1) * pl.tensor.dim(index_cache, 1)
    return pl.min(pl.tensor.dim(main_slots, 0), per_request)


@pl.jit.inline(auto_scope=False)
def dense_prefill_tile(
    keys: pl.Scalar[pl.INDEX],
    max_query_rows: pl.constexpr,
    score_budget_mib: pl.constexpr,
):
    """Fit BF16 scores in the budget and align query slices to the M256 projection."""
    width = pl.max(256, (pl.min(keys, MAX_REQUEST_KEYS) + 255) // 256 * 256)
    tiles = (score_budget_mib * 1024 * 1024 // (256 * 2)) // width
    return 256 * pl.min(max_query_rows // 256, pl.max(1, tiles))


@pl.jit.inline(auto_scope=False)
def _prefill_dense_logits(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    kv: pl.Tensor,
    kv_sf: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    max_row_keys: pl.Scalar[pl.INDEX],
    split_kv: pl.constexpr,
    logits_ready: pl.Scalar[pl.TASK_ID],
):
    """Run the dense FP4 MQA kernel; returns (logits, scored task id).

    The Q cast and the KV gather already publish their UE8M0 scales in DeepGEMM's MN-major layout,
    so the scorer consumes them in place without a packing task.
    """
    tokens = num_tokens
    # Scores start at column zero for each request. The scheduler still addresses the entire gathered KV.
    num_kv_tokens = pl.cast(pl.tensor.dim(kv, 0), pl.INT32)
    logits_width = (pl.min(max_row_keys, MAX_REQUEST_KEYS) + 255) // 256 * 256
    logits = pl.create_tensor([tokens, logits_width], dtype=pl.BF16)
    # Only C1A shares a query block across groups. C2A retains the Q-only launch and kernel.
    blocks = pl.max(1, (tokens + 15) // 16)
    available = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    if split_kv:
        kv_tiles = (num_kv_tokens + 511) // 512
        workers = pl.min(available, pl.max(1, blocks * kv_tiles))
        with pl.spmd(workers, name_hint="prefill_dense_logits_c1a", deps=[logits_ready]) as scored:
            logits = _prefill_dense_score_c1a(
                query, query_scale, kv, kv_sf, weights, ks, ke, logits, num_tokens, num_kv_tokens,
            )
    else:
        workers = pl.min(blocks, available)
        with pl.spmd(workers, name_hint="prefill_dense_logits", deps=[logits_ready]) as scored:
            logits = _prefill_dense_score(
                query, query_scale, kv, kv_sf, weights, ks, ke, logits, num_tokens, num_kv_tokens,
            )
    return logits, scored


@pl.jit.inline(auto_scope=False)
def score_prefill_dense_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    kv: pl.Tensor,
    kv_sf: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    klen: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    max_row_keys: pl.Scalar[pl.INDEX],
    logits_ready: pl.Scalar[pl.TASK_ID],
):
    """Dense BF16 logits over ``[ks, ke)`` then token TopK returning gathered positions (``offset = ks``).

    Return ``(scored, selected)`` for Cube overlap and double-buffered ``logits`` reuse.
    """
    workers = pl.min(num_tokens, pl.system.available_aiv_count())
    logits, scored = _prefill_dense_logits(
        query, query_scale, weights, kv, kv_sf, ks, ke, num_tokens, max_row_keys, split_kv=False,
        logits_ready=logits_ready,
    )
    with pl.spmd(workers, name_hint="prefill_dense_select", deps=[scored]) as selected:
        _selected_output = deep_select(logits, klen, ks, output, INDEX_TOPK, num_tokens, 1)
    return scored, selected


@pl.jit.inline(auto_scope=False)
def score_prefill_dense_pool_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    kv: pl.Tensor,
    kv_sf: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    klen: pl.Tensor,
    pool_ids: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    max_row_keys: pl.Scalar[pl.INDEX],
    logits_ready: pl.Scalar[pl.TASK_ID],
):
    """Select token TopK (``offset = ks``) and the Reindex block pool independently from dense logits.

    Returns the task id completing all dense score buffer consumers; ``output`` and ``pool_ids`` are
    written in place.
    """
    workers = pl.min(num_tokens, pl.system.available_aiv_count())
    logits, scored = _prefill_dense_logits(
        query, query_scale, weights, kv, kv_sf, ks, ke, num_tokens, max_row_keys, split_kv=True,
        logits_ready=logits_ready,
    )
    # MLA consumes token IDs directly. The independent block pool is first needed by Reindex.
    with pl.spmd(workers, name_hint="prefill_dense_select", deps=[scored]) as selected:
        _selected_output = deep_select(logits, klen, ks, output, INDEX_TOPK, num_tokens, 1)
    # Include the partial block at the causal boundary.
    row_keys = pl.min(max_row_keys, MAX_REQUEST_KEYS)
    block_count = pl.max(1, (row_keys + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE)
    block_width = (block_count + 511) // 512 * 512
    block_scores = pl.create_tensor([num_tokens, block_width], dtype=pl.BF16)
    valid_blocks = pl.create_tensor([num_tokens], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="prefill_block_max", deps=[scored]) as blocked:
        candidate_block_max(
            logits, klen, block_scores, valid_blocks, CANDIDATE_BLOCK_SIZE, num_tokens,
        )
    with pl.spmd(workers, name_hint="prefill_candidate_select", deps=[blocked]) as pooled:
        pool_ids = deep_select(
            block_scores, valid_blocks, valid_blocks, pool_ids,
            CANDIDATE_TOPK_BLOCKS, num_tokens, 0,
        )
    return pl.system.task_dummy(deps=[selected, pooled])


@pl.jit.inline(auto_scope=False)
def score_prefill_sparse_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    kv: pl.Tensor,
    kv_sf: pl.Tensor,
    ks: pl.Tensor,
    ke: pl.Tensor,
    klen: pl.Tensor,
    pool_ids: pl.Tensor,
    metadata: pl.Tensor,
    compact_lens: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    num_kv_tokens: pl.Scalar[pl.INT32],
    prepare_candidates: pl.Scalar[pl.INT32],
):
    """Sparse BF16 logits over the compact candidate KV, TopK, then restore with ``+ ks``.

    Returns the restore task id; ``output`` is written in place.
    """
    tokens = num_tokens
    workers = pl.min(num_tokens, pl.system.available_aiv_count())
    ai_cores = _prefill_sparse_workers(num_tokens)
    ready = pl.system.task_invalid()
    if prepare_candidates != 0:
        # The candidate pool and query ranges stay fixed across the reindex layers.
        # Only the schedule and compact lengths survive the first score.
        max_blocks = CANDIDATE_TOPK_BLOCKS
        absolute_blocks = pl.create_tensor([tokens, max_blocks], dtype=pl.INT32)
        metadata_cores = pl.min((num_tokens + 3) // 4, pl.system.available_aiv_count())
        schedule_cores = pl.min(metadata_cores, (num_tokens + 511) // 512)
        physical_offset = (METADATA_ALIGNMENT + tokens * 8 + 511) // 512 * 512
        outputs_offset = (physical_offset + tokens * max_blocks * 4 + 511) // 512 * 512
        split_count = tokens * ((max_blocks + 63) // 64)
        schedule_offset = (outputs_offset + split_count * 48 + 511) // 512 * 512
        with pl.spmd(workers, name_hint="prefill_absolute_blocks") as compacted:
            _prepare_candidate_blocks(
                pool_ids, ks, ke, klen, absolute_blocks, compact_lens, num_tokens, num_kv_tokens,
            )
        with pl.spmd(metadata_cores, name_hint="prefill_sparse_produce", deps=[compacted]) as produced:
            _prefill_sparse_prepare(
                absolute_blocks, ks, compact_lens, metadata, num_tokens, max_blocks,
                physical_offset, outputs_offset, schedule_offset, metadata_cores, schedule_cores, ai_cores, 0,
            )
        with pl.spmd(schedule_cores, name_hint="prefill_sparse_schedule", deps=[produced]) as scheduled:
            _prefill_sparse_prepare(
                absolute_blocks, ks, compact_lens, metadata, num_tokens, max_blocks,
                physical_offset, outputs_offset, schedule_offset, metadata_cores, schedule_cores, ai_cores, 1,
            )
        ready = scheduled
    logits = pl.create_tensor([tokens, CANDIDATE_TOKENS], dtype=pl.BF16)
    with pl.spmd(ai_cores, name_hint="prefill_sparse_logits", deps=[ready]) as scored:
        logits = _prefill_sparse_score(query, query_scale, kv, kv_sf, weights, metadata, logits, num_kv_tokens)
    with pl.spmd(workers, name_hint="prefill_sparse_select", deps=[scored]) as selected:
        output = deep_select(logits, compact_lens, compact_lens, output, INDEX_TOPK, num_tokens, 0)
    with pl.spmd(workers, name_hint="prefill_restore", deps=[selected]) as restored:
        _restored_output = restore_candidate_indices(
            output, pool_ids, ks, output, 1, CANDIDATE_BLOCK_SIZE, num_tokens,
        )
    return restored


def golden_prefill_indexer(
    x, qr, request_ids, index_cache, block_table, compressed_lens,
    wq_b, wq_b_scale, weights_proj, cos, sin, *,
    ks, pool_block_ids=None, c2a=False, topk=INDEX_TOPK,
):
    """Reference logical FP4 queries, BF16 rounding, and DeepInfer's prefill TopK contract.

    The score matrix and candidate blocks are request-relative. Selected IDs include the
    gathered KV base ``ks`` and keep -1 padding, as in DeepInfer's prefill TopK.
    """
    tokens = x.shape[0]
    width = int(compressed_lens.max()) if tokens else 0
    scores = torch.full((tokens, width), -torch.inf, dtype=torch.float32)
    selected = torch.full((tokens, topk), -1, dtype=torch.int32)
    query, weights = golden_index_query_and_weights(x, qr, wq_b, wq_b_scale, weights_proj, cos, sin)
    keys = index_cache.flatten(0, 1).squeeze(-2)
    page_rows = index_cache.shape[1]
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for token in range(tokens):
            length = max(0, int(compressed_lens[token]))
            positions = torch.arange(length)
            if pool_block_ids is not None:
                # DeepInfer contract: negative candidate-block ids mark invalid entries, so the
                # valid count comes from the ids row itself (no separate counts tensor).
                blocks = pool_block_ids[token]
                blocks = blocks[blocks >= 0].long()
                positions = (blocks[:, None] * 8 + torch.arange(8)).flatten()
                positions = positions[(positions >= 0) & (positions < length)]
            if not positions.numel():
                continue
            pages = block_table[int(request_ids[token]), positions // page_rows]
            present = (pages >= 0) & (pages < index_cache.shape[0])
            positions, pages = positions[present], pages[present]
            physical = pages.long() * page_rows + positions % page_rows
            if c2a and length <= topk:
                selected[token, :positions.numel()] = positions.int()
                continue
            dots = (query[token].float() @ keys[physical].T.float()).bfloat16()
            values = golden_index_weighted_sum(dots, weights[token])
            scores[token, positions] = values
            chosen = golden_select(values[None, :], [positions.numel()], topk, sorted_index=True)[0]
            live = chosen >= 0
            selected[token, live] = positions[chosen[live].long()].int()
    finally:
        torch.set_num_threads(torch_threads)
    return scores, torch.where(selected >= 0, selected + ks[:, None], -1)


def compare_prefill_output(actual, expected, *, inputs, **kwargs):
    """Apply the attention tolerance per rank and require zero padding after the live queries."""
    from golden import ratio_allclose

    counts = inputs["q_token_count"] if "q_token_count" in inputs else inputs["kv_token_count"]
    for rank, count in enumerate(counts):
        compare = ratio_allclose(atol=1e-2, rtol=1.0 / 128, valid_rows=int(count.item()), zero_tail=True)
        ok, detail = compare(actual[rank], expected[rank], inputs=inputs, **kwargs)
        if not ok:
            return False, f"rank {rank}: {detail}"
    return True, ""


def compare_compressed_topk(
    actual, expected, *, inputs, actual_outputs, expected_outputs, ratio, mode, cutoff_atol, cutoff_rtol, **kwargs,
):
    """Check DeepInfer's prefill TopK contract and the supplied cutoff budget.

    Actual and expected both hold gathered compressed positions (ascending,
    ``-1`` padded). Different members are accepted only when the dropped position's score exceeds
    the replacement's by less than the cutoff budget, recomputed from the index cache.
    """
    from config import CP_SIZE
    from qkv_proj_rope import golden_qkv_proj_rope
    from quant import quantize_mxfp8_upward_reference

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, "Top-K shape or dtype mismatch"
    cache = actual_outputs if mode == "full" else inputs
    for rank in range(actual.shape[0]):
        active = int(inputs["q_token_count"][rank, 0]) if CP_SIZE > 1 else int(inputs["kv_token_count"][rank, 0])
        if not bool((actual[rank, active:] == -1).all()):
            return False, f"rank {rank}: Top-K padding must be -1"
        scores = None
        for row in range(active):
            ar, er = actual[rank, row], expected[rank, row]
            base_offset = int(inputs["index_ks"][rank, row])
            av = ar[ar >= 0].long() - base_offset
            ev = er[er >= 0].long() - base_offset
            if bool((ar < -1).any()) or not bool((ar[av.numel():] == -1).all()):
                return False, f"rank {rank} row {row}: invalid Top-K padding"
            if av.numel() != ev.numel() or av.unique().numel() != av.numel():
                return False, f"rank {rank} row {row}: invalid Top-K count or duplicates"
            length = int(inputs["index_klen"][rank, row])
            order = av.tolist()
            if any(position < 0 or position >= length for position in order):
                return False, f"rank {rank} row {row}: noncausal Top-K member"
            if any(a >= b for a, b in zip(order, order[1:])):
                return False, f"rank {rank} row {row}: invalid Top-K ordering"
            if mode == "reindex":
                # DeepInfer contract: negative entries mark invalid candidate blocks, so the
                # valid count is derived from the ids row itself.
                pool = {block for block in inputs["q_pool_block_ids"][rank, row].tolist() if block >= 0}
                if any(position // M.candidate_block_size not in pool for position in order):
                    return False, f"rank {rank} row {row}: Top-K outside candidate pool"
            missing, extra = sorted(set(ev.tolist()) - set(av.tolist())), sorted(set(av.tolist()) - set(ev.tolist()))
            if not missing:
                continue
            if scores is None:
                # The CP gather has already packed the local head and tail in query order.
                hidden = actual_outputs["kv_hidden"][rank, :active]
                cos = inputs["q_rope_cos"][rank, :active] if CP_SIZE > 1 else inputs["kv_rope_cos"][rank, :active]
                sin = inputs["q_rope_sin"][rank, :active] if CP_SIZE > 1 else inputs["kv_rope_sin"][rank, :active]
                _, _, latent = golden_qkv_proj_rope(
                    hidden, inputs["wq_a"][rank], inputs["wq_a_scale"][rank], inputs["wq_norm"][rank],
                    inputs["wq_b"][rank], inputs["wq_b_scale"][rank], inputs["wkv"][rank], inputs["wkv_scale"][rank],
                    inputs["wkv_norm"][rank], cos, sin, sequential_query=True,
                    mhc_quantized_input=quantize_mxfp8_upward_reference(hidden),
                )
                payload, scale = cache["index_cache"][rank], cache["index_cache_scale"][rank]
                keys = dequantize_mxfp4_cache(payload, scale, 32, "e8m0").bfloat16()
                pool_args = {}
                if mode == "reindex":
                    pool_args = {"pool_block_ids": inputs["q_pool_block_ids"][rank, :active]}
                scores, _ = golden_prefill_indexer(
                    hidden, latent, inputs["q_request_ids"][rank, :active], keys, inputs["index_block_table"][rank],
                    inputs["index_klen"][rank, :active], inputs["w_index_q"][rank], inputs["w_index_q_scale"][rank],
                    inputs["w_index_score"][rank], cos, sin, ks=inputs["index_ks"][rank, :active],
                    c2a=ratio == 2, **pool_args,
                )
            missed = torch.sort(scores[row, missing], descending=True).values
            added = torch.sort(scores[row, extra], descending=True).values
            finite = scores[row][torch.isfinite(scores[row])]
            tolerance = cutoff_atol + cutoff_rtol * torch.maximum(missed.abs(), finite.abs().amax())
            if not bool((missed - added <= tolerance).all()):
                worst = int(torch.argmax(missed - added - tolerance))
                detail = f"missing={float(missed[worst]):.8g}, replacement={float(added[worst]):.8g}"
                return False, f"rank {rank} row {row}: Top-K cutoff {detail}, tolerance={float(tolerance[worst]):.8g}"
    return True, "causal Top-K with bounded cutoff drift"
