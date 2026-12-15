# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native Lightning Indexer projections, scoring and selection.

Decode uses flat cache and page-table views with explicit pitches. The full forwards consume NZ
weights, separate scales and request tables. Standalone attention uses checkpoint weights, fused
pages and query tables. Both specialize addressing at compile time and share the same math.
DeepSelect maps logical TopK positions to physical slots.

Prefill gathers compressed KV into contiguous FP4 data and UE8M0 scales. Each query addresses [ks, ke).
Dense TopK returns gathered positions. Sparse selection works on request-relative blocks and restores
the gathered positions after selection.
"""
from __future__ import annotations

import os
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir
from config import FLASH as M, INDEX_CACHE_GROUP, INDEX_POOL_BLOCKS_DYN, T_DYN
from qkv_proj_rope import qb_proj
from utils import materialize_kernel_source


ROPE_HALF = M.qk_rope_head_dim // 2
D = M.hidden_size
INDEX_DIM = M.index_head_dim
INDEX_H = M.index_n_heads
INDEX_TOPK = M.index_topk
MAX_REQUEST_KEYS = M.max_position_embeddings
CANDIDATE_BLOCK_SIZE = M.candidate_block_size
CANDIDATE_TOPK_BLOCKS = M.candidate_topk_blocks
INDEX_CACHE_BYTES = INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP
# AIC count the native index projections are compiled and launched with (DeepGEMM persistent scheduler).
INDEX_PROJECTION_CORES = 16
INDEX_CACHE_FLAT_DYN = pl.dynamic("INDEX_CACHE_FLAT_DYN")
TABLE_FLAT_DYN = pl.dynamic("TABLE_FLAT_DYN")
# Sparse MQA logits cover the candidate tokens (DeepInfer: row stride aligned to 1024 bytes).
CANDIDATE_TOKENS = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE
# DeepGEMM prefill sparse metadata layout constants (sparse_mqa_logits_metadata.hpp).
kMetadataAlignmentBytes = 512


KERNEL_DIR = Path(__file__).parent / "kernels"


def _indexer_source(section: str, *, serving=False) -> Path:
    """Select a native entry for jit.extern, which takes source paths, not compiler defines."""
    source = f'#define INDEXER_{section.upper()}\n#include "lightning_indexer.cpp"\n'
    if serving:
        source = "#define INDEXER_SERVING\n" + source
    return materialize_kernel_source(source, KERNEL_DIR / "lightning_indexer.cpp")


MQA_LOGITS = _indexer_source("score")
SERVING_LOGITS = _indexer_source("score", serving=True)
MQA_METADATA = _indexer_source("metadata")
CANDIDATE_BLOCKS = _indexer_source("candidates")
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
LI_INCLUDES = (
    pto_isa_include_dir(), KERNEL_DIR,
    CANN / "asc", CANN / "asc/include",
    CANN / "asc/include/basic_api", CANN / "include",
)


# One extern file backs the four index-preprocessing stages, dispatched by the trailing ``stage`` scalar:
# 0 = index-K projection, 1 = index-weights projection, 2 = index-Q RoPE/quantization publish,
# 3 = index-K norm/RoPE/quantization publish.  Tensor slots 2..4 repeat one of the stage's own inputs and
# slot 5 repeats a read-only input for the single-output stages.
@pl.jit.extern(
    core_type="aic", aic_source=_indexer_source("projection"), include_dirs=LI_INCLUDES,
)
def _index_preprocess(
    source: pl.Tensor,
    weight: pl.Tensor,
    aux0: pl.Tensor,
    aux1: pl.Tensor,
    aux2: pl.Tensor,
    unused: pl.Tensor,
    output: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    param: pl.Scalar[pl.INDEX],
    stage: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(
    core_type="aic", aic_source=_indexer_source("projection", serving=True), include_dirs=LI_INCLUDES,
)
def _index_project_nz(
    source: pl.Tensor,
    weight: pl.Tensor,
    aux0: pl.Tensor,
    aux1: pl.Tensor,
    aux2: pl.Tensor,
    unused: pl.Tensor,
    output: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    param: pl.Scalar[pl.INDEX],
    stage: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(
    core_type="aiv", aiv_source=_indexer_source("projection"), include_dirs=LI_INCLUDES,
)
def _index_k_publish(
    source: pl.Tensor,
    weight: pl.Tensor,
    aux0: pl.Tensor,
    aux1: pl.Tensor,
    aux2: pl.Tensor,
    unused: pl.Tensor,
    output: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    param: pl.Scalar[pl.INDEX],
    stage: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(
    core_type="aiv", aiv_source=_indexer_source("projection", serving=True), include_dirs=LI_INCLUDES,
)
def _index_publish_split(
    source: pl.Tensor,
    weight: pl.Tensor,
    aux0: pl.Tensor,
    aux1: pl.Tensor,
    aux2: pl.Tensor,
    index_scales: pl.InOut[pl.Tensor],
    output: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    param: pl.Scalar[pl.INDEX],
    stage: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def index_k_projection(
    source: pl.Tensor, weight: pl.Tensor, output: pl.Out[pl.Tensor], num_tokens: pl.Scalar[pl.INT32],
    serving: pl.constexpr,
):
    """Project 512 latent channels into a 128-wide index key with a direct BF16 store."""
    cores = pl.min(INDEX_PROJECTION_CORES, pl.system.available_cluster_count())
    workers = pl.max(1, pl.min(cores, (num_tokens + 63) // 64))
    with pl.spmd(workers, name_hint="index_k_projection"):
        if serving:
            output = _index_project_nz(source, weight, source, source, source, source, output, num_tokens, 0, 0)
        else:
            output = _index_preprocess(source, weight, source, source, source, source, output, num_tokens, 0, 0)


@pl.jit.inline(auto_scope=False)
def index_weights_projection(
    source: pl.Tensor, weight: pl.Tensor, output: pl.Out[pl.Tensor], num_tokens: pl.Scalar[pl.INT32],
    serving: pl.constexpr,
):
    """Project the hidden rows into 32 index head weights."""
    cores = pl.min(INDEX_PROJECTION_CORES, pl.system.available_cluster_count())
    workers = pl.max(1, pl.min(cores, (num_tokens + 63) // 64))
    with pl.spmd(workers, name_hint="index_weights_projection"):
        if serving:
            output = _index_project_nz(source, weight, source, source, source, source, output, num_tokens, 0, 1)
        else:
            output = _index_preprocess(source, weight, source, source, source, source, output, num_tokens, 0, 1)


# Each AIV publishes complete heads, including both rotary segments.
@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("projection"), include_dirs=LI_INCLUDES)
def _index_q_publish(
    source: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor, aux0: pl.Tensor, aux1: pl.Tensor,
    output: pl.Out[pl.Tensor], output_scale: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32], row_stride: pl.Scalar[pl.INDEX], stage: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def index_q_postprocess(
    q_b: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    output: pl.Tensor,
    output_scale: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    q_b_row_stride: pl.Scalar[pl.INDEX],
):
    """Trailing RoPE on the index-Q second half-head, group-32 UE8M0 scaling, and FP4 publication."""
    # Each group owns 16 heads and a full 32-byte segment of each dense scale plane.
    groups = num_tokens * (INDEX_H // 16)
    workers = pl.max(1, pl.min(groups, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_q_publish"):
        _index_q_publish(
            q_b, cosine, sine, q_b, q_b, output, output_scale, num_tokens, q_b_row_stride, 2,
        )


@pl.jit.inline(auto_scope=False)
def index_k_publish(
    input: pl.Tensor,
    weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    key_cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    index_scales: pl.Tensor, serving: pl.constexpr,
):
    """Index-K RMSNorm, BF16 RoPE, group-32 UE8M0 quantization, and page-owned cache publication."""
    # Page ownership keeps payload and adjacent scale writes on the same AIV.
    workers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_k_publish"):
        if serving:
            _index_publish_split(input, weight, cosine, sine, slots, index_scales, key_cache, num_tokens, page_rows, 3)
        else:
            key_cache = _index_k_publish(input, weight, cosine, sine, slots, slots, key_cache, num_tokens, page_rows, 3)


@pl.jit.inline(auto_scope=False)
def publish_c1a_index_key(
    latent: pl.Tensor, weight: pl.Tensor, norm: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    slots: pl.Tensor, cache: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], capacity: pl.Scalar[pl.INDEX],
    index_scales: pl.Tensor, serving: pl.constexpr,
):
    """Keep the restored projection extent and return the publication task for CP scratch reuse."""
    projected = pl.create_tensor([capacity, INDEX_DIM], dtype=pl.BF16)
    index_k_projection(latent, weight, projected, num_tokens, serving)
    rows = pl.tensor.dim(cache, 1)
    flat = pl.reshape(cache, [pl.tensor.dim(cache, 0) * rows * pl.tensor.dim(cache, 3)])
    workers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_k_publish") as published:
        if serving:
            _index_publish_split(projected, norm, cosine, sine, slots, index_scales, flat, num_tokens, rows, 3)
        else:
            flat = _index_k_publish(projected, norm, cosine, sine, slots, slots, flat, num_tokens, rows, 3)
    return published


@pl.jit.inline(auto_scope=False)
def publish_c2a_index_key(
    latent: pl.Tensor, weight: pl.Tensor, norm: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    slots: pl.Tensor, cache: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], ready: pl.Scalar[pl.TASK_ID],
    index_scales: pl.Tensor, serving: pl.constexpr,
):
    """Order the index page update after compressed cache publication."""
    rows = pl.tensor.dim(cache, 1)
    flat = pl.reshape(cache, [pl.tensor.dim(cache, 0) * rows * pl.tensor.dim(cache, 3)])
    tokens = pl.tensor.dim(latent, 0)
    projected = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    index_k_projection(latent, weight, projected, num_tokens, serving)
    workers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_k_publish", deps=[ready]) as published:
        if serving:
            _index_publish_split(projected, norm, cosine, sine, slots, index_scales, flat, num_tokens, rows, 3)
        else:
            flat = _index_k_publish(projected, norm, cosine, sine, slots, slots, flat, num_tokens, rows, 3)
    return published


@pl.jit.extern(core_type="aiv", aiv_source=MQA_METADATA, include_dirs=LI_INCLUDES)
def _paged_sparse_prepare(
    # The pool keeps its 2-D [tokens, 2048] shape (DeepGEMM's compile-time row pitch); the table arrives as a
    # flat view with an explicit row pitch so C1A/C2A tables share one extern operand descriptor.
    sparse_blocks: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    context_lens: pl.Tensor[[T_DYN], pl.INT32],
    indices: pl.Tensor[[T_DYN], pl.INT32],
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    physical: pl.Out[pl.Tensor],
    mapping: pl.Out[pl.Tensor],
    stats: pl.Out[pl.Tensor],
    range_costs: pl.Out[pl.Tensor],
    kv_splits: pl.Out[pl.Tensor],
    compact_lens: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
    # 0 = plan_range for every AIV; 1 = build_aiv_interval after the dispatcher synchronizes stage 0.
    stage: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("metadata", serving=True), include_dirs=LI_INCLUDES)
def _prepare_request_pages(
    # The pool keeps its 2-D [tokens, 2048] shape (DeepGEMM's compile-time row pitch); the table arrives as a
    # flat view with an explicit row pitch so C1A/C2A tables share one extern operand descriptor.
    sparse_blocks: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    context_lens: pl.Tensor[[T_DYN], pl.INT32],
    indices: pl.Tensor[[T_DYN], pl.INT32],
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    physical: pl.Out[pl.Tensor],
    mapping: pl.Out[pl.Tensor],
    stats: pl.Out[pl.Tensor],
    range_costs: pl.Out[pl.Tensor],
    kv_splits: pl.Out[pl.Tensor],
    compact_lens: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
    # 0 = plan_range for every AIV; 1 = build_aiv_interval after the dispatcher synchronizes stage 0.
    stage: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _paged_sparse_score(
    q: pl.Tensor,
    sf_q: pl.Tensor,
    raw_kv: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    physical: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    # FIRST writes packed KV; REUSE reads the same allocation in subsequent layers.
    compact: pl.InOut[pl.Tensor],
    logits: pl.Out[pl.Tensor],
    weights_stride: pl.Scalar[pl.INDEX],
    logits_stride: pl.Scalar[pl.INDEX],
    is_first: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=SERVING_LOGITS,
    aiv_source=SERVING_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _sparse_score_split(
    index_scales: pl.Tensor,
    q: pl.Tensor,
    sf_q: pl.Tensor,
    raw_kv: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    physical: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    # FIRST writes packed KV; REUSE reads the same allocation in subsequent layers.
    compact: pl.InOut[pl.Tensor],
    logits: pl.Out[pl.Tensor],
    weights_stride: pl.Scalar[pl.INDEX],
    logits_stride: pl.Scalar[pl.INDEX],
    is_first: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=MQA_METADATA, include_dirs=LI_INCLUDES)
def _paged_dense_prepare(
    context_lens: pl.Tensor,
    indices: pl.Tensor,
    metadata: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _paged_dense_score(
    q: pl.Tensor,
    sf_q: pl.Tensor,
    fused_kv: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    context_lens: pl.Tensor,
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    indices: pl.Tensor,
    metadata: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=SERVING_LOGITS,
    aiv_source=SERVING_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _dense_score_split(
    index_scales: pl.Tensor,
    q: pl.Tensor,
    sf_q: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    context_lens: pl.Tensor,
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    indices: pl.Tensor,
    metadata: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _paged_dense_candidate_score(
    q: pl.Tensor,
    sf_q: pl.Tensor,
    fused_kv: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    context_lens: pl.Tensor,
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    indices: pl.Tensor,
    metadata: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    block_scores: pl.Out[pl.Tensor],
    valid_blocks: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=SERVING_LOGITS,
    aiv_source=SERVING_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _candidate_score_split(
    index_scales: pl.Tensor,
    q: pl.Tensor,
    sf_q: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    context_lens: pl.Tensor,
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    indices: pl.Tensor,
    metadata: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    block_scores: pl.Out[pl.Tensor],
    valid_blocks: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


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


@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("gather"), include_dirs=LI_INCLUDES)
def _prefill_load_fused(
    main_slots: pl.Tensor,
    fused_cache: pl.Tensor,
    kv: pl.Out[pl.Tensor],
    kv_sf: pl.Out[pl.Tensor],
    total_k: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("gather", serving=True), include_dirs=LI_INCLUDES)
def _prefill_load_split(
    index_scales: pl.Tensor,
    main_slots: pl.Tensor,
    key_cache: pl.Tensor,
    kv: pl.Out[pl.Tensor],
    kv_sf: pl.Out[pl.Tensor],
    total_k: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


# DeepSelect `topk`: verbatim e90f113 device body (see the file header); one persistent AIV
# walks the rows it owns instead of launching one block per row.
@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("select"), include_dirs=LI_INCLUDES)
def _deep_select(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    output_offsets: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    topk: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
    use_offset: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


# The candidate operations share a CCE source but keep independent tasks and dependencies.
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


@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("select"), include_dirs=LI_INCLUDES)
def _deep_select_decode(
    scores: pl.Tensor,
    compact_lens: pl.Tensor,
    pool: pl.Tensor,
    block_tables: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("select", serving=True), include_dirs=LI_INCLUDES)
def _select_request_pages(
    request_ids: pl.Tensor,
    scores: pl.Tensor,
    compact_lens: pl.Tensor,
    pool: pl.Tensor,
    block_tables: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    ...


# DeepInfer adds the request block base before building sparse prefill metadata.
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
def make_paged_sparse_workspace(query: pl.Tensor, capacity: pl.constexpr = 0):
    tokens = pl.tensor.dim(query, 0)
    if capacity != 0:
        tokens = capacity
    records = 64 * ((tokens + 63) // 64) * 143 + 32 * 16
    physical_count = tokens * 2080 + 32 * 128
    mapping = pl.create_tensor([tokens, 2048], dtype=pl.INT16)
    physical = pl.create_tensor([physical_count], dtype=pl.INT32)
    kv_splits = pl.create_tensor([64 * 2 + records * 10], dtype=pl.INT32)
    compact = pl.create_tensor([physical_count * 8 * 68], dtype=pl.UINT8)
    stats = pl.create_tensor([tokens, 4], dtype=pl.INT32)
    range_costs = pl.create_tensor([64], dtype=pl.INT64)
    compact_lens = pl.create_tensor([tokens], dtype=pl.INT32)
    return mapping, physical, kv_splits, compact, stats, range_costs, compact_lens


@pl.jit.inline(auto_scope=False)
def _decode_score_workers():
    pairs = pl.max(1, pl.system.available_aiv_count() // 2)
    return pl.min(32, pl.min(pl.system.available_cluster_count(), pairs))


@pl.jit.inline(auto_scope=False)
def _decode_select_workers(tokens: pl.Scalar[pl.INDEX], num_tokens: pl.Scalar[pl.INT32]):
    # Empty ranks still join the task. The selector itself skips all inactive rows.
    live = pl.min(tokens, pl.cast(num_tokens, pl.INDEX))
    return pl.max(1, pl.min(live, pl.system.available_aiv_count()))


@pl.jit.inline(auto_scope=False)
def score_reindex_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    mapping: pl.Tensor,
    physical: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Tensor,
    stats: pl.Tensor,
    range_costs: pl.Tensor,
    compact_lens: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    index_scales: pl.Tensor, serving: pl.constexpr,
):
    tokens = pl.tensor.dim(query, 0)
    candidate_width = pl.tensor.dim(pool_ids, 1) * CANDIDATE_BLOCK_SIZE
    # Each worker strides over the fixed metadata partitions on smaller allocations.
    workers = pl.min(64, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="sparse_plan", deps=[ready]) as planned:
        if serving:
            _prepare_request_pages(
                pool_ids, lengths, request_ids, table, physical, mapping, stats, range_costs, kv_splits, compact_lens,
                num_tokens, table_stride, page_rows, pl.const(0, pl.INT32),
            )
        else:
            _paged_sparse_prepare(
                pool_ids, lengths, request_ids, table, physical, mapping, stats, range_costs, kv_splits, compact_lens,
                num_tokens, table_stride, page_rows, pl.const(0, pl.INT32),
            )
    # Join all plan_range results before any AIV builds compact metadata.
    with pl.spmd(workers, name_hint="sparse_prepare", deps=[planned]) as prepared:
        if serving:
            _prepare_request_pages(
                pool_ids, lengths, request_ids, table, physical, mapping, stats, range_costs, kv_splits, compact_lens,
                num_tokens, table_stride, page_rows, pl.const(1, pl.INT32),
            )
        else:
            _paged_sparse_prepare(
                pool_ids, lengths, request_ids, table, physical, mapping, stats, range_costs, kv_splits, compact_lens,
                num_tokens, table_stride, page_rows, pl.const(1, pl.INT32),
            )

    score_workers = _decode_score_workers()
    select_workers = _decode_select_workers(tokens, num_tokens)
    logits = pl.create_tensor([tokens, candidate_width], dtype=pl.BF16)
    with pl.spmd(score_workers, name_hint="sparse_logits", deps=[prepared]) as scored:
        if serving:
            _sparse_score_split(
                index_scales,
                query, query_scale, key_cache, weights, physical, mapping, kv_splits, compact, logits,
                INDEX_H, candidate_width, 1, page_rows,
            )
        else:
            _paged_sparse_score(
                query, query_scale, key_cache, weights, physical, mapping, kv_splits, compact, logits,
                INDEX_H, candidate_width, 1, page_rows,
            )
    with pl.spmd(select_workers, name_hint="deep_select_decode", deps=[scored]):
        if serving:
            output = _select_request_pages(
                request_ids,
                logits, compact_lens, pool_ids, table, output, num_tokens, page_rows, table_stride, table_width,
            )
        else:
            output = _deep_select_decode(
                logits, compact_lens, pool_ids, table, output, num_tokens, page_rows, table_stride, table_width,
            )
    return output


@pl.jit.inline(auto_scope=False)
def prepare_dense_decode(
    lengths: pl.Tensor, request_ids: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    produce_pool: pl.constexpr = False,
):
    """The dense schedule depends on request boundaries and lengths, not on layer weights."""
    # The flat schedule selects the candidate-producing ABI of the shared scorer.
    if produce_pool:
        metadata = pl.create_tensor([66], dtype=pl.INT32)
    else:
        metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
    with pl.spmd(1, name_hint="dense_prepare"):
        _paged_dense_prepare(lengths, request_ids, metadata, num_tokens)
    return metadata


@pl.jit.inline(auto_scope=False)
def score_dense_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    produce_pool: pl.constexpr,
    schedule: pl.Tensor,
    index_scales: pl.Tensor, serving: pl.constexpr,
):
    tokens = pl.tensor.dim(query, 0)
    if serving:
        page_stride = page_rows * (INDEX_DIM // 2)
    else:
        page_stride = page_rows * INDEX_CACHE_BYTES
    width = table_width * page_rows
    logits_width = (width + 255) // 256 * 256
    # Bound the launch from existing shape metadata without reading back lengths.
    # The scorer strides over all 32 logical partitions, including on smaller devices.
    splits = (width + 511) // 512
    work = pl.max(1, pl.cast(num_tokens, pl.INDEX) * splits)
    score_workers = pl.min(_decode_score_workers(), work)
    select_workers = _decode_select_workers(tokens, num_tokens)
    logits = pl.create_tensor([tokens, logits_width], dtype=pl.BF16)
    if produce_pool:
        block_count = pl.max(1, (width + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE)
        block_width = (block_count + 511) // 512 * 512
        block_scores = pl.create_tensor([tokens, block_width], dtype=pl.BF16)
        valid_blocks = pl.create_tensor([tokens], dtype=pl.INT32)
        with pl.spmd(score_workers, name_hint="dense_candidate_logits") as scored:
            if serving:
                _candidate_score_split(
                    index_scales,
                    query, query_scale, key_cache, weights, lengths, table, request_ids, schedule, logits,
                    block_scores, valid_blocks, num_tokens, table_stride, page_stride, page_rows,
                )
            else:
                _paged_dense_candidate_score(
                    query, query_scale, key_cache, weights, lengths, table, request_ids, schedule, logits,
                    block_scores, valid_blocks, num_tokens, table_stride, page_stride, page_rows,
                )
        with pl.spmd(select_workers, name_hint="candidate_deep_select", deps=[scored]):
            pool_ids = _deep_select(
                block_scores, valid_blocks, valid_blocks, pool_ids,
                CANDIDATE_TOPK_BLOCKS, num_tokens, 0,
            )
    else:
        with pl.spmd(score_workers, name_hint="dense_logits") as scored:
            if serving:
                logits = _dense_score_split(
                    index_scales,
                    query, query_scale, key_cache, weights, lengths, table, request_ids, schedule, logits,
                    num_tokens, table_stride, page_stride, page_rows,
                )
            else:
                logits = _paged_dense_score(
                    query, query_scale, key_cache, weights, lengths, table, request_ids, schedule, logits,
                    num_tokens, table_stride, page_stride, page_rows,
                )
    # Dense Decode maps the sorted logical IDs while they are still resident in UB.
    # The flat table in place of a rank-two candidate pool selects direct mapping.
    with pl.spmd(select_workers, name_hint="dense_deep_select", deps=[scored]):
        if serving:
            output = _select_request_pages(
                request_ids,
                logits, lengths, table, table, output, num_tokens, page_rows, table_stride, table_width,
            )
        else:
            output = _deep_select_decode(
                logits, lengths, table, table, output, num_tokens, page_rows, table_stride, table_width,
            )
    return output


@pl.jit.inline(auto_scope=False)
def score_reindex_reuse_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    lengths: pl.Tensor,
    pool_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    mapping: pl.Tensor,
    physical: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Tensor,
    compact_lens: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    request_ids: pl.Tensor, index_scales: pl.Tensor, serving: pl.constexpr,
):
    tokens = pl.tensor.dim(query, 0)
    candidate_width = pl.tensor.dim(pool_ids, 1) * CANDIDATE_BLOCK_SIZE
    score_workers = _decode_score_workers()
    select_workers = _decode_select_workers(tokens, num_tokens)
    logits = pl.create_tensor([tokens, candidate_width], dtype=pl.BF16)
    with pl.spmd(score_workers, name_hint="sparse_reuse_logits") as scored:
        if serving:
            _sparse_score_split(
                index_scales,
                query, query_scale, key_cache, weights, physical, mapping, kv_splits, compact, logits,
                INDEX_H, candidate_width, 0, page_rows,
            )
        else:
            _paged_sparse_score(
                query, query_scale, key_cache, weights, physical, mapping, kv_splits, compact, logits,
                INDEX_H, candidate_width, 0, page_rows,
            )
    with pl.spmd(select_workers, name_hint="deep_select_decode", deps=[scored]):
        if serving:
            output = _select_request_pages(
                request_ids,
                logits, compact_lens, pool_ids, table, output, num_tokens, page_rows, table_stride, table_width,
            )
        else:
            output = _deep_select_decode(
                logits, compact_lens, pool_ids, table, output, num_tokens, page_rows, table_stride, table_width,
            )
    return output


@pl.jit.inline(auto_scope=False)
def load_prefill_kv_native(
    main_slots: pl.Tensor, index_cache: pl.Tensor, total_k: pl.Scalar[pl.INDEX],
    index_scales: pl.Tensor, serving: pl.constexpr, sparse: pl.constexpr, pool: pl.constexpr,
):
    """Gather the scorer's keys and scales only on paths that consume logits."""
    kv = pl.create_tensor([total_k, 64], dtype=pl.UINT8)
    if sparse:
        kv_sf = pl.create_tensor([total_k, 4], dtype=pl.UINT8)
    else:
        kv_sf = pl.create_tensor([2 * total_k, 2], dtype=pl.UINT8)
    # C1A Full also scores short rows to build its candidate pool.
    if pool or total_k > INDEX_TOPK:
        page_rows = pl.tensor.dim(index_cache, 1)
        key_cache = pl.reshape(index_cache, [pl.tensor.dim(index_cache, 0) * page_rows * pl.tensor.dim(index_cache, 3)])
        workers = pl.min(pl.system.available_aiv_count(), (total_k + 63) // 64)
        with pl.spmd(workers, name_hint="prefill_load_fused"):
            if serving:
                _prefill_load_split(index_scales, main_slots, key_cache, kv, kv_sf, total_k, page_rows)
            else:
                _prefill_load_fused(main_slots, key_cache, kv, kv_sf, total_k, page_rows)
    return kv, kv_sf


@pl.jit.inline(auto_scope=False)
def _prefill_sparse_workers(num_tokens: pl.Scalar[pl.INT32]):
    """Size the schedule and the mixed launch with the same two-AIV allocation."""
    available = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    return pl.min(available, pl.min(32, num_tokens))


@pl.jit.inline(auto_scope=False)
def prefill_sparse_metadata_bytes(
    tokens: pl.Scalar[pl.INDEX], max_blocks: pl.Scalar[pl.INDEX], num_tokens: pl.Scalar[pl.INT32],
):
    """Byte size of the sparse schedule metadata buffer for one query chunk (same layout as the prepare)."""
    split_count = tokens * ((max_blocks + 63) // 64)
    physical_offset = (kMetadataAlignmentBytes + tokens * 8 + 511) // 512 * 512
    outputs_offset = (physical_offset + tokens * max_blocks * 4 + 511) // 512 * 512
    schedule_offset = (outputs_offset + split_count * 48 + 511) // 512 * 512
    ai_cores = _prefill_sparse_workers(num_tokens)
    return schedule_offset + (ai_cores + 1) * 8


@pl.jit.inline(auto_scope=False)
def prefill_index_query(
    qb_payload: pl.Tensor, qb_scales: pl.Tensor, hidden: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    w_index_q: pl.Tensor, w_index_q_scale: pl.Tensor, w_index_score: pl.Tensor,
    query_scale: pl.Tensor, active: pl.Scalar[pl.INT32],
    serving: pl.constexpr,
):
    """Project the shared Q latent and unscaled head weights. The caller chooses the scale layout."""
    rows = (active + 127) // 128 * 128
    projected = pl.create_tensor([rows, INDEX_H * INDEX_DIM], dtype=pl.BF16)
    qb_proj(
        qb_payload, w_index_q, qb_scales, w_index_q_scale, projected, active, INDEX_H * INDEX_DIM, 0,
        128, 256, 128, 32,
    )
    query = pl.create_tensor([active, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    index_q_postprocess(
        pl.slice(projected, [active, INDEX_H * INDEX_DIM], [0, 0]),
        pl.slice(cosine, [active, ROPE_HALF], [0, 0]), pl.slice(sine, [active, ROPE_HALF], [0, 0]),
        query, query_scale, active, INDEX_H * INDEX_DIM,
    )
    weights = pl.create_tensor([active, INDEX_H], dtype=pl.BF16)
    # Create the view before entering the projection's SPMD scope.
    active_hidden = pl.slice(hidden, [active, D], [0, 0])
    index_weights_projection(active_hidden, w_index_score, weights, active, serving)
    return query, weights


@pl.jit.inline(auto_scope=False)
def dense_prefill_tile(keys: pl.Scalar[pl.INDEX]):
    """Budget 512 MiB for BF16 scores, keeping query slices aligned to the M256 projection."""
    width = pl.max(256, (pl.min(keys, MAX_REQUEST_KEYS) + 255) // 256 * 256)
    tiles = (512 * 1024 * 1024 // (256 * 2)) // width
    return 256 * pl.min(4, pl.max(1, tiles))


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
    num_kv_tokens: pl.Scalar[pl.INT32],
):
    """Dense BF16 logits over ``[ks, ke)`` then token TopK returning gathered positions (``offset = ks``).

    Returns the selection task id; ``output`` is written in place.
    """
    workers = pl.min(num_tokens, pl.system.available_aiv_count())
    logits, scored = _prefill_dense_logits(query, query_scale, weights, kv, kv_sf, ks, ke, num_tokens, num_kv_tokens)
    # Bind the extern result to keep task IDs in SSA form inside query-chunk loops.
    with pl.spmd(workers, name_hint="prefill_dense_select", deps=[scored]) as selected:
        _selected_output = _deep_select(logits, klen, ks, output, INDEX_TOPK, num_tokens, 1)
    # Outputs are written in place; only the task id is returned (callers chain it inside query-chunk loops).
    return selected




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
    num_kv_tokens: pl.Scalar[pl.INT32],
):
    """Dense logits, then candidate block-max/TopK for the reindex layers, then token TopK (``offset = ks``).

    Returns the selection task id; ``output`` and ``pool_ids`` are written in place.
    """
    workers = pl.min(num_tokens, pl.system.available_aiv_count())
    logits, scored = _prefill_dense_logits(query, query_scale, weights, kv, kv_sf, ks, ke, num_tokens, num_kv_tokens)
    # Block scores cover every block the KV range touches, including a partial
    # trailing block. Flooring the block count to zero (num_kv_tokens < block
    # size) left an empty score buffer that the block-max/select kernels then
    # read and wrote out of bounds, so round the count up instead and keep at
    # least one padded block.
    row_keys = pl.min(num_kv_tokens, MAX_REQUEST_KEYS)
    block_count = pl.max(1, (row_keys + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE)
    block_width = (block_count + 511) // 512 * 512
    block_scores = pl.create_tensor([num_tokens, block_width], dtype=pl.BF16)
    valid_blocks = pl.create_tensor([num_tokens], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="prefill_block_max", deps=[scored]) as blocked:
        candidate_block_max(
            logits, klen, block_scores, valid_blocks, CANDIDATE_BLOCK_SIZE, num_tokens,
        )
    with pl.spmd(workers, name_hint="prefill_candidate_select", deps=[blocked]) as pooled:
        pool_ids = _deep_select(
            block_scores, valid_blocks, valid_blocks, pool_ids,
            CANDIDATE_TOPK_BLOCKS, num_tokens, 0,
        )
    # Bind the extern result to keep task IDs in SSA form inside query-chunk loops.
    with pl.spmd(workers, name_hint="prefill_dense_select", deps=[scored, pooled]) as selected:
        _selected_output = _deep_select(logits, klen, ks, output, INDEX_TOPK, num_tokens, 1)
    # Outputs are written in place; only the task id is returned.
    return selected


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
    num_kv_tokens: pl.Scalar[pl.INT32],
):
    """Run the dense FP4 MQA kernel; returns (logits, scored task id).

    The Q cast and the KV gather already publish their UE8M0 scales in DeepGEMM's MN-major layout,
    so the scorer consumes them in place without a packing task.
    """
    # Row count comes from num_tokens: a fresh tensor.dim symbol would not be provably equal to the caller's.
    tokens = num_tokens
    # Stores are relative to ks. Only the scheduler needs the aggregate key count.
    logits_width = (pl.min(num_kv_tokens, MAX_REQUEST_KEYS) + 255) // 256 * 256
    logits = pl.create_tensor([tokens, logits_width], dtype=pl.BF16)
    # Each mixed block covers 8 * 64 / 32 = 16 queries.
    blocks = pl.max(1, (tokens + 15) // 16)
    workers = pl.min(blocks, pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2))
    with pl.spmd(workers, name_hint="prefill_dense_logits") as scored:
        logits = _prefill_dense_score(
            query, query_scale, kv, kv_sf, weights, ks, ke, logits, num_tokens, num_kv_tokens,
        )
    return logits, scored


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
    absolute_blocks: pl.Tensor,
    compact_lens: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    num_kv_tokens: pl.Scalar[pl.INT32],
):
    """Sparse BF16 logits over the compact candidate KV, TopK, then restore with ``+ ks``.

    Returns the restore task id; ``output`` is written in place.
    """
    # Row count comes from num_tokens: a fresh tensor.dim symbol would not be provably equal to the caller's.
    tokens = num_tokens
    max_blocks = pl.tensor.dim(absolute_blocks, 1)
    workers = pl.min(num_tokens, pl.system.available_aiv_count())
    metadata_cores = pl.min((num_tokens + 3) // 4, pl.system.available_aiv_count())
    schedule_cores = pl.min(metadata_cores, (num_tokens + 511) // 512)
    ai_cores = _prefill_sparse_workers(num_tokens)
    physical_offset = (kMetadataAlignmentBytes + tokens * 8 + 511) // 512 * 512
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
    logits = pl.create_tensor([tokens, CANDIDATE_TOKENS], dtype=pl.BF16)
    with pl.spmd(ai_cores, name_hint="prefill_sparse_logits", deps=[scheduled]) as scored:
        logits = _prefill_sparse_score(query, query_scale, kv, kv_sf, weights, metadata, logits, num_kv_tokens)
    with pl.spmd(workers, name_hint="prefill_sparse_select", deps=[scored, compacted]) as selected:
        output = _deep_select(logits, compact_lens, compact_lens, output, INDEX_TOPK, num_tokens, 0)
    with pl.spmd(workers, name_hint="prefill_restore", deps=[selected]) as restored:
        _restored_output = restore_candidate_indices(
            output, pool_ids, ks, output, 1, CANDIDATE_BLOCK_SIZE, num_tokens,
        )
    # The output is written in place; only the task id is returned.
    return restored
