# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native Lightning Indexer stages and their Torch references.

Prefill and Decode share key projection, head accumulation and selection. DeepSelect's BF16
scan determines which IDs survive a tie. The Golden runner compares the
resulting IDs, while each caller owns its cache layout and output ordering.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from config import FLASH
from utils import materialize_kernel_source


# model config
ATTENTION_QUERY_WIDTH = FLASH.num_attention_heads * FLASH.head_dim

INDEX_DIM = FLASH.index_head_dim
INDEX_H = FLASH.index_n_heads
INDEX_TOPK = FLASH.index_topk
CANDIDATE_BLOCK_SIZE = FLASH.candidate_block_size
CANDIDATE_TOPK_BLOCKS = FLASH.candidate_topk_blocks
CANDIDATE_TOKENS = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE


KERNEL_DIR = Path(__file__).parent / "kernels"
LI_SOURCE = KERNEL_DIR / "lightning_indexer.cpp"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
WORKERS = 32


LI_INCLUDES = (
    pto_isa_include_dir(), KERNEL_DIR,
    CANN / "asc", CANN / "asc/include/basic_api", CANN / "asc/include", CANN / "include",
)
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


@pl.jit.inline
def _request_work(
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    start: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX],
):
    request = pl.read(request_ids, [start])
    end = start + 1
    context = pl.cast(pl.read(lengths, [start]), pl.INDEX)
    scanning = True
    while end < active and scanning:
        next_request = pl.read(request_ids, [end])
        if next_request == request:
            context = pl.max(context, pl.cast(pl.read(lengths, [end]), pl.INDEX))
            end = end + 1
        else:
            scanning = False
    splits = (context + 511) // 512
    tile_cost = pl.cast(2 + 2 * ((end - start + 1) // 2), pl.INDEX)
    split_cost = 4 * tile_cost + 2
    cost = pl.cast(0, pl.INDEX)
    if splits > 0:
        last_tokens = context - (splits - 1) * 512
        cost = (splits - 1) * split_cost + ((last_tokens + 127) // 128) * tile_cost + 2
    return end, splits, split_cost, cost


@pl.jit.incore
def _score_prepare(
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    # Persistent dispatches can reuse these GM addresses with updated inputs.
    pl.system.cacheinvalid()
    packed_bounds = pl.tile.create([1, 72], dtype=pl.INT32, target_memory=pl.MemorySpace.Vec)
    zero = pl.cast(0, pl.INDEX)
    for (row, accumulated_cost) in pl.while_(init_values=(zero, zero)):
        pl.cond(row < active)
        next_row, _splits, _split_cost, cost = _request_work(request_ids, lengths, row, active)
        _, total_cost = pl.yield_(next_row, accumulated_cost + cost)

    cost_per_worker = total_cost // WORKERS
    extra_workers = total_cost % WORKERS
    for (start, prefix, worker) in pl.while_(init_values=(zero, zero, zero)):
        pl.cond(start < active and worker < WORKERS)
        end, splits, split_cost, cost = _request_work(request_ids, lengths, start, active)
        next_prefix = prefix + cost
        target = worker * cost_per_worker + pl.min(worker, extra_workers)
        for (slot, boundary) in pl.while_(init_values=(worker, target)):
            pl.cond(boundary < next_prefix and slot < WORKERS)
            split = pl.min((boundary - prefix) // split_cost, splits - 1)
            pl.tile.write(packed_bounds, [0, 2 * slot], pl.cast(start, pl.INT32))
            pl.tile.write(packed_bounds, [0, 2 * slot + 1], pl.cast(split, pl.INT32))
            next_slot = slot + 1
            next_boundary = next_slot * cost_per_worker + pl.min(next_slot, extra_workers)
            next_worker, _ = pl.yield_(next_slot, next_boundary)
        _, _, worker_end = pl.yield_(end, next_prefix, next_worker)

    for unused_worker in pl.range(worker_end, WORKERS + 1):
        pl.tile.write(packed_bounds, [0, 2 * unused_worker], pl.cast(active, pl.INT32))
        pl.tile.write(packed_bounds, [0, 2 * unused_worker + 1], pl.cast(0, pl.INT32))
    return pl.store(pl.set_validshape(packed_bounds, 1, 66), [0, 0], metadata)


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
    active_rows = pl.cast(num_tokens, pl.INDEX)
    metadata = pl.create_tensor([1, 66], dtype=pl.INT32)
    with pl.spmd(1, name_hint="qli_score_metadata"):
        metadata = _score_prepare(request_ids, lengths, metadata, active_rows)
    return pl.reshape(metadata, [33, 2])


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
    with pl.spmd(WORKERS, name_hint="qli_score"):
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
    angles: pl.Tensor,
    positions: pl.Tensor,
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
    ready: pl.Scalar[pl.TASK_ID],
):
    """Wait for the published pool and an optional scheduling predecessor."""
    tokens = pl.tensor.dim(pool_ids, 0)
    active_rows = pl.cast(active, pl.INT64)
    aiv_workers = pl.max(1, pl.min(WORKERS * 2, pl.system.available_aiv_count()))
    q_block_stats = pl.create_tensor([tokens, 4], dtype=pl.INT32)
    range_costs = pl.create_tensor([64], dtype=pl.INT64)
    scratch = pl.create_tensor([aiv_workers * SPARSE_REINDEX_SCRATCH_WORDS], dtype=pl.INT32)
    with pl.spmd(aiv_workers, name_hint="sparse_reindex_plan", deps=[ready]):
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
    projected: pl.Tensor, angles: pl.Tensor, positions: pl.Tensor,
    output: pl.Tensor, output_scale: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
):
    """Apply index RoPE and MXFP4 quantization directly to the appended BF16 Q_B slice."""
    tokens = pl.tensor.dim(output, 0)
    active_rows = pl.cast(num_tokens, pl.INT64)
    col_offset = pl.cast(ATTENTION_QUERY_WIDTH, pl.INT64)
    workers = pl.max(1, pl.min(tokens * 2, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_q_rope_fp4"):
        _index_q_rope_fp4(
            projected, angles, positions, output, output_scale,
            INDEX_Q_ROPE_FP4, active_rows, col_offset,
        )
    return output, output_scale


def indexer_source(section: str) -> Path:
    """Compile a single stage from the prefill Lightning Indexer source."""
    kernel = KERNEL_DIR / "prefill_lightning_indexer.cpp"
    return materialize_kernel_source(f'#define INDEXER_{section}\n#include "{kernel.name}"\n', kernel)


PROJECTION = indexer_source("PROJECTION")
QUERY = indexer_source("QUERY")
SELECT = indexer_source("SELECT")


@pl.jit.extern(core_type="aic", aic_source=PROJECTION, include_dirs=LI_INCLUDES)
def _index_project(
    source: pl.Tensor,
    weight: pl.Tensor,
    output: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def index_projection(source: pl.Tensor, weight: pl.Tensor, output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32]):
    """Project index keys or head weights with one 64-row tile per worker."""
    cores = pl.min(16, pl.system.available_cluster_count())
    workers = pl.max(1, pl.min(cores, (num_tokens + 63) // 64))
    with pl.spmd(workers, name_hint="index_projection"):
        output = _index_project(source, weight, output, num_tokens)
    return output


@pl.jit.extern(core_type="aiv", aiv_source=PROJECTION, include_dirs=LI_INCLUDES)
def publish_index_rows(
    source: pl.Tensor,
    weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    positions: pl.Tensor,
    index_scales: pl.InOut[pl.Tensor],
    index_cache: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=QUERY, include_dirs=LI_INCLUDES)
def _index_q_publish(
    source: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    positions: pl.Tensor,
    output: pl.Out[pl.Tensor],
    output_scale: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    row_stride: pl.Scalar[pl.INDEX],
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
    positions: pl.Tensor,
):
    """Trailing RoPE on the index-Q second half-head, group-32 UE8M0 scaling, and FP4 publication."""
    # Each group owns 16 heads and a full 32-byte segment of each dense scale plane.
    groups = num_tokens * (INDEX_H // 16)
    workers = pl.max(1, pl.min(groups, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_q_publish"):
        _index_q_publish(q_b, cosine, sine, positions, output, output_scale, num_tokens, q_b_row_stride)


@pl.jit.extern(core_type="aiv", aiv_source=SELECT, include_dirs=LI_INCLUDES)
def deep_select(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    output_offsets: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    topk: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
    use_offset: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


def _compact(keys, indices, keep):
    cutoff = np.partition(keys, len(keys) - keep)[len(keys) - keep]
    greater = keys > cutoff
    equal = keys == cutoff
    equal_limit = keep - np.count_nonzero(greater)
    selected = greater | (equal & (np.cumsum(equal) <= equal_limit))
    return keys[selected], indices[selected], cutoff


def _select_row(bits, keep, sorted_index):
    length = len(bits)
    if np.any(((bits & 0x7f80) == 0x7f80) & ((bits & 0x7f) != 0)):
        raise ValueError('DeepSelect aborts on NaN inputs')
    if length <= keep:
        return np.pad(np.arange(length, dtype=np.int32), (0, keep-length), constant_values=-1)
    keys = bits ^ np.where((bits & 0x8000) != 0, 0xffff, 0x8000).astype(np.uint16)
    if keep <= 512:
        warmup, capacity, filtered = 2, 512, 4096 if length <= 32832 else 1536
    elif keep <= 1024:
        warmup, capacity, filtered = 3, 1024, 3072 if length <= 36800 else 2560
    else:
        warmup, capacity, filtered = 4, 4096, 2560 if length <= 10432 else 3072
    page_size = 2048
    pages = (length + page_size - 1) // page_size
    size = max(0, pages - 2)
    seed = sum(int(value) << (16*i) for i, value in enumerate(bits[:4])) ^ length
    seed0 = seed & 0xffff
    seed1 = ((seed >> 16) & 0xffff) % max(1, size)

    def page(logical):
        if pages <= warmup:
            first = logical * page_size
            return np.arange(first, min(first + page_size, length), dtype=np.int32)
        tail_start = ((length-page_size+127)//128)*128
        if logical == warmup-1:
            return np.arange(tail_start, length, dtype=np.int32)
        if logical == pages-1:
            return np.arange((pages-2)*page_size, tail_start, dtype=np.int32)
        value = logical if logical < warmup-1 else logical-1
        value = (value*65537 + seed0) % size
        value = seed1-value if value <= seed1 else size+seed1-value
        first = ((value*65521 + seed1) % size)*page_size
        return np.arange(first, first+page_size, dtype=np.int32)

    warmup_count = min(warmup, pages)
    indices = np.concatenate([page(i) for i in range(warmup_count)])
    selected_keys, indices, cutoff = _compact(keys[indices], indices, keep)
    for start in range(warmup_count, pages, 8):
        scanned = np.concatenate([page(i) for i in range(start, min(start+8, pages))])
        scanned_keys = keys[scanned]
        selected = scanned_keys > cutoff
        # Numeric BF16 comparisons treat the two signed zero encodings as equal.
        if cutoff == 0x7fff:
            selected &= scanned_keys != 0x8000
        accepted = scanned[selected]
        indices = np.concatenate((indices, accepted))
        selected_keys = np.concatenate((selected_keys, keys[accepted]))
        padding = (-len(indices)) % 16
        if padding:
            indices = np.pad(indices, (0, padding), constant_values=-1)
            selected_keys = np.pad(selected_keys, (0, padding), constant_values=0x007f)
        if len(indices) > capacity+filtered or start+8 >= pages:
            selected_keys, indices, cutoff = _compact(selected_keys, indices, keep)
    if sorted_index:
        indices.sort()
    return indices


def golden_select(scores, lengths, keep=512, sorted_index=False, num_tokens=None):
    """Apply DeepSelect's page scan before optionally sorting the selected IDs."""
    values = scores.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
    active = len(values) if num_tokens is None else max(0, min(len(values), int(num_tokens)))
    result = np.full((len(values), keep), -1, dtype=np.int32)
    for row in range(active):
        length = max(0, min(int(lengths[row]), values.shape[1]))
        result[row] = _select_row(values[row, :length], keep, sorted_index)
    return torch.from_numpy(result)


def golden_index_key(
    latent: torch.Tensor,
    wk: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Project an unrotated compressor latent into a rotated index key."""
    from qkv_proj_rope import golden_rope_interleave
    from quant import unpack_bf16_nz
    from rmsnorm import golden_rms_norm

    projected = torch.matmul(latent.float(), unpack_bf16_nz(wk).float()).to(latent.dtype)
    key = golden_rms_norm(projected, norm_weight)
    rd = cos.shape[-1] * 2
    return torch.cat((key[..., :-rd], golden_rope_interleave(key[..., -rd:], cos, sin)), dim=-1)


def golden_index_weighted_sum(dots, weights):
    """Accumulate heads in order with one BF16 rounding per fused multiply-add."""
    values = torch.zeros(dots.shape[1:], dtype=torch.bfloat16, device=dots.device)
    positive = dots.relu().double()
    head_weights = weights.double()
    for head in range(dots.shape[0]):
        values = (positive[head] * head_weights[head].unsqueeze(-1) + values.double()).bfloat16()
    return values.float()


def golden_index_query_and_weights(x, qr, wq_b, wq_b_scale, weights_proj, cos, sin, *, qa_scale_alg=0):
    """Match DeepInfer: BF16 Q-B and RoPE, grouped FP4 Q, and unscaled BF16 head weights."""
    from gemm import golden_mxfp8_linear_grouped_sum
    from qkv_proj_rope import golden_rope_tail
    from quant import dequantize_mxfp4_cache, quantize_mxfp4_cache, unpack_bf16_nz, unpack_fp8_nz

    query = golden_mxfp8_linear_grouped_sum(
        qr, unpack_fp8_nz(wq_b), wq_b_scale, output_dtype=torch.bfloat16, scale_alg=qa_scale_alg,
    )
    query = query.unflatten(-1, (FLASH.index_n_heads, FLASH.index_head_dim))
    rotated = golden_rope_tail(query, cos, sin).bfloat16()
    payload, scales = quantize_mxfp4_cache(rotated, 32, "e8m0", round_to_even=True)
    query = dequantize_mxfp4_cache(payload, scales, 32, "e8m0")
    weights = (x.float() @ unpack_bf16_nz(weights_proj).float()).bfloat16()
    return query, weights
