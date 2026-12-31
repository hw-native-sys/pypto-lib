# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Local prefill index projections, dense and candidate-restricted scoring, and selection."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pypto.language as pl
import torch
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash.kernel_source import materialize_kernel_source as _materialize

from .config import FLASH, TP_SIZE
from .gemm import golden_mxfp8_linear_grouped_sum
from .qkv_proj_rope import golden_rope_interleave
from .quant import (
    FP4_VALUES,
    decode_e8m0,
    pack_fp4_e2m1,
    quantize_mxfp8_upward_e8m0,
    unpack_fp4_e2m1,
    unpack_fp8_nz,
    unpack_mx_b_scale,
)
from .rmsnorm import golden_rms_norm

FLASH_KERNELS_DIR = Path(__file__).resolve().parent.parent / "deepseek_v4_1_flash" / "kernels"
TP_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
LI_INCLUDES = (
    pto_isa_include_dir(),
    FLASH_KERNELS_DIR,
    TP_KERNELS_DIR,
    CANN / "asc",
    CANN / "asc/include/basic_api",
    CANN / "asc/include",
    CANN / "include",
)


def materialize_kernel_source(text: str, *dependencies: Path) -> Path:
    """Disable device assertion strings before including any PTO headers."""
    guard = "#if defined(__CCE_AICORE__) && !defined(NDEBUG)\n#define NDEBUG\n#endif\n"
    return _materialize(guard + text, *dependencies)


def projection_source(stage: str, tp: int) -> Path:
    source = TP_KERNELS_DIR / "prefill_tp_attn_ops.cpp"
    text = f'#define PREFILL_TP_SIZE {tp}\n#define PREFILL_{stage}\n#include "{source.name}"\n'
    return materialize_kernel_source(text, source, FLASH_KERNELS_DIR / "prefill_qb.hpp")


@pl.jit.extern(core_type="aic", source=projection_source("QB", 8), include_dirs=LI_INCLUDES)
def _index_qb(
    x: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    out: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> None: ...


def prefill_rows_cp(capacity: int, cp_size: int = TP_SIZE) -> int:
    """Return the padded per-rank head and tail capacity."""
    if capacity < 0 or cp_size < 1:
        raise ValueError("Expected a nonnegative capacity and positive parallel degree")
    return 2 * ((capacity + 2 * cp_size - 1) // (2 * cp_size))


INDEX_DIM = FLASH.index_head_dim
INDEX_H = FLASH.index_n_heads
INDEX_TOPK = FLASH.index_topk
CANDIDATE_BLOCK_SIZE = FLASH.candidate_block_size
CANDIDATE_TOPK_BLOCKS = FLASH.candidate_topk_blocks
CANDIDATE_TOKENS = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE


def indexer_source(section: str, *headers: str) -> Path:
    """Compile a single stage from the shared Lightning Indexer source."""
    kernel = FLASH_KERNELS_DIR / "lightning_indexer.cpp"
    dependencies = tuple(FLASH_KERNELS_DIR / header for header in headers)
    return materialize_kernel_source(
        f'#define INDEXER_{section}\n#include "{kernel.name}"\n', kernel, *dependencies
    )


PROJECTION = indexer_source("PROJECTION")
QUERY = indexer_source("QUERY", "index_query.hpp")
SELECT = indexer_source("SELECT")


@pl.jit.extern(core_type="aic", aic_source=PROJECTION, include_dirs=LI_INCLUDES)
def _index_project(
    source: pl.Tensor,
    weight: pl.Tensor,
    output: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor: ...


@pl.jit.inline(auto_scope=False)
def index_projection(
    source: pl.Tensor,
    weight: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Project index keys or head weights with one 64-row tile per worker."""
    cores = pl.min(16, pl.system.available_cluster_count())
    launch_rows = pl.tensor.dim(output, 0)
    workers = pl.max(1, pl.min(cores, (launch_rows + 63) // 64))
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
    pair_start: pl.Scalar[pl.INT32],
) -> None: ...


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
) -> None: ...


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
    groups = pl.tensor.dim(output, 0) * (INDEX_H // 16)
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
) -> pl.Tensor: ...


D = FLASH.hidden_size
MAX_REQUEST_KEYS = FLASH.max_position_embeddings
METADATA_ALIGNMENT = 512

DENSE_QUERY = indexer_source("DENSE_QUERY", "index_query.hpp")
MQA_LOGITS = indexer_source("SCORE")
C1A_LOGITS = indexer_source("C1A_SCORE")
MQA_METADATA = indexer_source("METADATA")
CANDIDATE_BLOCKS = indexer_source("CANDIDATES")
GATHER = indexer_source("GATHER")


@pl.jit.extern(
    core_type="mixed",
    aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS,
    dual_aiv_dispatch=True,
    include_dirs=LI_INCLUDES,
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
) -> pl.Tensor: ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=C1A_LOGITS,
    aiv_source=C1A_LOGITS,
    dual_aiv_dispatch=True,
    include_dirs=LI_INCLUDES,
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
) -> pl.Tensor: ...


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
) -> None: ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS,
    dual_aiv_dispatch=True,
    include_dirs=LI_INCLUDES,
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
) -> pl.Tensor: ...


@pl.jit.extern(core_type="aiv", aiv_source=GATHER, include_dirs=LI_INCLUDES)
def _gather_index_rows(
    index_scales: pl.Tensor,
    main_slots: pl.Tensor,
    key_cache: pl.Tensor,
    kv: pl.Out[pl.Tensor],
    kv_sf: pl.Out[pl.Tensor],
    total_k: pl.Scalar[pl.INT32],
) -> None: ...


@pl.jit.extern(core_type="aiv", aiv_source=CANDIDATE_BLOCKS, include_dirs=LI_INCLUDES)
def candidate_block_max(
    logits: pl.Tensor,
    valid_lens: pl.Tensor,
    block_scores: pl.Out[pl.Tensor],
    valid_blocks: pl.Out[pl.Tensor],
    block_size: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
) -> None: ...


@pl.jit.extern(core_type="aiv", aiv_source=CANDIDATE_BLOCKS, include_dirs=LI_INCLUDES)
def map_short_prefill(
    lengths: pl.Tensor,
    pool: pl.Tensor,
    starts: pl.Tensor,
    output: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> pl.Tensor: ...


@pl.jit.extern(core_type="aiv", aiv_source=CANDIDATE_BLOCKS, include_dirs=LI_INCLUDES)
def restore_candidate_indices(
    compact_indices: pl.Tensor,
    candidate_blocks: pl.Tensor,
    output_idx_offset: pl.Tensor,
    restored_indices: pl.Out[pl.Tensor],
    use_offset: pl.Scalar[pl.INT32],
    block_size: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
) -> pl.Tensor: ...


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
) -> None: ...


@pl.jit.inline(auto_scope=False)
def publish_c1a_index_key(
    latent: pl.Tensor,
    weight: pl.Tensor,
    norm: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    capacity: pl.Scalar[pl.INDEX],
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
            projected,
            norm,
            cosine,
            sine,
            slots,
            positions,
            index_scales,
            flat,
            num_tokens,
            rows,
            0,
        )
    return published


@pl.jit.inline(auto_scope=False)
def publish_c2a_index_key(
    latent: pl.Tensor,
    weight: pl.Tensor,
    norm: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    index_scales: pl.Tensor,
    positions: pl.Tensor,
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
            projected,
            norm,
            cosine,
            sine,
            slots,
            positions,
            index_scales,
            flat,
            num_tokens,
            rows,
            0,
        )
    return published


@pl.jit.inline(auto_scope=False)
def gather_prefill_kv(
    main_slots: pl.Tensor,
    index_cache: pl.Tensor,
    index_scales: pl.Tensor,
    kv: pl.Tensor,
    kv_sf: pl.Tensor,
):
    """Gather into caller-owned storage so the C1A source can share keys with later layers."""
    total_k = pl.tensor.dim(kv, 0)
    page_rows = pl.tensor.dim(index_cache, 1)
    key_cache = pl.reshape(
        index_cache, [pl.tensor.dim(index_cache, 0) * page_rows * pl.tensor.dim(index_cache, 3)]
    )
    workers = pl.min(pl.system.available_aiv_count(), (total_k + 63) // 64)
    with pl.spmd(workers, name_hint="prefill_gather_index_rows"):
        _gather_index_rows(index_scales, main_slots, key_cache, kv, kv_sf, total_k)


@pl.jit.inline(auto_scope=False)
def load_prefill_kv_native(
    main_slots: pl.Tensor,
    index_cache: pl.Tensor,
    total_k: pl.Scalar[pl.INDEX],
    index_scales: pl.Tensor,
    sparse: pl.constexpr,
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
    tokens: pl.Scalar[pl.INDEX],
    max_blocks: pl.Scalar[pl.INDEX],
):
    """Aligned storage for a reusable sparse schedule, including its query chunk header."""
    split_count = tokens * ((max_blocks + 63) // 64)
    physical_offset = (METADATA_ALIGNMENT + tokens * 8 + 511) // 512 * 512
    outputs_offset = (physical_offset + tokens * max_blocks * 4 + 511) // 512 * 512
    schedule_offset = (outputs_offset + split_count * 48 + 511) // 512 * 512
    # At most 32 workers need 33 eight-byte boundaries. Align the next chunk's header.
    return schedule_offset + METADATA_ALIGNMENT


@pl.jit.extern(
    core_type="mixed",
    aic_source=DENSE_QUERY,
    aiv_source=DENSE_QUERY,
    dual_aiv_dispatch=True,
    include_dirs=LI_INCLUDES,
)
def _dense_index_q(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    w_index_q: pl.Tensor,
    w_index_q_scale: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    positions: pl.Tensor,
    query: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    start: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def publish_dense_index_q(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    w_index_q: pl.Tensor,
    w_index_q_scale: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    positions: pl.Tensor,
    start: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INDEX],
):
    """Project a dense query slice and publish both scale planes with the slice's own row pitch."""
    query = pl.create_tensor([count, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    scales = pl.create_tensor([2 * count * INDEX_H, 2], dtype=pl.FP8E8M0)
    available = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    workers = pl.min(available, ((count + 127) // 128) * 2)
    with pl.spmd(workers, name_hint="dense_index_q"):
        _dense_index_q(
            qb_payload,
            qb_scales,
            w_index_q,
            w_index_q_scale,
            cosine,
            sine,
            positions,
            query,
            scales,
            start,
            count,
        )
    return query, scales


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
    with pl.spmd(pl.system.available_cluster_count(), name_hint="prefill_index_qb"):
        _index_qb(qb_payload, qb_scales, w_index_q, w_index_q_scale, projected, active)
    return projected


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
    active_hidden = pl.slice(hidden, [active, D], [0, 0])
    index_projection(active_hidden, w_index_score, weights, active)
    return query, weights


@pl.jit.inline(auto_scope=False)
def dense_prefill_keys(main_slots: pl.Tensor, index_cache: pl.Tensor, index_block_table: pl.Tensor):
    """Bound one query's relative scores by its own request's page table."""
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
                query,
                query_scale,
                kv,
                kv_sf,
                weights,
                ks,
                ke,
                logits,
                num_tokens,
                num_kv_tokens,
            )
    else:
        workers = pl.min(blocks, available)
        with pl.spmd(workers, name_hint="prefill_dense_logits", deps=[logits_ready]) as scored:
            logits = _prefill_dense_score(
                query,
                query_scale,
                kv,
                kv_sf,
                weights,
                ks,
                ke,
                logits,
                num_tokens,
                num_kv_tokens,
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
        query,
        query_scale,
        weights,
        kv,
        kv_sf,
        ks,
        ke,
        num_tokens,
        max_row_keys,
        split_kv=False,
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
        query,
        query_scale,
        weights,
        kv,
        kv_sf,
        ks,
        ke,
        num_tokens,
        max_row_keys,
        split_kv=True,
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
            logits,
            klen,
            block_scores,
            valid_blocks,
            CANDIDATE_BLOCK_SIZE,
            num_tokens,
        )
    with pl.spmd(workers, name_hint="prefill_candidate_select", deps=[blocked]) as pooled:
        pool_ids = deep_select(
            block_scores,
            valid_blocks,
            valid_blocks,
            pool_ids,
            CANDIDATE_TOPK_BLOCKS,
            num_tokens,
            0,
        )
    completed = pl.system.task_dummy(deps=[selected, pooled])
    return completed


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
                pool_ids,
                ks,
                ke,
                klen,
                absolute_blocks,
                compact_lens,
                num_tokens,
                num_kv_tokens,
            )
        with pl.spmd(metadata_cores, name_hint="prefill_sparse_produce", deps=[compacted]) as produced:
            _prefill_sparse_prepare(
                absolute_blocks,
                ks,
                compact_lens,
                metadata,
                num_tokens,
                max_blocks,
                physical_offset,
                outputs_offset,
                schedule_offset,
                metadata_cores,
                schedule_cores,
                ai_cores,
                0,
            )
        with pl.spmd(schedule_cores, name_hint="prefill_sparse_schedule", deps=[produced]) as scheduled:
            _prefill_sparse_prepare(
                absolute_blocks,
                ks,
                compact_lens,
                metadata,
                num_tokens,
                max_blocks,
                physical_offset,
                outputs_offset,
                schedule_offset,
                metadata_cores,
                schedule_cores,
                ai_cores,
                1,
            )
        ready = scheduled
    logits = pl.create_tensor([tokens, CANDIDATE_TOKENS], dtype=pl.BF16)
    with pl.spmd(ai_cores, name_hint="prefill_sparse_logits", deps=[ready]) as scored:
        logits = _prefill_sparse_score(
            query, query_scale, kv, kv_sf, weights, metadata, logits, num_kv_tokens
        )
    with pl.spmd(workers, name_hint="prefill_sparse_select", deps=[scored]) as selected:
        output = deep_select(logits, compact_lens, compact_lens, output, INDEX_TOPK, num_tokens, 0)
    with pl.spmd(workers, name_hint="prefill_restore", deps=[selected]) as restored:
        _restored_output = restore_candidate_indices(
            output,
            pool_ids,
            ks,
            output,
            1,
            CANDIDATE_BLOCK_SIZE,
            num_tokens,
        )
    return restored


def _compact(keys, indices, keep):
    cutoff = np.partition(keys, len(keys) - keep)[len(keys) - keep]
    greater = keys > cutoff
    equal = keys == cutoff
    equal_limit = keep - np.count_nonzero(greater)
    selected = greater | (equal & (np.cumsum(equal) <= equal_limit))
    return keys[selected], indices[selected], cutoff


def _select_row(bits, keep, sorted_index):
    length = len(bits)
    if np.any(((bits & 0x7F80) == 0x7F80) & ((bits & 0x7F) != 0)):
        raise ValueError("DeepSelect aborts on NaN inputs")
    if length <= keep:
        return np.pad(np.arange(length, dtype=np.int32), (0, keep - length), constant_values=-1)
    keys = bits ^ np.where((bits & 0x8000) != 0, 0xFFFF, 0x8000).astype(np.uint16)
    if keep <= 512:
        warmup, capacity, filtered = 2, 512, 4096 if length <= 32832 else 1536
    else:
        warmup, capacity, filtered = 4, 4096, 2560 if length <= 10432 else 3072
    page_size = 2048
    pages = (length + page_size - 1) // page_size
    size = max(0, pages - 2)
    seed = sum(int(value) << (16 * i) for i, value in enumerate(bits[:4])) ^ length
    seed0 = seed & 0xFFFF
    seed1 = ((seed >> 16) & 0xFFFF) % max(1, size)

    def page(logical):
        if pages <= warmup:
            first = logical * page_size
            return np.arange(first, min(first + page_size, length), dtype=np.int32)
        tail_start = ((length - page_size + 127) // 128) * 128
        if logical == warmup - 1:
            return np.arange(tail_start, length, dtype=np.int32)
        if logical == pages - 1:
            return np.arange((pages - 2) * page_size, tail_start, dtype=np.int32)
        value = logical if logical < warmup - 1 else logical - 1
        value = (value * 65537 + seed0) % size
        value = seed1 - value if value <= seed1 else size + seed1 - value
        first = ((value * 65521 + seed1) % size) * page_size
        return np.arange(first, first + page_size, dtype=np.int32)

    warmup_count = min(warmup, pages)
    indices = np.concatenate([page(i) for i in range(warmup_count)])
    selected_keys, indices, cutoff = _compact(keys[indices], indices, keep)
    for start in range(warmup_count, pages, 8):
        scanned = np.concatenate([page(i) for i in range(start, min(start + 8, pages))])
        scanned_keys = keys[scanned]
        selected = scanned_keys > cutoff
        # Numeric BF16 comparisons treat the two signed zero encodings as equal.
        if cutoff == 0x7FFF:
            selected &= scanned_keys != 0x8000
        accepted = scanned[selected]
        indices = np.concatenate((indices, accepted))
        selected_keys = np.concatenate((selected_keys, keys[accepted]))
        padding = (-len(indices)) % 16
        if padding:
            indices = np.pad(indices, (0, padding), constant_values=-1)
            selected_keys = np.pad(selected_keys, (0, padding), constant_values=0x007F)
        if len(indices) > capacity + filtered or start + 8 >= pages:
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


def golden_index_weighted_sum(dots, weights):
    """Accumulate heads in order with one BF16 rounding per fused multiply-add."""
    values = torch.zeros(dots.shape[1:], dtype=torch.bfloat16, device=dots.device)
    positive = dots.relu().double()
    head_weights = weights.double()
    for head in range(dots.shape[0]):
        values = (positive[head] * head_weights[head].unsqueeze(-1) + values.double()).bfloat16()
    return values.float()


def unpack_bf16_nz(weight: torch.Tensor) -> torch.Tensor:
    """Restore NZ BF16 bytes to logical [..., K, N] weights."""
    if weight.ndim == 5 and weight.shape[0] == 1:
        weight = weight.reshape(weight.shape[2] * 16, weight.shape[1] * 16)
    *leading, k, n = weight.shape
    blocked = weight.reshape(*leading, n // 16, k // 16, 16, 16)
    return blocked.movedim(-4, -2).contiguous().reshape(weight.shape)


def pack_fp4_cache(values, scale, *, round_to_even=True):
    """Pack E2M1 with the source layer's tie rule and signed zero."""
    grouped = values.float().unflatten(-1, (scale.shape[-1], -1))
    normalized = (grouped / scale.float().unsqueeze(-1)).flatten(-2)
    levels = FP4_VALUES[:8].to(values.device)
    boundaries = (levels[1:] + levels[:-1]) / 2
    magnitude = normalized.abs()
    lower = torch.bucketize(magnitude, boundaries)
    if round_to_even:
        tie_up = (magnitude == boundaries[lower.clamp_max(6)]) & ((lower & 1) != 0)
        lower = lower + tie_up
    indices = lower.to(torch.uint8) | (normalized.signbit().byte() << 3)
    return pack_fp4_e2m1(indices)


def golden_index_query_and_weights(x, qr, wq_b, wq_b_scale, weights_proj, cos, sin):
    query = golden_mxfp8_linear_grouped_sum(qr, unpack_fp8_nz(wq_b), wq_b_scale, output_dtype=torch.bfloat16)
    query = query.unflatten(-1, (INDEX_H, INDEX_DIM))
    tail = golden_rope_interleave(query[..., -64:], cos, sin)
    rotated = torch.cat((query[..., :-64], tail), dim=-1)
    maxima = rotated.float().unflatten(-1, (-1, 32)).abs().amax(-1)
    scale = torch.exp2(torch.ceil(torch.log2((maxima / 6).clamp_min(2.0**-126))))
    payload = pack_fp4_cache(rotated, scale)
    keys = unpack_fp4_e2m1(payload) * scale.repeat_interleave(32, -1)
    weights = (x.float() @ unpack_bf16_nz(weights_proj).float()).bfloat16()
    return keys, weights


def golden_prefill_indexer(
    x,
    qr,
    request_ids,
    index_cache,
    block_table,
    compressed_lens,
    wq_b,
    wq_b_scale,
    weights_proj,
    cos,
    sin,
    *,
    ks,
    pool_block_ids=None,
    c2a=False,
    topk=INDEX_TOPK,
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
                selected[token, : positions.numel()] = positions.int()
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
    actual,
    expected,
    *,
    inputs,
    actual_outputs,
    expected_outputs,
    ratio,
    mode,
    cutoff_atol,
    cutoff_rtol,
    **kwargs,
):
    """Check DeepInfer's prefill TopK contract and the supplied cutoff budget.

    Actual and expected both hold gathered compressed positions (ascending,
    ``-1`` padded). Different members are accepted only when the dropped position's score exceeds
    the replacement's by less than the cutoff budget, recomputed from the index cache.
    """

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, "Top-K shape or dtype mismatch"
    cache = actual_outputs if mode == "full" else inputs

    def layer_weight(primary, fixture, rank):
        return inputs[primary if primary in inputs else fixture][rank]

    for rank in range(actual.shape[0]):
        active = (
            int(inputs["q_token_count"][rank, 0])
            if "q_token_count" in inputs
            else int(inputs["kv_token_count"][rank, 0])
        )
        if not bool((actual[rank, active:] == -1).all()):
            return False, f"rank {rank}: Top-K padding must be -1"
        scores = None
        for row in range(active):
            ar, er = actual[rank, row], expected[rank, row]
            base_offset = int(inputs["index_ks"][rank, row])
            av = ar[ar >= 0].long() - base_offset
            ev = er[er >= 0].long() - base_offset
            if bool((ar < -1).any()) or not bool((ar[av.numel() :] == -1).all()):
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
                if any(position // FLASH.candidate_block_size not in pool for position in order):
                    return False, f"rank {rank} row {row}: Top-K outside candidate pool"
            missing, extra = (
                sorted(set(ev.tolist()) - set(av.tolist())),
                sorted(set(av.tolist()) - set(ev.tolist())),
            )
            if not missing:
                continue
            if scores is None:
                # The CP gather has already packed the local head and tail in query order.
                hidden = actual_outputs["kv_hidden"][rank, :active]
                cos = (
                    inputs["q_rope_cos"][rank, :active]
                    if "q_token_count" in inputs
                    else inputs["kv_rope_cos"][rank, :active]
                )
                sin = (
                    inputs["q_rope_sin"][rank, :active]
                    if "q_token_count" in inputs
                    else inputs["kv_rope_sin"][rank, :active]
                )
                payload, codes = quantize_mxfp8_upward_e8m0(hidden)
                x = payload.float() * decode_e8m0(codes).repeat_interleave(32, -1)
                w = unpack_fp8_nz(inputs["wq_a"][rank]).float()
                factors = decode_e8m0(unpack_mx_b_scale(inputs["wq_a_scale"][rank]))
                projected = (x @ (w * factors.repeat_interleave(32, 0))).bfloat16()
                latent = golden_rms_norm(projected, layer_weight("q_norm_weight", "wq_norm", rank))
                keys = unpack_fp4_e2m1(cache["index_cache"][rank])
                scales = decode_e8m0(cache["index_cache_scale"][rank])
                keys = (keys * scales.repeat_interleave(32, -1)).bfloat16()
                pool_args = {}
                if mode == "reindex":
                    pool_args = {"pool_block_ids": inputs["q_pool_block_ids"][rank, :active]}
                scores, _ = golden_prefill_indexer(
                    hidden,
                    latent,
                    inputs["q_request_ids"][rank, :active],
                    keys,
                    inputs["index_block_table"][rank],
                    inputs["index_klen"][rank, :active],
                    layer_weight("index_wq_b", "w_index_q", rank),
                    layer_weight("index_wq_b_scale", "w_index_q_scale", rank),
                    layer_weight("index_weights_proj", "w_index_score", rank),
                    cos,
                    sin,
                    ks=inputs["index_ks"][rank, :active],
                    c2a=ratio == 2,
                    **pool_args,
                )
            missed = torch.sort(scores[row, missing], descending=True).values
            added = torch.sort(scores[row, extra], descending=True).values
            finite = scores[row][torch.isfinite(scores[row])]
            tolerance = cutoff_atol + cutoff_rtol * torch.maximum(missed.abs(), finite.abs().amax())
            if not bool((missed - added <= tolerance).all()):
                worst = int(torch.argmax(missed - added - tolerance))
                detail = f"missing={float(missed[worst]):.8g}, replacement={float(added[worst]):.8g}"
                return (
                    False,
                    f"rank {rank} row {row}: Top-K cutoff {detail}, tolerance={float(tolerance[worst]):.8g}",
                )
    return True, "causal Top-K with bounded cutoff drift"
