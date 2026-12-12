# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepInfer lightning-indexer kernels and host workspace layouts.

The three former ``native_*_indexer`` modules are merged here: the DeepGEMM/DeepSelect extern
stubs (their implementations are adapted inline in ``kernels/``), the decode (paged) orchestration,
and the prefill (non-paged) orchestration.

Decode extern operand layout: the fused index cache and the block table reach the kernels as flat 1-D views
with explicit pitch scalars. The stride pass only has to prove packed storage for a ``tensor.reshape`` inside
the graph body that owns the rank-sliced parameter, so the leaf layer functions (``decode_c2a_full``,
``decode_c1a_full``, ``decode_c1a_reindex``) create those views and pass them in as typed
``[INDEX_CACHE_FLAT_DYN]`` / ``[TABLE_FLAT_DYN]`` parameters.

Decode uses one page-table row per query, shared across layers. Request IDs group queries for scheduling.

Prefill is non-paged and token-major: the request's compressed KV is gathered into a contiguous ``[K, 64]``
MX-FP4 buffer with ``[K, 4]`` UE8M0 scales, every query row carries ``[ks, ke)`` over that buffer, and dense
TopK returns gathered positions directly (``output_idx_offset = ks``). Candidate blocks are relative to the
request start; the sparse prepare anchors them with ``floor(ks / 8)`` and the restore adds ``ks`` back.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir
from config import FLASH as M, INDEX_CACHE_GROUP, INDEX_POOL_BLOCKS_DYN, T_DYN


INDEX_DIM = M.index_head_dim
INDEX_H = M.index_n_heads
INDEX_TOPK = M.index_topk
CANDIDATE_BLOCK_SIZE = M.candidate_block_size
CANDIDATE_TOPK_BLOCKS = M.candidate_topk_blocks
INDEX_CACHE_BYTES = INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP
# AIC count the native index projections are compiled and launched with (DeepGEMM persistent scheduler).
INDEX_PROJECTION_CORES = 16
INDEX_CACHE_FLAT_DYN = pl.dynamic("INDEX_CACHE_FLAT_DYN")
TABLE_FLAT_DYN = pl.dynamic("TABLE_FLAT_DYN")
POOL_FLAT_DYN = pl.dynamic("POOL_FLAT_DYN")
# Sparse MQA logits cover the candidate tokens (DeepInfer: row stride aligned to 1024 bytes).
CANDIDATE_TOKENS = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE
# DeepGEMM prefill sparse metadata layout constants (sparse_mqa_logits_metadata.hpp).
kMetadataAlignmentBytes = 512
# DeepGEMM's paged sparse prepare is compiled with kNumMaxSparseBlocks == 2048: it strides candidate rows by
# kCapacity * 4 bytes and sizes the physical workspace as kCapacity + kPhysicalBlockSlack per query. The pool
# therefore must be allocated as [tokens, 2048] everywhere, and DeepSelect's candidate TopK must equal it.
POOL_BLOCK_CAPACITY = CANDIDATE_TOPK_BLOCKS
POOL_PITCH_BLOCKS = 2048


KERNEL_DIR = Path(__file__).parent / "kernels"


def _indexer_source(section: str) -> Path:
    """Select a native entry for jit.extern, which takes source paths, not compiler defines."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pypto-lib" / "dsv41-indexer"
    cache.mkdir(parents=True, exist_ok=True)
    unit = cache / f"{section}.cpp"
    source = f'#define INDEXER_{section.upper()}\n#include "lightning_indexer.cpp"\n'
    if not unit.exists() or unit.read_text() != source:
        with tempfile.NamedTemporaryFile(mode="w", dir=cache, delete=False) as tmp:
            tmp.write(source)
        os.replace(tmp.name, unit)
    return unit


MQA_LOGITS = _indexer_source("score")
MQA_METADATA = _indexer_source("metadata")
CANDIDATE_BLOCKS = _indexer_source("candidates")
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
LI_INCLUDES = (
    pto_isa_include_dir(), KERNEL_DIR,
    CANN / "asc", CANN / "asc/include",
    CANN / "asc/include/basic_api", CANN / "include",
)

_PAGED_OFFSET_ALIGNMENT = 512
_COMPACT_ALIGNMENT = 256
_PREFILL_ALIGNMENT = 512
_PREFILL_HEADER_BYTES = 512
# DeepGEMM sparse metadata record sizes.
_Q_BLOCK_HEADER_BYTES = 8
_Q_BLOCK_SPLIT_KV_OUTPUT_INFO_BYTES = 48
_SCHEDULE_BOUNDARY_BYTES = 8


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class PagedSparseLayout:
    """FP4 paged-sparse workspace sizes and combined-buffer offsets."""

    num_q_tokens: int
    num_ai_cores: int = 32
    num_ranges: int = 64
    row_capacity: int = 2048
    max_splits_per_qblock: int = 143

    @property
    def num_records(self) -> int:
        q_blocks = _ceil_div(self.num_q_tokens, self.num_ranges)
        return self.num_ranges * q_blocks * self.max_splits_per_qblock + self.num_ai_cores * 16

    @property
    def mapping_bytes(self) -> int:
        return self.num_q_tokens * self.row_capacity * 2

    @property
    def kv_splits_bytes(self) -> int:
        return self.num_ranges * 8 + self.num_records * 40

    @property
    def physical_count(self) -> int:
        return self.num_q_tokens * (self.row_capacity + 32) + self.num_ai_cores * 128

    @property
    def physical_bytes(self) -> int:
        return self.physical_count * 4

    @property
    def compact_bytes(self) -> int:
        return _align_up(self.physical_count * 8 * 68, _COMPACT_ALIGNMENT)

    # Combined offsets match the official layout; each region may instead be allocated independently.
    @property
    def kv_splits_offset(self) -> int:
        return _align_up(self.mapping_bytes, _PAGED_OFFSET_ALIGNMENT)

    @property
    def physical_offset(self) -> int:
        return _align_up(self.kv_splits_offset + self.kv_splits_bytes, _PAGED_OFFSET_ALIGNMENT)

    @property
    def compact_offset(self) -> int:
        return self.physical_offset + _align_up(self.physical_bytes, _PAGED_OFFSET_ALIGNMENT)

    @property
    def size_bytes(self) -> int:
        return self.compact_offset + self.compact_bytes


@dataclass(frozen=True)
class PrefillSparseLayout:
    """Prefill sparse metadata size and byte offsets."""

    num_q_tokens: int
    num_max_sparse_blocks: int
    num_ai_cores: int = 0
    blocks_per_split: int = 64

    def __post_init__(self) -> None:
        if self.num_ai_cores == 0:
            object.__setattr__(self, "num_ai_cores", min(32, self.num_q_tokens))

    @property
    def num_kv_splits_per_q(self) -> int:
        return _ceil_div(self.num_max_sparse_blocks, self.blocks_per_split)

    @property
    def physical_offset(self) -> int:
        header_end = _PREFILL_HEADER_BYTES + self.num_q_tokens * _Q_BLOCK_HEADER_BYTES
        return _align_up(header_end, _PREFILL_ALIGNMENT)

    @property
    def kv_split_outputs_offset(self) -> int:
        physical_end = self.physical_offset + self.num_q_tokens * self.num_max_sparse_blocks * 4
        return _align_up(physical_end, _PREFILL_ALIGNMENT)

    @property
    def schedule_offset(self) -> int:
        split_count = self.num_q_tokens * self.num_kv_splits_per_q
        outputs_end = self.kv_split_outputs_offset + split_count * _Q_BLOCK_SPLIT_KV_OUTPUT_INFO_BYTES
        return _align_up(outputs_end, _PREFILL_ALIGNMENT)

    @property
    def size_bytes(self) -> int:
        schedule_bytes = (self.num_ai_cores + 1) * _SCHEDULE_BOUNDARY_BYTES
        return self.schedule_offset + schedule_bytes


# One extern file backs the four index-preprocessing stages, dispatched by the trailing ``stage`` scalar:
# 0 = index-K projection, 1 = index-weights projection, 2 = index-Q RoPE/quantization publish,
# 3 = index-K norm/RoPE/quantization publish.  Tensor slots 2..4 repeat one of the stage's own inputs and
# slot 6 repeats slot 5 for the single-output stages, so one signature covers every call site.
@pl.jit.extern(
    core_type="mixed", aic_source=_indexer_source("projection"),
    aiv_source=_indexer_source("projection"), include_dirs=LI_INCLUDES,
)
def _index_preprocess(
    source: pl.Tensor,
    weight: pl.Tensor,
    aux0: pl.Tensor,
    aux1: pl.Tensor,
    aux2: pl.Tensor,
    output: pl.InOut[pl.Tensor],
    output_scale: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    param: pl.Scalar[pl.INDEX],
    stage: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def index_k_projection(
    source: pl.Tensor, weight: pl.Tensor, output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
):
    """Index K projection: latent ``[M, 512]`` @ ``w_index_k``^T, DeepGEMM BF16 GEMM with direct store."""
    _index_preprocess(source, weight, source, source, source, output, output, num_tokens, 0, 0)


@pl.jit.inline(auto_scope=False)
def index_weights_projection(
    source: pl.Tensor, weight: pl.Tensor, output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
):
    """Index head-weight projection: hidden ``[M, 5120]`` @ ``w_index_score``^T."""
    _index_preprocess(source, weight, source, source, source, output, output, num_tokens, 0, 1)


# Q publication has no Cube work. Keep the shared CCE argument slots but
# dispatch the two 64-element segments of each head on independent AIVs.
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
    with pl.spmd(pl.system.available_aiv_count(), name_hint="index_q_publish"):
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
    fused_cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
):
    """Index-K RMSNorm, BF16 RoPE, group-32 UE8M0 quantization, and page-owned cache publication."""
    _index_preprocess(input, weight, cosine, sine, slots, fused_cache, fused_cache, num_tokens, page_rows, 3)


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
    ke: pl.Tensor,
    metadata: pl.InOut[pl.Tensor],
    num_q_tokens: pl.Scalar[pl.INT32],
    num_kv_tokens: pl.Scalar[pl.INT32],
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
def get_candidate_compact_lens(
    candidate_blocks: pl.Tensor,
    valid_lens: pl.Tensor,
    compact_lens: pl.Out[pl.Tensor],
    block_size: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
) -> pl.Tensor:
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


@pl.jit.extern(core_type="aiv", aiv_source=_indexer_source("map"), include_dirs=LI_INCLUDES)
def convert_kv_index(
    topk_idxs: pl.Tensor,
    context_lens: pl.Tensor,
    block_tables: pl.Tensor,
    physical_idxs: pl.Out[pl.Tensor],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


# DeepInfer adds the request block base before building sparse prefill metadata.
@pl.jit.extern(core_type="aiv", aiv_source=CANDIDATE_BLOCKS, include_dirs=LI_INCLUDES)
def add_candidate_block_base(
    candidate_blocks: pl.Tensor,
    block_base: pl.Tensor,
    absolute_blocks: pl.Out[pl.Tensor],
    block_size: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
) -> pl.Tensor:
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
def score_reindex_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    fused_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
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
):
    tokens = pl.tensor.dim(query, 0)
    candidate_width = pl.tensor.dim(pool_ids, 1) * CANDIDATE_BLOCK_SIZE
    # The workspace has 64 logical ranges and 32 score partitions. Each mixed block synchronizes only
    # its own AIC and two AIVs, so the runtime can dispatch independent blocks in waves on smaller devices.
    with pl.spmd(64, name_hint="sparse_plan") as planned:
        _paged_sparse_prepare(
            pool_ids, lengths, request_ids, table, physical, mapping, stats, range_costs, kv_splits, compact_lens,
            num_tokens, table_stride, pl.const(0, pl.INT32),
        )
    # The dispatcher joins all plan_range results before any AIV builds its compact metadata. This replaces
    # DeepGEMM's CrossCore mode-0 barrier, which cannot be satisfied inside a PyPTO task.
    with pl.spmd(64, name_hint="sparse_prepare", deps=[planned]) as prepared:
        _paged_sparse_prepare(
            pool_ids, lengths, request_ids, table, physical, mapping, stats, range_costs, kv_splits, compact_lens,
            num_tokens, table_stride, pl.const(1, pl.INT32),
        )

    logits = pl.create_tensor([tokens, candidate_width], dtype=pl.BF16)
    with pl.spmd(32, name_hint="sparse_logits", deps=[prepared]) as scored:
        _paged_sparse_score(
            query, query_scale, fused_cache, weights, physical, mapping, kv_splits, compact, logits,
            INDEX_H, candidate_width, 1,
        )
    with pl.spmd(pl.min(tokens, pl.system.available_aiv_count()), name_hint="deep_select_decode", deps=[scored]):
        output = _deep_select_decode(
            logits, compact_lens, pool_ids, table, output, num_tokens, page_rows, table_stride, table_width,
        )
    return output


@pl.jit.inline(auto_scope=False)
def score_dense_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    fused_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    produce_pool: pl.constexpr,
):
    tokens = pl.tensor.dim(query, 0)
    page_stride = page_rows * INDEX_CACHE_BYTES
    width = table_width * page_rows
    logits_width = (width + 255) // 256 * 256
    logits = pl.create_tensor([tokens, logits_width], dtype=pl.BF16)
    if produce_pool:
        # The flat schedule selects the three-output ABI in the shared Decode kernel.
        candidate_metadata = pl.create_tensor([66], dtype=pl.INT32)
        with pl.spmd(1, name_hint="dense_prepare") as prepared:
            _paged_dense_prepare(lengths, request_ids, candidate_metadata, num_tokens)
        block_count = pl.max(1, (width + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE)
        block_width = (block_count + 511) // 512 * 512
        block_scores = pl.create_tensor([tokens, block_width], dtype=pl.BF16)
        valid_blocks = pl.create_tensor([tokens], dtype=pl.INT32)
        with pl.spmd(32, name_hint="dense_candidate_logits", deps=[prepared]) as scored:
            _paged_dense_candidate_score(
                query, query_scale, fused_cache, weights, lengths, table, request_ids, candidate_metadata, logits,
                block_scores, valid_blocks, num_tokens, table_stride, page_stride, page_rows,
            )
        with pl.spmd(pl.system.available_aiv_count(), name_hint="candidate_deep_select", deps=[scored]) as pooled:
            pool_ids = _deep_select(
                block_scores, valid_blocks, valid_blocks, pool_ids,
                CANDIDATE_TOPK_BLOCKS, num_tokens, 0,
            )
    else:
        metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
        with pl.spmd(1, name_hint="dense_prepare") as prepared:
            _paged_dense_prepare(lengths, request_ids, metadata, num_tokens)
        with pl.spmd(32, name_hint="dense_logits", deps=[prepared]) as scored:
            logits = _paged_dense_score(
                query, query_scale, fused_cache, weights, lengths, table, request_ids, metadata, logits,
                num_tokens, table_stride, page_stride, page_rows,
            )
    selected = output
    with pl.spmd(pl.system.available_aiv_count(), name_hint="dense_deep_select", deps=[scored]) as selected_task:
        selected = _deep_select(logits, lengths, lengths, selected, INDEX_TOPK, num_tokens, 0)
    with pl.spmd(pl.system.available_aiv_count(), name_hint="dense_convert_kv_index", deps=[selected_task]):
        output = convert_kv_index(
            selected, lengths, table, output, page_rows, table_stride, num_tokens,
        )
    return output, pool_ids


@pl.jit.inline(auto_scope=False)
def score_reindex_reuse_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    fused_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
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
):
    tokens = pl.tensor.dim(query, 0)
    candidate_width = pl.tensor.dim(pool_ids, 1) * CANDIDATE_BLOCK_SIZE
    logits = pl.create_tensor([tokens, candidate_width], dtype=pl.BF16)
    with pl.spmd(32, name_hint="sparse_reuse_logits") as scored:
        _paged_sparse_score(
            query, query_scale, fused_cache, weights, physical, mapping, kv_splits, compact, logits,
            INDEX_H, candidate_width, 0,
        )
    with pl.spmd(pl.min(tokens, pl.system.available_aiv_count()), name_hint="deep_select_decode", deps=[scored]):
        output = _deep_select_decode(
            logits, compact_lens, pool_ids, table, output, num_tokens, page_rows, table_stride, table_width,
        )
    return output


@pl.jit.inline(auto_scope=False)
def load_prefill_kv_native(
    main_slots: pl.Tensor,
    fused_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    page_rows: pl.Scalar[pl.INDEX],
    sparse: pl.constexpr,
):
    """Gather KV and publish SF as contiguous pairs for sparse or pair planes for dense."""
    total_k = pl.tensor.dim(main_slots, 0)
    kv = pl.create_tensor([total_k, 64], dtype=pl.UINT8)
    if sparse:
        kv_sf = pl.create_tensor([total_k, 4], dtype=pl.UINT8)
    else:
        kv_sf = pl.create_tensor([2 * total_k, 2], dtype=pl.UINT8)
    # Reindex maps an all-fit pool directly, so neither KV nor its scales are consumed.
    loaded = pl.system.task_invalid()
    if not sparse or total_k > INDEX_TOPK:
        with pl.spmd(1, name_hint="prefill_load_fused", sync_start=True) as gathered:
            _prefill_load_fused(main_slots, fused_cache, kv, kv_sf, total_k, page_rows)
        loaded = gathered
    # ``loaded`` orders the CP scratch reuse after the fused cache publication (it reads every published page).
    return kv, kv_sf, loaded


@pl.jit.inline(auto_scope=False)
def prefill_sparse_metadata_bytes(
    tokens: pl.Scalar[pl.INDEX], max_blocks: pl.Scalar[pl.INDEX], num_tokens: pl.Scalar[pl.INT32],
):
    """Byte size of the sparse schedule metadata buffer for one query chunk (same layout as the prepare)."""
    split_count = tokens * ((max_blocks + 63) // 64)
    physical_offset = (kMetadataAlignmentBytes + tokens * 8 + 511) // 512 * 512
    outputs_offset = (physical_offset + tokens * max_blocks * 4 + 511) // 512 * 512
    schedule_offset = (outputs_offset + split_count * 48 + 511) // 512 * 512
    ai_cores = pl.min(32, num_tokens)
    return schedule_offset + (ai_cores + 1) * 8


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
    logits, scored = _prefill_dense_logits(query, query_scale, weights, kv, kv_sf, ks, ke, num_tokens, num_kv_tokens)
    # Yielding a fresh tensor (not only the task id) keeps the frontend from pre-initialising the task-id variable,
    # which would violate SSA inside the callers' query-chunk loops.
    with pl.spmd(pl.system.available_aiv_count(), name_hint="prefill_dense_select", deps=[scored]) as selected:
        selected_output = _deep_select(logits, klen, ks, output, INDEX_TOPK, num_tokens, 1)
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
    logits, scored = _prefill_dense_logits(query, query_scale, weights, kv, kv_sf, ks, ke, num_tokens, num_kv_tokens)
    # Block scores cover every block the KV range touches, including a partial
    # trailing block. Flooring the block count to zero (num_kv_tokens < block
    # size) left an empty score buffer that the block-max/select kernels then
    # read and wrote out of bounds, so round the count up instead and keep at
    # least one padded block.
    block_count = pl.max(1, (num_kv_tokens + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE)
    block_width = (block_count + 511) // 512 * 512
    block_scores = pl.create_tensor([num_tokens, block_width], dtype=pl.BF16)
    valid_blocks = pl.create_tensor([num_tokens], dtype=pl.INT32)
    with pl.spmd(pl.system.available_aiv_count(), name_hint="prefill_block_max", deps=[scored]) as blocked:
        candidate_block_max(
            logits, klen, block_scores, valid_blocks, CANDIDATE_BLOCK_SIZE, num_tokens,
        )
    with pl.spmd(pl.system.available_aiv_count(), name_hint="prefill_candidate_select", deps=[blocked]) as pooled:
        pool_ids = _deep_select(
            block_scores, valid_blocks, valid_blocks, pool_ids,
            CANDIDATE_TOPK_BLOCKS, num_tokens, 0,
        )
    # Yielding a fresh tensor (not only the task id) keeps the frontend from pre-initialising the task-id variable,
    # which would violate SSA inside the callers' query-chunk loops.
    with pl.spmd(pl.system.available_aiv_count(), name_hint="prefill_dense_select", deps=[scored, pooled]) as selected:
        selected_output = _deep_select(logits, klen, ks, output, INDEX_TOPK, num_tokens, 1)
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
    # The dense kernel writes logits at columns [0, ke - ks); the widest row is bounded by the gathered KV.
    logits_width = (num_kv_tokens + 255) // 256 * 256
    logits = pl.create_tensor([tokens, logits_width], dtype=pl.BF16)
    with pl.spmd(32, name_hint="prefill_dense_logits") as scored:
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
    prepare: pl.Scalar[pl.INT32],
):
    """Sparse BF16 logits over the compact candidate KV, TopK, then restore with ``+ ks``.

    Returns the restore task id; ``output`` is written in place.
    """
    # Row count comes from num_tokens: a fresh tensor.dim symbol would not be provably equal to the caller's.
    tokens = num_tokens
    max_blocks = pl.tensor.dim(pool_ids, 1)
    metadata_cores = pl.min((num_tokens + 3) // 4, pl.system.available_aiv_count())
    schedule_cores = pl.min(metadata_cores, (num_tokens + 511) // 512)
    ai_cores = pl.min(32, num_tokens)
    physical_offset = (kMetadataAlignmentBytes + tokens * 8 + 511) // 512 * 512
    outputs_offset = (physical_offset + tokens * max_blocks * 4 + 511) // 512 * 512
    split_count = tokens * ((max_blocks + 63) // 64)
    schedule_offset = (outputs_offset + split_count * 48 + 511) // 512 * 512
    metadata_ready = pl.system.task_invalid()
    compacted = pl.system.task_invalid()
    if prepare != 0:
        with pl.spmd(pl.system.available_aiv_count(), name_hint="prefill_absolute_blocks") as absolute_ready:
            absolute_blocks = add_candidate_block_base(
                pool_ids, ks, absolute_blocks, CANDIDATE_BLOCK_SIZE, num_tokens,
            )
        with pl.spmd(pl.system.available_aiv_count(), name_hint="prefill_compact_lens", deps=[absolute_ready]) as compacted:
            compact_lens = get_candidate_compact_lens(
                pool_ids, klen, compact_lens, CANDIDATE_BLOCK_SIZE, num_tokens,
            )
        with pl.spmd(metadata_cores, name_hint="prefill_sparse_produce", deps=[compacted]) as produced:
            _prefill_sparse_prepare(
                absolute_blocks, ks, ke, metadata, num_tokens, num_kv_tokens, max_blocks,
                physical_offset, outputs_offset, schedule_offset, metadata_cores, schedule_cores, ai_cores, 0,
            )
        with pl.spmd(schedule_cores, name_hint="prefill_sparse_schedule", deps=[produced]) as scheduled:
            _prefill_sparse_prepare(
                absolute_blocks, ks, ke, metadata, num_tokens, num_kv_tokens, max_blocks,
                physical_offset, outputs_offset, schedule_offset, metadata_cores, schedule_cores, ai_cores, 1,
            )
        metadata_ready = scheduled
    logits = pl.create_tensor([tokens, CANDIDATE_TOKENS], dtype=pl.BF16)
    with pl.spmd(ai_cores, name_hint="prefill_sparse_logits", deps=[metadata_ready]) as scored:
        logits = _prefill_sparse_score(query, query_scale, kv, kv_sf, weights, metadata, logits, num_kv_tokens)
    with pl.spmd(pl.system.available_aiv_count(), name_hint="prefill_sparse_select", deps=[scored, compacted]) as selected:
        output = _deep_select(logits, compact_lens, compact_lens, output, INDEX_TOPK, num_tokens, 0)
    with pl.spmd(pl.system.available_aiv_count(), name_hint="prefill_restore", deps=[selected]) as restored:
        restored_output = restore_candidate_indices(
            output, pool_ids, ks, output, 1, CANDIDATE_BLOCK_SIZE, num_tokens,
        )
    # The output is written in place; only the task id is returned.
    return restored


__all__ = [
    "add_candidate_block_base",
    "candidate_block_max",
    "convert_kv_index",
    "get_candidate_compact_lens",
    "map_short_prefill",
    "restore_candidate_indices",
    "index_k_projection",
    "index_weights_projection",
    "index_q_postprocess",
    "index_k_publish",
    "PagedSparseLayout",
    "PrefillSparseLayout",
    "load_prefill_kv_native",
    "prefill_sparse_metadata_bytes",
    "score_prefill_dense_native",
    "score_prefill_dense_pool_native",
    "score_prefill_sparse_native",
    "make_paged_sparse_workspace",
    "score_dense_native",
    "score_reindex_native",
    "score_reindex_reuse_native",
    "_paged_sparse_prepare",
    "_paged_sparse_score",
    "_paged_dense_prepare",
    "_paged_dense_score",
    "_prefill_dense_score",
    "_prefill_sparse_prepare",
    "_prefill_sparse_score",
    "_prefill_load_fused",
    "_deep_select",
]
