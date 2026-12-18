# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Gather sparse attention over packed FP8/FP4 caches with an attention sink."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from .config import (
    FLASH as M,
)
from .config import (
    LOCAL_H,
)

# model config
HEAD_DIM = M.head_dim
WINDOW_KEYS = M.sliding_window

MAX_SPLIT_PARTS = 8
SPARSE_PARTIAL_STRIDE = 64 * (HEAD_DIM + 2)
COMPACT_PARTIAL_HEADS = ((LOCAL_H + 7) // 8) * 8
SPARSE_COMPACT_STAT_OFFSET = COMPACT_PARTIAL_HEADS * HEAD_DIM
SPARSE_COMPACT_PARTIAL_STRIDE = SPARSE_COMPACT_STAT_OFFSET + 128


@pl.jit.extern(core_type="mixed", aic_source=Path(__file__).parent / "kernels" / "sparse_gather_vf.cpp",
               aiv_source=Path(__file__).parent / "kernels" / "sparse_gather_vf.cpp",
               include_dirs=(pto_isa_include_dir(),), dual_aiv_dispatch=True)
def _gather_sparse_vf_rows(
    query: pl.Tensor,
    sink: pl.Tensor,
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    output: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    heads: pl.Scalar[pl.INT32],
    window_keys: pl.Scalar[pl.INT32],
    compressed_keys: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    cache_mode: pl.constexpr,
):
    """Stream cache rows through L1 with sink-aware sparse attention.

    Scalar gather indices use refreshed GM cache lines; vector masks use
    the asynchronous index copy in UB.
    """
    ...


_SPLIT_SOURCE = Path(__file__).parent / "kernels" / (
    "sparse_gather_tp8.cpp" if LOCAL_H == 8 else "sparse_gather_vf.cpp"
)


@pl.jit.extern(core_type="mixed", aic_source=_SPLIT_SOURCE, aiv_source=_SPLIT_SOURCE,
               include_dirs=(pto_isa_include_dir(),), dual_aiv_dispatch=True)
def _gather_split_rows(
    query: pl.Tensor,
    sink: pl.Tensor,
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    partials: pl.InOut[pl.Tensor],
    output: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    heads: pl.Scalar[pl.INT32],
    window_keys: pl.Scalar[pl.INT32],
    compressed_keys: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    cache_mode: pl.constexpr,
):
    """Write one partial per worker for the fused inverse RoPE and output projection."""
    ...


@pl.jit.inline(auto_scope=False)
def gather_sparse_attention(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    compressed_keys: pl.constexpr,
):
    parts = (WINDOW_KEYS + compressed_keys) // 128
    clusters = pl.system.available_cluster_count()
    full_split = pl.cast(0, pl.INT32)
    if compressed_keys > 0 and 2 <= parts and parts <= MAX_SPLIT_PARTS:
        if num_tokens > 0 and num_tokens * parts <= clusters:
            full_split = pl.cast(1, pl.INT32)

    attended = pl.system.task_invalid()
    if full_split != 0:
        workers = pl.max(1, num_tokens * parts)
        ready_offset = workers * SPARSE_PARTIAL_STRIDE
        partials_size = ready_offset + 2 * workers
        partials = pl.create_tensor([partials_size], dtype=pl.FP32)
        flat_partials = pl.reshape(partials, [1, partials_size])
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="sparse_gather_reset", allow_early_resolve=True) as reset:
            flags = pl.tile.full([1, 64], dtype=pl.FP32, value=0.0)
            flags = pl.tile.set_validshape(flags, 1, 2 * workers)
            pl.store(flags, [0, ready_offset], flat_partials)
        with pl.spmd(workers, name_hint="sparse_gather_vf", sync_start=True,
                     allow_early_resolve=True, deps=[reset]) as split_attended:
            _gather_sparse_vf_rows(
                query, sink, window, compressed, window_indices, compressed_indices, partials,
                output, num_tokens, LOCAL_H, WINDOW_KEYS, compressed_keys, pl.cast(3, pl.INT32),
                cache_mode=compressed_keys,
            )
        attended = split_attended
    else:
        workers = pl.max(1, pl.min(num_tokens, clusters))
        scratch = pl.create_tensor([SPARSE_PARTIAL_STRIDE + 64], dtype=pl.FP32)
        with pl.spmd(workers, name_hint="sparse_gather_vf", allow_early_resolve=True) as whole_attended:
            _gather_sparse_vf_rows(
                query, sink, window, compressed, window_indices, compressed_indices, scratch,
                output, num_tokens, LOCAL_H, WINDOW_KEYS, compressed_keys, pl.cast(0, pl.INT32),
                cache_mode=compressed_keys,
            )
        attended = whole_attended
    return attended


@pl.jit.inline(auto_scope=False)
def gather_sparse_attention_partials(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    compressed_keys: pl.constexpr,
):
    """Return partition statistics for fused projection, or write whole-token attention."""
    parts = (WINDOW_KEYS + compressed_keys) // 128
    clusters = pl.system.available_cluster_count()
    use_split = pl.cast(0, pl.INT32)
    if compressed_keys > 0 and 2 <= parts and parts <= MAX_SPLIT_PARTS:
        if num_tokens > 0 and num_tokens * parts <= clusters:
            use_split = pl.cast(1, pl.INT32)
    partials_rows = pl.max(1, pl.min(clusters, num_tokens * parts))
    partials = pl.create_tensor([partials_rows, SPARSE_COMPACT_PARTIAL_STRIDE], dtype=pl.FP32)
    if use_split != 0:
        workers = pl.max(1, num_tokens * parts)
        with pl.spmd(workers, name_hint="sparse_gather_vf", allow_early_resolve=True):
            _gather_split_rows(
                query, sink, window, compressed, window_indices, compressed_indices, partials,
                output, num_tokens, LOCAL_H, WINDOW_KEYS, compressed_keys, pl.cast(4, pl.INT32),
                cache_mode=compressed_keys,
            )
    else:
        workers = pl.max(1, pl.min(num_tokens, clusters))
        with pl.spmd(workers, name_hint="sparse_gather_vf", allow_early_resolve=True):
            _gather_sparse_vf_rows(
                query, sink, window, compressed, window_indices, compressed_indices, partials,
                output, num_tokens, LOCAL_H, WINDOW_KEYS, compressed_keys, pl.cast(0, pl.INT32),
                cache_mode=compressed_keys,
            )
    return use_split, partials
