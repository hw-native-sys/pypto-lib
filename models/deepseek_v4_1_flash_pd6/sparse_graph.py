# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path
import pypto.language as pl
from config import B_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN, TABLE_DYN, T_DYN
from decode_indexer import prepare_score_metadata, publish_index_rows
from full_index import select_qli
from lightning_indexer import (
    LI_INCLUDES, WORKERS, REINDEX_FIRST, REINDEX_REUSE, REINDEX_SELECT,
    _sparse_reindex_score_reuse, _deepseek_reindex_select,
    alloc_sparse_reindex_plan, prepare_sparse_reindex_plan,
)

FIRST = Path(__file__).parent / "kernels" / "first.cpp"
NATIVE = pl.dynamic("NATIVE")
@pl.jit.extern(core_type="mixed", aic_source=FIRST, aiv_source=FIRST,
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
    raw: pl.Tensor,
    lookup: pl.Tensor,
    compact: pl.Out[pl.Tensor],
    logits: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT64],
    mode: pl.Scalar[pl.INT64],
) -> None:
    ...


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
    raw: pl.Tensor,
    lookup: pl.Tensor,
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
                phys_starts, mapping, kv_splits, raw, lookup, compact, logits, active_rows, REINDEX_FIRST,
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


@pl.jit
def sparse_verify(
    query: pl.Tensor[[T_DYN, 2048], pl.UINT8],
    query_scale: pl.Tensor[[T_DYN, 128], pl.FP8E8M0],
    raw_weights: pl.Tensor[[T_DYN, 32], pl.BF16],
    source: pl.Tensor[[T_DYN, 128], pl.BF16],
    gamma: pl.Tensor[[128], pl.BF16],
    cosine: pl.Tensor[[T_DYN, 32], pl.FP32],
    sine: pl.Tensor[[T_DYN, 32], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    raw: pl.Tensor[[NATIVE, 58368], pl.UINT8],
    history: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    complete: pl.Tensor[[B_DYN], pl.INT32],
    lookup: pl.Tensor[[INDEX_BLOCKS_DYN], pl.INT32],
    key: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, 64], pl.UINT8]],
    key_scale: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, 4], pl.FP8E8M0]],
    physical: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
    pool_ids: pl.Out[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    pool_counts: pl.Out[pl.Tensor[[T_DYN], pl.INT32]],
    out: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
    reused: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Publish private keys, select over mixed history and query the compacted pages again."""
    query.bind_dynamic(0, T_DYN)
    key.bind_dynamic(0, INDEX_BLOCKS_DYN)
    raw.bind_dynamic(0, NATIVE)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    pool_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    tokens = pl.tensor.dim(query, 0)
    cap = pl.tensor.dim(pool_ids, 1)
    bucket = pl.cast(num_tokens, pl.UINT64) * pl.cast(1315423911, pl.UINT64) + pl.cast(tokens, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(table, 1), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(cap, pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    metadata = prepare_score_metadata(request_ids, lengths, num_tokens)
    publish_index_rows(source, gamma, cosine, sine, slots, key, key_scale, num_tokens)
    select_qli(
        query, query_scale, raw_weights, key, key_scale, table, request_ids, lengths, metadata,
        raw, history, complete, physical, pool_ids, pool_counts, num_tokens, True, True,
    )
    clean, sizes, phys, mapping, splits, compact = alloc_sparse_reindex_plan(tokens, cap)
    prepare_sparse_reindex_plan(
        pool_ids, pool_counts, lengths, request_ids, table, key, clean, sizes, phys, mapping, splits, num_tokens,
    )
    score_sparse_reindex(query, query_scale, raw_weights, key, key_scale, table, request_ids, lengths, clean, sizes,
                         phys, mapping, splits, raw, lookup, compact, out, num_tokens, True)
    score_sparse_reindex(query, query_scale, raw_weights, key, key_scale, table, request_ids, lengths, clean, sizes,
                         phys, mapping, splits, raw, lookup, compact, reused, num_tokens, False)


def build_native_index_specs():
    """Put exactly 512 positive keys across borrowed history and a partially written private page."""
    import torch
    from decode_indexer import index_pool_block_capacity
    from golden import ScalarSpec, TensorSpec

    tokens, pages, rows = 6, 6, 128
    # Logical pages 0 and 1 use native pages 2 and 1. Their private copies are deliberately stale.
    table = torch.tensor([[4, 2, 3, 0, 5, 1]], dtype=torch.int32)
    history = torch.tensor([[2, 1, 0, 0, 0, 0]], dtype=torch.int32)
    lookup = torch.zeros(pages, dtype=torch.int32)
    lookup[table[0, :2].long()] = history[0, :2]
    raw = torch.zeros(3, 58368, dtype=torch.uint8)
    raw[2, rows * 320:rows * 384] = 0x22
    raw[1:, rows * 384:rows * 388] = 127
    key = torch.zeros(pages, rows, 1, 64, dtype=torch.uint8)
    key[[3, 0, 2]] = 0x22
    key[1, :-tokens] = 0x22
    scale = torch.full((pages, rows, 1, 4), 127, dtype=torch.uint8)
    scale[1, -tokens:] = 120
    values = {
        "query": torch.full((tokens, 2048), 0x22, dtype=torch.uint8),
        "query_scale": torch.full((tokens, 128), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        "raw_weights": torch.ones(tokens, 32, dtype=torch.bfloat16),
        "source": torch.ones(tokens, 128, dtype=torch.bfloat16),
        "gamma": torch.ones(128, dtype=torch.bfloat16),
        "cosine": torch.ones(tokens, 32), "sine": torch.zeros(tokens, 32),
        "slots": torch.arange(2 * rows - tokens, 2 * rows),
        "table": table,
        "request_ids": torch.zeros(tokens, dtype=torch.int32),
        "lengths": torch.full((tokens,), pages * rows, dtype=torch.int32),
        "raw": raw, "history": history, "complete": torch.tensor([2], dtype=torch.int32), "lookup": lookup,
        "key": key, "key_scale": scale.view(torch.float8_e8m0fnu),
    }
    specs = [TensorSpec(name, list(value.shape), value.dtype, init_value=value) for name, value in values.items()]
    for name in ("physical", "pool_ids", "pool_counts", "out", "reused"):
        width = index_pool_block_capacity(pages * rows) if name == "pool_ids" else 512
        specs.append(TensorSpec(name, [tokens] if name == "pool_counts" else [tokens, width], torch.int32))
    specs.append(ScalarSpec("num_tokens", torch.int32, tokens, compile_runtime=True))
    return specs


def golden_native_index(tensors):
    """Compare both native address paths against one independent logical page view."""
    from decode_indexer import golden_qli
    from quant import _publish_quantized_cache, quantize_mxfp4_cache

    # Unit rows stay at one after BF16 RMS normalization and identity RoPE.
    key, scale = _publish_quantized_cache(
        tensors["key"], tensors["key_scale"], tensors["source"], tensors["slots"],
        lambda value: quantize_mxfp4_cache(value, 32, "e8m0", round_to_even=True),
    )
    tensors["key"].copy_(key)
    tensors["key_scale"].copy_(scale)
    # The original borrowed keys were positive on logical page zero and zero on page one.
    dense = key.clone()
    dense[4].fill_(0x22)
    dense[2].zero_()
    golden_qli(dict(tensors, key=dense), candidates=True, sorted_index=True)
    tensors["out"].copy_(tensors["physical"])
    tensors["reused"].copy_(tensors["physical"])
