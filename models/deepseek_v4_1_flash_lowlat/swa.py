# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Batch-one SWA over a shared paged union and a per-query sliding causal mask."""

import math

import pypto.language as pl
import torch
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import HEAD_DIM, WINDOW
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS

UNION_TILE = 160
Q_TILE = 16
KEY_TILE = 32
WINDOW_PARTS = UNION_TILE // KEY_TILE
STATS_TILE = 16


@pl.jit.extern(core_type="mixed", aic_source=KERNELS / "decode_attend.cpp", aiv_source=KERNELS / "decode_attend.cpp",
               include_dirs=(pto_isa_include_dir(),))
def _attend(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor,
    union: pl.Tensor, remap: pl.Tensor, count: pl.Tensor, numerator: pl.Out[pl.Tensor], stats: pl.Out[pl.Tensor],
    cosine: pl.Tensor, sine: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], heads: pl.Scalar[pl.INDEX], padded_heads: pl.Scalar[pl.INDEX],
    parts: pl.Scalar[pl.INDEX], capacity: pl.Scalar[pl.INDEX], layout: pl.Scalar[pl.INDEX],
    rotary: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return numerator, stats


@pl.jit.inline(auto_scope=False)
def attend_into(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor,
    union: pl.Tensor, remap: pl.Tensor, count: pl.Tensor,
    rows: pl.constexpr, heads: pl.constexpr, padded_heads: pl.Scalar[pl.INDEX], parts: pl.constexpr,
    capacity: pl.Scalar[pl.INDEX], layout: pl.Scalar[pl.INDEX], query_ready: pl.Scalar[pl.TASK_ID],
    slots_ready: pl.Scalar[pl.TASK_ID], cache_ready: pl.Scalar[pl.TASK_ID],
    cosine: pl.Tensor, sine: pl.Tensor, rotary: pl.constexpr,
    numerator: pl.Tensor, stats: pl.Tensor,
):
    workers = pl.min(rows * parts * (padded_heads // Q_TILE), pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="decode_attend", deps=[query_ready, slots_ready, cache_ready],
                 allow_early_resolve=True) as ready:
        numerator, stats = _attend(query, cache, slots, keys, positions, union, remap, count, numerator, stats,
                                    cosine, sine, rows, heads, padded_heads, parts, capacity, layout, rotary)
    return numerator, stats, ready


@pl.jit.inline(auto_scope=False)
def attend_partials(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor,
    union: pl.Tensor, remap: pl.Tensor, count: pl.Tensor,
    rows: pl.constexpr, heads: pl.constexpr, padded_heads: pl.Scalar[pl.INDEX], parts: pl.constexpr,
    capacity: pl.Scalar[pl.INDEX], layout: pl.Scalar[pl.INDEX], query_ready: pl.Scalar[pl.TASK_ID],
    slots_ready: pl.Scalar[pl.TASK_ID], cache_ready: pl.Scalar[pl.TASK_ID],
    cosine: pl.Tensor, sine: pl.Tensor, rotary: pl.constexpr,
):
    numerator = pl.create_tensor([rows * parts * padded_heads, HEAD_DIM], dtype=pl.FP32)
    stats = pl.create_tensor([rows * parts * padded_heads, STATS_TILE], dtype=pl.FP32)
    return attend_into(query, cache, slots, keys, positions, union, remap, count,
                       rows, heads, padded_heads, parts, capacity, layout, query_ready, slots_ready, cache_ready,
                       cosine, sine, rotary, numerator, stats)


@pl.jit.inline(auto_scope=False)
def window_partials(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, key_positions: pl.Tensor,
    query_positions: pl.Tensor, rows: pl.constexpr, heads: pl.constexpr, cache_rows: pl.constexpr,
    query_ready: pl.Scalar[pl.TASK_ID], published: pl.Scalar[pl.TASK_ID],
    full_block: pl.constexpr,
    cosine: pl.Tensor, sine: pl.Tensor, rotary: pl.constexpr,
):
    padded_heads = (heads + Q_TILE - 1) // Q_TILE * Q_TILE
    layout = 0
    if full_block:
        layout = 1
    start = pl.system.task_invalid()
    return attend_partials(query, cache, slots, key_positions, query_positions, query, slots, slots,
                           rows, heads, padded_heads, WINDOW_PARTS, cache_rows, layout,
                           query_ready, start, published, cosine, sine, rotary)


@pl.jit.extern(core_type="mixed", aic_source=KERNELS / "decode_attend_dual.cpp",
               aiv_source=KERNELS / "decode_attend_dual.cpp", include_dirs=(pto_isa_include_dir(),))
def _attend_dual(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor,
    compressed: pl.Tensor, top: pl.Tensor, window: pl.Out[pl.Tensor], window_stats: pl.Out[pl.Tensor],
    sparse: pl.Out[pl.Tensor], sparse_stats: pl.Out[pl.Tensor], cos: pl.Tensor, sin: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], heads: pl.Scalar[pl.INDEX], padded: pl.Scalar[pl.INDEX],
    capacity: pl.Scalar[pl.INDEX], compressed_capacity: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor]:
    return window, window_stats, sparse, sparse_stats


@pl.jit.inline(auto_scope=False)
def dual_partials(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor,
    compressed: pl.Tensor, top: pl.Tensor, window: pl.Tensor, window_stats: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, rows: pl.constexpr, heads: pl.constexpr, padded: pl.constexpr,
    capacity: pl.constexpr, compressed_parts: pl.constexpr,
    q_ready: pl.Scalar[pl.TASK_ID], window_ready: pl.Scalar[pl.TASK_ID],
    top_ready: pl.Scalar[pl.TASK_ID], cache_ready: pl.Scalar[pl.TASK_ID],
):
    sparse = pl.create_tensor([rows * compressed_parts * padded, HEAD_DIM], dtype=pl.FP32)
    sparse_stats = pl.create_tensor([rows * compressed_parts * padded, STATS_TILE], dtype=pl.FP32)
    compressed_capacity = pl.tensor.dim(compressed, 0)
    tiles = rows * (WINDOW_PARTS + compressed_parts) * (padded // Q_TILE)
    workers = pl.min(tiles, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="decode_attend_dual", deps=[q_ready, window_ready, top_ready, cache_ready],
                 allow_early_resolve=True) as ready:
        window, window_stats, sparse, sparse_stats = _attend_dual(
            query, cache, slots, keys, positions, compressed, top, window, window_stats,
            sparse, sparse_stats, cos, sin, rows, heads, padded, capacity, compressed_capacity)
    return window, window_stats, sparse, sparse_stats, ready


@pl.jit.extern(core_type="aiv", source=KERNELS / "swa_merge.cpp", include_dirs=(pto_isa_include_dir(),))
def _merge_attention(
    numerator: pl.Tensor, stats: pl.Tensor, compressed: pl.Tensor, compressed_stats: pl.Tensor,
    sink: pl.Tensor, output: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INDEX], heads: pl.Scalar[pl.INDEX],
    padded: pl.Scalar[pl.INDEX], parts: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return output


@pl.jit.extern(core_type="aiv", source=KERNELS / "swa_merge_o_quant.cpp", include_dirs=(pto_isa_include_dir(),))
def _merge_attention_quant(
    numerator: pl.Tensor, stats: pl.Tensor, compressed: pl.Tensor, compressed_stats: pl.Tensor,
    sink: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, active: pl.Tensor,
    data: pl.Out[pl.Tensor], codes: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], heads: pl.Scalar[pl.INDEX], padded: pl.Scalar[pl.INDEX],
    parts: pl.Scalar[pl.INDEX], group_width: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return data, codes


@pl.jit.inline(auto_scope=False)
def merge_attention_quant(
    numerator: pl.Tensor, stats: pl.Tensor, compressed: pl.Tensor, compressed_stats: pl.Tensor,
    sink: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, active: pl.Tensor, data: pl.Tensor, codes: pl.Tensor,
    heads: pl.constexpr, rows: pl.constexpr, parts: pl.constexpr, group_width: pl.constexpr,
    window_ready: pl.Scalar[pl.TASK_ID], compressed_ready: pl.Scalar[pl.TASK_ID],
):
    """Merge partitions and encode the inverse-rotated heads for O-A."""
    padded = (heads + Q_TILE - 1) // Q_TILE * Q_TILE
    workers = pl.min(2 * M_TILE * heads, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="swa_merge_chunks_quant", deps=[window_ready, compressed_ready],
                 allow_early_resolve=True) as ready:
        data, codes = _merge_attention_quant(numerator, stats, compressed, compressed_stats, sink, cos, sin,
                                             active, data, codes, rows, heads, padded, parts, group_width)
    return data, codes, ready


@pl.jit.inline(auto_scope=False)
def merge_attention(
    numerator: pl.Tensor, stats: pl.Tensor, compressed: pl.Tensor, compressed_stats: pl.Tensor,
    sink: pl.Tensor, output: pl.Tensor, heads: pl.constexpr, rows: pl.constexpr,
    parts: pl.constexpr, window_ready: pl.Scalar[pl.TASK_ID], compressed_ready: pl.Scalar[pl.TASK_ID],
):
    padded_heads = (heads + Q_TILE - 1) // Q_TILE * Q_TILE
    workers = pl.min(rows * heads, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="swa_merge_chunks", deps=[window_ready, compressed_ready],
                 allow_early_resolve=True) as done:
        output = _merge_attention(numerator, stats, compressed, compressed_stats, sink, output,
                                  rows, heads, padded_heads, parts)
    return output, done


@pl.jit.inline(auto_scope=False)
def swa(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, key_positions: pl.Tensor,
    query_positions: pl.Tensor, sink: pl.Tensor, output: pl.Tensor,
    rows: pl.constexpr, heads: pl.constexpr, packed_q: pl.constexpr, cache_rows: pl.constexpr,
    query_ready: pl.Scalar[pl.TASK_ID], published: pl.Scalar[pl.TASK_ID],
    full_block: pl.constexpr = False,
):
    num, stats, ready = window_partials(query, cache, slots, key_positions, query_positions, rows, heads,
                                        cache_rows, query_ready, published, full_block, query, query, False)
    start = pl.system.task_invalid()
    return merge_attention(num, stats, num, stats, sink, output, heads, rows, 0, ready, start)



def golden_swa(query, kv, query_positions, key_positions, slots, sink):
    """Compute the union result with a separate sink for each head."""
    q = query.float()
    values = kv.float()
    scores = torch.einsum("shd,kd->shk", q, values) / math.sqrt(query.shape[-1])
    valid = (key_positions <= query_positions[:, None]) & (key_positions > query_positions[:, None] - WINDOW)
    valid = valid & (slots >= 0)
    scores = scores.masked_fill(~valid[:, None], -torch.inf)
    extras = sink.float().expand(query.shape[0], -1).unsqueeze(-1)
    probs = torch.cat((scores, extras), dim=-1).softmax(dim=-1)[..., :-1].bfloat16().float()
    return (probs @ values).bfloat16()
