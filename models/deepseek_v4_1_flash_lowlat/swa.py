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
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS

UNION_TILE = 160
Q_TILE = 16
PV_TILE = HEAD_DIM
KEY_TILE = 32
WINDOW_PARTS = UNION_TILE // KEY_TILE
STATS_TILE = 16


@pl.jit.extern(core_type="mixed", aic_source=KERNELS / "decode_attend.cpp", aiv_source=KERNELS / "decode_attend.cpp",
               include_dirs=(pto_isa_include_dir(),))
def _attend(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor,
    union: pl.Tensor, remap: pl.Tensor, count: pl.Tensor, numerator: pl.Out[pl.Tensor], stats: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], heads: pl.Scalar[pl.INDEX], padded_heads: pl.Scalar[pl.INDEX],
    parts: pl.Scalar[pl.INDEX], capacity: pl.Scalar[pl.INDEX], layout: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return numerator, stats


@pl.jit.inline(auto_scope=False)
def attend_partials(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor,
    union: pl.Tensor, remap: pl.Tensor, count: pl.Tensor,
    rows: pl.constexpr, heads: pl.constexpr, padded_heads: pl.Scalar[pl.INDEX], parts: pl.constexpr,
    capacity: pl.Scalar[pl.INDEX], layout: pl.Scalar[pl.INDEX], query_ready: pl.Scalar[pl.TASK_ID],
    slots_ready: pl.Scalar[pl.TASK_ID], cache_ready: pl.Scalar[pl.TASK_ID],
):
    numerator = pl.create_tensor([rows * parts * padded_heads, HEAD_DIM], dtype=pl.FP32)
    stats = pl.create_tensor([rows * parts * padded_heads, STATS_TILE], dtype=pl.FP32)
    workers = pl.min(rows * parts * (padded_heads // Q_TILE), pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="decode_attend", deps=[query_ready, slots_ready, cache_ready]) as ready:
        numerator, stats = _attend(query, cache, slots, keys, positions, union, remap, count, numerator, stats,
                                    rows, heads, padded_heads, parts, capacity, layout)
    return numerator, stats, ready


@pl.jit.inline(auto_scope=False)
def window_partials(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, key_positions: pl.Tensor,
    query_positions: pl.Tensor, rows: pl.constexpr, heads: pl.constexpr, cache_rows: pl.constexpr,
    query_ready: pl.Scalar[pl.TASK_ID], published: pl.Scalar[pl.TASK_ID],
    full_block: pl.constexpr,
):
    padded_heads = (heads + Q_TILE - 1) // Q_TILE * Q_TILE
    layout = 0
    if full_block:
        layout = 1
    start = pl.system.task_invalid()
    return attend_partials(query, cache, slots, key_positions, query_positions, query, slots, slots,
                           rows, heads, padded_heads, WINDOW_PARTS, cache_rows, layout,
                           query_ready, start, published)


@pl.jit.inline(auto_scope=False)
def merge_attention(
    numerator: pl.Tensor, stats: pl.Tensor, compressed: pl.Tensor, compressed_stats: pl.Tensor,
    sink: pl.Tensor, output: pl.Tensor, heads: pl.constexpr, rows: pl.constexpr,
    parts: pl.constexpr, window_ready: pl.Scalar[pl.TASK_ID], compressed_ready: pl.Scalar[pl.TASK_ID],
):
    out = pl.reshape(output[0:rows, :], [rows * heads, HEAD_DIM])
    padded_heads = (heads + Q_TILE - 1) // Q_TILE * Q_TILE
    chunks = UNION_TILE // KEY_TILE
    merge_items = rows * heads * (HEAD_DIM // PV_TILE)
    merge_workers = pl.min(merge_items, 2 * pl.system.available_cluster_count())
    with pl.spmd(merge_workers, name_hint="swa_merge_chunks", deps=[window_ready, compressed_ready]) as done:
        for item in pl.range(pl.tile.get_block_idx(), merge_items, merge_workers):
            row = item // (HEAD_DIM // PV_TILE)
            col = item % (HEAD_DIM // PV_TILE) * PV_TILE
            token = row // heads
            head = row % heads
            sink_score = pl.read(sink, [0, head])
            common_max = sink_score
            for part in pl.range(chunks):
                source = (token * chunks + part) * padded_heads + head
                if pl.read(stats, [source, 1]) > 0.0:
                    common_max = pl.max(common_max, pl.read(stats, [source, 0]))
            for part in pl.range(parts):
                source = (token * parts + part) * padded_heads + head
                if pl.read(compressed_stats, [source, 1]) > 0.0:
                    common_max = pl.max(common_max, pl.read(compressed_stats, [source, 0]))
            zero = pl.full([1, STATS_TILE], dtype=pl.FP32, value=0.0)
            sink_norm = pl.exp(pl.add(zero, sink_score - common_max))
            denominator = pl.read(sink_norm, [0, 0])
            result = pl.full([1, PV_TILE], dtype=pl.FP32, value=0.0)
            for part in pl.range(chunks):
                source = (token * chunks + part) * padded_heads + head
                count = pl.read(stats, [source, 1])
                if count > 0.0:
                    delta = pl.read(stats, [source, 0]) - common_max
                    correction = pl.read(pl.exp(pl.add(zero, delta)), [0, 0])
                    denominator = denominator + correction * count
                    local_pv = numerator[source : source + 1, col : col + PV_TILE]
                    result = pl.add(result, pl.mul(local_pv, correction))
            for part in pl.range(parts):
                source = (token * parts + part) * padded_heads + head
                count = pl.read(compressed_stats, [source, 1])
                if count > 0.0:
                    delta = pl.read(compressed_stats, [source, 0]) - common_max
                    correction = pl.read(pl.exp(pl.add(zero, delta)), [0, 0])
                    denominator = denominator + correction * count
                    local_pv = compressed[source : source + 1, col : col + PV_TILE]
                    result = pl.add(result, pl.mul(local_pv, correction))
            inv_total = pl.recip(pl.add(zero, denominator))
            result = pl.mul(result, pl.read(inv_total, [0, 0]))
            out[row : row + 1, col : col + PV_TILE] = pl.cast(result, pl.BF16, mode="rint")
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
                                        cache_rows, query_ready, published, full_block)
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
