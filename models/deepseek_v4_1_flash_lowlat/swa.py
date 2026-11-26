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
from models.deepseek_v4_1_flash_lowlat.decode_shapes import WINDOW_UNION
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS

UNION_TILE = 160
Q_TILE = 16
K_TILE = 64
PV_TILE = 64
KEY_TILE = 32
STATS_TILE = 16
SCORE_SCALE = 1.0 / math.sqrt(HEAD_DIM)


@pl.jit.extern(core_type="aiv", source=KERNELS / "swa_gather.cpp", include_dirs=(pto_isa_include_dir(),))
def _swa_gather(
    cache: pl.Tensor, slots: pl.Tensor, keys: pl.Out[pl.Tensor], cache_rows: pl.Scalar[pl.INDEX], start: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return keys


@pl.jit.inline(auto_scope=False)
def window_partials(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, key_positions: pl.Tensor,
    query_positions: pl.Tensor,
    rows: pl.constexpr, heads: pl.constexpr, packed_q: pl.constexpr, cache_rows: pl.constexpr,
    query_ready: pl.Scalar[pl.TASK_ID], published: pl.Scalar[pl.TASK_ID],
    full_block: pl.constexpr = False,
):
    """Gather one 133-row union and apply independent sliding and future masks."""
    query_width = heads * HEAD_DIM
    active_q = query[0 : packed_q // heads, 0:query_width]
    qflat = pl.reshape(active_q, [packed_q, HEAD_DIM])
    chunks = UNION_TILE // KEY_TILE
    numerator = pl.create_tensor([chunks * packed_q, HEAD_DIM], dtype=pl.FP32)
    stats = pl.create_tensor([chunks * packed_q, STATS_TILE], dtype=pl.FP32)
    key_workers = pl.min(KEY_TILE // 4, 2 * pl.system.available_cluster_count())
    q_workers = pl.min(packed_q // Q_TILE, pl.system.available_cluster_count())
    soft_workers = pl.min(packed_q, 2 * pl.system.available_cluster_count())
    pv_items = (packed_q // Q_TILE) * (HEAD_DIM // PV_TILE)
    pv_workers = pl.min(pv_items, pl.system.available_cluster_count())
    for chunk in pl.range(chunks):
        start = chunk * KEY_TILE
        part_slots = slots[:, start : start + KEY_TILE]
        keys = pl.create_tensor([KEY_TILE, HEAD_DIM], dtype=pl.BF16)
        with pl.spmd(key_workers, name_hint="swa_gather_chunk", deps=[published]) as gathered:
            keys = _swa_gather(cache, part_slots, keys, cache_rows, start)
        scores = pl.create_tensor([packed_q, KEY_TILE], dtype=pl.FP32)
        with pl.spmd(q_workers, name_hint="swa_qk_chunk", deps=[gathered, query_ready]) as qk:
            for tile in pl.range(pl.tile.get_block_idx(), packed_q // Q_TILE, q_workers):
                base = tile * Q_TILE
                acc = pl.create_tensor([Q_TILE, KEY_TILE], dtype=pl.FP32)
                for k in pl.range(0, HEAD_DIM, K_TILE):
                    qa = qflat[base : base + Q_TILE, k : k + K_TILE]
                    kb = keys[:, k : k + K_TILE]
                    acc = pl.matmul_acc(acc, qa, kb, b_trans=True, init_cond=(k == 0))
                scores[base : base + Q_TILE, :] = acc
        probability = pl.create_tensor([packed_q, KEY_TILE], dtype=pl.BF16)
        with pl.spmd(soft_workers, name_hint="swa_mask_chunk", deps=[qk]) as normalized:
            for index in pl.range(pl.tile.get_block_idx(), packed_q, soft_workers):
                token = index // heads
                safe_token = pl.min(token, rows - 1)
                pos = pl.read(query_positions, [0, safe_token])
                score_row = pl.load(scores, [index, 0], [1, KEY_TILE])
                values = pl.mul(score_row, SCORE_SCALE)
                for lane in pl.range(KEY_TILE):
                    key_id = start + lane
                    key = pl.read(key_positions, [0, key_id])
                    slot = pl.read(part_slots, [0, lane])
                    outside = False
                    if not full_block:
                        outside = key > pos or key <= pos - WINDOW
                    if token >= rows or key_id >= WINDOW_UNION or slot < 0 or slot >= cache_rows or outside:
                        pl.write(values, [0, lane], pl.cast(-3.402823e38, pl.FP32))
                cols = pl.reshape(values, [KEY_TILE // 8, 8])
                maxima = pl.col_max(cols)
                maximum = pl.cast(-1e30, pl.FP32)
                for j in pl.unroll(8):
                    maximum = pl.max(maximum, pl.read(maxima, [0, j]))
                exps = pl.exp(pl.sub(values, maximum))
                exp_cols = pl.reshape(exps, [KEY_TILE // 8, 8])
                exp_sums = pl.col_sum(exp_cols)
                total = pl.cast(0.0, pl.FP32)
                for j in pl.unroll(8):
                    total = total + pl.read(exp_sums, [0, j])
                stat = pl.full([1, STATS_TILE], dtype=pl.FP32, value=0.0)
                pl.write(stat, [0, 0], maximum)
                pl.write(stat, [0, 1], total)
                stat_row = chunk * packed_q + index
                stats[stat_row : stat_row + 1, :] = stat
                rounded = pl.cast(exps, pl.BF16, mode="rint")
                pl.store(rounded, [index, 0], probability)
        with pl.spmd(pv_workers, name_hint="swa_pv_chunk", deps=[normalized]):
            for item in pl.range(pl.tile.get_block_idx(), pv_items, pv_workers):
                first = item // (HEAD_DIM // PV_TILE) * Q_TILE
                col = item % (HEAD_DIM // PV_TILE) * PV_TILE
                p = probability[first : first + Q_TILE, :]
                v = keys[:, col : col + PV_TILE]
                pv = pl.matmul(p, v, out_dtype=pl.FP32)
                write_row = chunk * packed_q + first
                numerator[write_row : write_row + Q_TILE, col : col + PV_TILE] = pv
    return numerator, stats


@pl.jit.inline(auto_scope=False)
def merge_attention(
    numerator: pl.Tensor, stats: pl.Tensor, compressed: pl.Tensor, compressed_stats: pl.Tensor,
    sink: pl.Tensor, output: pl.Tensor, heads: pl.constexpr, packed_q: pl.constexpr,
    parts: pl.constexpr, padded_heads: pl.constexpr, compressed_ready: pl.Scalar[pl.TASK_ID],
):
    active_out = output[0 : packed_q // heads, 0:heads * HEAD_DIM]
    out = pl.reshape(active_out, [packed_q, HEAD_DIM])
    chunks = UNION_TILE // KEY_TILE
    merge_items = packed_q * (HEAD_DIM // PV_TILE)
    merge_workers = pl.min(merge_items, 2 * pl.system.available_cluster_count())
    with pl.spmd(merge_workers, name_hint="swa_merge_chunks", deps=[compressed_ready]) as done:
        for item in pl.range(pl.tile.get_block_idx(), merge_items, merge_workers):
            row = item // (HEAD_DIM // PV_TILE)
            col = item % (HEAD_DIM // PV_TILE) * PV_TILE
            sink_score = pl.read(sink, [0, row % heads])
            common_max = sink_score
            for part in pl.range(chunks):
                common_max = pl.max(common_max, pl.read(stats, [part * packed_q + row, 0]))
            token = row // heads
            head = row % heads
            for part in pl.range(parts):
                source = (token * parts + part) * padded_heads + head
                common_max = pl.max(common_max, pl.read(compressed_stats, [source, 0]))
            zero = pl.full([1, STATS_TILE], dtype=pl.FP32, value=0.0)
            sink_norm = pl.exp(pl.add(zero, sink_score - common_max))
            denominator = pl.read(sink_norm, [0, 0])
            result = pl.full([1, PV_TILE], dtype=pl.FP32, value=0.0)
            for part in pl.range(chunks):
                source = part * packed_q + row
                delta = pl.read(stats, [source, 0]) - common_max
                correction = pl.read(pl.exp(pl.add(zero, delta)), [0, 0])
                denominator = denominator + correction * pl.read(stats, [source, 1])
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
    num, stats = window_partials(query, cache, slots, key_positions, query_positions, rows, heads,
                                 packed_q, cache_rows, query_ready, published, full_block)
    start = pl.system.task_invalid()
    return merge_attention(num, stats, num, stats, sink, output, heads, packed_q, 0, heads, start)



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
