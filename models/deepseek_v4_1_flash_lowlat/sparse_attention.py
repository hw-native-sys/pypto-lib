# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Token-local compressed split-K and the causal SWA union."""

import torch
import pypto.language as pl
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.compressor import FIXTURE_HISTORY, golden_pack, golden_unpack
from models.deepseek_v4_1_flash_lowlat.config import COMPRESSED_CACHE_BYTES, HEAD_DIM, INDEX_TOPK, WINDOW, WINDOW_CACHE_BYTES
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, WINDOW_UNION
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.swa import (
    KEY_TILE, K_TILE, PV_TILE, Q_TILE, SCORE_SCALE, STATS_TILE, UNION_TILE, merge_attention, window_partials,
)
from models.deepseek_v4_1_flash_lowlat.validation import validate

CMP_PARTS = INDEX_TOPK // KEY_TILE
UNION_CAP = 1024


@pl.jit.extern(core_type="aiv", source=KERNELS / "union_plan.cpp", include_dirs=(pto_isa_include_dir(),))
def _make_union(
    top: pl.Tensor, slots: pl.Out[pl.Tensor], remap: pl.Out[pl.Tensor], count: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor], extent: pl.Scalar[pl.INDEX],
    limit: pl.Scalar[pl.INDEX], capacity: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor]:
    return slots, remap, count, scratch


@pl.jit.extern(core_type="aiv", source=KERNELS / "compressed_gather.cpp", include_dirs=(pto_isa_include_dir(),))
def _gather(
    cache: pl.Tensor, ids: pl.Tensor, remap: pl.Tensor, count: pl.Tensor, union: pl.Tensor,
    output: pl.Out[pl.Tensor], valid: pl.Out[pl.Tensor], extent: pl.Scalar[pl.INDEX], capacity: pl.Scalar[pl.INDEX],
    chunk: pl.Scalar[pl.INDEX], mode: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return output, valid


@pl.jit.inline(auto_scope=False)
def compressed_partials(
    query: pl.Tensor, cache: pl.Tensor, top: pl.Tensor, rows: pl.constexpr, heads: pl.constexpr,
    padded_heads: pl.constexpr, use_union_kv: pl.constexpr,
    qready: pl.Scalar[pl.TASK_ID], top_ready: pl.Scalar[pl.TASK_ID], cache_ready: pl.Scalar[pl.TASK_ID],
):
    capacity = pl.tensor.dim(cache, 0)
    jobs = rows * CMP_PARTS
    decoded = pl.create_tensor([rows * INDEX_TOPK, HEAD_DIM], dtype=pl.BF16)
    has_keys = pl.create_tensor([jobs, 16], dtype=pl.INT32)
    workers = pl.min(jobs, 2 * pl.system.available_cluster_count())
    gathered = pl.system.task_invalid()
    if use_union_kv:
        slots = pl.create_tensor([1, UNION_CAP], dtype=pl.INT32)
        remap = pl.create_tensor([rows, INDEX_TOPK], dtype=pl.INT32)
        count = pl.create_tensor([1, 16], dtype=pl.INT32)
        scratch = pl.create_tensor([1, 2 * UNION_CAP], dtype=pl.INT32)
        with pl.spmd(1, name_hint="sparse_union_plan", deps=[top_ready]) as planned:
            slots, remap, count, scratch = _make_union(top, slots, remap, count, scratch,
                                                       rows * INDEX_TOPK, UNION_CAP, capacity)
        union = pl.create_tensor([UNION_CAP, HEAD_DIM], dtype=pl.BF16)
        dummy = pl.create_tensor([1, 16], dtype=pl.INT32)
        union_workers = 2 * pl.system.available_cluster_count()
        with pl.spmd(union_workers, name_hint="sparse_union_fetch", deps=[planned, cache_ready]) as loaded:
            union, dummy = _gather(cache, slots, remap, count, query, union, dummy, UNION_CAP, capacity, 1, 1)
        with pl.spmd(workers, name_hint="sparse_union_expand", deps=[loaded]) as union_ready:
            decoded, has_keys = _gather(cache, top, remap, count, union, decoded, has_keys,
                                        rows * INDEX_TOPK, capacity, KEY_TILE, 2)
        gathered = union_ready
    else:
        with pl.spmd(workers, name_hint="sparse_split_k_gather", deps=[top_ready, cache_ready]) as split_ready:
            decoded, has_keys = _gather(cache, top, top, top, query, decoded, has_keys,
                                        rows * INDEX_TOPK, capacity, KEY_TILE, 0)
        gathered = split_ready
    qflat = pl.reshape(query, [M_TILE * heads, HEAD_DIM])
    padded_query = pl.create_tensor([rows * padded_heads, HEAD_DIM], dtype=pl.BF16)
    with pl.spmd(rows, name_hint="sparse_pack_query", deps=[qready]) as qpacked:
        token = pl.tile.get_block_idx()
        for head in pl.range(padded_heads):
            if head < heads:
                value = qflat[token * heads + head : token * heads + head + 1, :]
            else:
                value = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
            dst = token * padded_heads + head
            padded_query[dst : dst + 1, :] = value
    scores = pl.create_tensor([jobs * padded_heads, KEY_TILE], dtype=pl.FP32)
    groups = padded_heads // Q_TILE
    qworkers = pl.min(jobs * groups, pl.system.available_cluster_count())
    with pl.spmd(qworkers, name_hint="sparse_qk", deps=[gathered, qpacked]) as scored:
        for item in pl.range(pl.tile.get_block_idx(), jobs * groups, qworkers):
            job = item // groups
            token = job // CMP_PARTS
            base = item % groups * Q_TILE
            if pl.read(has_keys, [job, 0]) > 0:
                acc = pl.create_tensor([Q_TILE, KEY_TILE], dtype=pl.FP32)
                for k in pl.range(0, HEAD_DIM, K_TILE):
                    qrow = token * padded_heads + base
                    q = padded_query[qrow : qrow + Q_TILE, k : k + K_TILE]
                    key = decoded[job * KEY_TILE : (job + 1) * KEY_TILE, k : k + K_TILE]
                    acc = pl.matmul_acc(acc, q, key, b_trans=True, init_cond=k == 0)
                dst = item * Q_TILE
                scores[dst : dst + Q_TILE, :] = acc
    prob = pl.create_tensor([jobs * padded_heads, KEY_TILE], dtype=pl.BF16)
    stats = pl.create_tensor([jobs * padded_heads, STATS_TILE], dtype=pl.FP32)
    with pl.spmd(workers, name_hint="sparse_mask_lse", deps=[scored]) as normalized:
        for job in pl.range(pl.tile.get_block_idx(), jobs, workers):
            token = job // CMP_PARTS
            first = job % CMP_PARTS * KEY_TILE
            visible = pl.read(has_keys, [job, 0])
            for head in pl.range(padded_heads):
                row = job * padded_heads + head
                maximum = pl.cast(-1e30, pl.FP32)
                total = pl.cast(0.0, pl.FP32)
                if visible > 0 and head < heads:
                    score_row = pl.load(scores, [row, 0], [1, KEY_TILE])
                    values = pl.mul(score_row, SCORE_SCALE)
                    for col in pl.range(KEY_TILE):
                        slot = pl.read(top, [token, first + col])
                        if slot < 0 or slot >= capacity:
                            pl.write(values, [0, col], pl.cast(-3.402823e38, pl.FP32))
                    maxima = pl.col_max(pl.reshape(values, [KEY_TILE // 8, 8]))
                    for i in pl.unroll(8):
                        maximum = pl.max(maximum, pl.read(maxima, [0, i]))
                    exps = pl.exp(pl.sub(values, maximum))
                    sums = pl.col_sum(pl.reshape(exps, [KEY_TILE // 8, 8]))
                    for i in pl.unroll(8):
                        total = total + pl.read(sums, [0, i])
                    pl.store(pl.cast(exps, pl.BF16, mode="rint"), [row, 0], prob)
                stat = pl.full([1, STATS_TILE], dtype=pl.FP32, value=0.0)
                pl.write(stat, [0, 0], maximum)
                pl.write(stat, [0, 1], total)
                stats[row : row + 1, :] = stat
    numerator = pl.create_tensor([jobs * padded_heads, HEAD_DIM], dtype=pl.FP32)
    output_items = jobs * groups * (HEAD_DIM // PV_TILE)
    pworkers = pl.min(output_items, pl.system.available_cluster_count())
    with pl.spmd(pworkers, name_hint="sparse_pv", deps=[normalized]) as ready:
        for item in pl.range(pl.tile.get_block_idx(), output_items, pworkers):
            job = item // (groups * (HEAD_DIM // PV_TILE))
            start = item // (HEAD_DIM // PV_TILE) * Q_TILE
            col = item % (HEAD_DIM // PV_TILE) * PV_TILE
            if pl.read(has_keys, [job, 0]) > 0:
                p = prob[start : start + Q_TILE, :]
                v = decoded[job * KEY_TILE : (job + 1) * KEY_TILE, col : col + PV_TILE]
                numerator[start : start + Q_TILE, col : col + PV_TILE] = pl.matmul(p, v)
    return numerator, stats, ready


@pl.jit.inline(auto_scope=False)
def sparse_attention(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor, sink: pl.Tensor,
    compressed: pl.Tensor, top: pl.Tensor, out: pl.Tensor,
    rows: pl.constexpr, heads: pl.constexpr, packed_q: pl.constexpr, padded_heads: pl.constexpr,
    cache_rows: pl.constexpr, use_union_kv: pl.constexpr,
    qready: pl.Scalar[pl.TASK_ID], window_ready: pl.Scalar[pl.TASK_ID],
    top_ready: pl.Scalar[pl.TASK_ID], cache_ready: pl.Scalar[pl.TASK_ID],
):
    win_num, win_stats = window_partials(query, cache, slots, keys, positions, rows, heads,
                                        packed_q, cache_rows, qready, window_ready, False)
    cmp_num, cmp_stats, done = compressed_partials(query, compressed, top, rows, heads, padded_heads,
                                                   use_union_kv, qready, top_ready, cache_ready)
    return merge_attention(win_num, win_stats, cmp_num, cmp_stats, sink, out,
                           heads, packed_q, CMP_PARTS, padded_heads, done)


@pl.jit(auto_scope=False)
def sparse_entry(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor, sink: pl.Tensor,
    compressed: pl.Tensor, top: pl.Tensor, out: pl.Out[pl.Tensor],
    rows: pl.constexpr, heads: pl.constexpr, packed_q: pl.constexpr, padded_heads: pl.constexpr,
    cache_rows: pl.constexpr, use_union_kv: pl.constexpr,
):
    start = pl.system.task_invalid()
    out, _ = sparse_attention(query, cache, slots, keys, positions, sink, compressed, top, out, rows, heads,
                              packed_q, padded_heads, cache_rows, use_union_kv, start, start, start, start)
    return out


def build(g):
    tensors = (
        ("query", (M_TILE, g.local_h * HEAD_DIM), torch.bfloat16),
        ("cache", (2, 128, WINDOW_CACHE_BYTES), torch.uint8),
        ("slots", (1, UNION_TILE), torch.int32), ("keys", (1, UNION_TILE), torch.int32),
        ("positions", (1, M_TILE), torch.int32), ("sink", (1, g.local_h), torch.float32),
        ("compressed", (FIXTURE_HISTORY + M_TILE, COMPRESSED_CACHE_BYTES), torch.uint8),
        ("top", (g.rows, INDEX_TOPK), torch.int32),
        ("out", (M_TILE, g.local_h * HEAD_DIM), torch.bfloat16),
    )
    constants = (("rows", g.rows), ("heads", g.local_h), ("packed_q", max(M_TILE, g.rows * g.local_h)),
                 ("padded_heads", max(M_TILE, g.local_h)), ("cache_rows", 256))
    return [
        *(TensorSpec(name, dims, dtype) for name, dims, dtype in tensors),
        *(ScalarSpec(name, torch.int32, val) for name, val in constants),
    ]


def golden_sparse(q, window, positions, key_pos, window_slots, compressed, top, sink, *, union=False, split=False):
    if union:
        unique, inverse = top.unique(sorted=True, return_inverse=True)
        if int((unique >= 0).sum()) <= UNION_CAP:
            compressed_rows = compressed[unique.clamp_min(0)][inverse]
        else:
            compressed_rows = compressed[top.clamp_min(0)]
    else:
        compressed_rows = compressed[top.clamp_min(0)]
    results = []
    for row in range(q.shape[0]):
        window_valid = (window_slots >= 0) & (key_pos <= positions[row]) & (key_pos > positions[row] - WINDOW)
        kv = torch.cat((window[window_valid], compressed_rows[row][top[row] >= 0]), dim=0).float()
        scores = (q[row].float() @ kv.T) * q.shape[-1] ** -0.5
        if split:
            maximum = sink.clone()
            spans = []
            for k, points in zip(kv.split(KEY_TILE), scores.split(KEY_TILE, -1), strict=True):
                if points.shape[-1] == 0:
                    continue
                best = points.amax(-1)
                exp = (points - best[:, None]).exp()
                spans.append((best, exp.sum(-1), exp @ k))
                maximum = torch.maximum(maximum, best)
            mass = (sink - maximum).exp()
            out = torch.zeros_like(q[row], dtype=torch.float32)
            for best, count, values in spans:
                gain = (best - maximum).exp()
                mass = mass + gain * count
                out = out + values * gain[:, None]
            output = out / mass[:, None]
        else:
            probability = torch.cat((scores, sink[:, None]), dim=-1).softmax(-1)[:, :-1]
            output = probability @ kv
        results.append(output.bfloat16())
    return torch.stack(results)


def check(g):
    rng = torch.Generator().manual_seed(81)
    q = torch.randn(g.rows, 64, HEAD_DIM, generator=rng).bfloat16()
    window = torch.randn(WINDOW_UNION, HEAD_DIM, generator=rng).bfloat16()
    value = torch.randn(71, HEAD_DIM, generator=rng).bfloat16()
    compressed = golden_unpack(golden_pack(value, 16, e8m0=False, even=True), HEAD_DIM, 16, e8m0=False).bfloat16()
    top = torch.randint(-1, len(compressed), (g.rows, INDEX_TOPK), generator=rng)
    top[:, ::13] = -1
    top[0].fill_(-1)
    key_pos = torch.arange(WINDOW_UNION)
    positions = torch.arange(127, 127 + g.rows)
    window_slots = key_pos.clone()
    window_slots[::9] = -1
    sink = torch.linspace(-1, 24, 64)
    ref = golden_sparse(q, window, positions, key_pos, window_slots, compressed, top, sink)
    for union in (False, True):
        pieces = [
            golden_sparse(qs, window, positions, key_pos, window_slots, compressed, top, ss, union=union, split=True)
            for qs, ss in zip(q.chunk(g.tp, 1), sink.chunk(g.tp), strict=True)
        ]
        torch.testing.assert_close(torch.cat(pieces, 1), ref, rtol=0.008, atol=0.002)

    if g.rows == 6:
        too_many = torch.arange(g.rows * INDEX_TOPK).reshape(g.rows, INDEX_TOPK)
        bank = torch.randn(g.rows * INDEX_TOPK, HEAD_DIM, generator=rng).bfloat16()
        direct = golden_sparse(q[:, :1], window, positions, key_pos, window_slots, bank, too_many,
                               sink[:1], split=True)
        guarded = golden_sparse(q[:, :1], window, positions, key_pos, window_slots, bank, too_many,
                                sink[:1], split=True, union=True)
        torch.testing.assert_close(guarded, direct, rtol=0, atol=0)


if __name__ == "__main__":
    validate(sparse_entry, build, check, variants={"use_union_kv": (0, 1)})
