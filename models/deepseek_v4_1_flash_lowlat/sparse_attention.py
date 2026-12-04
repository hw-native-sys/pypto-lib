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
    KEY_TILE, UNION_TILE, attend_partials, merge_attention, window_partials,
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
    cosine: pl.Tensor, sine: pl.Tensor, rotary: pl.constexpr,
):
    capacity = pl.tensor.dim(cache, 0)
    if use_union_kv:
        slots = pl.create_tensor([1, UNION_CAP], dtype=pl.INT32)
        remap = pl.create_tensor([rows, INDEX_TOPK], dtype=pl.INT32)
        count = pl.create_tensor([1, 16], dtype=pl.INT32)
        scratch = pl.create_tensor([1, 2 * UNION_CAP], dtype=pl.INT32)
        with pl.spmd(1, name_hint="sparse_union_plan", deps=[top_ready], allow_early_resolve=True) as planned:
            slots, remap, count, scratch = _make_union(top, slots, remap, count, scratch,
                                                       rows * INDEX_TOPK, UNION_CAP, capacity)
        union = pl.create_tensor([UNION_CAP, HEAD_DIM], dtype=pl.BF16)
        dummy = pl.create_tensor([1, 16], dtype=pl.INT32)
        union_workers = 2 * pl.system.available_cluster_count()
        with pl.spmd(union_workers, name_hint="sparse_union_fetch", deps=[planned, cache_ready],
                     allow_early_resolve=True) as loaded:
            union, dummy = _gather(cache, slots, remap, count, query, union, dummy, UNION_CAP, capacity, 1, 1)
        return attend_partials(query, cache, top, top, top, union, remap, count,
                               rows, heads, padded_heads, CMP_PARTS, capacity, 3, qready, top_ready, loaded, cosine, sine, rotary)
    return attend_partials(query, cache, top, top, top, query, top, top,
                           rows, heads, padded_heads, CMP_PARTS, capacity, 2, qready, top_ready, cache_ready, cosine, sine, rotary)


@pl.jit.inline(auto_scope=False)
def sparse_attention(
    query: pl.Tensor, cache: pl.Tensor, slots: pl.Tensor, keys: pl.Tensor, positions: pl.Tensor, sink: pl.Tensor,
    compressed: pl.Tensor, top: pl.Tensor, out: pl.Tensor,
    rows: pl.constexpr, heads: pl.constexpr, packed_q: pl.constexpr, padded_heads: pl.constexpr,
    cache_rows: pl.constexpr, use_union_kv: pl.constexpr,
    qready: pl.Scalar[pl.TASK_ID], window_ready: pl.Scalar[pl.TASK_ID],
    top_ready: pl.Scalar[pl.TASK_ID], cache_ready: pl.Scalar[pl.TASK_ID],
):
    win_num, win_stats, win_done = window_partials(query, cache, slots, keys, positions, rows, heads,
                                                   cache_rows, qready, window_ready, False, query, query, False)
    cmp_num, cmp_stats, done = compressed_partials(query, compressed, top, rows, heads, padded_heads,
                                                   use_union_kv, qready, top_ready, cache_ready, query, query, False)
    return merge_attention(win_num, win_stats, cmp_num, cmp_stats, sink, out,
                           heads, rows, CMP_PARTS, win_done, done)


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
