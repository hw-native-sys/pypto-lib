# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
# VPTO register helpers require real A5 device execution.
"""Gather sparse attention over packed FP8/FP4 caches with an attention sink."""

from __future__ import annotations

from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from .config import (
    COMPRESSED_CACHE_BYTES,
    LOCAL_H,
    WINDOW_CACHE_BYTES,
)
from .config import (
    FLASH as M,
)

# model config
HEAD_DIM = M.head_dim
WINDOW_KEYS = M.sliding_window
INDEX_TOPK = M.index_topk

MAX_SPLIT_PARTS = 8
SPARSE_PARTIAL_STRIDE = 64 * (HEAD_DIM + 2)
COMPACT_PARTIAL_HEADS = ((LOCAL_H + 7) // 8) * 8
SPARSE_COMPACT_STAT_OFFSET = COMPACT_PARTIAL_HEADS * HEAD_DIM
SPARSE_COMPACT_PARTIAL_STRIDE = SPARSE_COMPACT_STAT_OFFSET + 128

_VF_SOURCE = Path(__file__).parent / "kernels" / "sparse_gather_vf.cpp"
_TP8_SPLIT_SOURCE = Path(__file__).parent / "kernels" / "sparse_gather_tp8.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_VF_SOURCE, aiv_source=_VF_SOURCE,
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


@pl.jit.extern(core_type="mixed", aic_source=_TP8_SPLIT_SOURCE, aiv_source=_TP8_SPLIT_SOURCE,
               include_dirs=(pto_isa_include_dir(),), dual_aiv_dispatch=True)
def _gather_split_tp8_rows(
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
    """Write one partial per worker for the TP8 eight-head split attention path."""
    ...


_gather_split_rows = _gather_split_tp8_rows if LOCAL_H == 8 else _gather_sparse_vf_rows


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
        workers = pl.max(1, clusters)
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


# Four tokens yield 20 partitions so both 24-cluster and 32-cluster A5 allocations
# exercise active single-tile blocks and idle early-exit blocks together.
TP8_TEST_HEADS = 8
TP8_TEST_TOKENS = 4
TP8_TEST_PARTS = 5
TP8_TEST_PARTIALS_ROWS = TP8_TEST_TOKENS * TP8_TEST_PARTS
TP8_TEST_STAT_OFFSET = TP8_TEST_HEADS * HEAD_DIM
TP8_TEST_PARTIAL_STRIDE = TP8_TEST_STAT_OFFSET + 128
TP8_TEST_STAT_HEADS = 64


@pl.jit
def tp8_split_attention_test(
    query: pl.Tensor[[TP8_TEST_TOKENS, TP8_TEST_HEADS * HEAD_DIM], pl.BF16],
    sink: pl.Tensor[[TP8_TEST_HEADS], pl.FP32],
    window: pl.Tensor[[1, WINDOW_KEYS, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[1, WINDOW_KEYS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_ids: pl.Tensor[[TP8_TEST_TOKENS, WINDOW_KEYS], pl.INT32],
    compressed_ids: pl.Tensor[[TP8_TEST_TOKENS, INDEX_TOPK], pl.INT32],
    partials: pl.InOut[pl.Tensor[[TP8_TEST_PARTIALS_ROWS, TP8_TEST_PARTIAL_STRIDE], pl.FP32]],
):
    output = pl.create_tensor([TP8_TEST_TOKENS, TP8_TEST_HEADS * HEAD_DIM], dtype=pl.BF16)
    workers = pl.max(1, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="sparse_gather_vf", allow_early_resolve=True):
        _gather_split_tp8_rows(
            query, sink, window, compressed, window_ids, compressed_ids, partials,
            output, pl.cast(TP8_TEST_TOKENS, pl.INT32), TP8_TEST_HEADS, WINDOW_KEYS, INDEX_TOPK,
            pl.cast(4, pl.INT32), cache_mode=INDEX_TOPK,
        )
    return partials


def golden_tp8_split_partials(tensors):
    """Compute per-partition numerators, maxima, and denominators for the TP8 single-tile path."""
    import torch

    from .quant import unpack_fp4_e2m1, unpack_quantized_cache

    query = tensors["query"].unflatten(-1, (TP8_TEST_HEADS, HEAD_DIM)).float()
    window_data, window_scale = unpack_quantized_cache(tensors["window"][0, :, 0], False)
    window_kv = (window_data.float() * window_scale.float().repeat_interleave(32, -1)).bfloat16().float()
    cmp_data, cmp_scale = unpack_quantized_cache(tensors["compressed"][0, :, 0], True)
    cmp_kv = (unpack_fp4_e2m1(cmp_data).float() * cmp_scale.float().repeat_interleave(16, -1)).bfloat16().float()
    scale = float(torch.tensor(HEAD_DIM**-0.5, dtype=torch.float32))
    out = tensors["partials"]
    out.zero_()
    for token in range(TP8_TEST_TOKENS):
        for part in range(TP8_TEST_PARTS):
            slot = token * TP8_TEST_PARTS + part
            if part == 0:
                ids = tensors["window_ids"][token].long()
                kv_table = window_kv
            else:
                start = (part - 1) * WINDOW_KEYS
                ids = tensors["compressed_ids"][token, start:start + WINDOW_KEYS].long()
                kv_table = cmp_kv
            valid = ids >= 0
            kv = kv_table[ids.clamp_min(0)] * valid[:, None].float()
            scores = (query[token] @ kv.transpose(0, 1)) * scale
            scores = scores.masked_fill(~valid[None, :], -1e30)
            maxima = scores.max(dim=-1).values.clamp_min(-1e30)
            probs = torch.exp(scores - maxima[:, None]) * valid[None, :].float()
            denominators = probs.sum(dim=-1)
            numerators = probs.bfloat16().float() @ kv
            out[slot, :TP8_TEST_STAT_OFFSET] = numerators.flatten()
            out[slot, TP8_TEST_STAT_OFFSET:TP8_TEST_STAT_OFFSET + TP8_TEST_HEADS] = maxima
            den_offset = TP8_TEST_STAT_OFFSET + TP8_TEST_STAT_HEADS
            out[slot, den_offset:den_offset + TP8_TEST_HEADS] = denominators


def build_tp8_test_specs():
    import torch

    from .quant import pack_fp4_e2m1, unpack_quantized_cache
    from .utils import operator_specs

    rows = torch.arange(TP8_TEST_TOKENS)[:, None]
    heads = torch.arange(TP8_TEST_HEADS)[None, :]
    gains = ((3 * heads + 5 * rows) % 16 * 2 + 1) / 256
    query = gains.bfloat16().repeat_interleave(HEAD_DIM, dim=-1).contiguous()
    keys = torch.arange(WINDOW_KEYS)[:, None]
    codes = 1 + (keys + torch.arange(HEAD_DIM) // 64) % 7
    key_scales = 2.0 ** (keys // 16 - 5)
    window = torch.empty(1, WINDOW_KEYS, 1, WINDOW_CACHE_BYTES, dtype=torch.uint8)
    compressed = torch.empty(1, WINDOW_KEYS, 1, COMPRESSED_CACHE_BYTES, dtype=torch.uint8)
    for cache, fp4 in ((window, False), (compressed, True)):
        data, scales = unpack_quantized_cache(cache, fp4)
        data[0, :, 0] = pack_fp4_e2m1(codes) if fp4 else codes
        scales[0, :, 0] = key_scales

    # Exercise strided FP8 (part 0), strided FP4 (part 1), empty tile (part 2),
    # mixed pairs/singles/masked (part 3), and reversed/duplicate pairs (part 4).
    window_ids = torch.empty((TP8_TEST_TOKENS, WINDOW_KEYS), dtype=torch.int32)
    compressed_ids = torch.full((TP8_TEST_TOKENS, INDEX_TOPK), -1, dtype=torch.int32)
    lane_offsets = torch.arange(WINDOW_KEYS, dtype=torch.int32) % 32
    for token in range(TP8_TEST_TOKENS):
        window_ids[token] = (token * 7) + lane_offsets * 3
        compressed_ids[token, :128] = (token * 16) + lane_offsets
        for pair in range(64):
            col = 256 + pair * 2
            mode = pair % 4
            if mode == 0:
                compressed_ids[token, col] = token * 5 + pair
                compressed_ids[token, col + 1] = token * 5 + pair + 17
            elif mode == 1:
                compressed_ids[token, col] = token * 5 + pair + 23
            elif mode == 2:
                compressed_ids[token, col + 1] = token * 5 + pair + 31
            rev_col = 384 + pair * 2
            if pair % 8 == 0:
                compressed_ids[token, rev_col] = token * 3 + pair + 10
                compressed_ids[token, rev_col + 1] = token * 3 + pair + 10
            else:
                compressed_ids[token, rev_col] = token * 3 + pair + 40
                compressed_ids[token, rev_col + 1] = token * 3 + pair + 10

    initial = dict(
        query=query,
        sink=torch.linspace(-0.75, 0.75, TP8_TEST_HEADS),
        window=window,
        compressed=compressed,
        window_ids=window_ids,
        compressed_ids=compressed_ids,
        partials=torch.full((TP8_TEST_PARTIALS_ROWS, TP8_TEST_PARTIAL_STRIDE), 1234.0, dtype=torch.float32),
    )
    return operator_specs(tp8_split_attention_test, initial)


def compare_tp8_partials(actual, expected, **kwargs):
    from golden import ratio_allclose

    den_offset = TP8_TEST_STAT_OFFSET + TP8_TEST_STAT_HEADS
    slices = (
        ("numerators", slice(0, TP8_TEST_STAT_OFFSET), 1e-2, 1e-2),
        ("maxima", slice(TP8_TEST_STAT_OFFSET, TP8_TEST_STAT_OFFSET + TP8_TEST_HEADS), 1e-4, 1e-4),
        ("denominators", slice(den_offset, den_offset + TP8_TEST_HEADS), 1e-3, 1e-4),
    )
    for name, cols, rtol, atol in slices:
        comparator = ratio_allclose(atol=atol, rtol=rtol, max_error_ratio=0.0)
        passed, message = comparator(actual[:, cols], expected[:, cols], **kwargs)
        if not passed:
            return False, f"{name} mismatch:\n{message}"
    return True, ""


def validate():
    import argparse

    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    result = run(
        fn=tp8_split_attention_test,
        specs=build_tp8_test_specs(),
        golden_fn=golden_tp8_split_partials,
        compare_fn={"partials": compare_tp8_partials},
        config=dict(backend_type="a5", execution_mode=False, device_id=args.device),
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


if __name__ == "__main__":
    validate()
