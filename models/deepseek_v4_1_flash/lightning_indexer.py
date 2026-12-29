# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native Lightning Indexer stages and their Torch references.

Prefill and Decode share key projection, head accumulation and selection. DeepSelect's BF16
scan determines which IDs survive a tie. The Golden runner compares the
resulting IDs, while each caller owns its cache layout and output ordering.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from config import FLASH
from kernel_source import materialize_kernel_source


INDEX_DIM = FLASH.index_head_dim
INDEX_H = FLASH.index_n_heads
INDEX_TOPK = FLASH.index_topk
CANDIDATE_BLOCK_SIZE = FLASH.candidate_block_size
CANDIDATE_TOPK_BLOCKS = FLASH.candidate_topk_blocks
CANDIDATE_TOKENS = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE


KERNEL_DIR = Path(__file__).parent / "kernels"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))

LI_INCLUDES = (
    pto_isa_include_dir(), KERNEL_DIR,
    CANN / "asc", CANN / "asc/include/basic_api", CANN / "asc/include", CANN / "include",
)


def indexer_source(section: str, *headers: str) -> Path:
    """Compile a single stage from the shared Lightning Indexer source."""
    kernel = KERNEL_DIR / "lightning_indexer.cpp"
    dependencies = tuple(KERNEL_DIR / header for header in headers)
    return materialize_kernel_source(f'#define INDEXER_{section}\n#include "{kernel.name}"\n', kernel, *dependencies)


PROJECTION = indexer_source("PROJECTION")
QUERY = indexer_source("QUERY", "index_query.hpp")
SELECT = indexer_source("SELECT")


@pl.jit.extern(core_type="aic", aic_source=PROJECTION, include_dirs=LI_INCLUDES)
def _index_project(
    source: pl.Tensor,
    weight: pl.Tensor,
    output: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def index_projection(
    source: pl.Tensor, weight: pl.Tensor, output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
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
) -> None:
    ...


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
) -> pl.Tensor:
    ...


def _compact(keys, indices, keep):
    cutoff = np.partition(keys, len(keys) - keep)[len(keys) - keep]
    greater = keys > cutoff
    equal = keys == cutoff
    equal_limit = keep - np.count_nonzero(greater)
    selected = greater | (equal & (np.cumsum(equal) <= equal_limit))
    return keys[selected], indices[selected], cutoff


def _select_row(bits, keep, sorted_index):
    length = len(bits)
    if np.any(((bits & 0x7f80) == 0x7f80) & ((bits & 0x7f) != 0)):
        raise ValueError('DeepSelect aborts on NaN inputs')
    if length <= keep:
        return np.pad(np.arange(length, dtype=np.int32), (0, keep-length), constant_values=-1)
    keys = bits ^ np.where((bits & 0x8000) != 0, 0xffff, 0x8000).astype(np.uint16)
    if keep <= 512:
        warmup, capacity, filtered = 2, 512, 4096 if length <= 32832 else 1536
    else:
        warmup, capacity, filtered = 4, 4096, 2560 if length <= 10432 else 3072
    page_size = 2048
    pages = (length + page_size - 1) // page_size
    size = max(0, pages - 2)
    seed = sum(int(value) << (16*i) for i, value in enumerate(bits[:4])) ^ length
    seed0 = seed & 0xffff
    seed1 = ((seed >> 16) & 0xffff) % max(1, size)

    def page(logical):
        if pages <= warmup:
            first = logical * page_size
            return np.arange(first, min(first + page_size, length), dtype=np.int32)
        tail_start = ((length-page_size+127)//128)*128
        if logical == warmup-1:
            return np.arange(tail_start, length, dtype=np.int32)
        if logical == pages-1:
            return np.arange((pages-2)*page_size, tail_start, dtype=np.int32)
        value = logical if logical < warmup-1 else logical-1
        value = (value*65537 + seed0) % size
        value = seed1-value if value <= seed1 else size+seed1-value
        first = ((value*65521 + seed1) % size)*page_size
        return np.arange(first, first+page_size, dtype=np.int32)

    warmup_count = min(warmup, pages)
    indices = np.concatenate([page(i) for i in range(warmup_count)])
    selected_keys, indices, cutoff = _compact(keys[indices], indices, keep)
    for start in range(warmup_count, pages, 8):
        scanned = np.concatenate([page(i) for i in range(start, min(start+8, pages))])
        scanned_keys = keys[scanned]
        selected = scanned_keys > cutoff
        # Numeric BF16 comparisons treat the two signed zero encodings as equal.
        if cutoff == 0x7fff:
            selected &= scanned_keys != 0x8000
        accepted = scanned[selected]
        indices = np.concatenate((indices, accepted))
        selected_keys = np.concatenate((selected_keys, keys[accepted]))
        padding = (-len(indices)) % 16
        if padding:
            indices = np.pad(indices, (0, padding), constant_values=-1)
            selected_keys = np.pad(selected_keys, (0, padding), constant_values=0x007f)
        if len(indices) > capacity+filtered or start+8 >= pages:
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


def golden_select_candidate_block_pool(scores, lengths):
    """Rank causal blocks with the same BF16 selector as Decode, keeping the newest block."""
    tokens, width = scores.shape
    pool = torch.full((tokens, CANDIDATE_TOPK_BLOCKS), -1, dtype=torch.int32)
    if not width:
        return pool
    columns = torch.arange(width)
    # Bound temporary storage for long prefill requests.
    for begin in range(0, tokens, 16):
        rows = slice(begin, begin + 16)
        visible = lengths[rows].long().clamp(0, width)
        masked = scores[rows].masked_fill(columns >= visible[:, None], -torch.inf)
        padded = torch.nn.functional.pad(masked, (0, -width % CANDIDATE_BLOCK_SIZE), value=-torch.inf)
        maxima = padded.unflatten(-1, (-1, CANDIDATE_BLOCK_SIZE)).amax(dim=-1).bfloat16()
        maxima.clamp_max_(torch.finfo(torch.bfloat16).max)
        counts = (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
        live = torch.where(counts > 0)[0]
        last = counts[live] - 1
        newest = maxima[live, last]
        maxima[live, last] = torch.where(newest.isnan(), newest, torch.inf)
        pool[rows] = golden_select(maxima, counts, CANDIDATE_TOPK_BLOCKS, sorted_index=True)
    return pool


def golden_index_key(
    latent: torch.Tensor,
    wk: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Project an unrotated compressor latent into a rotated index key."""
    from qkv_proj_rope import golden_rope_interleave
    from quant import unpack_bf16_nz
    from rmsnorm import golden_rms_norm

    projected = torch.matmul(latent.float(), unpack_bf16_nz(wk).float()).to(latent.dtype)
    key = golden_rms_norm(projected, norm_weight)
    rd = cos.shape[-1] * 2
    return torch.cat((key[..., :-rd], golden_rope_interleave(key[..., -rd:], cos, sin)), dim=-1)


def golden_index_weighted_sum(dots, weights):
    """Accumulate heads in order with one BF16 rounding per fused multiply-add."""
    values = torch.zeros(dots.shape[1:], dtype=torch.bfloat16, device=dots.device)
    positive = dots.relu().double()
    head_weights = weights.double()
    for head in range(dots.shape[0]):
        values = (positive[head] * head_weights[head].unsqueeze(-1) + values.double()).bfloat16()
    return values.float()


def golden_index_query_and_weights(x, qr, wq_b, wq_b_scale, weights_proj, cos, sin, *, qa_scale_alg=0):
    """Match DeepInfer: BF16 Q-B and RoPE, grouped FP4 Q, and unscaled BF16 head weights."""
    from gemm import golden_mxfp8_linear_grouped_sum
    from qkv_proj_rope import golden_rope_tail
    from quant import dequantize_mxfp4_cache, quantize_mxfp4_cache, unpack_bf16_nz, unpack_fp8_nz

    query = golden_mxfp8_linear_grouped_sum(
        qr, unpack_fp8_nz(wq_b), wq_b_scale, output_dtype=torch.bfloat16, scale_alg=qa_scale_alg,
    )
    query = query.unflatten(-1, (FLASH.index_n_heads, FLASH.index_head_dim))
    rotated = golden_rope_tail(query, cos, sin).bfloat16()
    payload, scales = quantize_mxfp4_cache(rotated, 32, "e8m0", round_to_even=True)
    query = dequantize_mxfp4_cache(payload, scales, 32, "e8m0")
    weights = (x.float() @ unpack_bf16_nz(weights_proj).float()).bfloat16()
    return query, weights
