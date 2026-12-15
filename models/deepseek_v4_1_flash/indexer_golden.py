# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Shared Lightning Indexer reference for FP4 projections, BF16 scoring and DeepSelect."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from config import FLASH
from gemm import golden_mxfp8_linear_grouped_sum
from qkv_proj_rope import golden_rope_tail, golden_rope_interleave
from quant import golden_index_query_fp4
from rmsnorm import golden_rms_norm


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
    elif keep <= 1024:
        warmup, capacity, filtered = 3, 1024, 3072 if length <= 36800 else 2560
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


def golden_select(scores, lengths, keep=512, sorted_index=True, num_tokens=None):
    values = scores.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
    active = len(values) if num_tokens is None else max(0, min(len(values), int(num_tokens)))
    result = np.full((len(values), keep), -1, dtype=np.int32)
    for row in range(active):
        length = max(0, min(int(lengths[row]), values.shape[1]))
        result[row] = _select_row(values[row, :length], keep, sorted_index)
    return torch.from_numpy(result)


def golden_select_candidate_block_pool(
    logits: torch.Tensor,
    compressed_lens: torch.Tensor | int,
    topk_blocks: int = FLASH.candidate_topk_blocks,
    block_size: int = FLASH.candidate_block_size,
    *,
    num_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sorted logical block IDs and counts with a causal tail and fixed selected prefix."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be rank-2, got shape {tuple(logits.shape)}")
    if block_size != FLASH.candidate_block_size:
        raise ValueError(f"block_size must be {FLASH.candidate_block_size}, got {block_size}")
    if topk_blocks != FLASH.candidate_topk_blocks:
        raise ValueError(f"topk_blocks must be {FLASH.candidate_topk_blocks}, got {topk_blocks}")

    tokens, width = logits.shape
    # Inactive tensor rows publish canonical empty pool state.
    active_tokens = tokens if num_tokens is None else max(0, min(tokens, int(num_tokens)))
    # DeepInfer's candidate pool has the fixed 2048-block width (the native sparse prepare's compile-time pitch).
    capacity = FLASH.candidate_topk_blocks
    if width == 0:
        return torch.full((tokens, capacity), -1, dtype=torch.int32), torch.zeros(tokens, dtype=torch.int32)

    lengths = torch.as_tensor(compressed_lens, device=logits.device, dtype=torch.int64)
    if lengths.ndim == 0:
        lengths = lengths.expand(tokens)
    if lengths.ndim != 1 or lengths.numel() != tokens:
        raise ValueError("compressed_lens must provide one causal length per score row")

    visible = lengths.clamp(0, width).clone()
    visible[active_tokens:] = 0
    # Bound the temporary FP32 copy to 8 MiB at 128K without changing the caller's token scores.
    block_scores = logits.new_empty((tokens, (width + block_size - 1) // block_size), dtype=torch.bfloat16)
    columns = torch.arange(width, device=logits.device)
    for start in range(0, tokens, 16):
        chunk = slice(start, start + 16)
        masked = logits[chunk].masked_fill(columns >= visible[chunk, None], -torch.inf)
        if width % block_size:
            masked = F.pad(masked, (0, -width % block_size), value=-torch.inf)
        block_scores[chunk] = masked.unflatten(-1, (-1, block_size)).amax(dim=-1)
    block_scores.clamp_max_(torch.finfo(torch.bfloat16).max)
    valid_blocks = (visible + block_size - 1) // block_size
    rows = torch.where(valid_blocks > 0)[0]
    last = valid_blocks[rows] - 1
    newest = block_scores[rows, last]
    block_scores[rows, last] = torch.where(newest.isnan(), newest, torch.inf)
    ids = golden_select(block_scores, valid_blocks, capacity, num_tokens=active_tokens)
    return ids, valid_blocks.clamp_max(capacity).int()


def golden_index_key(
    latent: torch.Tensor,
    wk: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Project an unrotated compressor latent into a rotated index key."""

    # ``wk`` is the raw torch [out, in] weight (DeepInfer layout).
    projected = torch.matmul(latent.float(), wk.float().T).to(latent.dtype)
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
    from quant import unpack_fp8_nz

    query = golden_mxfp8_linear_grouped_sum(
        qr, unpack_fp8_nz(wq_b), wq_b_scale, output_dtype=torch.bfloat16, scale_alg=qa_scale_alg,
    )
    query = query.unflatten(-1, (weights_proj.shape[0], FLASH.index_head_dim))
    query = golden_index_query_fp4(golden_rope_tail(query, cos, sin))
    weights = (x.float() @ weights_proj.float().T).bfloat16()
    return query, weights
