# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Reference decode Lightning Indexer goldens: index keys, FP4 queries, scoring and TopK.

The device path is the native DeepInfer port (``indexer_ops.py``); this module holds only
the golden implementations the harnesses compare against.
"""

from __future__ import annotations


import numpy as np
import torch
import torch.nn.functional as F

from config import FLASH, INDEX_CACHE_GROUP
from gemm import golden_mxfp8_linear_grouped_sum
from qkv_proj_rope import golden_rope_tail, golden_rope_interleave
from quant import dequantize_mxfp4_cache, golden_index_query_fp4
from rmsnorm import golden_rms_norm


INDEX_TOPK = FLASH.index_topk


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


def golden_select_qli(scores, physical, lengths, *, pool_capacity=0, sorted_index=True, num_tokens=None):
    """Select physical attention rows and the official sorted candidate blocks."""
    tokens, width = scores.shape
    active = tokens if num_tokens is None else max(0, min(tokens, int(num_tokens)))
    visible = torch.as_tensor(lengths).to(torch.int64).clamp(0, width).clone()
    visible[active:] = 0
    logical = golden_select(scores, visible, 512, sorted_index, active)
    selected = torch.full_like(logical, -1)
    if width:
        selected = physical.gather(1, logical.to(torch.int64).clamp_min(0)).to(torch.int32)
    selected.masked_fill_(logical < 0, -1)
    pool = torch.full((tokens, pool_capacity), -1, dtype=torch.int32)
    if pool_capacity:
        ids, _ = golden_select_candidate_block_pool(scores, visible, num_tokens=active)
        keep = min(ids.shape[1], pool_capacity)
        pool[:, :keep] = ids[:, :keep]
    return selected, pool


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
    masked = logits.masked_fill(torch.arange(width, device=logits.device)[None, :] >= visible[:, None], -torch.inf)
    padded = F.pad(masked, (0, -width % block_size), value=-torch.inf)
    block_scores = padded.unflatten(-1, (-1, block_size)).amax(dim=-1).bfloat16()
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


def _golden_paged_index_scores(query, weights, keys, table, request_ids, lengths, *, page_rows=128):
    """Score request-local history in token batches with sequential BF16 head accumulation."""
    tokens, heads, dim = query.shape
    if table.shape[0] != tokens:
        raise ValueError("decode index_block_table must have one row per query token")
    width = table.shape[-1] * page_rows
    scores = torch.full((tokens, width), -torch.inf)
    physical = torch.full((tokens, width), -1, dtype=torch.int64)
    for request in request_ids.unique().tolist():
        if request < 0:
            continue
        token_ids = (request_ids == request).nonzero().flatten()
        count = max(0, min(int(lengths[token_ids].max()), width))
        logical = torch.arange(count)
        pages = table[token_ids[0], logical // page_rows].long()
        rows = pages * page_rows + logical.remainder(page_rows)
        valid = (pages >= 0) & (rows >= 0) & (rows < keys.shape[0])
        logical, rows = logical[valid], rows[valid]
        if not rows.numel():
            continue
        history = keys[rows].T.float()
        for begin in range(0, token_ids.numel(), 8):
            selected = token_ids[begin:begin + 8]
            visible = logical.unsqueeze(0) < lengths[selected].unsqueeze(-1)
            mapped = rows.unsqueeze(0).expand(selected.numel(), -1).masked_fill(~visible, -1)
            physical[selected[:, None], logical] = mapped
            dots = query[selected].reshape(-1, dim).float() @ history
            dots = dots.reshape(selected.numel(), heads, -1).transpose(0, 1).bfloat16()
            total = golden_index_weighted_sum(dots, weights[selected].T)
            scores[selected[:, None], logical] = total.masked_fill(~visible, -torch.inf)
    return scores, physical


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


def golden_c1a_index_scores(a, qr, index_payload, index_scale, *, qa_scale_alg=0):
    """Rebuild the per-token index scores and the physical row behind every logical column."""
    lengths = a["compressed_lens"]
    iq, weight = golden_index_query_and_weights(
        a["x"], qr, a["index_wq_b"], a["index_wq_b_scale"], a["index_weights_proj"],
        a["rope_cos"], a["rope_sin"], qa_scale_alg=qa_scale_alg,
    )
    keys = dequantize_mxfp4_cache(index_payload, index_scale, INDEX_CACHE_GROUP, "e8m0").bfloat16().flatten(0, 1)[:, 0]
    return _golden_paged_index_scores(iq, weight, keys, a["index_block_table"], a["request_ids"], lengths, page_rows=index_payload.shape[1])


def golden_pool_index_scores(scores, physical, pool_block_ids):
    """Pack dense logical scores into the Reindex block-pool score layout."""
    tokens, dense_width = scores.shape
    capacity = pool_block_ids.shape[-1]
    compact_width = capacity * FLASH.candidate_block_size
    compact_scores = torch.full((tokens, compact_width), -torch.inf, dtype=scores.dtype)
    compact_physical = torch.full((tokens, compact_width), -1, dtype=physical.dtype)
    for token in range(tokens):
        # DeepInfer contract: negative entries mark invalid candidate blocks, so the valid
        # slot count is derived from the ids row itself.
        count = sum(1 for block in pool_block_ids[token].tolist() if block >= 0)
        for slot in range(count):
            block = int(pool_block_ids[token, slot])
            logical_begin = block * FLASH.candidate_block_size
            if block < 0 or logical_begin >= dense_width:
                continue
            logical_end = min(logical_begin + FLASH.candidate_block_size, dense_width)
            compact_begin = slot * FLASH.candidate_block_size
            compact_end = compact_begin + (logical_end - logical_begin)
            compact_scores[token, compact_begin:compact_end] = scores[token, logical_begin:logical_end]
            compact_physical[token, compact_begin:compact_end] = physical[token, logical_begin:logical_end]
    return compact_scores, compact_physical


def golden_c1a_index_topk(scores, physical, lengths, pool_block_ids=None):
    """Run DeepSelect over the visible prefix, including a partial last block."""
    if pool_block_ids is not None:
        size = FLASH.candidate_block_size
        remaining = lengths.long()[:, None] - pool_block_ids.long() * size
        lengths = remaining.clamp(0, size).masked_fill(pool_block_ids < 0, 0).sum(dim=1)
    selected, _ = golden_select_qli(scores, physical, lengths)
    return selected


def golden_c2a_index(t, qr, index_payload, index_scales, *, qa_scale_alg=0):
    """Score and select C2A paged history with BF16 head reduction.

    ``index_payload`` and ``index_scales`` are the DATA and SF views of one fused index cache
    (``unpack_fused_index_cache``), not two independent cache tensors.
    """
    index_values = dequantize_mxfp4_cache(index_payload, index_scales, INDEX_CACHE_GROUP, "e8m0").flatten(0, -2)
    index_q, head_weights = golden_index_query_and_weights(
        t["x"], qr, t["index_wq_b"], t["index_wq_b_scale"], t["index_weights_proj"],
        t["rope_cos"], t["rope_sin"], qa_scale_alg=qa_scale_alg,
    )
    lens = t["compressed_lens"].long()
    keys = index_values.to(torch.bfloat16)
    scores, physical_rows = _golden_paged_index_scores(
        index_q, head_weights, keys, t["index_block_table"], t["token_to_req_indices"], lens, page_rows=index_payload.shape[1],
    )
    selected, _ = golden_select_qli(
        scores, physical_rows, lens, num_tokens=t.get("num_tokens"),
    )
    return selected
