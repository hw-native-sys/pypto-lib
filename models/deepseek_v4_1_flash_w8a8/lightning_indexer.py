# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Candidate block sorting and Torch references shared by the A3 indexers."""

import pypto.language as pl
import torch
import torch.nn.functional as F
from config import FLASH
from config import FLASH as M
from gemm import golden_dynamic_int8
from qkv_proj_rope import golden_rope_tail
from quant import FP4_VALUES, dequantize_mxfp4_cache, quantize_mxfp4_cache

# Model config.
CANDIDATE_BLOCK_SIZE = FLASH.candidate_block_size
CANDIDATE_TOPK_BLOCKS = FLASH.candidate_topk_blocks
CANDIDATE_PAIR_WIDTH = 2 * CANDIDATE_TOPK_BLOCKS

# Candidate block sorting.
CANDIDATE_LEAF_TILE = 8192
CANDIDATE_SHORT_LEAF_TILE = 2048


@pl.jit.inline
def merge_candidate_pairs(
    arena: pl.Tensor,
    left: pl.Scalar[pl.INDEX],
    right: pl.Scalar[pl.INDEX],
    output: pl.Scalar[pl.INDEX],
):
    left_pairs = pl.load(arena, [left, 0], [1, CANDIDATE_PAIR_WIDTH])
    right_pairs = pl.load(arena, [right, 0], [1, CANDIDATE_PAIR_WIDTH])
    temporary = pl.tile.create([1, 2 * CANDIDATE_PAIR_WIDTH], dtype=pl.FP32)
    merged_all = pl.tile.mrgsort(left_pairs, right_pairs, tmp=temporary)
    merged = pl.tile.slice(merged_all, [1, CANDIDATE_PAIR_WIDTH], [0, 0])
    pl.store(merged, [output, 0], arena)


@pl.jit.inline
def merge_candidate_level(
    arena: pl.Tensor,
    base: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INDEX],
):
    output_count = (count + 1) // 2
    for output in pl.range(output_count):
        left = base + 2 * output
        right = left + 1
        if right < base + count:
            merge_candidate_pairs(arena, left, right, base + output)
        else:
            forwarded = pl.load(arena, [left, 0], [1, CANDIDATE_PAIR_WIDTH])
            pl.store(forwarded, [base + output, 0], arena)
    return output_count


@pl.jit.inline
def sort_candidate_leaf(
    scores: pl.Tensor,
    arena: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    block_begin: pl.Scalar[pl.INDEX],
    valid_count: pl.Scalar[pl.INDEX],
    output_slot: pl.Scalar[pl.INDEX],
):
    raw = pl.load(scores, [token, block_begin], [1, CANDIDATE_LEAF_TILE], valid_shape=[1, valid_count])
    padded = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
    floor = pl.tile.full([1, CANDIDATE_LEAF_TILE], dtype=pl.FP32, value=-1e30)
    values = pl.maximum(padded, floor)
    block_begin_i32 = pl.cast(block_begin, pl.INT32)
    indices = pl.add(pl.tile.arange(0, [1, CANDIDATE_LEAF_TILE], dtype=pl.INT32), block_begin_i32)
    pairs = pl.tile.sort32(values, pl.reinterpret_view(indices, pl.UINT32))
    pairs = pl.tile.mrgsort(pairs, block_len=64)
    pairs = pl.tile.mrgsort(pairs, block_len=256)
    pairs = pl.tile.mrgsort(pairs, block_len=1024)
    pairs = pl.tile.mrgsort(pairs, block_len=4096)
    top_pairs = pl.tile.slice(pairs, [1, CANDIDATE_PAIR_WIDTH], [0, 0])
    pl.store(top_pairs, [output_slot, 0], arena)


@pl.jit.inline
def sort_candidate_short_leaf(
    scores: pl.Tensor,
    arena: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    valid_count: pl.Scalar[pl.INDEX],
    output_slot: pl.Scalar[pl.INDEX],
):
    raw = pl.load(scores, [token, 0], [1, CANDIDATE_SHORT_LEAF_TILE], valid_shape=[1, valid_count])
    values = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
    values = pl.maximum(values, -1e30)
    indices = pl.tile.arange(0, [1, CANDIDATE_SHORT_LEAF_TILE], dtype=pl.INT32)
    pairs = pl.tile.sort32(values, pl.reinterpret_view(indices, pl.UINT32))
    pairs = pl.tile.mrgsort(pairs, block_len=64)
    pairs = pl.tile.mrgsort(pairs, block_len=256)
    pairs = pl.tile.mrgsort(pairs, block_len=1024)
    top_pairs = pl.tile.slice(pairs, [1, CANDIDATE_PAIR_WIDTH], [0, 0])
    pl.store(top_pairs, [output_slot, 0], arena)


@pl.jit.inline(auto_scope=False)
def rank_candidate_blocks(
    block_scores: pl.Tensor, arena: pl.Tensor, token: pl.Scalar[pl.INDEX],
    visible: pl.Scalar[pl.INDEX], capacity: pl.Scalar[pl.INDEX], max_leaves: pl.constexpr,
):
    """Rank visible blocks by score, then emit selected IDs in logical order."""
    visible_blocks = (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
    arena_base = token * max_leaves
    count = 0
    if visible_blocks > 0 and visible_blocks <= CANDIDATE_SHORT_LEAF_TILE:
        sort_candidate_short_leaf(block_scores, arena, token, visible_blocks, arena_base)
        count = 1
    elif visible_blocks > 0:
        leaf_count = (visible_blocks + CANDIDATE_LEAF_TILE - 1) // CANDIDATE_LEAF_TILE
        for leaf in pl.range(leaf_count):
            block_begin = leaf * CANDIDATE_LEAF_TILE
            valid_count = pl.min(CANDIDATE_LEAF_TILE, visible_blocks - block_begin)
            sort_candidate_leaf(block_scores, arena, token, block_begin, valid_count, arena_base + leaf)
        count = leaf_count
    if count > 1:
        count = merge_candidate_level(arena, arena_base, count)
    if count > 1:
        count = merge_candidate_level(arena, arena_base, count)
    if count > 1:
        count = merge_candidate_level(arena, arena_base, count)
    if count > 1:
        count = merge_candidate_level(arena, arena_base, count)

    selected_count = pl.min(pl.min(visible_blocks, CANDIDATE_TOPK_BLOCKS), capacity)
    ordered_scores = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.FP32, value=-1e30)
    ordered_indices = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32, value=-1)
    if selected_count > 0:
        root = pl.load(arena, [arena_base, 0], [1, CANDIDATE_PAIR_WIDTH])
        selected = pl.tile.gather_mask(root, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        for lane in pl.range(selected_count):
            block_id = pl.tile.read(selected, [0, lane])
            pl.tile.write(ordered_scores, [0, lane], -pl.cast(pl.cast(block_id, pl.INT32), pl.FP32))
            pl.tile.write(ordered_indices, [0, lane], block_id)
    ordered = pl.tile.sort32(ordered_scores, pl.reinterpret_view(ordered_indices, pl.UINT32))
    ordered = pl.tile.mrgsort(ordered, block_len=64)
    ordered = pl.tile.mrgsort(ordered, block_len=256)
    ordered = pl.tile.mrgsort(ordered, block_len=1024)
    sorted_ids = pl.tile.gather_mask(ordered, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
    return sorted_ids


def index_pool_block_capacity(score_width: int) -> int:
    """Return the aligned compact-pool capacity for one score row."""
    if score_width < 0:
        raise ValueError(f"score_width must be nonnegative, got {score_width}")
    block_size = FLASH.candidate_block_size
    blocks = max(1, (score_width + block_size - 1) // block_size)
    aligned = (blocks + 31) // 32 * 32
    return min(FLASH.candidate_topk_blocks, aligned)


def golden_index_query_fp4(value: torch.Tensor) -> torch.Tensor:
    """Round group-32 index queries to E2M1 with upward E8M0 scales."""
    payload, scales = quantize_mxfp4_cache(value, 32, "e8m0", round_to_even=True)
    return dequantize_mxfp4_cache(payload, scales, 32, "e8m0").to(value.dtype)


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
    if block_size != CANDIDATE_BLOCK_SIZE:
        raise ValueError(f"block_size must be {CANDIDATE_BLOCK_SIZE}, got {block_size}")
    if topk_blocks != CANDIDATE_TOPK_BLOCKS:
        raise ValueError(f"topk_blocks must be {CANDIDATE_TOPK_BLOCKS}, got {topk_blocks}")

    tokens, width = logits.shape
    # Inactive tensor rows publish canonical empty pool state.
    active_tokens = tokens if num_tokens is None else max(0, min(tokens, int(num_tokens)))
    capacity = index_pool_block_capacity(width)
    ids = torch.full((tokens, capacity), -1, dtype=torch.int32, device=logits.device)
    counts = torch.zeros((tokens,), dtype=torch.int32, device=logits.device)
    if width == 0:
        return ids, counts

    lengths = torch.as_tensor(compressed_lens, device=logits.device, dtype=torch.int64)
    if lengths.ndim == 0:
        lengths = lengths.expand(tokens)
    if lengths.ndim != 1 or lengths.numel() != tokens:
        raise ValueError("compressed_lens must provide one causal length per score row")

    padded = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    block_scores = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)
    for token in range(active_tokens):
        visible = max(0, min(int(lengths[token]), width))
        visible_blocks = (visible + block_size - 1) // block_size
        if visible_blocks == 0:
            continue
        selected_count = min(visible_blocks, topk_blocks, capacity)
        # Rank invalid block maxima at the device sort floor.
        scores = block_scores[token, :visible_blocks].clone().clamp_min(-1e30)
        # Include the newest causal block independently of its score.
        scores[visible_blocks - 1] = 1e30
        # Resolve equal block maxima by stable logical order.
        selected = torch.argsort(scores, descending=True, stable=True)[:selected_count].to(torch.int32)
        ids[token, :selected_count] = selected.sort().values
        counts[token] = selected_count
    return ids, counts


def make_index_case(history, *, ties=False, num_tokens=12, request_lens=None):
    """Create page permutations, a zero row, causal boundaries and initialized inactive rows."""
    pages = (history + 127) // 128
    generator = torch.Generator().manual_seed(41051)
    lengths = torch.tensor([0, 1, 127, 128, 129, 511, 512, 513, 8191, 8192, 8193, 16513, 0, 0, 0, 0])
    lengths = lengths.clamp_max(history).int()
    if num_tokens == 1:
        lengths[0] = history
    x = torch.randn(16, M.hidden_size, generator=generator).bfloat16()
    latent = torch.randn(16, M.q_lora_rank, generator=generator).bfloat16()
    latent[1] = 0
    if ties:
        latent.zero_()
    columns = torch.arange(M.index_n_heads * M.index_head_dim)
    weight = torch.zeros(M.q_lora_rank, columns.numel(), dtype=torch.int8)
    weight[columns % M.q_lora_rank, columns] = (columns % 11 - 5).to(torch.int8)
    scale = torch.full((1, columns.numel()), 1.0 / 32)
    heads = torch.arange(M.index_n_heads)
    head_weight = torch.zeros(M.hidden_size, M.index_n_heads, dtype=torch.bfloat16)
    head_weight[heads, heads] = 1.0
    request_ids = torch.zeros(16, dtype=torch.int32)
    requests = 1
    if request_lens is not None:
        requests = len(request_lens)
        num_tokens = sum(len(rows) for rows in request_lens)
        lengths.zero_()
        start = 0
        for request, rows in enumerate(request_lens):
            end = start + len(rows)
            request_ids[start:end] = request
            lengths[start:end] = torch.tensor(rows, dtype=torch.int32)
            start = end
    values = torch.randn(requests * pages + 1, 128, 1, M.index_head_dim, generator=generator).bfloat16()
    cache, scales = quantize_mxfp4_cache(values, 32, "e8m0", round_to_even=True)
    table = torch.stack([torch.randperm(pages, generator=generator) + request * pages
                         for request in range(requests)]).int()
    positions = torch.arange(history - 16, history).float().unsqueeze(-1)
    frequency = 10000.0 ** (-torch.arange(0, 64, 2).float() / 64)
    angles = positions * frequency
    return dict(x=x, latent=latent, query_weight=weight, query_weight_scale=scale,
                weight_projection=head_weight, cos=angles.cos(), sin=angles.sin(),
                cache=cache, cache_scale=scales, table=table,
                request_ids=request_ids, lengths=lengths, num_tokens=num_tokens)


def indexer_reference(inputs):
    """Evaluate exact W8A8 projection, FP4 rounding and the BF16 score boundaries."""
    t = inputs
    tokens, heads, dim = t["x"].shape[0], M.index_n_heads, M.index_head_dim
    width = t["table"].shape[-1] * 128
    projected = golden_dynamic_int8(t["latent"], t["query_weight"], t["query_weight_scale"])
    query = golden_rope_tail(projected.reshape(tokens, heads, dim), t["cos"], t["sin"])
    codes, scales = quantize_mxfp4_cache(query, 32, "e8m0", round_to_even=True)
    rounded = dequantize_mxfp4_cache(codes, scales, 32, "e8m0").bfloat16()
    raw_weights = (t["x"].float() @ t["weight_projection"].float()).bfloat16()
    weights = (raw_weights.float() * (heads * dim) ** -0.5).bfloat16()
    keys = dequantize_mxfp4_cache(t["cache"], t["cache_scale"], 32, "e8m0").bfloat16()
    keys = keys.reshape(-1, dim)
    scores = torch.full((tokens, width), -torch.inf)
    c1a = torch.full((tokens, M.index_topk), -1, dtype=torch.int32)
    c2a = c1a.clone()
    physical = torch.full((tokens, width), -1, dtype=torch.int32)
    for row in range(int(t["num_tokens"])):
        count = int(t["lengths"][row])
        logical = torch.arange(count)
        pages = t["table"][t["request_ids"][row].long(), logical // 128]
        selected = pages.long() * 128 + logical.remainder(128)
        physical[row, :count] = selected.int()
        if not count:
            continue
        dot = (rounded[row].float() @ keys[selected].float().t()).bfloat16()
        product = (dot.float().relu() * weights[row].float().unsqueeze(-1)).bfloat16()
        values = product.float().sum(0).bfloat16().float()
        scores[row, :count] = values
        chosen = torch.argsort(values, descending=True, stable=True)[:M.index_topk]
        c1a[row, :chosen.numel()] = selected[chosen.sort().values].int()
        if count <= M.index_topk:
            c2a[row, :count] = selected.int()
        else:
            c2a[row, :chosen.numel()] = selected[chosen].sort().values.int()
    carrier = torch.stack((FP4_VALUES[(codes & 15).long()], FP4_VALUES[(codes >> 4).long()]), dim=-1)
    carrier = carrier.flatten(-2).to(torch.float8_e4m3fn).view(torch.uint8).flatten(1)
    return dict(codes=codes.flatten(1), fp8_codes=carrier, scales=scales.flatten(1), query=rounded.flatten(1),
                raw_weights=raw_weights, weights=weights, scores=scores, c1a=c1a, c2a=c2a, physical=physical)


def compare_index_scores(actual, expected, *, inputs, **kwargs):
    """Compare valid scores with the standard gate and retain exact masked/tail values."""
    from golden import ratio_allclose

    active = int(inputs["num_tokens"])
    positions = torch.arange(actual.shape[-1]).unsqueeze(0)
    valid = positions < inputs["lengths"].unsqueeze(-1)
    valid[active:] = False
    gate = ratio_allclose(atol=0.003, rtol=0.03, max_error_ratio=0.0)
    passed, detail = gate(actual[valid], expected[valid], inputs=inputs, **kwargs)
    preserved = torch.equal(actual[~valid], expected[~valid])
    return passed and preserved, f"{detail}; exact_mask_and_tail={preserved}"


def compare_pool_scores(actual, expected, *, inputs, **kwargs):
    """Compare compact candidate scores and retain exact invalid and inactive lanes."""
    from golden import ratio_allclose

    active = int(inputs["num_tokens"])
    valid = torch.isfinite(expected)
    valid[active:] = False
    gate = ratio_allclose(atol=0.003, rtol=0.03, max_error_ratio=0.0)
    passed, detail = gate(actual[valid], expected[valid], inputs=inputs, **kwargs)
    preserved = torch.equal(actual[~valid], expected[~valid])
    return passed and preserved, f"{detail}; exact_pool_mask_and_tail={preserved}"
