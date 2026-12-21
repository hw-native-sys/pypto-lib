# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Paged Decode index scoring, request-local Top-K and compact candidate reuse."""
from __future__ import annotations

import torch
import pypto.language as pl

from config import FLASH, INDEX_CACHE_GROUP, T_DYN
from lightning_indexer import (
    CANDIDATE_BLOCK_SIZE, CANDIDATE_TOPK_BLOCKS, INDEX_DIM, INDEX_H, LI_INCLUDES, deep_select,
    golden_index_query_and_weights, golden_index_weighted_sum, golden_select, golden_select_candidate_block_pool,
    indexer_source, publish_index_rows,
)
from quant import dequantize_mxfp4_cache


INDEX_CACHE_FLAT_DYN = pl.dynamic("INDEX_CACHE_FLAT_DYN")
TABLE_FLAT_DYN = pl.dynamic("TABLE_FLAT_DYN")
MQA_LOGITS = indexer_source("PAGED_SCORE")
MQA_METADATA = indexer_source("PAGED_METADATA")
PAGED_SELECT = indexer_source("PAGED_SELECT")


@pl.jit.extern(core_type="aiv", aiv_source=MQA_METADATA, include_dirs=LI_INCLUDES)
def _prepare_request_pages(
    # The sparse schedule reads a fixed candidate pitch and a per-request table stride.
    sparse_blocks: pl.Tensor[[T_DYN, CANDIDATE_TOPK_BLOCKS], pl.INT32],
    context_lens: pl.Tensor[[T_DYN], pl.INT32],
    indices: pl.Tensor[[T_DYN], pl.INT32],
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    physical: pl.Out[pl.Tensor],
    mapping: pl.Out[pl.Tensor],
    stats: pl.Out[pl.Tensor],
    range_costs: pl.Out[pl.Tensor],
    kv_splits: pl.Out[pl.Tensor],
    compact_lens: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
    # 0 = plan_range for every AIV; 1 = build_aiv_interval after the dispatcher synchronizes stage 0.
    stage: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _sparse_score(
    index_scales: pl.Tensor,
    q: pl.Tensor,
    sf_q: pl.Tensor,
    raw_kv: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    physical: pl.Tensor,
    mapping: pl.Tensor,
    kv_splits: pl.Tensor,
    # FIRST writes packed KV; REUSE reads the same allocation in subsequent layers.
    compact: pl.InOut[pl.Tensor],
    logits: pl.Out[pl.Tensor],
    weights_stride: pl.Scalar[pl.INDEX],
    logits_stride: pl.Scalar[pl.INDEX],
    is_first: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=MQA_METADATA, include_dirs=LI_INCLUDES)
def _paged_dense_prepare(
    context_lens: pl.Tensor,
    indices: pl.Tensor,
    metadata: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _dense_score(
    index_scales: pl.Tensor,
    q: pl.Tensor,
    sf_q: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    context_lens: pl.Tensor,
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    indices: pl.Tensor,
    metadata: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=MQA_LOGITS,
    aiv_source=MQA_LOGITS, dual_aiv_dispatch=True, include_dirs=LI_INCLUDES,
)
def _candidate_score(
    index_scales: pl.Tensor,
    q: pl.Tensor,
    sf_q: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    weights: pl.Tensor,
    context_lens: pl.Tensor,
    block_table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    indices: pl.Tensor,
    metadata: pl.Tensor,
    logits: pl.Out[pl.Tensor],
    block_scores: pl.Out[pl.Tensor],
    valid_blocks: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    table_stride: pl.Scalar[pl.INDEX],
    page_stride: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=PAGED_SELECT, include_dirs=LI_INCLUDES)
def _select_request_pages(
    request_ids: pl.Tensor,
    scores: pl.Tensor,
    compact_lens: pl.Tensor,
    pool: pl.Tensor,
    block_tables: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def index_k_publish(
    input: pl.Tensor,
    weight: pl.Tensor,
    angles: pl.Tensor,
    positions: pl.Tensor,
    slots: pl.Tensor,
    key_cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    index_scales: pl.Tensor,
    pair_start: pl.constexpr,
):
    """Index-K RMSNorm, BF16 RoPE, group-32 UE8M0 quantization, and page-owned cache publication."""
    # Page ownership keeps payload and adjacent scale writes on the same AIV.
    workers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="index_k_publish"):
        publish_index_rows(
            input, weight, angles, angles, slots, positions, index_scales, key_cache, num_tokens, page_rows, pair_start,
        )


@pl.jit.inline(auto_scope=False)
def make_paged_sparse_workspace(
    tokens: pl.Scalar[pl.INDEX], table_stride: pl.Scalar[pl.INDEX], page_rows: pl.Scalar[pl.INDEX],
):
    # IDs and mapping keep the native pitch. Only blocks addressable through the table need KV storage.
    blocks = pl.min(CANDIDATE_TOPK_BLOCKS, table_stride * (page_rows // CANDIDATE_BLOCK_SIZE))
    splits_per_group = (4 * blocks + 63) // 64 + 15
    records = 64 * ((tokens + 63) // 64) * splits_per_group + 32 * 16
    physical_count = tokens * (blocks + 32) + 32 * 128
    mapping = pl.create_tensor([tokens, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT16)
    physical = pl.create_tensor([physical_count], dtype=pl.INT32)
    kv_splits = pl.create_tensor([64 * 2 + records * 10], dtype=pl.INT32)
    compact = pl.create_tensor([physical_count * 8 * 68], dtype=pl.UINT8)
    stats = pl.create_tensor([tokens, 4], dtype=pl.INT32)
    range_costs = pl.create_tensor([64], dtype=pl.INT64)
    compact_lens = pl.create_tensor([tokens], dtype=pl.INT32)
    return mapping, physical, kv_splits, compact, stats, range_costs, compact_lens


@pl.jit.inline(auto_scope=False)
def _decode_score_workers():
    pairs = pl.max(1, pl.system.available_aiv_count() // 2)
    return pl.min(32, pl.min(pl.system.available_cluster_count(), pairs))


@pl.jit.inline(auto_scope=False)
def _decode_select_workers(tokens: pl.Scalar[pl.INDEX], num_tokens: pl.Scalar[pl.INT32]):
    # A worker must publish padding even when a rank has no active queries.
    live = pl.min(tokens, pl.cast(num_tokens, pl.INDEX))
    return pl.max(1, pl.min(live, pl.system.available_aiv_count()))


@pl.jit.inline(auto_scope=False)
def prepare_dense_decode(
    lengths: pl.Tensor, request_ids: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    produce_pool: pl.constexpr = False,
):
    """The dense schedule depends on request boundaries and lengths, not on layer weights."""
    # The flat schedule selects the candidate-producing ABI of the shared scorer.
    if produce_pool:
        metadata = pl.create_tensor([66], dtype=pl.INT32)
    else:
        metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
    with pl.spmd(1, name_hint="dense_prepare"):
        _paged_dense_prepare(lengths, request_ids, metadata, num_tokens)
    return metadata


@pl.jit.inline(auto_scope=False)
def score_dense_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    produce_pool: pl.constexpr,
    schedule: pl.Tensor,
    index_scales: pl.Tensor,
):
    tokens = pl.tensor.dim(query, 0)
    page_stride = page_rows * (INDEX_DIM // 2)
    width = table_width * page_rows
    logits_width = (width + 255) // 256 * 256
    # Bound the launch from existing shape metadata without reading back lengths.
    # The scorer strides over all 32 logical partitions, including on smaller devices.
    splits = (width + 511) // 512
    work = pl.max(1, pl.cast(num_tokens, pl.INDEX) * splits)
    score_workers = pl.min(_decode_score_workers(), work)
    select_workers = _decode_select_workers(tokens, num_tokens)
    logits = pl.create_tensor([tokens, logits_width], dtype=pl.BF16)
    if produce_pool:
        block_count = pl.max(1, (width + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE)
        block_width = (block_count + 511) // 512 * 512
        block_scores = pl.create_tensor([tokens, block_width], dtype=pl.BF16)
        valid_blocks = pl.create_tensor([tokens], dtype=pl.INT32)
        with pl.spmd(score_workers, name_hint="dense_candidate_logits") as scored:
            _candidate_score(
                index_scales,
                query, query_scale, key_cache, weights, lengths, table, request_ids, schedule, logits,
                block_scores, valid_blocks, num_tokens, table_stride, page_stride, page_rows,
            )
        with pl.spmd(select_workers, name_hint="candidate_deep_select", deps=[scored]):
            pool_ids = deep_select(
                block_scores, valid_blocks, valid_blocks, pool_ids,
                CANDIDATE_TOPK_BLOCKS, num_tokens, 0,
            )
    else:
        with pl.spmd(score_workers, name_hint="dense_logits") as scored:
            logits = _dense_score(
                index_scales,
                query, query_scale, key_cache, weights, lengths, table, request_ids, schedule, logits,
                num_tokens, table_stride, page_stride, page_rows,
            )
    # Dense Decode maps the sorted logical IDs while they are still resident in UB.
    # The flat table in place of a rank-two candidate pool selects direct mapping.
    with pl.spmd(select_workers, name_hint="dense_deep_select", deps=[scored]):
        output = _select_request_pages(
            request_ids,
            logits, lengths, table, table, output, num_tokens, page_rows, table_stride, table_width,
        )
    return output


@pl.jit.inline(auto_scope=False)
def score_reindex_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor[[T_DYN, CANDIDATE_TOPK_BLOCKS], pl.INT32],
    mapping: pl.Tensor,
    physical: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Tensor,
    stats: pl.Tensor,
    range_costs: pl.Tensor,
    compact_lens: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    index_scales: pl.Tensor,
):
    tokens = pl.tensor.dim(query, 0)
    candidate_width = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE
    # Each worker strides over the fixed metadata partitions on smaller allocations.
    workers = pl.min(64, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="sparse_plan") as planned:
        _prepare_request_pages(
            pool_ids, lengths, request_ids, table, physical, mapping, stats, range_costs, kv_splits, compact_lens,
            num_tokens, table_stride, page_rows, pl.const(0, pl.INT32),
        )
    # Join all plan_range results before any AIV builds compact metadata.
    with pl.spmd(workers, name_hint="sparse_prepare", deps=[planned]) as prepared:
        _prepare_request_pages(
            pool_ids, lengths, request_ids, table, physical, mapping, stats, range_costs, kv_splits, compact_lens,
            num_tokens, table_stride, page_rows, pl.const(1, pl.INT32),
        )
    score_workers = _decode_score_workers()
    select_workers = _decode_select_workers(tokens, num_tokens)
    logits = pl.create_tensor([tokens, candidate_width], dtype=pl.BF16)
    with pl.spmd(score_workers, name_hint="sparse_logits", deps=[prepared]) as scored:
        _sparse_score(
            index_scales,
            query, query_scale, key_cache, weights, physical, mapping, kv_splits, compact, logits,
            INDEX_H, candidate_width, 1, page_rows,
        )
    with pl.spmd(select_workers, name_hint="deep_select_decode", deps=[scored]):
        output = _select_request_pages(
            request_ids,
            logits, compact_lens, pool_ids, table, output, num_tokens, page_rows, table_stride, table_width,
        )
    return output


@pl.jit.inline(auto_scope=False)
def score_reindex_reuse_native(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key_cache: pl.Tensor[[INDEX_CACHE_FLAT_DYN], pl.UINT8],
    table: pl.Tensor[[TABLE_FLAT_DYN], pl.INT32],
    pool_ids: pl.Tensor[[T_DYN, CANDIDATE_TOPK_BLOCKS], pl.INT32],
    mapping: pl.Tensor,
    physical: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Tensor,
    compact_lens: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INDEX],
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    request_ids: pl.Tensor, index_scales: pl.Tensor,
):
    tokens = pl.tensor.dim(query, 0)
    candidate_width = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE
    score_workers = _decode_score_workers()
    select_workers = _decode_select_workers(tokens, num_tokens)
    logits = pl.create_tensor([tokens, candidate_width], dtype=pl.BF16)
    with pl.spmd(score_workers, name_hint="sparse_reuse_logits") as scored:
        _sparse_score(
            index_scales,
            query, query_scale, key_cache, weights, physical, mapping, kv_splits, compact, logits,
            INDEX_H, candidate_width, 0, page_rows,
        )
    with pl.spmd(select_workers, name_hint="deep_select_decode", deps=[scored]):
        output = _select_request_pages(
            request_ids,
            logits, compact_lens, pool_ids, table, output, num_tokens, page_rows, table_stride, table_width,
        )
    return output


def golden_select_qli(scores, physical, lengths, *, produce_pool=False, num_tokens=None):
    """Select physical attention rows and the official sorted candidate blocks."""
    tokens, width = scores.shape
    active = tokens if num_tokens is None else max(0, min(tokens, int(num_tokens)))
    visible = torch.as_tensor(lengths).to(torch.int64).clamp(0, width).clone()
    visible[active:] = 0
    logical = golden_select(scores, visible, FLASH.index_topk, sorted_index=True, num_tokens=active)
    selected = torch.full_like(logical, -1)
    if width:
        selected = physical.gather(1, logical.to(torch.int64).clamp_min(0)).to(torch.int32)
    selected.masked_fill_(logical < 0, -1)
    pool = golden_select_candidate_block_pool(scores, visible) if produce_pool else None
    return selected, pool


def _golden_paged_index_scores(query, weights, keys, table, request_ids, lengths, *, page_rows=128):
    """Score request-local history in token batches with sequential BF16 head accumulation."""
    tokens, heads, dim = query.shape
    width = table.shape[-1] * page_rows
    scores = torch.full((tokens, width), -torch.inf)
    physical = torch.full((tokens, width), -1, dtype=torch.int64)
    for request in request_ids.unique().tolist():
        if not 0 <= request < table.shape[0]:
            continue
        token_ids = (request_ids == request).nonzero().flatten()
        count = max(0, min(int(lengths[token_ids].max()), width))
        logical = torch.arange(count)
        pages = table[request, logical // page_rows].long()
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


def golden_c1a_index_topk(scores, physical, lengths, pool_block_ids):
    """Select from the Reindex pool, including a partial last block."""
    size = FLASH.candidate_block_size
    remaining = lengths.long()[:, None] - pool_block_ids.long() * size
    lengths = remaining.clamp(0, size).masked_fill(pool_block_ids < 0, 0).sum(dim=1)
    selected, _ = golden_select_qli(scores, physical, lengths)
    return selected


def golden_c2a_index(t, qr, index_payload, index_scales, *, qa_scale_alg=0):
    """Score and select C2A paged history with BF16 head reduction."""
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


def mapped_fp4_cache_compare(
    mapping_name: str,
    *,
    mapping_shape: tuple[int, ...],
    block_size: int,
    pool_name: str,
    leading_rank_axis: bool = False,
    max_error_ratio: float = 0.005,
    allow_signed_zero: bool = False,
):
    """Bound sparse E2M1 changes after floating-point model computation.

    The existing mapped comparator keeps every unwritten byte exact and bounds
    differing written bytes by the declared ratio. A second, unconditional gate
    rejects sign changes or a jump over more than one magnitude level in either
    nibble. Callers can opt into treating both encodings of zero as equal for
    the sign check. This is an end-to-end numerical policy,
    not an exact quantizer test or a proof of a floating-point error bound.
    """
    from golden import mapped_pool_ratio_allclose

    mapped = mapped_pool_ratio_allclose(
        mapping_name, mapping_shape=mapping_shape, block_size=block_size,
        leading_rank_axis=leading_rank_axis, pool_name=pool_name,
        atol=0.0, rtol=0.0, max_error_ratio=max_error_ratio,
    )

    def compare(actual, expected, **kwargs):
        if actual.dtype != torch.uint8 or expected.dtype != torch.uint8:
            return False, f"{pool_name}: packed E2M1 payload must have UINT8 storage"
        ok, detail = mapped(actual, expected, **kwargs)
        if not ok:
            return False, detail
        a = actual.detach().cpu().to(torch.int16)
        e = expected.detach().cpu().to(torch.int16)
        sign_bits = torch.bitwise_and(torch.bitwise_xor(a, e), 0x88)
        sign_changed = sign_bits != 0
        if bool(sign_changed.any()):
            changes = sign_bits[sign_changed]
            if allow_signed_zero:
                magnitude = a[sign_changed] | e[sign_changed]
                low_changed = ((changes & 0x08) != 0) & ((magnitude & 0x07) != 0)
                high_changed = ((changes & 0x80) != 0) & ((magnitude & 0x70) != 0)
                changes = low_changed | high_changed
            count = int(torch.count_nonzero(changes))
            if count:
                positions = sign_changed.nonzero()[changes != 0][:4]
                examples = []
                for position in positions.tolist():
                    coordinate = tuple(position)
                    actual_byte = int(a[coordinate])
                    expected_byte = int(e[coordinate])
                    examples.append(f"{coordinate} actual=0x{actual_byte:02x} golden=0x{expected_byte:02x}")
                return False, f"{pool_name}: E2M1 sign changed in {count} byte(s): " + "; ".join(examples)
        low_distance = ((a & 7) - (e & 7)).abs()
        high_distance = (((a >> 4) & 7) - ((e >> 4) & 7)).abs()
        invalid = (low_distance > 1) | (high_distance > 1)
        if bool(invalid.any()):
            return False, f"{pool_name}: E2M1 magnitude skips a level in {int(invalid.sum())} byte(s)"
        return True, ""

    return compare
