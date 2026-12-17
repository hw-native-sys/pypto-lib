# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prefill C1A and C2A index-key preparation, paged scoring, and selection."""

from gemm import _gemm_bf16_to_bf16, gemm_bf16_to_bf16

import torch
import torch.nn.functional as F


import pypto.language as pl

from config import CACHE_ROWS_DYN, CP_SIZE
from config import INDEX_CACHE_GROUP, FLASH as M, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN, T_DYN
from rmsnorm import EPS, rms_norm, golden_rms_norm
from quant import quantize_bf16_to_mxfp8, dequantize_mxfp4_cache, golden_index_query_fp4, fp4_e4m3_lut
from lightning_indexer import (
    ATTENTION, INDEX_Q_M_TILE, INDEX_Q_WIDE_M_TILE, KERNEL_DIR, LI_INCLUDES, SCORE, _prefill_score, idx_q_pypto,
)
from gemm import golden_mxfp8_linear_grouped_sum
from qkv_proj_rope import golden_rope_tail, golden_rope_interleave


# model config
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
INDEX_QUERY_WIDTH = M.index_n_heads * INDEX_DIM
CANDIDATE_BLOCK_SIZE = M.candidate_block_size
CANDIDATE_TOPK_BLOCKS = M.candidate_topk_blocks
ALL_FIT_BLOCKS = INDEX_TOPK // CANDIDATE_BLOCK_SIZE
CANDIDATE_PAIR_WIDTH = 2 * CANDIDATE_TOPK_BLOCKS
TOPK_CACHED_PAGES = (M.max_position_embeddings + 127) // 128


PREFILL_SCORE_WORKERS = 12
INDEX_SCORE_SCALE = INDEX_DIM ** -0.5 * INDEX_H ** -0.5
POOL_ROW_TILE = 8
POOL_COUNT_TILE = 256
INDEX_MAX_LOGITS_BYTES = 64 * 1024 * 1024
TOPK_LEAF = 2048
TOPK_PAIR_WIDTH = 2 * INDEX_TOPK
TOPK_GROUP_LEAVES = 2
C1A_DECODE_ROWS = 128
INDEX_ROPE_ROW_TILE = 8
INDEX_ROPE_TILE_WIDTH = INDEX_ROPE_ROW_TILE * ROPE_DIM
C2_INDEX_WORKERS = 64
IDX_SCALES = INDEX_DIM // 32
IDX_PACKED = INDEX_DIM // 2
FP4_MAX_INV = 1.0 / 6.0
FP4_SCALE_FLOOR = 2.0**-9
LEAF = 2048
SORT_FLOOR = -3.0e38

# tiling
M_TILE = 16
INDEX_PROJ_N_TILE = 128
INDEX_PROJ_K_TILE = 256


CANDIDATE_SCORE_TILE = 1024
CANDIDATE_LEAF_TILE = 8192
CANDIDATE_SHORT_LEAF_TILE = 2048
CANDIDATE_MAX_LEAVES = (M.max_position_embeddings // CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_LEAF_TILE + 1
C1A_ALL_FIT, C1A_PAGED_PAIRED, C1A_PAGED_SINGLE, C1A_POOL_PAIRED, C1A_POOL_SINGLE, PAGED_NATIVE = range(6)
INDEX_SCORE_POSITIONS_DYN = pl.dynamic("INDEX_SCORE_POSITIONS_DYN")


@pl.jit.inline(auto_scope=False)
def _quantize_index_query_latent(
    latent: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    route: pl.Tensor[[1], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Pack the BF16 latent and zero-pad it to a complete projection tile."""
    padded_rows = pl.tensor.dim(payload, 0)
    with pl.spmd(16, name_hint="prefill_index_input_quant", deps=[ready]) as quantized:
        worker = pl.tile.get_block_idx()
        blocks = padded_rows // 16 * (Q_LORA // 256)
        if pl.read(route, [0]) == 0:
            blocks = pl.cast(0, pl.INDEX)
        for block in pl.range(worker, blocks, 16):
            row = block // (Q_LORA // 256) * 16
            column = block % (Q_LORA // 256) * 256
            active = pl.max(0, pl.min(16, num_tokens - row))
            if active > 0:
                values, codes = quantize_bf16_to_mxfp8(latent, row, column, active, 16)
                pl.store(values, [row, column], payload)
                flat_codes = pl.reshape(codes, [1, 128])
                pl.store(flat_codes, [0, row * (Q_LORA // 32) + column // 256 * 128], scales)
            else:
                zero_bytes = pl.tile.full([16, 256], dtype=pl.INT8, value=0)
                zeros = pl.reinterpret_view(zero_bytes, pl.FP8E4M3FN)
                zero_codes = pl.tile.full([1, 128], dtype=pl.UINT8, value=0)
                pl.store(zeros, [row, column], payload)
                pl.store(pl.reinterpret_view(zero_codes, pl.FP8E8M0), [0, row * (Q_LORA // 32) + column // 256 * 128], scales)
    return quantized


@pl.jit.inline(auto_scope=False)
def _index_query_carrier(
    packed_result: pl.Tensor,
    query: pl.Tensor,
    route: pl.Tensor[[1], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    projected: pl.Scalar[pl.TASK_ID],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Expand packed FP4 queries for the MXFP8 DSL score accumulator."""
    with pl.spmd(16, name_hint="prefill_index_query_carrier", deps=[projected, ready]) as completed:
        worker = pl.tile.get_block_idx()
        lut = fp4_e4m3_lut()
        active_tokens = num_tokens
        mode = pl.read(route, [0])
        if mode == 0 or mode == PAGED_NATIVE:
            active_tokens = pl.cast(0, pl.INT32)
        for row in pl.range(worker, active_tokens, 16):
            packed_row = pl.tile.load(packed_result, [row, 0], [1, INDEX_QUERY_WIDTH // 2])
            signed_bytes = pl.reinterpret_view(packed_row, pl.INT8)
            byte_values = pl.ands(pl.cast(signed_bytes, pl.INT16), 255)
            low = pl.ands(byte_values, 15)
            high = pl.ands(pl.shrs(byte_values, 4), 15)
            temporary = pl.tile.create([1, 32], dtype=pl.UINT8)
            low_bytes = pl.tile.gather(lut, low, temporary)
            high_bytes = pl.tile.gather(lut, high, temporary)
            words = pl.or_(low_bytes, pl.shls(high_bytes, 8))
            signed = pl.reinterpret_view(words, pl.INT8, shape=[1, INDEX_QUERY_WIDTH])
            carrier = pl.reinterpret_view(signed, pl.FP8E4M3FN)
            pl.store(carrier, [row, 0], query)
    return completed


@pl.jit.inline
def publish_index_cache(
    value: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    scales: pl.Tensor[
        [INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP],
        pl.FP8E8M0,
    ],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Publish index-key rows as group-32 MXFP4 with E8M0 scales."""
    cache_rows = pl.tensor.dim(cache, 0) * pl.tensor.dim(cache, 1)
    cache_flat = pl.reshape(cache, [cache_rows, INDEX_DIM // 2])
    scale_flat = pl.reshape(scales, [cache_rows, INDEX_DIM // INDEX_CACHE_GROUP])
    with pl.spmd(32, name_hint="c1a_index_publish") as publish_tid:
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, num_tokens, 32):
            slot_i64 = pl.read(slots, [token])
            if slot_i64 >= 0:
                slot = pl.cast(slot_i64, pl.INDEX)
                source = pl.cast(pl.load(value, [token, 0], [1, INDEX_DIM]), pl.FP32)
                source_groups = pl.reshape(source, [INDEX_DIM // INDEX_CACHE_GROUP, INDEX_CACHE_GROUP])
                grouped = pl.tile.full([8, INDEX_CACHE_GROUP], dtype=pl.FP32, value=0.0)
                grouped[:INDEX_DIM // INDEX_CACHE_GROUP, :] = source_groups
                maximum_tmp = pl.create_tile([8, 128], dtype=pl.FP32)
                maximum = pl.row_max(pl.abs(grouped), tmp_tile=maximum_tmp)
                raw_scale = pl.maximum(pl.mul(maximum, 1.0 / 6.0), 2.0**-126)
                bits = pl.reinterpret_view(raw_scale, pl.INT32)
                exponent = pl.shrs(pl.add(bits, 8388607), 23)
                scale = pl.reinterpret_view(pl.shls(exponent, 23), pl.FP32)
                normalized = pl.reshape(pl.row_expand_div(grouped, scale), [1, 8 * INDEX_CACHE_GROUP])
                padded = pl.tile.full([1, HEAD_DIM], dtype=pl.FP32, value=0.0)
                padded[:, :8 * INDEX_CACHE_GROUP] = normalized
                magnitude = pl.minimum(pl.abs(padded), 6.0)
                delta0 = pl.reinterpret_view(pl.sub(magnitude, 0.25), pl.INT32)
                delta1 = pl.reinterpret_view(pl.sub(magnitude, 0.75), pl.INT32)
                delta2 = pl.reinterpret_view(pl.sub(magnitude, 1.25), pl.INT32)
                delta3 = pl.reinterpret_view(pl.sub(magnitude, 1.75), pl.INT32)
                delta4 = pl.reinterpret_view(pl.sub(magnitude, 2.5), pl.INT32)
                delta5 = pl.reinterpret_view(pl.sub(magnitude, 3.5), pl.INT32)
                delta6 = pl.reinterpret_view(pl.sub(magnitude, 5.0), pl.INT32)
                step0 = pl.shrs(pl.sub(delta0, 1), 31)
                step1 = pl.shrs(delta1, 31)
                step2 = pl.shrs(pl.sub(delta2, 1), 31)
                step3 = pl.shrs(delta3, 31)
                step4 = pl.shrs(pl.sub(delta4, 1), 31)
                step5 = pl.shrs(delta5, 31)
                step6 = pl.shrs(pl.sub(delta6, 1), 31)
                lower = pl.add(pl.add(step0, step1), pl.add(step2, step3))
                upper = pl.add(pl.add(step4, step5), pl.add(step6, 7))
                unsigned = pl.add(lower, upper)
                sign = pl.ands(pl.shrs(pl.reinterpret_view(padded, pl.INT32), 28), 8)
                payload_codes = pl.or_(unsigned, sign)
                pair_ids = pl.tile.arange(0, [1, HEAD_DIM // 2], dtype=pl.INT32)
                low_indices = pl.mul(pair_ids, 2)
                high_indices = pl.add(low_indices, 1)
                low_tmp = pl.create_tile([1, HEAD_DIM // 2], dtype=pl.INT32)
                high_tmp = pl.create_tile([1, HEAD_DIM // 2], dtype=pl.INT32)
                low = pl.tile.gather(payload_codes, low_indices, low_tmp)
                high = pl.tile.gather(payload_codes, high_indices, high_tmp)
                packed = pl.reshape(
                    pl.cast(pl.add(low, pl.shls(high, 4)), pl.UINT8),
                    [1, HEAD_DIM // 2],
                )
                payload_bytes = pl.tile.slice(packed, [1, INDEX_DIM // 2], [0, 0])
                pl.store(payload_bytes, [slot, 0], cache_flat)
                exponent_row = pl.reshape(exponent, [1, 8])
                exponent_padded = pl.tile.full([1, 32], dtype=pl.INT32, value=0)
                exponent_padded[:, :8] = exponent_row
                signed_exponent = pl.sub(
                    exponent_padded,
                    pl.mul(pl.shrs(exponent_padded, 7), 256),
                )
                codes = pl.reinterpret_view(pl.cast(signed_exponent, pl.INT8), pl.UINT8)
                encoded = pl.reinterpret_view(codes, pl.FP8E8M0)
                encoded = pl.tile.set_validshape(
                    encoded,
                    1,
                    INDEX_DIM // INDEX_CACHE_GROUP,
                )
                pl.store(
                    encoded,
                    [slot, 0],
                    scale_flat,
                )
    return publish_tid




@pl.jit.inline
def materialize_index_topk(
    scores: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    pool_ids: pl.Tensor,
    output: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    token: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    cutoff: pl.Scalar[pl.FP32],
    tie_quota: pl.Scalar[pl.INDEX],
    pool: pl.constexpr,
):
    """Compact winners in logical order and gather physical pages from UB."""
    request = pl.cast(pl.read(request_ids, [token]), pl.INDEX)
    table_width = pl.tensor.dim(block_table, 1)
    valid_pages = pl.min(table_width, TOPK_CACHED_PAGES)
    raw_pages = pl.load(block_table, [request, 0], [1, TOPK_CACHED_PAGES], valid_shape=[1, valid_pages])
    pages = pl.tile.fillpad(raw_pages, pad_value=pl.PadValue.zero)
    empty_blocks = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32, value=0)
    pool_blocks = pl.tile.fillpad(empty_blocks, pad_value=pl.PadValue.zero)
    if pool:
        pool_width = pl.tensor.dim(pool_ids, 1)
        raw_blocks = pl.load(pool_ids, [token, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, pool_width])
        pool_blocks = pl.tile.fillpad(raw_blocks, pad_value=pl.PadValue.zero)
    pl.store(pl.tile.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1), [token, 0], output)
    ones = pl.tile.full([1, 256], dtype=pl.FP32, value=1.0)
    lanes = pl.tile.arange(0, [1, 256], dtype=pl.INT32)
    lane_origin = pl.tile.full([1, 256], dtype=pl.INT32, value=256)
    # Unique integer lane keys: selected=256-lane, discarded=0.
    priority_fp32 = pl.cast(pl.sub(lane_origin, lanes), pl.FP32)
    tmp = pl.tile.create([1, 256], dtype=pl.UINT8)
    count = pl.cast(0, pl.INDEX)
    remaining = tie_quota
    for start in pl.range(0, width, 256):
        if count < INDEX_TOPK:
            valid = pl.min(256, width - start)
            raw = pl.load(scores, [token, start], [1, 256], valid_shape=[1, valid])
            values = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
            strict = pl.tile.select(pl.tile.cmps(values, cutoff, cmp_type=4), ones, 0.0)
            ties = pl.tile.full([1, 256], dtype=pl.FP32, value=0.0)
            if remaining > 0:
                eq = pl.tile.select(pl.tile.cmps(values, cutoff, cmp_type=0), ones, 0.0)
                eq_valid = pl.tile.cmps(lanes, pl.cast(valid, pl.INT32), cmp_type=2)
                eq = pl.tile.select(eq_valid, eq, 0.0)
                eq_sums64 = pl.col_sum(pl.reshape(eq, [4, 64]))
                eq_sums8 = pl.col_sum(pl.reshape(eq_sums64, [8, 8]))
                available = pl.cast(0, pl.INDEX)
                for eq_lane in pl.unroll(8):
                    eq_partial = pl.cast(pl.tile.read(eq_sums8, [0, eq_lane]), pl.INT32)
                    available = available + pl.cast(eq_partial, pl.INDEX)
                take = pl.min(available, remaining)
                if take > 0:
                    if take == available:
                        ties = eq
                    else:
                        # Only the chunk crossing the tie quota needs this boundary.
                        tie_keys = pl.mul(eq, priority_fp32)
                        tie_pairs = pl.tile.sort32(tie_keys, pl.reinterpret_view(lanes, pl.UINT32))
                        tie_pairs = pl.tile.mrgsort(tie_pairs, block_len=64)
                        tie_left = pl.tile.slice(tie_pairs, [1, 256], [0, 0])
                        tie_right = pl.tile.slice(tie_pairs, [1, 256], [0, 256])
                        tie_tmp = pl.tile.create([1, 512], dtype=pl.FP32)
                        tie_merged = pl.tile.mrgsort(tie_left, tie_right, tmp=tie_tmp)
                        equal_keys = pl.tile.gather_mask(tie_merged, mask_pattern=pl.tile.MaskPattern.P0101)
                        last_key = pl.cast(pl.tile.read(equal_keys, [0, take - 1]), pl.INT32)
                        boundary = pl.cast(256, pl.INT32) - last_key
                        ties = pl.tile.select(pl.tile.cmps(lanes, boundary, cmp_type=3), eq, 0.0)
                    remaining = remaining - take
            keep = pl.maximum(strict, ties)
            keep_valid = pl.tile.set_validshape(keep, 1, valid)
            keep_padded = pl.tile.fillpad(keep_valid, pad_value=pl.PadValue.zero)
            keep_sums64 = pl.col_sum(pl.reshape(keep_padded, [4, 64]))
            keep_sums8 = pl.col_sum(pl.reshape(keep_sums64, [8, 8]))
            keep_count = pl.cast(0, pl.INDEX)
            for keep_lane in pl.unroll(8):
                keep_partial = pl.cast(pl.tile.read(keep_sums8, [0, keep_lane]), pl.INT32)
                keep_count = keep_count + pl.cast(keep_partial, pl.INDEX)
            selected_count = pl.min(keep_count, INDEX_TOPK - count)
            if selected_count > 0:
                order_keys = pl.mul(keep_padded, priority_fp32)
                order_pairs = pl.tile.sort32(order_keys, pl.reinterpret_view(lanes, pl.UINT32))
                order_pairs = pl.tile.mrgsort(order_pairs, block_len=64)
                order_left = pl.tile.slice(order_pairs, [1, 256], [0, 0])
                order_right = pl.tile.slice(order_pairs, [1, 256], [0, 256])
                order_tmp = pl.tile.create([1, 512], dtype=pl.FP32)
                order_merged = pl.tile.mrgsort(order_left, order_right, tmp=order_tmp)
                order_keys = pl.tile.gather_mask(order_merged, mask_pattern=pl.tile.MaskPattern.P0101)
                offsets_i32 = pl.sub(lane_origin, pl.cast(order_keys, pl.INT32))
                compact_valid = pl.tile.set_validshape(offsets_i32, 1, selected_count)
                compact_safe = pl.tile.fillpad(compact_valid, pad_value=pl.PadValue.zero)
                logical = pl.add(compact_safe, pl.cast(start, pl.INT32))
                if pool:
                    block_indices = pl.tile.shrs(logical, 3)
                    blocks = pl.tile.gather(pool_blocks, block_indices, tmp)
                    logical = pl.add(pl.mul(blocks, CANDIDATE_BLOCK_SIZE), pl.ands(logical, 7))
                page_indices = pl.tile.shrs(logical, 7)
                if start < TOPK_CACHED_PAGES * 128:
                    page_ids = pl.tile.gather(pages, page_indices, tmp)
                else:
                    # A scan chunk spans at most two pages; keep gathers within this bank.
                    first_page = start // 128
                    bank_valid = pl.min(8, table_width - first_page)
                    bank_raw = pl.load(block_table, [request, first_page], [1, 8], valid_shape=[1, bank_valid])
                    bank = pl.tile.fillpad(bank_raw, pad_value=pl.PadValue.zero)
                    local_pages = pl.sub(page_indices, pl.cast(first_page, pl.INT32))
                    page_ids = pl.tile.gather(bank, local_pages, tmp)
                offsets = pl.sub(logical, pl.mul(page_indices, 128))
                physical = pl.add(pl.mul(page_ids, 128), offsets)
                pl.store(pl.tile.set_validshape(physical, 1, selected_count), [token, count], output)
                count = count + selected_count
    return output


@pl.jit.inline
def _merge_candidate_pairs(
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
def _merge_candidate_level(
    arena: pl.Tensor,
    base: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INDEX],
):
    output_count = (count + 1) // 2
    for output in pl.range(output_count):
        left = base + 2 * output
        right = left + 1
        if right < base + count:
            _merge_candidate_pairs(arena, left, right, base + output)
        else:
            forwarded = pl.load(arena, [left, 0], [1, CANDIDATE_PAIR_WIDTH])
            pl.store(forwarded, [base + output, 0], arena)
    return output_count


@pl.jit.inline
def _sort_candidate_leaf(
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
def _sort_candidate_short_leaf(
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
def select_candidate_block_pool(
    index_scores: pl.Tensor[[T_DYN, INDEX_SCORE_POSITIONS_DYN], pl.FP32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Publish sorted logical candidate block IDs and per-query counts."""
    tokens = pl.tensor.dim(index_scores, 0)
    positions = pl.tensor.dim(index_scores, 1)
    capacity = pl.tensor.dim(pool_block_ids, 1)
    block_count = (positions + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
    padded_block_count = (block_count + CANDIDATE_LEAF_TILE - 1) // CANDIDATE_LEAF_TILE * CANDIDATE_LEAF_TILE
    score_tiles = (block_count + CANDIDATE_SCORE_TILE - 1) // CANDIDATE_SCORE_TILE
    active_tokens = pl.cast(num_tokens, pl.INDEX)
    if active_tokens < 0:
        active_tokens = pl.cast(0, pl.INDEX)
    if active_tokens > tokens:
        active_tokens = pl.cast(tokens, pl.INDEX)
    complete = pl.array.create(1, pl.TASK_ID)
    if block_count <= pl.min(capacity, CANDIDATE_TOPK_BLOCKS):
        # Every visible block is selected, including the causal tail.
        with pl.spmd(32, name_hint="c1a_pool_all_blocks") as all_blocks:
            worker = pl.tile.get_block_idx()
            block_ids = pl.tile.arange(0, [1, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32)
            for token in pl.range(worker, tokens, 32):
                visible = pl.cast(0, pl.INDEX)
                if token < active_tokens:
                    visible = pl.min(pl.max(pl.read(compressed_lens, [token]), 0), positions)
                count = (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                valid = pl.tile.cmps(block_ids, pl.cast(count, pl.INT32), cmp_type=2)
                ids = pl.tile.select(valid, block_ids, -1)
                pl.store(pl.tile.set_validshape(ids, 1, capacity), [token, 0], pool_block_ids)
        complete[0] = all_blocks
    else:
        block_scores = pl.create_tensor([tokens, padded_block_count], dtype=pl.FP32)
        # Dispatch one guarded work item for an empty batch.
        score_task_tokens = pl.max(active_tokens, pl.cast(1, pl.INDEX))
        score_task_tiles = pl.max(score_tiles, pl.cast(1, pl.INDEX))

        with pl.spmd(
            32,
            name_hint="c1a_pool_block_scores",
        ):
            worker = pl.tile.get_block_idx()
            for work in pl.range(worker, score_task_tokens * score_task_tiles, 32):
                token = work // score_task_tiles
                score_tile = work % score_task_tiles
                if token < active_tokens and score_tile < score_tiles:
                    block_begin = score_tile * CANDIDATE_SCORE_TILE
                    position_begin = block_begin * CANDIDATE_BLOCK_SIZE
                    valid_blocks = pl.min(CANDIDATE_SCORE_TILE, block_count - block_begin)
                    valid_positions = pl.min(CANDIDATE_SCORE_TILE * CANDIDATE_BLOCK_SIZE, positions - position_begin)
                    raw = pl.load(
                        index_scores,
                        [token, position_begin],
                        [1, CANDIDATE_SCORE_TILE * CANDIDATE_BLOCK_SIZE],
                        valid_shape=[1, valid_positions],
                    )
                    padded = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
                    grouped = pl.reshape(padded, [CANDIDATE_SCORE_TILE, CANDIDATE_BLOCK_SIZE])
                    reduce_tmp = pl.create_tile([CANDIDATE_SCORE_TILE, CANDIDATE_BLOCK_SIZE], dtype=pl.FP32)
                    maxima = pl.reshape(pl.row_max(grouped, tmp_tile=reduce_tmp), [1, CANDIDATE_SCORE_TILE])
                    visible = pl.min(pl.max(pl.read(compressed_lens, [token]), 0), positions)
                    if visible > 0:
                        last_block = (visible - 1) // CANDIDATE_BLOCK_SIZE
                        if last_block >= block_begin and last_block < block_begin + valid_blocks:
                            pl.tile.write(maxima, [0, last_block - block_begin], 1e30)
                    maxima = pl.tile.set_validshape(maxima, 1, valid_blocks)
                    pl.store(maxima, [token, block_begin], block_scores)

        arena = pl.create_tensor([tokens * CANDIDATE_MAX_LEAVES, CANDIDATE_PAIR_WIDTH], dtype=pl.FP32)
        with pl.spmd(32, name_hint="c1a_pool_block_select") as pool_tid:
            worker = pl.tile.get_block_idx()
            for token in pl.range(worker, tokens, 32):
                sorted_ids = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32, value=-1)
                if token < active_tokens:
                    visible = pl.min(pl.max(pl.read(compressed_lens, [token]), 0), positions)
                    visible_blocks = (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                    arena_base = token * CANDIDATE_MAX_LEAVES
                    count = 0
                    if visible_blocks > 0 and visible_blocks <= CANDIDATE_SHORT_LEAF_TILE:
                        _sort_candidate_short_leaf(block_scores, arena, token, visible_blocks, arena_base)
                        count = 1
                    elif visible_blocks > 0:
                        leaf_count = (visible_blocks + CANDIDATE_LEAF_TILE - 1) // CANDIDATE_LEAF_TILE
                        for leaf in pl.range(leaf_count):
                            block_begin = leaf * CANDIDATE_LEAF_TILE
                            valid_count = pl.min(CANDIDATE_LEAF_TILE, visible_blocks - block_begin)
                            _sort_candidate_leaf(block_scores, arena, token, block_begin, valid_count, arena_base + leaf)
                        count = leaf_count
                    if count > 1:
                        count = _merge_candidate_level(arena, arena_base, count)
                    if count > 1:
                        count = _merge_candidate_level(arena, arena_base, count)
                    if count > 1:
                        count = _merge_candidate_level(arena, arena_base, count)
                    if count > 1:
                        count = _merge_candidate_level(arena, arena_base, count)

                    selected_count = pl.min(pl.min(visible_blocks, CANDIDATE_TOPK_BLOCKS), capacity)
                    ordered_scores = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.FP32, value=-1e30)
                    ordered_indices = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32, value=-1)
                    if selected_count > 0:
                        root = pl.load(arena, [arena_base, 0], [1, CANDIDATE_PAIR_WIDTH])
                        selected = pl.tile.gather_mask(root, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                        for lane in pl.range(selected_count):
                            block_id = pl.tile.read(selected, [0, lane])
                            pl.tile.write(ordered_scores, [0, lane], -pl.cast(block_id, pl.FP32))
                            pl.tile.write(ordered_indices, [0, lane], block_id)
                    ordered = pl.tile.sort32(ordered_scores, pl.reinterpret_view(ordered_indices, pl.UINT32))
                    ordered = pl.tile.mrgsort(ordered, block_len=64)
                    ordered = pl.tile.mrgsort(ordered, block_len=256)
                    ordered = pl.tile.mrgsort(ordered, block_len=1024)
                    sorted_ids = pl.tile.gather_mask(ordered, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                # Publish the sorted prefix and -1 padding as one aligned pool row.
                pl.store(pl.tile.set_validshape(sorted_ids, 1, capacity), [token, 0], pool_block_ids)
        complete[0] = pool_tid
    # Publish cache-line-sharing counts from one worker after the ID rows.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="c1a_pool_count_publish", deps=[complete[0]]) as counts_tid:
        for publish_token in pl.range(tokens):
            published_count = pl.cast(0, pl.INT32)
            if publish_token < active_tokens:
                publish_visible = pl.min(pl.max(pl.read(compressed_lens, [publish_token]), 0), positions)
                publish_blocks = (publish_visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                published_count = pl.cast(pl.min(pl.min(publish_blocks, CANDIDATE_TOPK_BLOCKS), capacity), pl.INT32)
            pl.write(pool_block_counts, [publish_token], published_count)
    return counts_tid


@pl.jit.inline
def _index_rope(
    x: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    max_workers: pl.constexpr,
):
    """Rotate index-key rows in tiles, preserving BF16 publication."""
    blocks = (num_tokens + INDEX_ROPE_ROW_TILE - 1) // INDEX_ROPE_ROW_TILE
    workers = pl.max(1, pl.min(blocks, max_workers))
    for worker in pl.spmd(workers, name_hint="prefill_index_rope"):
        for block in pl.range(worker, blocks, workers):
            token = block * INDEX_ROPE_ROW_TILE
            rows = pl.min(INDEX_ROPE_ROW_TILE, num_tokens - token)
            nope = pl.load(x, [token, 0], [INDEX_ROPE_ROW_TILE, INDEX_DIM - ROPE_DIM], valid_shape=[rows, INDEX_DIM - ROPE_DIM])
            pl.store(nope, [token, 0], output)
            tail = pl.load(x, [token, INDEX_DIM - ROPE_DIM], [INDEX_ROPE_ROW_TILE, ROPE_DIM], valid_shape=[rows, ROPE_DIM])
            wide = pl.cast(tail, pl.FP32)
            packed = pl.reshape(pl.set_validshape(wide, INDEX_ROPE_ROW_TILE, ROPE_DIM), [1, INDEX_ROPE_TILE_WIDTH])
            even = pl.tile.gather_mask(packed, mask_pattern=pl.tile.MaskPattern.P0101)
            odd = pl.tile.gather_mask(packed, mask_pattern=pl.tile.MaskPattern.P1010)
            c = pl.load(cos, [token, 0], [INDEX_ROPE_ROW_TILE, ROPE_DIM // 2], valid_shape=[rows, ROPE_DIM // 2])
            s = pl.load(sin, [token, 0], [INDEX_ROPE_ROW_TILE, ROPE_DIM // 2], valid_shape=[rows, ROPE_DIM // 2])
            cosine = pl.reshape(pl.set_validshape(c, INDEX_ROPE_ROW_TILE, ROPE_DIM // 2), [1, INDEX_ROPE_TILE_WIDTH // 2])
            sine = pl.reshape(pl.set_validshape(s, INDEX_ROPE_ROW_TILE, ROPE_DIM // 2), [1, INDEX_ROPE_TILE_WIDTH // 2])
            real = pl.sub(pl.mul(even, cosine), pl.mul(odd, sine))
            imag = pl.add(pl.mul(even, sine), pl.mul(odd, cosine))
            halves = pl.create_tile([1, INDEX_ROPE_TILE_WIDTH], dtype=pl.FP32)
            halves = pl.tile.assemble(halves, real, [0, 0])
            halves = pl.tile.assemble(halves, imag, [0, INDEX_ROPE_TILE_WIDTH // 2])
            lanes = pl.tile.arange(0, [1, INDEX_ROPE_TILE_WIDTH], dtype=pl.INT32)
            parity = pl.ands(lanes, 1)
            pair = pl.shrs(lanes, 1)
            addresses = pl.add(pair, pl.mul(parity, INDEX_ROPE_TILE_WIDTH // 2))
            gather_tmp = pl.create_tile([1, INDEX_ROPE_TILE_WIDTH], dtype=pl.INT32)
            rotated = pl.tile.gather(halves, addresses, gather_tmp)
            rounded = pl.cast(rotated, pl.BF16, mode="rint")
            result = pl.reshape(rounded, [INDEX_ROPE_ROW_TILE, ROPE_DIM])
            pl.store(pl.set_validshape(result, rows, ROPE_DIM), [token, INDEX_DIM - ROPE_DIM], output)
    return output


@pl.jit.inline
def _scale_index_weights(
    projected_weights: pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
    output: pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
    route: pl.Tensor[[1], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    scale_blocks = (num_tokens + M_TILE - 1) // M_TILE
    scale_workers = pl.max(pl.min(scale_blocks, 8), 1)
    with pl.spmd(scale_workers, name_hint="c1a_index_weights_scale") as weights_tid:
        worker = pl.tile.get_block_idx()
        active_blocks = scale_blocks
        mode = pl.read(route, [0])
        if mode == 0 or mode == PAGED_NATIVE:
            active_blocks = pl.cast(0, pl.INDEX)
        for block in pl.range(worker, active_blocks, scale_workers):
            token = block * M_TILE
            rows = pl.min(M_TILE, num_tokens - token)
            projected = pl.slice(projected_weights, [M_TILE, INDEX_H], [token, 0], valid_shape=[rows, INDEX_H])
            scaled = pl.mul(pl.cast(projected, pl.FP32), INDEX_SCORE_SCALE)
            rounded = pl.cast(scaled, pl.BF16, mode="rint")
            output[token:token + M_TILE, :] = pl.set_validshape(rounded, rows, INDEX_H)
    return weights_tid


@pl.jit.inline(auto_scope=False)
def _prefill_index_scores(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    tile_n: pl.constexpr,
    query_tile: pl.constexpr,
    pool: pl.constexpr,
    head_rows: pl.constexpr,
    part_rows: pl.constexpr,
    route: pl.Tensor[[1], pl.INT32],
    required_mode: pl.constexpr,
):
    """Score paged or compact-pool MX index keys."""
    groups = pl.cast((num_tokens + query_tile - 1) // query_tile, pl.INDEX)
    width = pl.tensor.dim(output, 1)
    capacity = pl.tensor.dim(pool_ids, 1)
    prefix_rows = groups + 1
    prefix = pl.create_tensor([prefix_rows], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_index_plan", deps=[ready]) as plan_tid:
        total = pl.cast(0, pl.INDEX)
        pl.write(prefix, [0], pl.cast(total, pl.INT32))
        active_groups = groups
        if required_mode != 0:
            if pl.read(route, [0]) != required_mode:
                active_groups = pl.cast(0, pl.INDEX)
        for group in pl.range(active_groups):
            visible = pl.cast(0, pl.INDEX)
            for row in pl.unroll(query_tile):
                token = group * query_tile + row
                if token < num_tokens:
                    length = pl.cast(pl.max(0, pl.read(lengths, [token])), pl.INDEX)
                    if pool:
                        length = pl.min(capacity, pl.max(0, pl.read(pool_counts, [token]))) * 8
                    visible = pl.max(visible, pl.min(length, width))
            total = total + (visible + tile_n - 1) // tile_n
            pl.write(prefix, [group + 1], pl.cast(total, pl.INT32))

    output_panels = (width + 127) // 128
    with pl.spmd(32, name_hint="prefill_index_score_clear", deps=[ready]) as clear_tid:
        worker = pl.tile.get_block_idx()
        active_tokens = num_tokens
        if required_mode != 0:
            if pl.read(route, [0]) != required_mode:
                active_tokens = pl.cast(0, pl.INT32)
        for work in pl.range(worker, active_tokens * output_panels, 32):
            token = work // output_panels
            begin = (work % output_panels) * 128
            clear_value = pl.reinterpret_view(pl.tile.full([1, 128], dtype=pl.INT32, value=-8388608), pl.FP32)
            pl.store(pl.set_validshape(clear_value, 1, pl.min(128, width - begin)), [token, begin], output)

    cache_pages = pl.tensor.dim(cache, 0)
    page_rows = pl.tensor.dim(cache, 1)
    cache_rows = cache_pages * page_rows
    packed_flat = pl.reshape(cache, [cache_rows, INDEX_DIM // 2])
    scale_rows = cache_rows // 8
    scale_flat = pl.reshape(cache_scale, [scale_rows, 32])
    # Keep each transposed C1A page contiguous. The Cube reads a whole
    # page, while compact pools address individual eight-key groups.
    decoded_rows = cache_pages * INDEX_DIM
    decoded_cols = page_rows
    if pool:
        decoded_rows = cache_rows
        decoded_cols = INDEX_DIM
    decoded_keys = pl.create_tensor([decoded_rows, decoded_cols], dtype=pl.FP8E4M3FN)
    decode_workers = pl.max(1, pl.min(pl.system.available_aiv_count(), cache_rows // C1A_DECODE_ROWS))
    with pl.spmd(decode_workers, name_hint="prefill_index_cache_decode", deps=[ready]) as decoded_tid:
        decode_worker = pl.tile.get_block_idx()
        decode_lut = fp4_e4m3_lut()
        request_count = pl.tensor.dim(block_table, 0)
        if required_mode != 0:
            if pl.read(route, [0]) != required_mode:
                request_count = pl.cast(0, pl.INDEX)
        first_page = cache_pages
        end_page = pl.cast(0, pl.INDEX)
        for decode_request in pl.range(request_count):
            decode_visible = pl.cast(0, pl.INDEX)
            for decode_token in pl.range(num_tokens):
                if pl.read(request_ids, [decode_token]) == decode_request:
                    decode_visible = pl.max(decode_visible, pl.cast(pl.read(lengths, [decode_token]), pl.INDEX))
            columns = pl.min(pl.tensor.dim(block_table, 1), (decode_visible + page_rows - 1) // page_rows)
            for column in pl.range(columns):
                decode_page = pl.read(block_table, [decode_request, column])
                if decode_page >= 0 and decode_page < cache_pages:
                    first_page = pl.min(first_page, pl.cast(decode_page, pl.INDEX))
                    end_page = pl.max(end_page, pl.cast(decode_page, pl.INDEX) + 1)
        # Keep physical addressing, including shared and fragmented pages.
        first_row = first_page * page_rows // C1A_DECODE_ROWS * C1A_DECODE_ROWS
        for decode_row in pl.range(first_row + decode_worker * C1A_DECODE_ROWS, end_page * page_rows, decode_workers * C1A_DECODE_ROWS):
            decode_packed = pl.load(packed_flat, [decode_row, 0], [C1A_DECODE_ROWS, INDEX_DIM // 2])
            decode_signed = pl.reinterpret_view(decode_packed, pl.INT8)
            decode_bytes = pl.ands(pl.cast(decode_signed, pl.INT16), 255)
            decode_low = pl.ands(decode_bytes, 15)
            decode_high = pl.ands(pl.shrs(decode_bytes, 4), 15)
            decode_tmp = pl.create_tile([1, 32], dtype=pl.UINT8)
            decode_low_bytes = pl.tile.gather(decode_lut, decode_low, decode_tmp)
            decode_high_bytes = pl.tile.gather(decode_lut, decode_high, decode_tmp)
            decode_words = pl.or_(decode_low_bytes, pl.shls(decode_high_bytes, 8))
            decode_raw = pl.reinterpret_view(decode_words, pl.INT8, shape=[C1A_DECODE_ROWS, INDEX_DIM])
            if pool:
                decode_carrier = pl.reinterpret_view(decode_raw, pl.FP8E4M3FN)
                pl.store(decode_carrier, [decode_row, 0], decoded_keys)
            else:
                decode_kn = pl.tile.transpose(decode_raw, 0, 1)
                decode_transposed = pl.reinterpret_view(decode_kn, pl.FP8E4M3FN)
                page_base = decode_row // page_rows * INDEX_DIM
                pl.store(decode_transposed, [page_base, decode_row % page_rows], decoded_keys)
    query_rows = pl.tensor.dim(query, 0) * INDEX_H
    query_flat = pl.reshape(query, [query_rows, INDEX_DIM])
    table_width = pl.tensor.dim(block_table, 1)
    requests = pl.tensor.dim(block_table, 0)
    workers = pl.max(1, pl.min(32, pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_index_mx_scores", deps=[plan_tid, clear_tid, decoded_tid],
                 optimizations=[pl.cross_core_slot(slot_num=2)]) as score_tid:
        worker = pl.tile.get_block_idx()
        work_items = pl.cast(0, pl.INDEX)
        if required_mode == 0:
            work_items = pl.cast(pl.read(prefix, [groups]), pl.INDEX)
        else:
            if pl.read(route, [0]) == required_mode:
                work_items = pl.cast(pl.read(prefix, [groups]), pl.INDEX)
        for work in pl.range(worker, work_items, workers):
            lower = pl.cast(0, pl.INDEX)
            upper = groups
            for _ in pl.range(32):
                if lower + 1 < upper:
                    middle = (lower + upper) // 2
                    if pl.read(prefix, [middle]) <= work:
                        lower = middle
                    else:
                        upper = middle
            token = lower * query_tile
            macro = work - pl.read(prefix, [lower])
            begin = macro * tile_n
            request = pl.read(request_ids, [token])
            maximum_visible = pl.cast(0, pl.INDEX)
            for row in pl.unroll(query_tile):
                if token + row < num_tokens:
                    row_length = pl.cast(pl.max(0, pl.read(lengths, [token + row])), pl.INDEX)
                    maximum_visible = pl.max(maximum_visible, row_length)
            valid_heads = pl.min(query_tile, num_tokens - token) * INDEX_H
            query_panel = pl.load(query_flat, [token * INDEX_H, 0], [head_rows, INDEX_DIM],
                                  valid_shape=[valid_heads, INDEX_DIM])
            query_padded = pl.tile.fillpad(pl.reinterpret_view(query_panel, pl.INT8),
                                           pad_value=pl.PadValue.zero)
            query_panel = pl.reinterpret_view(query_padded, pl.FP8E4M3FN)
            query_scales = pl.load(query_scale, [token, 0], [query_tile, INDEX_H * 4],
                                   valid_shape=[pl.min(query_tile, num_tokens - token), INDEX_H * 4])
            query_signed = pl.reinterpret_view(pl.reinterpret_view(query_scales, pl.UINT8), pl.INT8)
            query_signed = pl.tile.fillpad(query_signed, pad_value=pl.PadValue.zero)
            query_bytes = pl.reinterpret_view(query_signed, pl.UINT8)
            query_bytes = pl.reshape(query_bytes, [1, head_rows * 4])
            query_tmp = pl.create_tile([1, 96], dtype=pl.UINT8)
            query_zz = pl.tmov_x2zz(query_bytes, query_tmp, group_axis=1, dst_rows=head_rows, dst_cols=4)
            query_mat = pl.tile.move(query_panel, target_memory=pl.MemorySpace.Mat,
                                     blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major)
            query_left = pl.tile.move(query_mat, target_memory=pl.MemorySpace.Left)
            query_scale_mat = pl.tile.move(pl.reinterpret_view(query_zz, pl.FP8E8M0),
                                           target_memory=pl.MemorySpace.Mat,
                                           blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major)
            query_scale_left = pl.tile.move(query_scale_mat, target_memory=pl.MemorySpace.LeftScale)
            if pool:
                carrier = pl.tile.full([tile_n, INDEX_DIM], dtype=pl.INT8, value=0)
            else:
                carrier = pl.tile.full([INDEX_DIM, tile_n], dtype=pl.INT8, value=0)
            raw_scale = pl.tile.full([1, tile_n * 4], dtype=pl.INT8, value=127)
            valid_lanes = pl.tile.full([1, tile_n], dtype=pl.INT32, value=0)
            for part in pl.range(tile_n // part_rows):
                if pool:
                    slot = begin // 8 + part
                    logical = pl.cast(-1, pl.INDEX)
                    if slot < pl.min(capacity, pl.max(0, pl.read(pool_counts, [token]))):
                        candidate = pl.read(pool_ids, [token, slot])
                        if candidate >= 0 and candidate < (maximum_visible + 7) // 8:
                            logical = pl.cast(candidate, pl.INDEX) * 8
                else:
                    logical = begin + part * part_rows
                if logical >= 0 and logical < maximum_visible:
                    logical_page = logical // page_rows
                    if request >= 0 and request < requests and logical_page < table_width:
                        page = pl.read(block_table, [pl.cast(request, pl.INDEX), logical_page])
                        if page >= 0 and page < cache_pages:
                            physical_row = pl.cast(page, pl.INDEX) * page_rows + logical % page_rows
                            valid_rows = pl.min(part_rows, maximum_visible - logical)
                            if pool:
                                payload_raw = pl.load(decoded_keys, [physical_row, 0], [part_rows, INDEX_DIM])
                                payload = pl.reinterpret_view(payload_raw, pl.INT8)
                                carrier = pl.tile.assemble(carrier, payload, [part * part_rows, 0])
                            else:
                                page_base = pl.cast(page, pl.INDEX) * INDEX_DIM
                                payload_kn = pl.load(decoded_keys, [page_base, logical % page_rows], [INDEX_DIM, part_rows])
                                payload_transposed = pl.reinterpret_view(payload_kn, pl.INT8)
                                carrier = pl.tile.assemble(carrier, payload_transposed, [0, part * part_rows])
                            scales = pl.load(scale_flat, [physical_row // 8, 0], [part_rows // 8, 32])
                            scale_bytes = pl.reinterpret_view(pl.reinterpret_view(scales, pl.UINT8), pl.INT8)
                            scale_bytes = pl.reshape(scale_bytes, [1, part_rows * 4])
                            raw_scale = pl.tile.assemble(raw_scale, scale_bytes, [0, part * part_rows * 4])
                            lanes = pl.tile.arange(0, [1, part_rows], dtype=pl.INT32)
                            ones = pl.tile.full([1, part_rows], dtype=pl.INT32, value=1)
                            part_mask = pl.tile.cmps(lanes, pl.cast(valid_rows, pl.INT32), cmp_type=2)
                            if pool:
                                ones = pl.add(lanes, pl.cast(logical + 1, pl.INT32))
                            part_valid = pl.tile.select(part_mask, ones, 0)
                            valid_lanes = pl.tile.assemble(valid_lanes, part_valid, [0, part * part_rows])
            keys = pl.reinterpret_view(carrier, pl.FP8E4M3FN)
            scale_tmp = pl.create_tile([1, 128], dtype=pl.UINT8)
            scale_zz = pl.tmov_x2zz(pl.reinterpret_view(raw_scale, pl.UINT8), scale_tmp,
                                   group_axis=1, dst_rows=tile_n, dst_cols=4)
            scale_nn = pl.tile.transpose_view(pl.reinterpret_view(scale_zz, pl.FP8E8M0))
            if pool:
                keys_transposed = pl.tile.transpose(pl.reinterpret_view(keys, pl.INT8), 0, 1)
                keys_kn = pl.reinterpret_view(keys_transposed, pl.FP8E4M3FN)
            else:
                keys_kn = keys
            dot = pl.cast(pl.matmul_mx(query_left, query_scale_left, keys_kn, scale_nn),
                          pl.BF16, mode="rint")
            relu = pl.maximum(pl.cast(dot, pl.FP32), 0.0)
            weight_rows = pl.load(weights, [token, 0], [query_tile, INDEX_H],
                                  valid_shape=[pl.min(query_tile, num_tokens - token), INDEX_H])
            weight_rows = pl.tile.fillpad(weight_rows, pad_value=pl.PadValue.zero)
            head_weights = pl.reshape(pl.cast(weight_rows, pl.FP32), [head_rows, 1])
            weighted = pl.row_expand_mul(relu, head_weights)
            weighted = pl.cast(pl.cast(weighted, pl.BF16, mode="rint"), pl.FP32)
            for row in pl.unroll(query_tile):
                if token + row < num_tokens:
                    heads = pl.tile.slice(weighted, [INDEX_H, tile_n], [row * INDEX_H, 0])
                    reduced_scores = pl.cast(pl.cast(pl.col_sum(heads), pl.BF16, mode="rint"), pl.FP32)
                    length = pl.cast(pl.read(lengths, [token + row]), pl.INDEX)
                    if pool:
                        positive = pl.tile.cmps(valid_lanes, 0, cmp_type=4)
                        causal = pl.tile.cmps(valid_lanes, pl.cast(length + 1, pl.INT32), cmp_type=2)
                        causal_ones = pl.tile.full([1, tile_n], dtype=pl.INT32, value=1)
                        causal_valid = pl.tile.select(causal, causal_ones, 0)
                        valid = pl.tile.select(positive, causal_valid, 0)
                    else:
                        positions = pl.add(pl.tile.arange(0, [1, tile_n], dtype=pl.INT32),
                                           pl.cast(begin, pl.INT32))
                        visible_mask = pl.tile.cmps(positions, pl.cast(length, pl.INT32), cmp_type=2)
                        valid = pl.tile.select(visible_mask, valid_lanes, 0)
                    invalid = pl.reinterpret_view(pl.tile.full([1, tile_n], dtype=pl.INT32,
                                                              value=-8388608), pl.FP32)
                    masked = pl.tile.select(pl.tile.cmps(valid, 1, cmp_type=0), reduced_scores, invalid)
                    pl.store(pl.set_validshape(masked, 1, pl.min(tile_n, width - begin)),
                             [token + row, begin], output)
    return score_tid


@pl.jit.inline
def _merge_topk_pairs(
    arena: pl.Tensor,
    left: pl.Scalar[pl.INDEX],
    right: pl.Scalar[pl.INDEX],
    output: pl.Scalar[pl.INDEX],
):
    left_pairs = pl.load(arena, [left, 0], [1, TOPK_PAIR_WIDTH])
    right_pairs = pl.load(arena, [right, 0], [1, TOPK_PAIR_WIDTH])
    temporary = pl.tile.create([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
    merged_all = pl.tile.mrgsort(left_pairs, right_pairs, tmp=temporary)
    merged = pl.tile.slice(merged_all, [1, TOPK_PAIR_WIDTH], [0, 0])
    pl.store(merged, [output, 0], arena)


@pl.jit.inline
def _merge_topk_level(
    arena: pl.Tensor,
    base: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INDEX],
):
    output_count = (count + 1) // 2
    for output in pl.range(output_count):
        left = base + 2 * output
        right = left + 1
        if right < base + count:
            _merge_topk_pairs(arena, left, right, base + output)
        else:
            forwarded = pl.load(arena, [left, 0], [1, TOPK_PAIR_WIDTH])
            pl.store(forwarded, [base + output, 0], arena)
    return output_count


@pl.jit.inline
def _sort_topk_leaf(
    scores: pl.Tensor,
    arena: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    logical_begin: pl.Scalar[pl.INDEX],
    valid_count: pl.Scalar[pl.INDEX],
    output_slot: pl.Scalar[pl.INDEX],
):
    raw = pl.load(
        scores,
        [token, logical_begin],
        [1, TOPK_LEAF],
        valid_shape=[1, valid_count],
    )
    padded = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
    floor = pl.tile.full([1, TOPK_LEAF], dtype=pl.FP32, value=-1e30)
    values = pl.maximum(padded, floor)
    logical_begin_i32 = pl.cast(logical_begin, pl.INT32)
    indices = pl.add(pl.tile.arange(0, [1, TOPK_LEAF], dtype=pl.INT32), logical_begin_i32)
    pairs = pl.tile.sort32(values, pl.reinterpret_view(indices, pl.UINT32))
    pairs = pl.tile.mrgsort(pairs, block_len=64)
    pairs = pl.tile.mrgsort(pairs, block_len=256)
    pairs = pl.tile.mrgsort(pairs, block_len=1024)
    top_pairs = pl.tile.slice(pairs, [1, TOPK_PAIR_WIDTH], [0, 0])
    pl.store(top_pairs, [output_slot, 0], arena)


@pl.jit.inline
def _store_short_c1a_pages(
    logical: pl.Tile[[1, INDEX_TOPK], pl.INT32],
    table: pl.Tensor,
    request: pl.Scalar[pl.INT32],
    output: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
):
    pages = pl.load(table, [request, 0], [1, 8], valid_shape=[1, pl.min(8, pl.tensor.dim(table, 1))])
    pages = pl.tile.fillpad(pages, pad_value=pl.PadValue.zero)
    safe = pl.maximum(logical, 0)
    tmp = pl.tile.create([1, 256], dtype=pl.UINT8)
    physical_pages = pl.tile.gather(pages, pl.shrs(safe, 7), tmp)
    physical = pl.add(pl.shls(physical_pages, 7), pl.ands(safe, 127))
    mapped = pl.tile.select(pl.tile.cmps(logical, -1, cmp_type=4), physical, -1)
    pl.store(mapped, [row, 0], output)


@pl.jit.inline(auto_scope=False)
def _select_short_c1a_topk(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    route: pl.Tensor[[1], pl.INT32],
    bf16_scores: pl.constexpr = False,
):
    """Sort one score tile per row, breaking BF16 ties by logical position."""
    width = pl.tensor.dim(scores, 1)
    workers = pl.min(64, num_tokens)
    with pl.spmd(workers, name_hint="prefill_c1a_short_topk", deps=[ready]) as selected:
        worker = pl.tile.get_block_idx()
        lanes = pl.tile.arange(0, [1, 1024], dtype=pl.INT32)
        tie = pl.sub(pl.tile.full([1, 1024], dtype=pl.INT32, value=1023), lanes)
        empty = pl.tile.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
        active_tokens = num_tokens
        mode = pl.read(route, [0])
        if bf16_scores:
            if mode != PAGED_NATIVE:
                active_tokens = pl.cast(0, pl.INT32)
        elif mode == PAGED_NATIVE:
            active_tokens = pl.cast(0, pl.INT32)
        for row in pl.range(worker, active_tokens, workers):
            request = pl.read(requests, [row])
            if request >= 0 and request < pl.tensor.dim(table, 0):
                length = pl.min(width, pl.max(0, pl.read(lengths, [row])))
                raw = pl.load(scores, [row, 0], [1, 1024], valid_shape=[1, length])
                values = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
                if bf16_scores:
                    values = pl.cast(values, pl.FP32)
                # Count eligible scores before emitting the whole visible prefix.
                all_visible = pl.cast(0, pl.INT32)
                if length <= INDEX_TOPK:
                    observed = pl.tile.slice(values, [1, INDEX_TOPK], [0, 0])
                    status = pl.create_tile([1, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                    flat_status = pl.reshape(status, [64])
                    flat_values = pl.reshape(observed, [INDEX_TOPK])
                    with pl.reg_scope():
                        full = pl.reg.full_mask(lanes=64)
                        one = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                        zero = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                        sums = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                        for segment in pl.hardware_loop(INDEX_TOPK // 64):
                            item = pl.reg.load(flat_values, segment * 64, lanes=64)
                            keep = pl.reg.compares(item, -1e29, full, predicate="gt")
                            sums = pl.reg.add(sums, pl.reg.select(keep, one, zero), full)
                        total = pl.reg.reduce_sum(sums, full)
                        _saved = pl.reg.store(flat_status, 0, total, pl.reg.active_mask(1, lanes=1))
                    all_visible = pl.cast(pl.tile.read(status, [0, 0]) == pl.cast(length, pl.INT32), pl.INT32)
                if all_visible != 0:
                    short_lanes = pl.tile.slice(lanes, [1, INDEX_TOPK], [0, 0])
                    short_logical = pl.tile.select(pl.tile.cmps(short_lanes, pl.cast(length, pl.INT32), cmp_type=2), short_lanes, -1)
                    _store_short_c1a_pages(short_logical, table, request, output, row)
                else:
                    # The producer rounds to BF16 before storing FP32. Embed its sortable
                    # bit rank and reverse lane in the bits of a positive normal FP32.
                    # This also preserves subnormal-score ties on flush-to-zero hardware.
                    bits = pl.shrs(pl.reinterpret_view(values, pl.INT32), 16)
                    low = pl.sub(pl.tile.full([1, 1024], dtype=pl.INT32, value=-1), bits)
                    rank = pl.tile.select(pl.tile.cmps(bits, 0, cmp_type=2), low, pl.add(bits, 32768))
                    rank = pl.tile.select(pl.tile.cmps(bits, -32768, cmp_type=0),
                                          pl.tile.full([1, 1024], dtype=pl.INT32, value=32768), rank)
                    keys = pl.reinterpret_view(pl.add(pl.add(pl.shls(rank, 10), tie), 1065353216), pl.FP32)
                    keys = pl.tile.select(pl.tile.cmps(values, -1e29, cmp_type=4), keys, 0.0)
                    pairs = pl.tile.sort32(keys, pl.reinterpret_view(lanes, pl.UINT32))
                    pairs = pl.tile.mrgsort(pairs, block_len=64)
                    pairs = pl.tile.mrgsort(pairs, block_len=256)
                    left = pl.tile.slice(pairs, [1, 1024], [0, 0])
                    right = pl.tile.slice(pairs, [1, 1024], [0, 1024])
                    merge_tmp = pl.tile.create([1, 2048], dtype=pl.FP32)
                    pairs = pl.tile.mrgsort(left, right, tmp=merge_tmp)
                    top = pl.tile.slice(pairs, [1, 2 * INDEX_TOPK], [0, 0])
                    key = pl.tile.gather_mask(top, mask_pattern=pl.tile.MaskPattern.P0101)
                    ids = pl.tile.gather_mask(top, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                    valid = pl.tile.cmps(key, 0.0, cmp_type=4)
                    order = pl.tile.select(valid, pl.mul(pl.cast(ids, pl.FP32), -1.0), -2048.0)
                    ids = pl.tile.select(valid, ids, -1)
                    ordered = pl.tile.sort32(order, pl.reinterpret_view(ids, pl.UINT32))
                    ordered = pl.tile.mrgsort(ordered, block_len=64)
                    ordered = pl.tile.mrgsort(ordered, block_len=256)
                    logical = pl.tile.gather_mask(ordered, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                    _store_short_c1a_pages(logical, table, request, output, row)
            else:
                pl.store(empty, [row, 0], output)
    return selected


@pl.jit.inline(auto_scope=False)
def _select_c1a_topk(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    route: pl.Tensor[[1], pl.INT32],
    pool: pl.constexpr,
):
    """Select stable C1A Top-K physical rows."""
    tokens = pl.tensor.dim(scores, 0)
    width = pl.tensor.dim(scores, 1)
    groups_per_token = (width + TOPK_GROUP_LEAVES * TOPK_LEAF - 1) // (TOPK_GROUP_LEAVES * TOPK_LEAF)
    roots = tokens * groups_per_token
    # A short replay can have just one query over a long prefix. Split its
    # leaf groups across workers, with private scratch for each worker.
    workers = pl.max(1, pl.min(roots, pl.system.available_aiv_count()))
    arena_rows = roots + workers * TOPK_GROUP_LEAVES
    arena = pl.create_tensor([arena_rows, TOPK_PAIR_WIDTH], dtype=pl.FP32)
    with pl.spmd(workers, name_hint="prefill_index_topk_groups", deps=[ready]) as group_tid:
        worker = pl.tile.get_block_idx()
        active_tokens = num_tokens
        if pl.read(route, [0]) == C1A_ALL_FIT or pl.read(route, [0]) == PAGED_NATIVE:
            active_tokens = pl.cast(0, pl.INT32)
        scratch = roots + worker * TOPK_GROUP_LEAVES
        for root in pl.range(worker, active_tokens * groups_per_token, workers):
            token = root // groups_per_token
            group = root % groups_per_token
            visible = pl.min(pl.max(pl.read(lengths, [token]), 0), width)
            if pool:
                visible = pl.min(pl.max(pl.read(pool_counts, [token]), 0) * 8, width)
            work_visible = pl.max(visible, 1)
            leaves = (work_visible + TOPK_LEAF - 1) // TOPK_LEAF
            leaf_begin = group * TOPK_GROUP_LEAVES
            if leaf_begin < leaves:
                count = pl.min(TOPK_GROUP_LEAVES, leaves - leaf_begin)
                if count == 1:
                    begin = leaf_begin * TOPK_LEAF
                    valid = pl.min(TOPK_LEAF, work_visible - begin)
                    _sort_topk_leaf(scores, arena, token, begin, valid, root)
                else:
                    for leaf in pl.unroll(TOPK_GROUP_LEAVES):
                        begin = (leaf_begin + leaf) * TOPK_LEAF
                        valid = pl.min(TOPK_LEAF, work_visible - begin)
                        _sort_topk_leaf(scores, arena, token, begin, valid, scratch + leaf)
                    _merge_topk_pairs(arena, scratch, scratch + 1, root)
    merge_workers = pl.max(1, pl.min(tokens, pl.system.available_aiv_count()))
    with pl.spmd(merge_workers, name_hint="prefill_index_topk_merge", deps=[group_tid]) as selected:
        worker = pl.tile.get_block_idx()
        active_tokens = num_tokens
        if pl.read(route, [0]) == C1A_ALL_FIT or pl.read(route, [0]) == PAGED_NATIVE:
            active_tokens = pl.cast(0, pl.INT32)
        for token in pl.range(worker, active_tokens, merge_workers):
            visible = pl.min(pl.max(pl.read(lengths, [token]), 0), width)
            if pool:
                visible = pl.min(pl.max(pl.read(pool_counts, [token]), 0) * 8, width)
            count = (pl.max(visible, 1) + TOPK_GROUP_LEAVES * TOPK_LEAF - 1) // (TOPK_GROUP_LEAVES * TOPK_LEAF)
            base = token * groups_per_token
            for _ in pl.unroll(8):
                if count > 1:
                    count = _merge_topk_level(arena, base, count)
            pairs = pl.load(arena, [base, 0], [1, TOPK_PAIR_WIDTH])
            values = pl.tile.gather_mask(pairs, mask_pattern=pl.tile.MaskPattern.P0101)
            finite_values = pl.maximum(values, -1e29)
            cutoff = pl.tile.read(finite_values, [0, INDEX_TOPK - 1])
            ones = pl.tile.full([1, INDEX_TOPK], dtype=pl.FP32, value=1.0)
            flags = pl.tile.select(pl.tile.cmps(values, cutoff, cmp_type=4), ones, 0.0)
            sums64 = pl.col_sum(pl.reshape(flags, [8, 64]))
            sums8 = pl.col_sum(pl.reshape(sums64, [8, 8]))
            above = pl.cast(0, pl.INDEX)
            for lane in pl.unroll(8):
                partial = pl.cast(pl.tile.read(sums8, [0, lane]), pl.INT32)
                above = above + pl.cast(partial, pl.INDEX)
            materialize_index_topk(
                scores, table, requests, pool_ids, output, token, visible, cutoff, INDEX_TOPK - above, pool=pool,
            )
    return selected


@pl.jit.extern(core_type="aiv", source=KERNEL_DIR / "prefill_lightning_indexer.cpp", include_dirs=(*LI_INCLUDES, KERNEL_DIR))
def _prefill_select(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
    sorted_index: pl.Scalar[pl.INT64],
    page_rows: pl.Scalar[pl.INT64],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def _select_c2a_topk(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    cache_pages: pl.Scalar[pl.INDEX],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    score_lengths: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
):
    """Select in logical order, then sort the selected physical rows for C2A."""
    width = pl.tensor.dim(table, 1) * 64
    workers = pl.min(num_tokens, pl.system.available_aiv_count())
    selected_rows = pl.create_tensor([tokens, INDEX_TOPK], dtype=pl.INT32)
    completed = pl.array.create(1, pl.TASK_ID)
    completed[0] = ready
    if width > INDEX_TOPK:
        # Scoring safely redirects missing pages. Exclude them before selecting,
        # including rows where fewer than 512 physical keys remain.
        stride = (pl.tensor.dim(table, 1) + 15) // 16 * 16
        pages = pl.create_tensor([tokens, stride], dtype=pl.INT32)
        ids = pl.create_tensor([tokens], dtype=pl.INT32)
        with pl.spmd(workers, name_hint="prefill_c2a_topk_mask", deps=[ready]) as mapped:
            worker = pl.tile.get_block_idx()
            for group in pl.range(worker * 16, num_tokens, workers * 16):
                for lane in pl.range(pl.min(16, num_tokens - group)):
                    token = group + lane
                    visible = pl.cast(pl.read(score_lengths, [token]), pl.INDEX)
                    if visible > 0:
                        request = pl.read(requests, [token])
                        pl.write(ids, [token], pl.cast(token, pl.INT32))
                        page_count = (visible + 63) // 64
                        for begin in pl.range(0, page_count, 256):
                            count = pl.min(256, page_count - begin)
                            raw = pl.load(table, [request, begin], [1, 256], valid_shape=[1, count])
                            loaded = pl.tile.fillpad(raw, pad_value=pl.PadValue.zero)
                            page_mask = pl.tile.cmps(loaded, pl.cast(cache_pages, pl.INT32), cmp_type=2)
                            physical = pl.tile.select(page_mask, pl.maximum(loaded, -1), -1)
                            pl.store(pl.set_validshape(physical, 1, count), [token, begin], pages)
                            flat = pl.reshape(physical, [256])
                            smallest = pl.create_tile([1, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                            scalar = pl.reshape(smallest, [64])
                            with pl.reg_scope():
                                full = pl.reg.full_mask(lanes=64)
                                low = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                                for segment in pl.hardware_loop(4):
                                    items = pl.reg.load(flat, segment * 64, lanes=64)
                                    low = pl.reg.minimum(low, items, full)
                                minimum = pl.reg.reduce_min(low, full)
                                _stored = pl.reg.store(scalar, 0, minimum, pl.reg.active_mask(1, lanes=1))
                            if pl.tile.read(smallest, [0, 0]) < 0:
                                excluded = pl.tile.full([1, 64], dtype=pl.BF16, value=-1.0e30)
                                for item in pl.range(count):
                                    if pl.tile.read(physical, [0, item]) < 0:
                                        pl.store(excluded, [token, (begin + item) * 64], scores)
        active = pl.cast(num_tokens, pl.INT64)
        with pl.spmd(workers, name_hint="prefill_c2a_topk_select", deps=[mapped]) as found:
            _prefill_select(
                scores, score_lengths, pages, ids, selected_rows, ATTENTION, active,
                pl.cast(0, pl.INT64), pl.cast(64, pl.INT64),
            )
        completed[0] = found
    with pl.spmd(workers, name_hint="prefill_c2a_topk", deps=[completed[0]]) as selected:
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, num_tokens, workers):
            request = pl.read(requests, [token])
            length = pl.min(pl.max(pl.read(lengths, [token]), 0), width)
            empty = pl.tile.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
            pl.store(empty, [token, 0], output)
            if request < 0 or request >= pl.tensor.dim(table, 0) or cache_pages == 0:
                length = pl.cast(0, pl.INDEX)
            if length <= INDEX_TOPK:
                written = pl.cast(0, pl.INDEX)
                for part in pl.range(INDEX_TOPK // 64):
                    begin = part * 64
                    if begin < length and request >= 0 and request < pl.tensor.dim(table, 0):
                        page = pl.read(table, [request, part])
                        if page >= 0 and page < cache_pages:
                            count = pl.min(64, length - begin)
                            short_rows = pl.add(pl.tile.arange(0, [1, 64], dtype=pl.INT32), pl.cast(page * 64, pl.INT32))
                            pl.store(pl.set_validshape(short_rows, 1, count), [token, written], output)
                            written = written + count
            else:
                chosen = pl.load(selected_rows, [token, 0], [1, INDEX_TOPK])
                valid = pl.tile.cmps(chosen, -1, cmp_type=4)
                order_values = pl.tile.select(valid, pl.mul(pl.cast(chosen, pl.FP32), -1.0), SORT_FLOOR)
                order_rows = pl.tile.select(valid, chosen, -1)
                ordered = pl.tile.sort32(order_values, pl.reinterpret_view(order_rows, pl.UINT32))
                ordered = pl.tile.mrgsort(ordered, block_len=64)
                ordered = pl.tile.mrgsort(ordered, block_len=256)
                final = pl.tile.gather_mask(ordered, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                pl.store(final, [token, 0], output)
    return selected


@pl.jit.inline
def publish_index_key(
    keys: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, IDX_PACKED], pl.UINT8],
    scales: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, IDX_SCALES], pl.FP8E8M0],
    num_tokens: pl.Scalar[pl.INT32],
    cache_ready: pl.Scalar[pl.TASK_ID],
):
    """Publish C2A group-32 MXFP4 keys after cache_ready.

    Scales have a 2**-9 floor and midpoint ties round toward zero;
    publish_index_cache uses a 2**-126 floor and round-to-nearest-even.
    Both payloads use the same group-32 MXFP4 scoring reader.
    """
    blocks = pl.tensor.dim(cache, 0)
    cache_rows = blocks * pl.tensor.dim(cache, 1)
    flat = pl.reshape(cache, [cache_rows, IDX_PACKED])
    scale_flat = pl.reshape(scales, [cache_rows, IDX_SCALES])
    with pl.spmd(C2_INDEX_WORKERS, name_hint="c2a_index_publish", deps=[cache_ready]) as publish_tid:
        worker = pl.tile.get_block_idx()
        # Distribute contiguous token ranges to balance alternate writable slots.
        rows_per_worker = (num_tokens + C2_INDEX_WORKERS - 1) // C2_INDEX_WORKERS
        first = worker * rows_per_worker
        end = pl.min(first + rows_per_worker, num_tokens)
        for t in pl.range(first, end):
            slot_i64 = pl.read(slots, [t])
            if slot_i64 >= 0:
                slot = pl.cast(slot_i64, pl.INDEX)
                source = pl.slice(keys, [1, INDEX_DIM * 8], [t, 0], valid_shape=[1, INDEX_DIM])
                source = pl.set_validshape(pl.fillpad(source, pad_value=pl.PadValue.zero), 1, INDEX_DIM * 8)
                groups = pl.reshape(pl.cast(source, pl.FP32), [INDEX_DIM * 8 // 32, 32])
                amax = pl.row_max(pl.abs(groups))
                raw = pl.maximum(pl.mul(amax, FP4_MAX_INV), FP4_SCALE_FLOOR)
                exponent = pl.shrs(pl.add(pl.reinterpret_view(raw, pl.INT32), 8388607), 23)
                factor = pl.reinterpret_view(pl.shls(exponent, 23), pl.FP32)
                normalized = pl.minimum(pl.maximum(pl.row_expand_div(groups, factor), -6.0), 6.0)
                magnitude = pl.abs(normalized)
                step0 = pl.shrs(pl.sub(pl.reinterpret_view(pl.sub(magnitude, 0.25), pl.INT32), 1), 31)
                step1 = pl.shrs(pl.sub(pl.reinterpret_view(pl.sub(magnitude, 0.75), pl.INT32), 1), 31)
                step2 = pl.shrs(pl.sub(pl.reinterpret_view(pl.sub(magnitude, 1.25), pl.INT32), 1), 31)
                step3 = pl.shrs(pl.sub(pl.reinterpret_view(pl.sub(magnitude, 1.75), pl.INT32), 1), 31)
                step4 = pl.shrs(pl.sub(pl.reinterpret_view(pl.sub(magnitude, 2.5), pl.INT32), 1), 31)
                step5 = pl.shrs(pl.sub(pl.reinterpret_view(pl.sub(magnitude, 3.5), pl.INT32), 1), 31)
                step6 = pl.shrs(pl.sub(pl.reinterpret_view(pl.sub(magnitude, 5.0), pl.INT32), 1), 31)
                lower = pl.add(pl.add(step0, step1), pl.add(step2, step3))
                upper = pl.add(pl.add(step4, step5), pl.add(step6, 7))
                index = pl.add(lower, upper)
                sign = pl.shrs(pl.reinterpret_view(normalized, pl.INT32), 31)
                codes = pl.reshape(pl.sub(index, pl.mul(sign, 8)), [1, INDEX_DIM * 8])
                low = pl.gather(codes, mask_pattern=pl.tile.MaskPattern.P0101, output_dtype=pl.INT32)
                high = pl.gather(codes, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                packed = pl.add(low, pl.mul(high, 16))
                signed = pl.sub(packed, pl.mul(pl.shrs(packed, 7), 256))
                packed_bytes = pl.reinterpret_view(pl.cast(signed, pl.INT8), pl.UINT8)
                flat[slot : slot + 1, :] = pl.set_validshape(packed_bytes, 1, IDX_PACKED)
                signed_exponent = pl.sub(exponent, pl.mul(pl.shrs(exponent, 7), 256))
                scale_bytes = pl.reinterpret_view(pl.cast(signed_exponent, pl.INT8), pl.UINT8)
                encoded = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
                encoded_row = pl.reshape(encoded, [1, INDEX_DIM * 8 // 32])
                scale_flat[slot : slot + 1, :] = pl.set_validshape(encoded_row, 1, IDX_SCALES)
    return publish_tid


@pl.jit.inline
def prefill_index_key_project(
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    weight: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    output: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    pool_ready: pl.Scalar[pl.TASK_ID],
):
    """Project C2A keys, then normalize after the compressor pool_ready dependency."""
    tokens = pl.tensor.dim(latent, 0)
    projected = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    gemm_bf16_to_bf16(
        latent, weight, projected, num_tokens,
        width=HEAD_DIM, output_width=INDEX_DIM, n_tile=INDEX_PROJ_N_TILE, k_tile=INDEX_PROJ_K_TILE,
        workers=4, name_hint="prefill_index_key",
    )
    norm_blocks = (num_tokens + M_TILE - 1) // M_TILE
    norm_workers = pl.max(pl.min(norm_blocks, 8), 1)
    with pl.spmd(norm_workers, name_hint="prefill_c2a_index_norm", deps=[pool_ready]) as norm_tid:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, norm_blocks, norm_workers):
            t0 = block * M_TILE
            rows = pl.min(M_TILE, num_tokens - t0)
            value = pl.cast(pl.slice(projected, [M_TILE, INDEX_DIM], [t0, 0], valid_shape=[rows, INDEX_DIM]), pl.FP32)
            square = pl.mul(pl.row_sum(pl.mul(value, value)), 1.0 / INDEX_DIM)
            inv = pl.rsqrt(pl.add(square, EPS), high_precision=True)
            gamma = pl.reshape(pl.cast(norm_weight[:], pl.FP32), [1, INDEX_DIM])
            normalized = pl.col_expand_mul(pl.row_expand_mul(value, inv), gamma)
            output[t0 : t0 + M_TILE, :] = pl.set_validshape(pl.cast(normalized, pl.BF16, mode="rint"), rows, INDEX_DIM)
    return norm_tid


@pl.jit.inline(auto_scope=False)
def publish_c1a_index_key(
    compressed_latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0],
    num_tokens: pl.Scalar[pl.INT32],
):
    tokens = pl.tensor.dim(compressed_latent, 0)
    index_projection = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    gemm_bf16_to_bf16(
        compressed_latent, index_wk, index_projection, num_tokens,
        width=HEAD_DIM, output_width=INDEX_DIM, n_tile=INDEX_PROJ_N_TILE, k_tile=INDEX_PROJ_K_TILE,
        workers=4, name_hint="prefill_index_key",
    )
    index_normalized = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    rms_norm(index_projection, index_norm_weight, index_normalized, num_tokens, width=INDEX_DIM, zero_tail=False)
    index_rotated = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    _index_rope(
        index_normalized, compressed_rope_cos, compressed_rope_sin, index_rotated, num_tokens,
        max_workers=16,
    )
    index_ready = publish_index_cache(
        index_rotated, compressed_slots, index_cache, index_cache_scale, num_tokens,
    )
    return index_ready


@pl.jit.inline(auto_scope=False)
def publish_c2a_index_key(
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, IDX_PACKED], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, IDX_SCALES], pl.FP8E8M0],
    num_tokens: pl.Scalar[pl.INT32],
    pool_tid: pl.Scalar[pl.TASK_ID],
    cache_ready: pl.Scalar[pl.TASK_ID],
):
    tokens = pl.tensor.dim(latent, 0)
    index_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    prefill_index_key_project(latent, index_wk, index_norm_weight, index_key, num_tokens, pool_tid)
    rotated_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    _index_rope(
        index_key, compressed_rope_cos, compressed_rope_sin, rotated_key, num_tokens,
        max_workers=C2_INDEX_WORKERS,
    )
    index_publish_tid = publish_index_key(
        rotated_key, compressed_slots, index_cache, index_cache_scale, num_tokens, cache_ready,
    )
    return index_publish_tid


@pl.jit.inline(auto_scope=False)
def _clear_inactive_pool(
    ids: pl.Tensor,
    counts: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
):
    rows = pl.tensor.dim(ids, 0)
    width = pl.tensor.dim(ids, 1)
    first = pl.cast(pl.max(num_tokens, 0), pl.INDEX)
    tiles = (width + 127) // 128
    with pl.spmd(32, name_hint="prefill_inactive_pool_ids", deps=[ready]) as ids_tid:
        worker = pl.tile.get_block_idx()
        for work in pl.range(worker, (rows - first) * tiles, 32):
            row = first + work // tiles
            column = work % tiles * 128
            invalid = pl.tile.full([1, 128], dtype=pl.INT32, value=-1)
            pl.store(pl.set_validshape(invalid, 1, pl.min(128, width - column)), [row, column], ids)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_inactive_pool_counts", deps=[ids_tid]) as counts_tid:
        for row in pl.range(first, rows):
            pl.write(counts, [row], pl.cast(0, pl.INT32))
    return counts_tid


@pl.jit.inline
def _map_pool_rows(
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    lengths: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    cache_pages: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
    output: pl.Tensor,
    active_tokens: pl.Scalar[pl.INT32],
    worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
):
    """Compact each worker's candidate blocks in pool order and publish complete output rows."""
    offsets = pl.tile.arange(0, [1, CANDIDATE_BLOCK_SIZE], dtype=pl.INT32)
    group_rows = pl.min(POOL_ROW_TILE, pl.max(1, (active_tokens + workers - 1) // workers))
    groups = (active_tokens + group_rows - 1) // group_rows
    for group in pl.range(worker, groups, workers):
        # Traverse alternate waves in reverse to balance longer causal rows.
        wave = group // workers
        assigned = group
        if wave % 2 != 0:
            wave_groups = pl.min(workers, groups - wave * workers)
            assigned = wave * workers + wave_groups - 1 - worker
        start = assigned * group_rows
        rows = pl.min(group_rows, active_tokens - start)
        packed = pl.tile.full([POOL_ROW_TILE, INDEX_TOPK], dtype=pl.INT32, value=-1)
        for row in pl.range(rows):
            token = start + row
            request = pl.read(requests, [token])
            length = pl.max(0, pl.read(lengths, [token]))
            count = pl.min(pl.max(0, pl.read(pool_counts, [token])), pl.tensor.dim(pool_ids, 1))
            written = pl.cast(0, pl.INDEX)
            if request >= 0 and request < pl.tensor.dim(table, 0):
                for slot in pl.range(count):
                    block = pl.read(pool_ids, [token, slot])
                    logical = pl.cast(block, pl.INDEX) * CANDIDATE_BLOCK_SIZE
                    if block >= 0 and logical < length and logical // page_rows < pl.tensor.dim(table, 1):
                        page = pl.read(table, [request, logical // page_rows])
                        if page >= 0 and page < cache_pages:
                            valid = pl.min(CANDIDATE_BLOCK_SIZE, length - logical)
                            first = pl.cast(page, pl.INDEX) * page_rows + logical % page_rows
                            physical = pl.add(offsets, pl.cast(first, pl.INT32))
                            # A partial block can leave the next tile destination unaligned.
                            if valid == CANDIDATE_BLOCK_SIZE and written % CANDIDATE_BLOCK_SIZE == 0:
                                packed = pl.tile.assemble(packed, physical, [row, written])
                            else:
                                for lane in pl.range(valid):
                                    pl.tile.write(packed, [row, written + lane], pl.cast(first + lane, pl.INT32))
                            written = written + valid
        pl.store(pl.set_validshape(packed, rows, INDEX_TOPK), [start, 0], output)
    return output


@pl.jit.inline(auto_scope=False)
def _select_all_pool_rows(
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    lengths: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    cache_pages: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    route: pl.Tensor[[1], pl.INT32],
):
    """Map a sorted candidate pool directly when every valid key fits the output."""
    workers = pl.min(64, num_tokens)
    with pl.spmd(workers, name_hint="prefill_c1a_all_pool_rows", deps=[ready]) as selected:
        worker = pl.tile.get_block_idx()
        if pl.read(route, [0]) == C1A_ALL_FIT:
            _map_pool_rows(
                pool_ids, pool_counts, lengths, requests, table, cache_pages, page_rows, output,
                num_tokens, worker, workers,
            )
    return selected


@pl.jit.inline
def _pool_counts_fit(
    flat_counts: pl.Tensor,
    capacity: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Check the active count prefix against the output row capacity."""
    all_fit = pl.cast(1, pl.INT32)
    if num_tokens > 0 and capacity > ALL_FIT_BLOCKS:
        if pl.read(flat_counts, [0, num_tokens - 1]) > ALL_FIT_BLOCKS:
            all_fit = pl.cast(0, pl.INT32)
        else:
            for start in pl.range(0, num_tokens, POOL_COUNT_TILE):
                count_lanes = pl.min(POOL_COUNT_TILE, num_tokens - start)
                counts = pl.load(flat_counts, [0, start], [1, POOL_COUNT_TILE], valid_shape=[1, count_lanes])
                counts = pl.tile.fillpad(counts, pad_value=pl.PadValue.zero)
                flat = pl.reshape(counts, [POOL_COUNT_TILE])
                largest = pl.create_tile([1, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                largest_flat = pl.reshape(largest, [64])
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    peak = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                    for segment in pl.hardware_loop(POOL_COUNT_TILE // 64):
                        items = pl.reg.load(flat, segment * 64, lanes=64)
                        peak = pl.reg.maximum(peak, items, full)
                    row_max = pl.reg.reduce_max(peak, full)
                    _saved = pl.reg.store(largest_flat, 0, row_max, pl.reg.active_mask(1, lanes=1))
                if pl.tile.read(largest, [0, 0]) > pl.cast(ALL_FIT_BLOCKS, pl.INT32):
                    all_fit = pl.cast(0, pl.INT32)
    return all_fit


@pl.jit.inline(auto_scope=False)
def _prefill_pool_is_dense(
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    lengths: pl.Tensor,
    request_ids: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    score_width: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Identify dense pools and four-query groups with matching candidate lists."""
    capacity = pl.tensor.dim(pool_ids, 1)
    flags = pl.create_tensor([32, 16], dtype=pl.INT32)
    flat_counts = pl.reshape(pool_counts, [1, pl.tensor.dim(pool_counts, 0)])
    with pl.spmd(32, name_hint="prefill_pool_plan", deps=[ready]) as planned:
        worker = pl.tile.get_block_idx()
        dense = pl.cast(1, pl.INT32)
        # The ranked routes only need density and pairing for a chunk that overflows.
        all_fit = _pool_counts_fit(flat_counts, capacity, num_tokens)
        check_rows = num_tokens
        if all_fit != 0:
            check_rows = pl.cast(0, pl.INT32)
        mismatch = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
        for token in pl.range(worker, check_rows, 32):
            count = pl.max(0, pl.min(pl.read(pool_counts, [token]), capacity))
            visible = pl.max(0, pl.read(lengths, [token]))
            if count != (visible + 7) // 8 or visible > score_width or visible > table_width * 128:
                dense = pl.cast(0, pl.INT32)
            if dense == 1:
                for start in pl.range(0, count, 128):
                    active = pl.min(128, count - start)
                    raw = pl.load(pool_ids, [token, start], [1, 128], valid_shape=[1, active])
                    ids = pl.tile.fillpad(raw, pad_value=pl.PadValue.zero)
                    lanes = pl.tile.arange(0, [1, 128], dtype=pl.INT32)
                    expected = pl.add(lanes, pl.cast(start, pl.INT32))
                    difference = pl.sub(pl.cast(ids, pl.FP32), pl.cast(expected, pl.FP32))
                    error = pl.abs(difference)
                    valid = pl.tile.cmps(lanes, pl.cast(active, pl.INT32), cmp_type=2)
                    error = pl.tile.select(valid, error, 0.0)
                    mismatch = pl.add(mismatch, pl.col_sum(pl.reshape(error, [8, 16])))
        sums = pl.col_sum(pl.reshape(mismatch, [2, 8]))
        for lane in pl.unroll(8):
            if pl.tile.read(sums, [0, lane]) != 0.0:
                dense = pl.cast(0, pl.INT32)
        pl.write(flags, [worker, 0], dense)
        grouped_requests = pl.cast(num_tokens % 4 == 0, pl.INT32)
        paired = grouped_requests
        pair_error = pl.tile.full([1, 16], dtype=pl.FP32, value=0.0)
        for token in pl.range(worker * 4, check_rows, 128):
            count = pl.max(0, pl.min(pl.read(pool_counts, [token]), capacity))
            request = pl.read(request_ids, [token])
            for row in pl.unroll(1, 4):
                if token + row < num_tokens:
                    other_count = pl.max(0, pl.min(pl.read(pool_counts, [token + row]), capacity))
                    if pl.read(request_ids, [token + row]) != request:
                        grouped_requests = pl.cast(0, pl.INT32)
                        paired = pl.cast(0, pl.INT32)
                    if other_count != count:
                        paired = pl.cast(0, pl.INT32)
                    for start in pl.range(0, count, 128):
                        active = pl.min(128, count - start)
                        first = pl.load(pool_ids, [token, start], [1, 128], valid_shape=[1, active])
                        other = pl.load(pool_ids, [token + row, start], [1, 128], valid_shape=[1, active])
                        first = pl.tile.fillpad(first, pad_value=pl.PadValue.zero)
                        other = pl.tile.fillpad(other, pad_value=pl.PadValue.zero)
                        error = pl.abs(pl.sub(pl.cast(first, pl.FP32), pl.cast(other, pl.FP32)))
                        pair_error = pl.add(pair_error, pl.col_sum(pl.reshape(error, [8, 16])))
        pair_sums = pl.col_sum(pl.reshape(pair_error, [2, 8]))
        for lane in pl.unroll(8):
            if pl.tile.read(pair_sums, [0, lane]) != 0.0:
                paired = pl.cast(0, pl.INT32)
        pl.write(flags, [worker, 1], paired)
        pl.write(flags, [worker, 2], all_fit)
        pl.write(flags, [worker, 3], grouped_requests)
    return flags, planned


@pl.jit.inline(auto_scope=False)
def _group_prefill_index_queries(
    requests: pl.Tensor,
    table: pl.Tensor,
    query_ids: pl.Tensor,
    query_pages: pl.Tensor,
    metadata: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    route: pl.Tensor[[1], pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    cache_pages: pl.Scalar[pl.INDEX],
    score_workers: pl.Scalar[pl.INDEX],
    page_tile: pl.constexpr,
):
    """Partition native scoring at query group boundaries, keeping an independent page map per group."""
    width = pl.tensor.dim(table, 1)
    groups = (num_tokens + 15) // 16
    workers = pl.min(groups, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_group_score_pages", deps=[ready]) as pages_ready:
        worker = pl.tile.get_block_idx()
        # Each worker owns whole 64-byte lines of request indices.
        active_tokens = num_tokens
        if pl.read(route, [0]) != PAGED_NATIVE:
            active_tokens = pl.cast(0, pl.INT32)
        for begin in pl.range(worker * 16, active_tokens, workers * 16):
            first = pl.read(requests, [begin])
            for lane in pl.range(pl.min(16, num_tokens - begin)):
                row = begin + lane
                request = pl.read(requests, [row])
                alias = pl.cast(begin, pl.INT32)
                if request != first:
                    alias = pl.cast(row, pl.INT32)
                pl.write(query_ids, [row], alias)
                if lane == 0 or request != first:
                    source = pl.max(0, pl.min(request, pl.tensor.dim(table, 0) - 1))
                    for col in pl.range(0, width, page_tile):
                        valid = pl.min(page_tile, width - col)
                        raw = pl.load(table, [source, col], [1, page_tile], valid_shape=[1, valid])
                        # The scorer may fetch missing pages. Top-K masks them using the original table.
                        pages = pl.minimum(pl.maximum(raw, 0), pl.cast(cache_pages - 1, pl.INT32))
                        pl.store(pl.set_validshape(pages, 1, valid), [row, col], query_pages)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_group_score_bounds", deps=[ready]) as bounds_ready:
        # Every boundary is a distinct virtual request. The native scheduler
        # can walk complete KV splits without crossing the next core's queries.
        for core in pl.range(33):
            first_group = (groups * pl.min(core, score_workers)) // score_workers
            # A boundary at num_tokens describes an empty interval to the native scorer.
            first_token = pl.cast(num_tokens, pl.INT32)
            if pl.read(route, [0]) == PAGED_NATIVE:
                first_token = pl.cast(pl.min(num_tokens, first_group * 16), pl.INT32)
            pl.write(metadata, [core, 0], first_token)
            pl.write(metadata, [core, 1], pl.cast(0, pl.INT32))
    return pl.system.task_dummy(deps=[pages_ready, bounds_ready])


@pl.jit.inline(auto_scope=False)
def _valid_index_pages(
    requests: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    cache_pages: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    flags: pl.Tensor,
):
    """Check request and page bounds before dispatching the packed native scorer."""
    table_rows = pl.tensor.dim(table, 0)
    table_width = pl.tensor.dim(table, 1)
    with pl.spmd(16, name_hint="prefill_c1a_native_bounds", deps=[ready]) as checked:
        worker = pl.tile.get_block_idx()
        errors = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
        ones = pl.tile.full([1, 64], dtype=pl.FP32, value=1.0)
        for start in pl.range(worker * 64, num_tokens, 16 * 64):
            active = pl.min(64, num_tokens - start)
            req = pl.reshape(pl.load(requests, [start], [64], valid_shape=[active]), [1, 64])
            length = pl.reshape(pl.load(lengths, [start], [64], valid_shape=[active]), [1, 64])
            rq = pl.tile.fillpad(req, pad_value=pl.PadValue.zero)
            ln = pl.tile.fillpad(length, pad_value=pl.PadValue.zero)
            bad = pl.tile.select(pl.tile.cmps(rq, 0, cmp_type=2), ones, 0.0)
            bad = pl.add(bad, pl.tile.select(pl.tile.cmps(rq, pl.cast(table_rows - 1, pl.INT32), cmp_type=4), ones, 0.0))
            bad = pl.add(bad, pl.tile.select(pl.tile.cmps(ln, 1, cmp_type=2), ones, 0.0))
            bad = pl.add(bad, pl.tile.select(pl.tile.cmps(ln, pl.cast(width, pl.INT32), cmp_type=4), ones, 0.0))
            bad = pl.tile.fillpad(pl.set_validshape(bad, 1, active), pad_value=pl.PadValue.zero)
            errors = pl.add(errors, pl.col_sum(pl.reshape(bad, [8, 8])))
        page_ones = pl.tile.full([1, 8], dtype=pl.FP32, value=1.0)
        for req_id in pl.range(worker, table_rows, 16):
            raw = pl.load(table, [req_id, 0], [1, 8], valid_shape=[1, table_width])
            pages = pl.tile.fillpad(raw, pad_value=pl.PadValue.zero)
            errors = pl.add(errors, pl.tile.select(pl.tile.cmps(pages, 0, cmp_type=2), page_ones, 0.0))
            errors = pl.add(errors, pl.tile.select(pl.tile.cmps(pages, pl.cast(cache_pages - 1, pl.INT32), cmp_type=4), page_ones, 0.0))
        valid = pl.cast(1, pl.INT32)
        for lane in pl.unroll(8):
            if pl.tile.read(errors, [0, lane]) != 0.0:
                valid = pl.cast(0, pl.INT32)
        pl.write(flags, [worker, 0], valid)
    return flags, checked


@pl.jit.inline(auto_scope=False)
def _plan_c2a_score_route(
    requests: pl.Tensor,
    lengths: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    table: pl.Tensor,
    cache_pages: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    route: pl.Tensor[[1], pl.INT32],
    score_lengths: pl.Tensor,
):
    """Only rows with more than Top-K visible keys need logits."""
    width = pl.cast(pl.tensor.dim(table, 1) * 64, pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_c2a_score_route", deps=[ready]) as planned:
        mode = pl.cast(0, pl.INT32)
        for token in pl.range(count):
            request = pl.read(requests, [token])
            length = pl.min(width, pl.read(lengths, [token]))
            visible = pl.cast(0, pl.INT32)
            if length > INDEX_TOPK and request >= 0 and request < pl.tensor.dim(table, 0) and cache_pages > 0:
                visible = length
                mode = pl.cast(PAGED_NATIVE, pl.INT32)
            pl.write(score_lengths, [token], visible)
        pl.write(route, [0], mode)
    return planned


@pl.jit.inline(auto_scope=False)
def _plan_c1a_score_route(
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    lengths: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    cache_pages: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    allow_native: pl.Scalar[pl.INT32],
    route: pl.Tensor[[1], pl.INT32],
    pool: pl.constexpr,
):
    """Classify C1A batches without reading device results in orchestration."""
    page_flags = pl.create_tensor([16, 16], dtype=pl.INT32)
    pending = pl.array.create(1, pl.TASK_ID)
    pending[0] = ready
    if allow_native != 0:
        _, page_ready = _valid_index_pages(requests, lengths, table, cache_pages, width, count, ready, page_flags)
        pending[0] = page_ready
    if pool:
        pool_flags, pool_ready = _prefill_pool_is_dense(
            pool_ids, pool_counts, lengths, requests, count, width, pl.tensor.dim(table, 1), ready,
        )
        classify_ready = pl.system.task_dummy(deps=[pending[0], pool_ready])
    else:
        pool_flags = page_flags
        classify_ready = pending[0]
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_c1a_score_route", deps=[classify_ready]) as planned:
        dense = pl.cast(1, pl.INT32)
        all_fit = pl.cast(0, pl.INT32)
        pool_paired = pl.cast(1, pl.INT32)
        grouped_requests = pl.cast(0, pl.INT32)
        if pool:
            all_fit = pl.read(pool_flags, [0, 2])
            if all_fit == 0:
                raw = pl.load(pool_flags, [0, 0], [32, 16], valid_shape=[32, 4])
                features = pl.col_min(pl.cast(raw, pl.FP32))
                dense = pl.cast(pl.tile.read(features, [0, 0]), pl.INT32)
                pool_paired = pl.cast(pl.tile.read(features, [0, 1]), pl.INT32)
                grouped_requests = pl.cast(pl.tile.read(features, [0, 3]), pl.INT32)
        mode = pl.cast(C1A_ALL_FIT, pl.INT32)
        if all_fit == 0:
            if dense != 0:
                paired = pl.cast(width >= 256 and count % 4 == 0, pl.INT32)
                if pool:
                    paired = paired * grouped_requests
                else:
                    for token in pl.range(count):
                        if token % 4 != 0:
                            if pl.read(requests, [token]) != pl.read(requests, [token - token % 4]):
                                paired = pl.cast(0, pl.INT32)
                mode = pl.cast(C1A_PAGED_SINGLE, pl.INT32)
                if paired != 0:
                    mode = pl.cast(C1A_PAGED_PAIRED, pl.INT32)
                if allow_native != 0:
                    native = pl.cast(1, pl.INT32)
                    for worker in pl.range(16):
                        native = native * pl.read(page_flags, [worker, 0])
                    if native != 0:
                        mode = pl.cast(PAGED_NATIVE, pl.INT32)
            elif pool_paired != 0:
                mode = pl.cast(C1A_POOL_PAIRED, pl.INT32)
            else:
                mode = pl.cast(C1A_POOL_SINGLE, pl.INT32)
        pl.write(route, [0], mode)
    return planned


@pl.jit.inline(auto_scope=False)
def prefill_indexer(
    latent_payload: pl.Tensor,
    latent_scales: pl.Tensor,
    x: pl.Tensor,
    latent: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    query_weight: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN, pl.NZ],
    query_weight_scale: pl.Tensor,
    weight_projection: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    pool: pl.constexpr,
    c2a: pl.constexpr,
):
    """Prepare queries, score bounded chunks, and select sparse cache rows."""
    width = pl.tensor.dim(table, 1) * pl.tensor.dim(cache, 1)
    if pool:
        width = pl.tensor.dim(pool_ids, 1) * 8
    width = (width + 127) // 128 * 128
    completion = pl.array.create(1, pl.TASK_ID)
    completion[0] = ready
    if not pool and not c2a:
        if num_tokens < pl.tensor.dim(x, 0):
            cleared = _clear_inactive_pool(pool_ids, pool_counts, num_tokens, ready)
            completion[0] = cleared
    score_tokens = num_tokens
    if pool and not c2a:
        # Map the pool directly when its physical width bounds every row count.
        if pl.tensor.dim(pool_ids, 1) <= ALL_FIT_BLOCKS and num_tokens > 0:
            workers = pl.min(64, num_tokens)
            with pl.spmd(workers, name_hint="prefill_c1a_all_pool_rows_direct", deps=[ready]) as selected:
                _map_pool_rows(
                    pool_ids, pool_counts, lengths, request_ids, table,
                    pl.tensor.dim(cache, 0), pl.tensor.dim(cache, 1), output,
                    num_tokens, pl.tile.get_block_idx(), workers,
                )
            completion[0] = selected
            score_tokens = pl.cast(0, pl.INT32)
    if score_tokens > 0:
        active = pl.cast(score_tokens, pl.INDEX)
        if c2a:
            chunk = pl.min(active, pl.max(1, INDEX_MAX_LOGITS_BYTES // (width * 2)))
            scores = pl.create_tensor([chunk, width], dtype=pl.BF16)
        else:
            # Keep four-query groups intact across chunk boundaries. A partial
            # group switches the entire chunk to single-query scoring.
            limit = pl.max(1, INDEX_MAX_LOGITS_BYTES // (width * 4))
            if limit >= 4:
                limit = limit // 4 * 4
            chunk = pl.min(active, limit)
            scores = pl.create_tensor([chunk, width], dtype=pl.FP32)
        for begin in pl.range(0, active, chunk):
            with pl.scope():
                rows = pl.min(chunk, active - begin)
                count = pl.cast(rows, pl.INT32)
                chunk_x = pl.slice(x, [rows, D], [begin, 0])
                chunk_latent = pl.slice(latent, [rows, Q_LORA], [begin, 0])
                chunk_requests = pl.slice(request_ids, [rows], [begin])
                chunk_lengths = pl.slice(lengths, [rows], [begin])
                chunk_cos = pl.slice(cos, [rows, ROPE_DIM // 2], [begin, 0])
                chunk_sin = pl.slice(sin, [rows, ROPE_DIM // 2], [begin, 0])
                capacity = pl.tensor.dim(pool_ids, 1)
                chunk_pool = pl.slice(pool_ids, [rows, capacity], [begin, 0])
                chunk_counts = pl.slice(pool_counts, [rows], [begin])
                chunk_output = pl.slice(output, [rows, INDEX_TOPK], [begin, 0])
                chunk_scores = pl.slice(scores, [rows, width], [0, 0])
                query_scale = pl.create_tensor([rows, INDEX_H * 4], dtype=pl.FP8E8M0)
                chunk_ready = completion[0]
                score_route = pl.create_tensor([1], dtype=pl.INT32)
                allow_native = pl.cast(
                    width <= 1024 and pl.tensor.dim(cache, 1) == 128
                    and pl.tensor.dim(table, 1) <= 8 and capacity * 8 >= width,
                    pl.INT32,
                )
                if not c2a:
                    chunk_ready = _plan_c1a_score_route(
                        chunk_pool, chunk_counts, chunk_lengths, chunk_requests, table,
                        pl.tensor.dim(cache, 0), width, count, chunk_ready,
                        allow_native, score_route, pool=pool,
                    )
                scoring = pl.array.create(1, pl.TASK_ID)
                scoring[0] = chunk_ready
                # C1A full still needs scores to produce its candidate pool.
                # A bounded reindex pool only maps rows when every key fits.
                score_lengths = pl.create_tensor([rows], dtype=pl.INT32)
                if width > INDEX_TOPK or (not c2a and not pool):
                    if c2a:
                        chunk_ready = _plan_c2a_score_route(
                            chunk_requests, chunk_lengths, count, table, pl.tensor.dim(cache, 0),
                            chunk_ready, score_route, score_lengths,
                        )
                    packed_query = pl.create_tensor([rows, INDEX_QUERY_WIDTH // 2], dtype=pl.UINT8)
                    raw_weights = pl.create_tensor([rows, INDEX_H], dtype=pl.BF16)
                    # Index-Q and Q-B consume MXFP8 from the same rounded BF16 latent.
                    narrow_rows = (rows + INDEX_Q_M_TILE - 1) // INDEX_Q_M_TILE * INDEX_Q_M_TILE
                    wide_rows = (rows + INDEX_Q_WIDE_M_TILE - 1) // INDEX_Q_WIDE_M_TILE * INDEX_Q_WIDE_M_TILE
                    required_rows = pl.min(narrow_rows, wide_rows)
                    scale_count = required_rows * (Q_LORA // 32)
                    packed_done = pl.array.create(1, pl.TASK_ID)
                    if begin % 16 == 0 and begin + required_rows <= pl.tensor.dim(latent_payload, 0):
                        q_payload = pl.slice(latent_payload, [required_rows, Q_LORA], [begin, 0])
                        # The MX_A_ZZ scale slice starts at an M16 boundary.
                        scale_stream = pl.reshape(latent_scales, [pl.tensor.dim(latent_scales, 1)])
                        q_scales = pl.slice(scale_stream, [scale_count], [begin * (Q_LORA // 32)])
                        packed_done[0] = idx_q_pypto(
                            q_payload, query_weight, q_scales, query_weight_scale,
                            chunk_cos, chunk_sin, packed_query, query_scale,
                            count, chunk_ready, worker_limit=8, route=score_route, guarded=True,
                        )
                    else:
                        padded_payload = pl.create_tensor([required_rows, Q_LORA], dtype=pl.FP8E4M3FN)
                        scale_backing = pl.create_tensor([1, scale_count], dtype=pl.FP8E8M0)
                        quantized = _quantize_index_query_latent(
                            chunk_latent, padded_payload, scale_backing, score_route, count, chunk_ready,
                        )
                        packed_done[0] = idx_q_pypto(
                            padded_payload, query_weight, scale_backing, query_weight_scale,
                            chunk_cos, chunk_sin, packed_query, query_scale,
                            count, quantized, worker_limit=8, route=score_route, guarded=True,
                        )
                    packed_tid = packed_done[0]
                    # CP1 C1A full always scores. Its raw weights only depend on hidden,
                    # so compute them ahead of the previous chunk's completion fence.
                    # Scaling and cache reads still follow the route and publication.
                    _gemm_bf16_to_bf16(
                        chunk_x, weight_projection, raw_weights, count,
                        width=D, output_width=INDEX_H, n_tile=INDEX_H, k_tile=INDEX_PROJ_K_TILE,
                        workers=8 if CP_SIZE == 1 and c2a else 4, name_hint="prefill_index_weights",
                        route=score_route, guarded=CP_SIZE != 1 or pool or c2a,
                    )
                    available = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
                    if c2a:
                        c2a_workers = pl.min(32, pl.min(available, (rows + 15) // 16))
                        c2a_requests = pl.create_tensor([rows], dtype=pl.INT32)
                        page_stride = (pl.tensor.dim(table, 1) + 15) // 16 * 16
                        c2a_pages = pl.create_tensor([rows, page_stride], dtype=pl.INT32)
                        c2a_metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
                        c2a_metadata_ready = _group_prefill_index_queries(
                            chunk_requests, table, c2a_requests, c2a_pages, c2a_metadata, count,
                            score_route, chunk_ready, pl.tensor.dim(cache, 0), c2a_workers, page_tile=256,
                        )
                        c2a_active = pl.cast(count, pl.INT64)
                        with pl.spmd(c2a_workers, name_hint="prefill_c2a_score", deps=[packed_tid, c2a_metadata_ready]) as c2a_tid:
                            _prefill_score(
                                packed_query, query_scale, raw_weights, cache, cache_scale, c2a_pages,
                                c2a_requests, score_lengths, c2a_metadata, chunk_scores, c2a_active, SCORE,
                            )
                        scoring[0] = c2a_tid
                    else:
                        query = pl.create_tensor([rows, INDEX_H * INDEX_DIM], dtype=pl.FP8E4M3FN)
                        weights = pl.create_tensor([rows, INDEX_H], dtype=pl.BF16)
                        query_tid = _index_query_carrier(packed_query, query, score_route, count, packed_tid, chunk_ready)
                        weights_tid = _scale_index_weights(raw_weights, weights, score_route, count)
                        prepared = pl.system.task_dummy(deps=[query_tid, weights_tid])
                        paired_tid = _prefill_index_scores(
                            query, query_scale, weights, cache, cache_scale, table,
                            chunk_requests, chunk_lengths, chunk_pool, chunk_counts, chunk_scores,
                            count, prepared, tile_n=128, query_tile=4, pool=False,
                            head_rows=4 * INDEX_H, part_rows=128, route=score_route, required_mode=C1A_PAGED_PAIRED,
                        )
                        paged_tid = _prefill_index_scores(
                            query, query_scale, weights, cache, cache_scale, table,
                            chunk_requests, chunk_lengths, chunk_pool, chunk_counts, chunk_scores,
                            count, paired_tid, tile_n=128, query_tile=1, pool=False,
                            head_rows=INDEX_H, part_rows=128, route=score_route, required_mode=C1A_PAGED_SINGLE,
                        )
                        scoring[0] = paged_tid
                        if pool:
                            pooled_tid = _prefill_index_scores(
                                query, query_scale, weights, cache, cache_scale, table,
                                chunk_requests, chunk_lengths, chunk_pool, chunk_counts, chunk_scores,
                                count, paged_tid, tile_n=128, query_tile=4, pool=True,
                                head_rows=4 * INDEX_H, part_rows=8, route=score_route, required_mode=C1A_POOL_PAIRED,
                            )
                            scoring[0] = _prefill_index_scores(
                                query, query_scale, weights, cache, cache_scale, table,
                                chunk_requests, chunk_lengths, chunk_pool, chunk_counts, chunk_scores,
                                count, pooled_tid, tile_n=128, query_tile=1, pool=True,
                                head_rows=INDEX_H, part_rows=8, route=score_route, required_mode=C1A_POOL_SINGLE,
                            )
                        if allow_native != 0:
                            packed_scores = pl.create_tensor([rows, (width + 255) // 256 * 256], dtype=pl.BF16)
                            score_requests = pl.create_tensor([rows], dtype=pl.INT32)
                            score_pages = pl.create_tensor([rows, 8], dtype=pl.INT32)
                            metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
                            score_workers = pl.min(PREFILL_SCORE_WORKERS, available)
                            metadata_ready = _group_prefill_index_queries(
                                chunk_requests, table, score_requests, score_pages, metadata,
                                count, score_route, chunk_ready, pl.tensor.dim(cache, 0), score_workers, page_tile=8,
                            )
                            score_active = pl.cast(count, pl.INT64)
                            with pl.spmd(score_workers, name_hint="qli_score", deps=[packed_tid, metadata_ready]) as native_tid:
                                _prefill_score(
                                    packed_query, query_scale, raw_weights, cache, cache_scale, score_pages,
                                    score_requests, chunk_lengths, metadata, packed_scores, score_active, SCORE,
                                )
                            native_selected = _select_short_c1a_topk(
                                packed_scores, chunk_lengths, chunk_requests, table, chunk_output,
                                count, native_tid, score_route, bf16_scores=True,
                            )
                            scoring[0] = pl.system.task_dummy(deps=[scoring[0], native_selected])
                score_ready = scoring[0]
                selection = pl.array.create(1, pl.TASK_ID)
                if c2a:
                    selection[0] = _select_c2a_topk(
                        chunk_scores, chunk_lengths, chunk_requests,
                        table, pl.tensor.dim(cache, 0), chunk_output, count, score_ready, score_lengths, rows,
                    )
                elif not pool and width <= 1024 and pl.tensor.dim(cache, 1) == 128:
                    selection[0] = _select_short_c1a_topk(
                        chunk_scores, chunk_lengths, chunk_requests, table, chunk_output,
                        count, score_ready, score_route, bf16_scores=False,
                    )
                else:
                    topk_tid = _select_c1a_topk(
                        chunk_scores, chunk_lengths, chunk_requests, table,
                        chunk_pool, chunk_counts, chunk_output, count, score_ready, score_route, pool=pool,
                    )
                    selection[0] = topk_tid
                    if pool:
                        selection[0] = _select_all_pool_rows(
                            chunk_pool, chunk_counts, chunk_lengths, chunk_requests, table,
                            pl.tensor.dim(cache, 0), pl.tensor.dim(cache, 1), chunk_output, count,
                            topk_tid, score_route,
                        )
                topk_ready = selection[0]
                completion[0] = topk_ready
                if not c2a:
                    if not pool:
                        pool_ready = select_candidate_block_pool(chunk_scores, chunk_lengths, chunk_pool,
                                                                chunk_counts, count)
                        completion[0] = pl.system.task_dummy(deps=[topk_ready, pool_ready])
    return completion[0]


def golden_index_key(
    latent: torch.Tensor,
    wk: torch.Tensor,
    norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Project an unrotated compressor latent into a rotated index key."""
    from quant import unpack_bf16_nz

    projected = torch.matmul(latent.float(), unpack_bf16_nz(wk).float()).to(latent.dtype)
    key = golden_rms_norm(projected, norm_weight)
    rd = cos.shape[-1] * 2
    return torch.cat((key[..., :-rd], golden_rope_interleave(key[..., -rd:], cos, sin)), dim=-1)


def golden_select_candidate_block_pool(
    logits: torch.Tensor,
    compressed_lens: torch.Tensor | int,
    topk_blocks: int = M.candidate_topk_blocks,
    block_size: int = M.candidate_block_size,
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


def golden_prefill_indexer(
    x, qr, request_ids, index_cache, block_table, compressed_lens,
    wq_b, wq_b_scale, weights_proj, cos, sin, *,
    pool_block_ids=None, pool_block_counts=None, c2a=False, topk=INDEX_TOPK,
):
    """Reference logical FP4 queries, BF16 rounding, and sparse physical-row selection."""
    from quant import unpack_bf16_nz, unpack_fp8_nz

    tokens = x.shape[0]
    width = int(compressed_lens.max()) if tokens else 0
    scores = torch.full((tokens, width), -torch.inf, dtype=torch.float32)
    selected = torch.full((tokens, topk), -1, dtype=torch.int32)
    query = golden_mxfp8_linear_grouped_sum(qr, unpack_fp8_nz(wq_b), wq_b_scale, output_dtype=torch.float32)
    query = query.reshape(tokens, INDEX_H, INDEX_DIM)
    query = golden_rope_tail(query, cos, sin)
    query = golden_index_query_fp4(query)
    weights = (x.float() @ unpack_bf16_nz(weights_proj).float()).bfloat16()
    weights = (weights.float() * INDEX_SCORE_SCALE).bfloat16()
    keys = index_cache.flatten(0, 1).squeeze(-2)
    page_rows = index_cache.shape[1]
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for token in range(tokens):
            length = max(0, int(compressed_lens[token]))
            positions = torch.arange(length)
            if pool_block_ids is not None:
                count = int(pool_block_counts[token])
                positions = (pool_block_ids[token, :count, None].long() * 8 + torch.arange(8)).flatten()
                positions = positions[(positions >= 0) & (positions < length)]
            if not positions.numel():
                continue
            pages = block_table[int(request_ids[token]), positions // page_rows]
            present = (pages >= 0) & (pages < index_cache.shape[0])
            positions, pages = positions[present], pages[present]
            physical = pages.long() * page_rows + positions % page_rows
            if c2a and length <= topk:
                selected[token, :physical.numel()] = physical.int()
                continue
            dots = (query[token].float() @ keys[physical].T.float()).bfloat16().float().relu()
            weighted = (dots * weights[token].float()[:, None]).bfloat16().float()
            values = weighted.sum(0).bfloat16().float()
            scores[token, positions] = values
            count = min(topk, positions.numel())
            if count:
                chosen = torch.argsort(values, descending=True, stable=True)[:count]
                order = physical[chosen].argsort() if c2a else positions[chosen].argsort()
                selected[token, :count] = physical[chosen[order]].int()
    finally:
        torch.set_num_threads(torch_threads)
    return scores, selected


def index_pool_block_capacity(score_width: int) -> int:
    """Return the aligned compact-pool capacity for one score row."""
    if score_width < 0:
        raise ValueError(f"score_width must be nonnegative, got {score_width}")
    block_size = M.candidate_block_size
    blocks = max(1, (score_width + block_size - 1) // block_size)
    aligned = (blocks + 31) // 32 * 32
    return min(M.candidate_topk_blocks, aligned)


def compare_compressed_topk(
    actual, expected, *, inputs, actual_outputs, expected_outputs, ratio, mode, cutoff_atol, cutoff_rtol, **kwargs,
):
    """Check causal membership, ordering, padding and the supplied cutoff budget."""
    from qkv_proj_rope import golden_qkv_proj_rope
    from quant import quantize_mxfp8_upward_reference

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, "Top-K shape or dtype mismatch"
    cache = actual_outputs if mode == "full" else inputs
    page_rows = cache["index_cache"].shape[2]
    for rank in range(actual.shape[0]):
        active = int(inputs["q_token_count"][rank, 0]) if CP_SIZE > 1 else int(inputs["kv_token_count"][rank, 0])
        if not bool((actual[rank, active:] == -1).all()):
            return False, f"rank {rank}: Top-K padding must be -1"
        scores = None
        for row in range(active):
            ar, er = actual[rank, row], expected[rank, row]
            if torch.equal(ar, er):
                continue
            av, ev = ar[ar >= 0].long(), er[er >= 0].long()
            if bool((ar < -1).any()) or not bool((ar[av.numel():] == -1).all()):
                return False, f"rank {rank} row {row}: invalid Top-K padding"
            if av.numel() != ev.numel() or av.unique().numel() != av.numel():
                return False, f"rank {rank} row {row}: invalid Top-K count or duplicates"
            length = int(inputs["q_compressed_lens"][rank, row])
            request = int(inputs["q_request_ids"][rank, row])
            logical = torch.arange(length)
            physical = inputs["index_block_table"][rank, request, logical // page_rows].long() * page_rows + logical % page_rows
            inverse = {int(p): int(l) for p, l in zip(physical, logical)}
            if any(int(p) not in inverse for p in av):
                return False, f"rank {rank} row {row}: noncausal Top-K member"
            order = av.tolist() if ratio == 2 and length > M.index_topk else [inverse[int(p)] for p in av]
            if any(a >= b for a, b in zip(order, order[1:])):
                return False, f"rank {rank} row {row}: invalid Top-K ordering"
            if mode == "reindex":
                count = int(inputs["q_pool_block_counts"][rank, row])
                pool = set(inputs["q_pool_block_ids"][rank, row, :count].tolist())
                if any(inverse[int(p)] // 8 not in pool for p in av):
                    return False, f"rank {rank} row {row}: Top-K outside candidate pool"
            missing, extra = sorted(set(ev.tolist()) - set(av.tolist())), sorted(set(av.tolist()) - set(ev.tolist()))
            if not missing:
                continue
            if scores is None:
                hidden = actual_outputs["kv_hidden"][rank, :active]
                cos = inputs["q_rope_cos"][rank, :active] if CP_SIZE > 1 else inputs["kv_rope_cos"][rank, :active]
                sin = inputs["q_rope_sin"][rank, :active] if CP_SIZE > 1 else inputs["kv_rope_sin"][rank, :active]
                _, _, latent = golden_qkv_proj_rope(
                    hidden, inputs["wq_a"][rank], inputs["wq_a_scale"][rank], inputs["wq_norm"][rank],
                    inputs["wq_b"][rank], inputs["wq_b_scale"][rank], inputs["wkv"][rank], inputs["wkv_scale"][rank],
                    inputs["wkv_norm"][rank], cos, sin, sequential_query=True,
                    mhc_quantized_input=quantize_mxfp8_upward_reference(hidden),
                )
                keys = dequantize_mxfp4_cache(cache["index_cache"][rank], cache["index_cache_scale"][rank], 32, "e8m0").bfloat16()
                pool_args = {}
                if mode == "reindex":
                    pool_args = {name: inputs["q_" + name][rank, :active] for name in ("pool_block_ids", "pool_block_counts")}
                scores, _ = golden_prefill_indexer(
                    hidden, latent, inputs["q_request_ids"][rank, :active], keys, inputs["index_block_table"][rank],
                    inputs["q_compressed_lens"][rank, :active], inputs["w_index_q"][rank], inputs["w_index_q_scale"][rank],
                    inputs["w_index_score"][rank], cos, sin, c2a=ratio == 2, **pool_args,
                )
            missed = torch.sort(scores[row, [inverse[p] for p in missing]], descending=True).values
            added = torch.sort(scores[row, [inverse[p] for p in extra]], descending=True).values
            finite = scores[row][torch.isfinite(scores[row])]
            tolerance = cutoff_atol + cutoff_rtol * torch.maximum(missed.abs(), finite.abs().amax())
            if not bool((missed - added <= tolerance).all()):
                worst = int(torch.argmax(missed - added - tolerance))
                detail = f"missing={float(missed[worst]):.8g}, replacement={float(added[worst]):.8g}"
                return False, f"rank {rank} row {row}: Top-K cutoff {detail}, tolerance={float(tolerance[worst]):.8g}"
    return True, "causal Top-K with bounded cutoff drift"
