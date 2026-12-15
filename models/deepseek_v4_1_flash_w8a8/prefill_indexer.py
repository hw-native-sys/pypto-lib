# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
"""Prefill C1A and C2A index-key preparation, paged scoring, and selection."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import pypto.language as pl
import torch
import torch.nn.functional as F

from config import (
    B_DYN, CMP_BLOCKS_DYN, INDEX_BLOCKS_DYN, INDEX_CACHE_GROUP, INDEX_POOL_BLOCKS_DYN, MAX_BATCH_PER_DP,
    ORI_BLOCKS_DYN, T_DYN, TABLE_DYN, FLASH as M,
)
from gemm import bf16_ordered_accumulate, gemm_bf16_to_bf16, gemm_int8, golden_dynamic_int8, prefill_gemm_int8_tiled
from golden import ratio_allclose, run, ScalarSpec, TensorSpec
from lightning_indexer import (
    CANDIDATE_BLOCK_SIZE, CANDIDATE_LEAF_TILE, CANDIDATE_PAIR_WIDTH, CANDIDATE_TOPK_BLOCKS, golden_index_query_fp4,
    golden_select_candidate_block_pool, index_pool_block_capacity, rank_candidate_blocks,
)
from qkv_proj_rope import _rotate_rope, golden_rope_tail, make_pipelined_rope
from quant import (
    decode_scale, dequantize_mxfp4_cache, dequantize_mxfp8_cache, fp4_bf16_bits, quantize_mxfp4_cache,
    quantize_mxfp8_cache, quantize_projection_activation_1280,
)
from rmsnorm import EPS, rms_norm
from sparse_attention import (
    KEY_TILE, LOCAL_H, TOKEN_TILE, attend_packed, golden_paged_sparse_attention, prefill_directory_storage,
)

INDEX_POOL_SCORE_DYN = pl.dynamic("A3_INDEX_POOL_SCORE_DYN")


# model config
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
INDEX_QUERY_WIDTH = M.index_n_heads * INDEX_DIM
INDEX_QUERY_SCALE_WIDTH = INDEX_QUERY_WIDTH // 32
CANDIDATE_BLOCK_SHIFT = CANDIDATE_BLOCK_SIZE.bit_length() - 1
TOPK_CACHED_PAGES = (M.max_position_embeddings + 127) // 128
rotate_index_query = make_pipelined_rope(
    T_DYN, INDEX_H, INDEX_DIM, inverse=False, name_hint="prefill_index_rope", allow_early_resolve=False, inplace=True,
)

INDEX_SCORE_SCALE = INDEX_DIM ** -0.5 * INDEX_H ** -0.5
# Keep the reference FP32 panel boundaries for values at BF16 rounding midpoints.
INDEX_WEIGHT_K_TILE = 352
INDEX_WEIGHT_ROWS = 64
INDEX_WEIGHT_PANELS = (D + INDEX_WEIGHT_K_TILE - 1) // INDEX_WEIGHT_K_TILE
INDEX_WEIGHT_TAIL = (D - (INDEX_WEIGHT_PANELS - 2) * INDEX_WEIGHT_K_TILE) // 2
INDEX_WEIGHT_LANES = 16
INDEX_WEIGHT_FRONT = INDEX_WEIGHT_PANELS - 2
INDEX_WEIGHT_PACKED_K = INDEX_WEIGHT_K_TILE * INDEX_WEIGHT_LANES
INDEX_WEIGHT_PACKED_N = INDEX_H * INDEX_WEIGHT_LANES
INDEX_WEIGHT_CUBE_M = 128
INDEX_WEIGHT_CUBE_N = 256
INDEX_WEIGHT_CUBE_K = 256
INDEX_MAX_LOGITS_BYTES = 64 * 1024 * 1024
TOPK_LEAF = 8192
TOPK_PAIR_WIDTH = 2 * INDEX_TOPK
TOPK_GROUP_LEAVES = 2
TOPK_ORDER_BITS = 14
TOPK_ORDER_WIDTH = 1 << TOPK_ORDER_BITS
WIDE_POOL_BASE_KEYS = 4 * TOPK_ORDER_WIDTH  # Two banks of packed BF16 pairs.
WIDE_POOL_TAIL_KEYS = TOPK_ORDER_WIDTH // 2
TOPK_KEY_BIAS = (1 << 23) + TOPK_ORDER_WIDTH - 1
IDX_SCALES = INDEX_DIM // 32
IDX_PACKED = INDEX_DIM // 2
TOPK_SHORT_LEAF = 1024
LEAF = 2048
SORT_FLOOR = -3.0e38

# tiling
M_TILE = 16
INDEX_PROJ_N_TILE = 128
INDEX_PROJ_K_TILE = 256
INDEX_POOL_QUERY_TILE = 128
INDEX_SCORE_WORKERS = 24
INDEX_SCORE_QUERY_TILE = 2
INDEX_SCORE_SHARED_QUERIES = 4
INDEX_BAND_TILE = 16384
INDEX_STREAM_KEYS = INDEX_BAND_TILE
# Four queries share a key tile. Four full groups per Cube core amortize band
# orchestration while the two FP32 score buffers stay below 64 MiB.
INDEX_STREAM_QUERIES = INDEX_SCORE_WORKERS * INDEX_SCORE_SHARED_QUERIES * 4
INDEX_REQUEST_TILE = 32
# Bound the resident query and projection scratch independently of the history width.
INDEX_RESIDENT_QUERY_ROWS = 8192
INDEX_PACKED_CHUNK_ROWS = 768
INDEX_PACKED_BAND_ROWS = INDEX_STREAM_QUERIES
INDEX_PACKED_SCORE_BANKS = 4
INDEX_MAX_QUERY_CHUNKS = (INDEX_RESIDENT_QUERY_ROWS + INDEX_PACKED_BAND_ROWS - 1) // INDEX_PACKED_BAND_ROWS
CANDIDATE_SCORE_TILE = 1024
CANDIDATE_DIRECT_ROWS_TILE = 8
CANDIDATE_MAX_LEAVES = (M.max_position_embeddings // CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_LEAF_TILE + 1
INDEX_SCORE_POSITIONS_DYN = pl.dynamic("V41_INDEX_SCORE_POSITIONS_DYN")
INDEX_WEIGHT_ROWS_DYN = pl.dynamic("A3_INDEX_WEIGHT_ROWS_DYN")
INDEX_BLOCK_SCORE_ROWS_DYN = pl.dynamic("A3_INDEX_BLOCK_SCORE_ROWS_DYN")
INDEX_BLOCK_SCORE_COLS_DYN = pl.dynamic("A3_INDEX_BLOCK_SCORE_COLS_DYN")


@pl.jit.inline
def publish_index_cache(
    value: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // 2], pl.UINT8],
    scales: pl.Tensor[
        [INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // INDEX_CACHE_GROUP],
        pl.UINT8,
    ],
    num_tokens: pl.Scalar[pl.INT32],
    cache_ready: pl.Scalar[pl.TASK_ID],
):
    """Publish nearest-even group-32 E2M1 keys with upward E8M0 scales."""
    cache_rows = pl.tensor.dim(cache, 0) * 128
    cache_flat = pl.reshape(cache, [cache_rows, INDEX_DIM // 2])
    scale_flat = pl.reshape(scales, [cache_rows, INDEX_DIM // INDEX_CACHE_GROUP])
    publish_tiles = num_tokens
    publish_workers = pl.max(1, pl.min(publish_tiles, pl.system.available_aiv_count()))
    with pl.spmd(publish_workers, name_hint="prefill_index_publish", deps=[cache_ready]) as publish_tid:
        publish_worker = pl.tile.get_block_idx()
        for token in pl.range(publish_worker, publish_tiles, publish_workers):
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
                sign = pl.mul(pl.shrs(pl.reinterpret_view(padded, pl.INT32), 31), -8)
                payload_codes = pl.add(unsigned, sign)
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
                encoded = codes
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


@pl.jit.inline(auto_scope=False)
def quantize_index_query(
    source: pl.Tensor[[T_DYN, INDEX_QUERY_WIDTH], pl.BF16],
    output: pl.Tensor[[T_DYN, INDEX_QUERY_WIDTH], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Round group-32 queries to E2M1/E8M0 and materialize them in BF16."""
    # Materialize the producer dependency before entering the scoped task.
    entry_deps = pl.array.create(1, pl.TASK_ID)
    entry_deps[0] = ready
    workers = pl.min(pl.system.available_aiv_count(), num_tokens)
    with pl.spmd(workers, name_hint="prefill_index_query_fp4", deps=[entry_deps[0]]) as quant_tid:
        worker = pl.tile.get_block_idx()
        for t in pl.range(worker, num_tokens, workers):
            raw = pl.load(source, [t, 0], [1, INDEX_QUERY_WIDTH])
            values = pl.reshape(pl.cast(raw, pl.FP32), [INDEX_QUERY_SCALE_WIDTH, 32])
            reduce_tmp = pl.tile.create([INDEX_QUERY_SCALE_WIDTH, 32], dtype=pl.FP32)
            raw_maximum = pl.row_max(pl.abs(values), tmp_tile=reduce_tmp)
            maximum = pl.maximum(raw_maximum, 7.052966104933725e-38)
            bits = pl.reinterpret_view(pl.mul(maximum, 1.0 / 6.0), pl.INT32)
            exponent = pl.shrs(pl.add(bits, 8388607), 23)
            scale = pl.reinterpret_view(pl.shls(exponent, 23), pl.FP32)
            inverse_exponent = pl.add(pl.mul(exponent, -1), 254)
            reciprocal = pl.reinterpret_view(pl.shls(inverse_exponent, 23), pl.FP32)
            normalized = pl.row_expand_mul(values, reciprocal)
            magnitude = pl.minimum(pl.abs(normalized), 6.0)
            # An FP32 bias with exponent 22 + floor(log2(max(x, 1))) gives
            # the E2M1 spacing (0.5, 1, or 2) when adding and subtracting it.
            bias_input = pl.maximum(magnitude, 1.0)
            bias_exponent = pl.shrs(pl.reinterpret_view(bias_input, pl.INT32), 23)
            bias_bits = pl.shls(pl.add(bias_exponent, 22), 23)
            bias = pl.reinterpret_view(bias_bits, pl.FP32)
            biased = pl.add(magnitude, bias)
            rounded = pl.sub(biased, bias)
            sign = pl.shrs(pl.reinterpret_view(values, pl.INT32), 31)
            signed_bits = pl.add(pl.reinterpret_view(rounded, pl.INT32), pl.shls(sign, 31))
            exact = pl.reinterpret_view(signed_bits, pl.FP32)
            dequantized = pl.row_expand_mul(exact, scale)
            stored_values = pl.reshape(dequantized, [1, INDEX_QUERY_WIDTH])
            bf16_result = pl.cast(stored_values, pl.BF16, mode="rint")
            pl.store(bf16_result, [t, 0], output)
    return quant_tid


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
    tmp = pl.tile.create([1, 256], dtype=pl.INT32)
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
                eq_valid = pl.tile.cmps(pl.cast(lanes, pl.FP32), pl.cast(pl.cast(valid, pl.INT32), pl.FP32), cmp_type=2)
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
                        ties = pl.tile.select(pl.tile.cmps(pl.cast(lanes, pl.FP32), pl.cast(pl.cast(boundary, pl.INT32), pl.FP32), cmp_type=3), eq, 0.0)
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
                    logical = pl.add(pl.mul(blocks, CANDIDATE_BLOCK_SIZE), pl.sub(logical, pl.shls(pl.shrs(logical, 3), 3)))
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


@pl.jit.inline(auto_scope=False)
def _publish_all_candidate_blocks(
    lengths: pl.Tensor,
    block_ids: pl.Tensor,
    counts: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    positions: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    first: pl.Scalar[pl.INDEX],
):
    """Publish a contiguous logical pool when every visible block fits."""
    tokens = pl.tensor.dim(lengths, 0)
    capacity = pl.tensor.dim(block_ids, 1)
    blocks = (num_tokens + CANDIDATE_DIRECT_ROWS_TILE - 1) // CANDIDATE_DIRECT_ROWS_TILE
    workers = pl.min(pl.system.available_aiv_count(), blocks)
    length_rows = pl.reshape(lengths, [1, tokens])
    count_rows = pl.reshape(counts, [1, tokens])
    entry_deps = pl.array.create(1, pl.TASK_ID)
    entry_deps[0] = ready
    with pl.spmd(workers, name_hint="c1a_pool_all_blocks", deps=[entry_deps[0]]) as pool_ready:
        worker = pl.tile.get_block_idx()
        flat_lanes = pl.tile.arange(0, [1, CANDIDATE_DIRECT_ROWS_TILE * 1024], dtype=pl.INT32)
        lane_ids = pl.sub(flat_lanes, pl.shls(pl.shrs(flat_lanes, 10), 10))
        indices = pl.reshape(lane_ids, [CANDIDATE_DIRECT_ROWS_TILE, 1024])
        for block in pl.range(worker, blocks, workers):
            begin = block * CANDIDATE_DIRECT_ROWS_TILE
            rows = pl.min(CANDIDATE_DIRECT_ROWS_TILE, num_tokens - begin)
            active = pl.min(rows, pl.max(0, num_tokens - begin))
            raw = pl.load(length_rows, [0, first + begin], [1, CANDIDATE_DIRECT_ROWS_TILE], valid_shape=[1, active])
            padded = pl.fillpad(raw, pad_value=pl.PadValue.zero)
            padded = pl.set_validshape(padded, 1, CANDIDATE_DIRECT_ROWS_TILE)
            visible = pl.minimum(pl.maximum(padded, 0), pl.cast(positions, pl.INT32))
            sizes = pl.shrs(pl.add(visible, CANDIDATE_BLOCK_SIZE - 1), CANDIDATE_BLOCK_SHIFT)
            limits = pl.reshape(pl.cast(sizes, pl.FP32), [CANDIDATE_DIRECT_ROWS_TILE, 1])
            for col in pl.range(0, capacity, 1024):
                cols = pl.min(1024, capacity - col)
                if col * CANDIDATE_BLOCK_SIZE >= positions:
                    # The entire tile is padding, including in a reused output buffer.
                    empty = pl.tile.full([CANDIDATE_DIRECT_ROWS_TILE, 1024], dtype=pl.INT32, value=-1)
                    pl.store(pl.set_validshape(empty, rows, cols), [first + begin, col], block_ids)
                else:
                    logical = pl.add(indices, pl.cast(col, pl.INT32))
                    diff = pl.row_expand_sub(pl.cast(logical, pl.FP32), limits)
                    keep = pl.tile.cmps(diff, 0.0, cmp_type=2)
                    selected = pl.tile.select(keep, logical, -1)
                    pl.store(pl.set_validshape(selected, rows, cols), [first + begin, col], block_ids)
            pl.store(pl.set_validshape(sizes, 1, rows), [0, first + begin], count_rows)
    return pool_ready


@pl.jit.inline(auto_scope=False)
def _score_candidate_blocks(
    index_scores: pl.Tensor[[T_DYN, INDEX_SCORE_POSITIONS_DYN], pl.FP32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    block_scores: pl.Tensor[[INDEX_BLOCK_SCORE_ROWS_DYN, INDEX_BLOCK_SCORE_COLS_DYN], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    positions: pl.Scalar[pl.INDEX],
    position_base: pl.Scalar[pl.INDEX],
    scores_ready: pl.Scalar[pl.TASK_ID],
):
    """Reduce a score band into logical block maxima."""
    tokens = pl.tensor.dim(index_scores, 0)
    band_width = pl.min(pl.tensor.dim(index_scores, 1), positions - position_base)
    block_count = (band_width + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
    score_tiles = (block_count + CANDIDATE_SCORE_TILE - 1) // CANDIDATE_SCORE_TILE
    active_tokens = pl.min(pl.max(pl.cast(num_tokens, pl.INDEX), 0), tokens)
    # Dispatch one guarded work item for an empty batch.
    score_task_tokens = pl.max(active_tokens, pl.cast(1, pl.INDEX))
    score_task_tiles = pl.max(score_tiles, pl.cast(1, pl.INDEX))

    score_work = score_task_tokens * score_task_tiles
    score_workers = pl.max(1, pl.min(score_work, pl.system.available_aiv_count()))
    with pl.spmd(
        score_workers,
        name_hint="c1a_pool_block_scores",
        deps=[scores_ready],
    ) as score_tid:
        score_worker = pl.tile.get_block_idx()
        for work in pl.range(score_worker, score_work, score_workers):
            token = work // score_task_tiles
            score_tile = work % score_task_tiles
            if token < active_tokens and score_tile < score_tiles:
                visible = pl.min(pl.max(pl.read(compressed_lens, [token]), 0), positions)
                position_offset = score_tile * CANDIDATE_SCORE_TILE * CANDIDATE_BLOCK_SIZE
                position_begin = position_base + position_offset
                if visible > position_begin:
                    block_begin = position_begin // CANDIDATE_BLOCK_SIZE
                    cols = pl.min(CANDIDATE_SCORE_TILE * CANDIDATE_BLOCK_SIZE, band_width - position_offset)
                    cols = pl.min(cols, visible - position_begin)
                    valid_blocks = (cols + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                    raw = pl.load(index_scores, [token, position_offset],
                                  [1, CANDIDATE_SCORE_TILE * CANDIDATE_BLOCK_SIZE], valid_shape=[1, cols])
                    padded = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
                    grouped = pl.reshape(padded, [CANDIDATE_SCORE_TILE, CANDIDATE_BLOCK_SIZE])
                    reduce_tmp = pl.create_tile([CANDIDATE_SCORE_TILE, CANDIDATE_BLOCK_SIZE], dtype=pl.FP32)
                    maxima = pl.reshape(pl.row_max(grouped, tmp_tile=reduce_tmp), [1, CANDIDATE_SCORE_TILE])
                    last_block = (visible - 1) // CANDIDATE_BLOCK_SIZE
                    if last_block >= block_begin and last_block < block_begin + valid_blocks:
                        pl.tile.write(maxima, [0, last_block - block_begin], 1e30)
                    maxima = pl.tile.set_validshape(maxima, 1, valid_blocks)
                    pl.store(maxima, [token, block_begin], block_scores)
    return score_tid


@pl.jit.inline(auto_scope=False)
def _select_candidate_blocks(
    block_scores: pl.Tensor[[INDEX_BLOCK_SCORE_ROWS_DYN, INDEX_BLOCK_SCORE_COLS_DYN], pl.FP32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    positions: pl.Scalar[pl.INDEX],
    score_tid: pl.Scalar[pl.TASK_ID],
):
    """Select and publish the highest-scoring logical blocks."""
    tokens = pl.tensor.dim(block_scores, 0)
    capacity = pl.tensor.dim(pool_block_ids, 1)
    active_tokens = pl.min(pl.max(pl.cast(num_tokens, pl.INDEX), 0), tokens)
    arena = pl.create_tensor([tokens * CANDIDATE_MAX_LEAVES, CANDIDATE_PAIR_WIDTH], dtype=pl.FP32)
    select_tiles = tokens
    select_workers = pl.max(1, pl.min(select_tiles, pl.system.available_aiv_count()))
    with pl.spmd(select_workers, name_hint="c1a_pool_block_select", deps=[score_tid]) as pool_tid:
        select_worker = pl.tile.get_block_idx()
        for token in pl.range(select_worker, select_tiles, select_workers):
            sorted_ids = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32, value=-1)
            if token < active_tokens:
                visible = pl.min(pl.max(pl.read(compressed_lens, [token]), 0), positions)
                sorted_ids = rank_candidate_blocks(block_scores, arena, token, visible, capacity, CANDIDATE_MAX_LEAVES)
            # Publish the sorted prefix and -1 padding as one aligned pool row.
            pl.store(pl.tile.set_validshape(sorted_ids, 1, capacity), [token, 0], pool_block_ids)
    return _publish_pool_counts(compressed_lens, pool_block_counts, tokens, num_tokens, positions, capacity, pool_tid)


@pl.jit.inline(auto_scope=False)
def _publish_pool_counts(
    compressed_lens: pl.Tensor, pool_block_counts: pl.Tensor, tokens: pl.Scalar[pl.INDEX],
    active_tokens: pl.Scalar[pl.INT32], positions: pl.Scalar[pl.INDEX], capacity: pl.Scalar[pl.INDEX],
    pool_tid: pl.Scalar[pl.TASK_ID],
):
    """Publish cache-line-sharing counts from one worker after the ID rows."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="c1a_pool_count_publish", deps=[pool_tid]) as counts_tid:
        for publish_token in pl.range(tokens):
            published_count = pl.cast(0, pl.INT32)
            if publish_token < active_tokens:
                publish_visible = pl.min(pl.max(pl.read(compressed_lens, [publish_token]), 0), positions)
                publish_blocks = (publish_visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                published_count = pl.cast(pl.min(pl.min(publish_blocks, CANDIDATE_TOPK_BLOCKS), capacity), pl.INT32)
            pl.write(pool_block_counts, [publish_token], published_count)
    return counts_tid


@pl.jit.inline(auto_scope=False)
def select_candidate_block_pool(
    index_scores: pl.Tensor[[T_DYN, INDEX_SCORE_POSITIONS_DYN], pl.FP32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    scores_ready: pl.Scalar[pl.TASK_ID],
):
    """Publish sorted logical candidate block IDs and per-query counts."""
    tokens = pl.tensor.dim(index_scores, 0)
    positions = pl.tensor.dim(index_scores, 1)
    block_count = (positions + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
    padded = (block_count + CANDIDATE_LEAF_TILE - 1) // CANDIDATE_LEAF_TILE * CANDIDATE_LEAF_TILE
    block_scores = pl.create_tensor([tokens, padded], dtype=pl.FP32)
    score_tid = _score_candidate_blocks(index_scores, compressed_lens, block_scores, num_tokens, positions, 0, scores_ready)
    return _select_candidate_blocks(
        block_scores, compressed_lens, pool_block_ids, pool_block_counts, num_tokens, positions, score_tid,
    )


@pl.jit.inline
def _index_rope(
    x: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    heads: pl.constexpr,
    max_workers: pl.constexpr,
):
    """Rotate adjacent pairs in trailing lanes of INDEX_DIM-wide heads."""
    blocks = num_tokens * heads
    workers = pl.min(pl.min(blocks, max_workers), pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="prefill_index_rope"):
        for block in pl.range(worker, blocks, workers):
            token = block // heads
            head = block % heads
            base = head * INDEX_DIM
            rope_start = base + INDEX_DIM - ROPE_DIM
            nope = pl.slice(x, [1, INDEX_DIM - ROPE_DIM], [token, base])
            output[token:token + 1, base:base + INDEX_DIM - ROPE_DIM] = nope
            tail = pl.cast(pl.slice(x, [1, ROPE_DIM], [token, rope_start]), pl.FP32)
            even = pl.gather(tail, mask_pattern=pl.tile.MaskPattern.P0101)
            odd = pl.gather(tail, mask_pattern=pl.tile.MaskPattern.P1010)
            c = cos[token:token + 1, :]
            sine = pl.mul(sin[token:token + 1, :], 1.0)
            re = pl.sub(pl.mul(even, c), pl.mul(odd, sine))
            im = pl.add(pl.mul(even, sine), pl.mul(odd, c))
            rotated = pl.full([1, ROPE_DIM], dtype=pl.FP32, value=0.0)
            rotated = pl.tensor.scatter(re, mask_pattern=pl.tile.MaskPattern.P0101, dst=rotated)
            rotated = pl.tensor.scatter(im, mask_pattern=pl.tile.MaskPattern.P1010, dst=rotated)
            output[token:token + 1, rope_start:rope_start + ROPE_DIM] = pl.cast(rotated, pl.BF16, mode="rint")
    return output


@pl.jit.inline(auto_scope=False)
def _weight_panel(
    x: pl.Tensor, weight: pl.Tensor, row: pl.Scalar[pl.INDEX], live: pl.Scalar[pl.INDEX],
    start: pl.Scalar[pl.INDEX], width: pl.constexpr,
):
    a = pl.load(x, [row, start], [INDEX_WEIGHT_ROWS, width], valid_shape=[live, width])
    b = pl.load(weight, [start, 0], [width, INDEX_H])
    initial = pl.tile.full([INDEX_WEIGHT_ROWS, INDEX_H], dtype=pl.FP32, value=0.0)
    return bf16_ordered_accumulate(initial, pl.set_validshape(a, INDEX_WEIGHT_ROWS, width), b,
                                   INDEX_WEIGHT_ROWS, INDEX_H, width)


@pl.jit.inline(auto_scope=False)
def _project_index_weights_vector(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    weight: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    output: pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    output_ready: pl.Scalar[pl.TASK_ID],
):
    """Round head weights once after a fixed-order FP32 reduction over the hidden dimension."""
    parts = INDEX_WEIGHT_PANELS
    tokens = pl.tensor.dim(x, 0)
    rows = (num_tokens + INDEX_WEIGHT_ROWS - 1) // INDEX_WEIGHT_ROWS
    partials = pl.create_tensor([parts * tokens, INDEX_H], dtype=pl.FP32)
    jobs = rows * parts
    workers = pl.max(1, pl.min(jobs, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_index_weight_partials") as projected:
        for job in pl.range(pl.tile.get_block_idx(), jobs, workers):
            row = job // parts * INDEX_WEIGHT_ROWS
            part = job % parts
            live = pl.min(INDEX_WEIGHT_ROWS, num_tokens - row)
            if part < INDEX_WEIGHT_PANELS - 2:
                product = _weight_panel(x, weight, row, live, part * INDEX_WEIGHT_K_TILE, INDEX_WEIGHT_K_TILE)
                pl.store(pl.set_validshape(product, live, INDEX_H), [part * tokens + row, 0], partials)
            else:
                tail_begin = (INDEX_WEIGHT_PANELS - 2) * INDEX_WEIGHT_K_TILE
                start = tail_begin + (part - (INDEX_WEIGHT_PANELS - 2)) * INDEX_WEIGHT_TAIL
                tail = _weight_panel(x, weight, row, live, start, INDEX_WEIGHT_TAIL)
                pl.store(pl.set_validshape(tail, live, INDEX_H), [part * tokens + row, 0], partials)
    reducers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(reducers, name_hint="prefill_index_weight_sum", deps=[projected, output_ready]) as weights_tid:
        for block in pl.range(pl.tile.get_block_idx(), rows, reducers):
            row = block * INDEX_WEIGHT_ROWS
            live = pl.min(INDEX_WEIGHT_ROWS, num_tokens - row)
            total = pl.tile.full([INDEX_WEIGHT_ROWS, INDEX_H], dtype=pl.FP32, value=0.0)
            for part in pl.range(parts):
                value = pl.load(partials, [part * tokens + row, 0], [INDEX_WEIGHT_ROWS, INDEX_H], valid_shape=[live, INDEX_H])
                total = pl.add(total, pl.set_validshape(value, INDEX_WEIGHT_ROWS, INDEX_H))
            rounded = pl.cast(total, pl.BF16, mode="rint")
            pl.store(pl.set_validshape(rounded, live, INDEX_H), [row, 0], output)
    return weights_tid


@pl.jit.inline(auto_scope=False)
def _pack_index_weight_operands(
    x: pl.Tensor,
    w: pl.Tensor,
    packed_x: pl.Tensor,
    packed_w: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    suffix: pl.Scalar[pl.INDEX],
    prefix: pl.Scalar[pl.INDEX],
    compact: pl.constexpr,
):
    """Place independent reference panels in the lanes of a Cube K16 group."""
    workers = pl.max(1, pl.min(count, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_index_weight_x_pack") as x_ready:
        for row in pl.range(pl.tile.get_block_idx(), count, workers):
            source = row
            if compact:
                source = row + (row // suffix + 1) * prefix
            body = pl.load(x, [source, 0], [1, INDEX_WEIGHT_FRONT * INDEX_WEIGHT_K_TILE])
            tail = pl.load(x, [source, INDEX_WEIGHT_FRONT * INDEX_WEIGHT_K_TILE], [1, 2 * INDEX_WEIGHT_TAIL])
            bands = pl.tile.full([INDEX_WEIGHT_LANES, INDEX_WEIGHT_K_TILE], dtype=pl.BF16, value=0.0)
            bands = pl.tile.assemble(bands, pl.reshape(body, [INDEX_WEIGHT_FRONT, INDEX_WEIGHT_K_TILE]), [0, 0])
            bands = pl.tile.assemble(bands, pl.reshape(tail, [2, INDEX_WEIGHT_TAIL]), [INDEX_WEIGHT_FRONT, 0])
            packed = pl.reshape(pl.tile.transpose(bands, 0, 1), [1, INDEX_WEIGHT_PACKED_K])
            pl.store(packed, [row, 0], packed_x)
    jobs = INDEX_WEIGHT_K_TILE // 16 * INDEX_WEIGHT_LANES
    writers = pl.min(jobs, pl.system.available_aiv_count())
    with pl.spmd(writers, name_hint="prefill_index_weight_diag_pack") as w_ready:
        for job in pl.range(pl.tile.get_block_idx(), jobs, writers):
            panel = job % INDEX_WEIGHT_LANES
            begin = job // INDEX_WEIGHT_LANES * 16
            sparse = pl.tile.full([16 * INDEX_WEIGHT_LANES, INDEX_H], dtype=pl.BF16, value=0.0)
            if panel < INDEX_WEIGHT_FRONT or (panel < INDEX_WEIGHT_PANELS and begin < INDEX_WEIGHT_TAIL):
                k = panel * INDEX_WEIGHT_K_TILE + begin
                if panel >= INDEX_WEIGHT_FRONT:
                    k = INDEX_WEIGHT_FRONT * INDEX_WEIGHT_K_TILE + (panel - INDEX_WEIGHT_FRONT) * INDEX_WEIGHT_TAIL + begin
                dense = pl.load(w, [k, 0], [16, INDEX_H])
                for step in pl.unroll(16):
                    part = pl.tile.slice(dense, [1, INDEX_H], [step, 0])
                    sparse = pl.tile.assemble(sparse, part, [step * INDEX_WEIGHT_LANES + panel, 0])
            pl.store(sparse, [begin * INDEX_WEIGHT_LANES, panel * INDEX_H], packed_w)
    return pl.system.task_dummy(deps=[x_ready, w_ready])


@pl.jit.inline(auto_scope=False)
def _project_index_weights_cube(
    x: pl.Tensor,
    weight: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    output_ready: pl.Scalar[pl.TASK_ID],
    compact: pl.constexpr,
    suffix: pl.Scalar[pl.INDEX],
    prefix: pl.Scalar[pl.INDEX],
):
    """Accumulate one BF16 product per native K16 step and per output panel."""
    tokens = pl.tensor.dim(x, 0)
    if compact:
        tokens = pl.tensor.dim(output, 0)
    packed_x = pl.create_tensor([tokens, INDEX_WEIGHT_PACKED_K], dtype=pl.BF16)
    packed_w = pl.create_tensor([INDEX_WEIGHT_PACKED_K, INDEX_WEIGHT_PACKED_N], dtype=pl.BF16)
    partials = pl.create_tensor([tokens, INDEX_WEIGHT_PACKED_N], dtype=pl.FP32)
    prepared = _pack_index_weight_operands(x, weight, packed_x, packed_w, num_tokens, suffix, prefix, compact=compact)
    blocks = ((num_tokens + INDEX_WEIGHT_CUBE_M - 1) // INDEX_WEIGHT_CUBE_M
              * (INDEX_WEIGHT_PACKED_N // INDEX_WEIGHT_CUBE_N))
    workers = pl.max(1, pl.min(blocks, pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_index_weight_panel_cube", deps=[prepared]) as projected:
        for block in pl.range(pl.tile.get_block_idx(), blocks, workers):
            row = block // (INDEX_WEIGHT_PACKED_N // INDEX_WEIGHT_CUBE_N) * INDEX_WEIGHT_CUBE_M
            col = block % (INDEX_WEIGHT_PACKED_N // INDEX_WEIGHT_CUBE_N) * INDEX_WEIGHT_CUBE_N
            live = pl.min(INDEX_WEIGHT_CUBE_M, num_tokens - row)
            seed = pl.create_tile([INDEX_WEIGHT_CUBE_M, INDEX_WEIGHT_CUBE_N], dtype=pl.FP32,
                                  target_memory=pl.MemorySpace.Acc, compact=True)
            acc = pl.set_validshape(seed, live, INDEX_WEIGHT_CUBE_N)
            for k in pl.pipeline(0, INDEX_WEIGHT_PACKED_K, INDEX_WEIGHT_CUBE_K, stage=2):
                a = pl.load(packed_x, [row, k], [INDEX_WEIGHT_CUBE_M, INDEX_WEIGHT_CUBE_K],
                            valid_shape=[live, INDEX_WEIGHT_CUBE_K], target_memory=pl.MemorySpace.Mat)
                b = pl.load(packed_w, [k, col], [INDEX_WEIGHT_CUBE_K, INDEX_WEIGHT_CUBE_N], target_memory=pl.MemorySpace.Mat)
                acc = pl.matmul_acc(acc, a, b, init_cond=(k == 0))
            pl.store(pl.set_validshape(acc, live, INDEX_WEIGHT_CUBE_N), [row, col], partials)
    reducers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
    with pl.spmd(reducers, name_hint="prefill_index_weight_panel_sum", deps=[projected, output_ready]) as completed:
        for row in pl.range(pl.tile.get_block_idx(), num_tokens, reducers):
            packed = pl.load(partials, [row, 0], [1, INDEX_WEIGHT_PACKED_N])
            ordered = pl.col_sum(pl.reshape(packed, [INDEX_WEIGHT_LANES, INDEX_H]))
            pl.store(pl.cast(ordered, pl.BF16, mode="rint"), [row, 0], output)
    return completed


@pl.jit.inline(auto_scope=False)
def _project_index_weights_after(
    x: pl.Tensor,
    weight: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    output_ready: pl.Scalar[pl.TASK_ID],
):
    if num_tokens >= 128:
        weights_tid = _project_index_weights_cube(x, weight, output, num_tokens, output_ready, compact=False, suffix=0, prefix=0)
    else:
        weights_tid = _project_index_weights_vector(x, weight, output, num_tokens, output_ready)
    return weights_tid


@pl.jit.inline(auto_scope=False)
def project_index_weights(x: pl.Tensor, weight: pl.Tensor, output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32]):
    entry = pl.system.task_dummy(deps=[])
    projected = _project_index_weights_after(x, weight, output, num_tokens, entry)
    return projected


@pl.jit.inline
def _scale_index_weights(projected: pl.Tile[[INDEX_WEIGHT_ROWS_DYN, INDEX_H], pl.BF16]):
    """Round the scaled head weights to BF16."""
    scaled = pl.mul(pl.cast(projected, pl.FP32), INDEX_SCORE_SCALE)
    return pl.cast(scaled, pl.BF16, mode="rint")


@pl.jit.inline(auto_scope=False)
def _project_index_query(
    latent_payload: pl.Tensor,
    latent_scales: pl.Tensor,
    query_weight: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    query_weight_scale: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    query: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    large_batch: pl.constexpr = False,
):
    """Project shared W8A8 activations, rotate the query, and quantize it to FP4."""
    tokens = pl.tensor.dim(cos, 0)
    projected = pl.create_tensor([tokens, INDEX_H * INDEX_DIM], dtype=pl.BF16)
    if large_batch:
        prefill_gemm_int8_tiled(
            latent_payload, latent_scales, query_weight, query_weight_scale, projected, num_tokens,
            Q_LORA, INDEX_QUERY_WIDTH, "c1a_mx_projection", 128, 256, False, 64,
        )
        rotated = rotate_index_query(projected, cos, sin, projected, num_tokens)
    else:
        if num_tokens >= 128:
            prefill_gemm_int8_tiled(
                latent_payload, latent_scales, query_weight, query_weight_scale, projected, num_tokens,
                Q_LORA, INDEX_QUERY_WIDTH, "c1a_mx_projection", 128, 256, False, 64,
            )
        else:
            gemm_int8(
                latent_payload, latent_scales, query_weight, query_weight_scale, projected, num_tokens,
                Q_LORA, INDEX_QUERY_WIDTH, "c1a_mx_projection", 128, 256, False,
            )
        if num_tokens >= 64:
            rotated = rotate_index_query(projected, cos, sin, projected, num_tokens)
        else:
            rotated = _rotate_rope(projected, projected, cos, sin, 0, num_tokens, INDEX_H, INDEX_DIM, "prefill_index_rope", False, False)
    query_tid = quantize_index_query(rotated, query, num_tokens, ready)
    return query_tid


@pl.jit.inline(auto_scope=False)
def prepare_prefill_index_query(
    x: pl.Tensor,
    latent_payload: pl.Tensor,
    latent_scales: pl.Tensor,
    query_weight: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    query_weight_scale: pl.Tensor,
    weight_projection: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    cos: pl.Tensor,
    sin: pl.Tensor,
    query: pl.Tensor,
    weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    large_batch: pl.constexpr = False,
):
    query_tid = _project_index_query(
        latent_payload, latent_scales, query_weight, query_weight_scale, cos, sin, query, num_tokens, ready,
        large_batch=large_batch,
    )
    weights_tid = _project_index_weights_after(x, weight_projection, weights, num_tokens, ready)
    return query_tid, weights_tid


@pl.jit.inline
def _index_fp4_pairs():
    """Build one lookup of the two BF16 values in each signed cache byte."""
    code = pl.cast(pl.tile.arange(-128, [1, 256], dtype=pl.INT32), pl.INT16, mode="rint")
    low = pl.cast(pl.cast(fp4_bf16_bits(code), pl.FP32), pl.INT32, mode="rint")
    high = pl.cast(pl.cast(fp4_bf16_bits(pl.shrs(code, 4)), pl.FP32), pl.INT32, mode="rint")
    low_bits = pl.sub(low, pl.mul(pl.shrs(low, 31), 65536))
    return pl.add(low_bits, pl.shls(high, 16))


@pl.jit.inline
def _decode_index_tile(
    packed: pl.Tensor, scales: pl.Tensor, source_row: pl.Scalar[pl.INDEX],
    pairs: pl.Tile[[1, 256], pl.INT32], tile_rows: pl.constexpr,
):
    codes = pl.load(packed, [source_row, 0], [tile_rows, INDEX_DIM // 2])
    raw_scales = pl.load(scales, [0, source_row * IDX_SCALES], [1, tile_rows * IDX_SCALES])
    signed = pl.reinterpret_view(codes, pl.INT8)
    offsets = pl.add(pl.cast(signed, pl.FP16), 128.0)
    wide = pl.cast(pl.cast(offsets, pl.FP32), pl.INT32, mode="rint")
    indices = pl.reshape(wide, [1, tile_rows * IDX_PACKED])
    tmp = pl.create_tile([1, tile_rows * IDX_PACKED], dtype=pl.INT32)
    decoded = pl.tile.gather(pairs, indices, tmp)
    magnitudes = pl.reinterpret_view(decoded, pl.BF16, shape=[tile_rows, INDEX_DIM])
    groups = pl.reshape(pl.cast(magnitudes, pl.FP32), [tile_rows * IDX_SCALES, 32])
    factors = pl.reshape(decode_scale(raw_scales, 1, tile_rows * IDX_SCALES), [tile_rows * IDX_SCALES, 1])
    scaled = pl.row_expand_mul(groups, factors)
    values = pl.reshape(pl.cast(scaled, pl.BF16, mode="rint"), [tile_rows, INDEX_DIM])
    return values


@pl.jit.inline(auto_scope=False)
def _decode_index_pages(
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    decoded: pl.Tensor,
    first: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    ordered: pl.Scalar[pl.INT32],
    request: pl.Scalar[pl.INDEX],
    packed_pages: pl.constexpr = False,
    packed_slots: pl.Scalar[pl.INDEX] = 0,
):
    """Decode FP4 keys in physical or request-local page order."""
    pages = pl.tensor.dim(cache, 0)
    cache_rows = pages * 128
    rows = pl.tensor.dim(decoded, 0)
    table_pages = pl.tensor.dim(table, 1)
    packed = pl.reshape(cache, [cache_rows, INDEX_DIM // 2])
    scales = pl.reshape(cache_scale, [1, cache_rows * IDX_SCALES])
    workers = pl.min(pl.min(32, rows // 32), pl.system.available_aiv_count())
    entry_deps = pl.array.create(1, pl.TASK_ID)
    entry_deps[0] = ready
    with pl.spmd(workers, name_hint="prefill_index_decode_pages", deps=[entry_deps[0]]) as decoded_tid:
        worker = pl.tile.get_block_idx()
        pairs = _index_fp4_pairs()
        for panel in pl.range(worker, rows // 32, workers):
            row = panel * 32
            source_row = first + row
            if ordered != 0:
                logical = (first + row) // 128
                owner = request
                if packed_pages:
                    stride = rows // packed_slots // 128
                    owner = logical // stride
                    logical = logical % stride
                physical = pl.cast(0, pl.INT32)
                if logical < table_pages:
                    physical = pl.read(table, [owner, logical])
                physical = pl.min(pages - 1, pl.max(physical, 0))
                source_row = physical * 128 + row % 128
            values = _decode_index_tile(packed, scales, source_row, pairs, tile_rows=32)
            pl.store(values, [row, 0], decoded)
    return decoded_tid


@pl.jit.inline(auto_scope=False)
def _compact_pool_cache(
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    pool_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_counts: pl.Tensor[[T_DYN], pl.INT32],
    compact: pl.Tensor,
    valid_keys: pl.Tensor,
    compact_table: pl.Tensor,
    compact_requests: pl.Tensor[[T_DYN], pl.INT32],
    compact_lengths: pl.Tensor[[T_DYN], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    skewed: pl.Scalar[pl.BOOL],
):
    """Decode selected eight-key blocks and publish their page and causal validity."""
    pages = pl.tensor.dim(compact_table, 1)
    capacity = pages * 16
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_pool_plan", deps=[ready]) as planned:
        for token in pl.range(num_tokens):
            count = pl.min(capacity, pl.max(0, pl.read(pool_counts, [token])))
            retained = pl.cast(count * CANDIDATE_BLOCK_SIZE, pl.INT32)
            if skewed and retained <= INDEX_TOPK:
                retained = pl.cast(0, pl.INT32)
            pl.write(compact_lengths, [token], retained)
            pl.write(compact_requests, [token], pl.cast(token, pl.INT32))
            for page in pl.range((retained + 127) // 128):
                physical = pl.cast(token * pages + page, pl.INT32)
                pl.write(compact_table, [token, page], physical)
    cache_pages = pl.tensor.dim(cache, 0)
    packed = pl.reshape(cache, [cache_pages * 128, IDX_PACKED])
    scales = pl.reshape(cache_scale, [1, cache_pages * 128 * IDX_SCALES])
    gather_workers = pl.max(1, pl.min(pl.min(num_tokens * capacity, 32), pl.system.available_aiv_count()))
    rows_per_group = pl.cast(num_tokens, pl.INDEX)
    if skewed:
        rows_per_group = pl.cast(1, pl.INDEX)
    with pl.spmd(gather_workers, name_hint="prefill_pool_gather", deps=[planned]) as gathered:
        worker = pl.tile.get_block_idx()
        pairs = _index_fp4_pairs()
        lanes = pl.cast(pl.tile.arange(0, [1, CANDIDATE_BLOCK_SIZE], dtype=pl.INT32), pl.FP32)
        for begin in pl.range(0, num_tokens, rows_per_group):
            span = rows_per_group * capacity
            if skewed:
                # The packed Cube consumes complete 128-key panels only for ranked rows.
                ranked = pl.read(compact_lengths, [begin])
                span = (ranked + 127) // 128 * 16
            for item in pl.range(worker, span, gather_workers):
                work = begin * capacity + item
                token = work // capacity
                slot = work % capacity
                values = pl.tile.full([8, INDEX_DIM], dtype=pl.BF16, value=0.0)
                count = pl.min(capacity, pl.max(0, pl.read(pool_counts, [token])))
                live = pl.cast(0, pl.INT32)
                if slot < count:
                    logical = pl.read(pool_ids, [token, slot]) * 8
                    request = pl.read(request_ids, [token])
                    visible = pl.min(pl.read(lengths, [token]), pl.tensor.dim(table, 1) * 128)
                    if logical >= 0 and logical < visible and request >= 0 and request < pl.tensor.dim(table, 0):
                        physical_page = pl.read(table, [request, logical // 128])
                        if physical_page >= 0 and physical_page < cache_pages:
                            physical_row = physical_page * 128 + logical % 128
                            values = _decode_index_tile(packed, scales, physical_row, pairs, tile_rows=CANDIDATE_BLOCK_SIZE)
                            live = pl.cast(pl.min(CANDIDATE_BLOCK_SIZE, visible - logical), pl.INT32)
                mask = pl.tile.cmps(lanes, pl.cast(live, pl.FP32), cmp_type=2)
                ones = pl.tile.full([1, CANDIDATE_BLOCK_SIZE], dtype=pl.FP32, value=1.0)
                pl.store(pl.tile.select(mask, ones, 0.0), [token, slot * CANDIDATE_BLOCK_SIZE], valid_keys)
                pl.store(values, [work * CANDIDATE_BLOCK_SIZE, 0], compact)
    return gathered


@pl.jit.inline(auto_scope=False)
def _gather_pool_scores(
    scores: pl.Tensor,
    score_row: pl.Scalar[pl.INDEX],
    pool_ids: pl.Tensor,
    pool_row: pl.Scalar[pl.INDEX],
    counts: pl.Tensor,
    lengths: pl.Tensor,
    compact: pl.Tensor,
    compact_row: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    two_bands: pl.constexpr = False,
    bf_scores: pl.constexpr = False,
):
    """Gather request-local scores in candidate order and mask the partial causal block."""
    width = pl.tensor.dim(scores, 1)
    workers = pl.min(48, num_tokens)
    with pl.spmd(workers, name_hint="prefill_pool_gather_scores", deps=[ready]) as gathered:
        worker = pl.tile.get_block_idx()
        lanes = pl.tile.arange(0, [1, 256], dtype=pl.INT32)
        groups = pl.shrs(lanes, CANDIDATE_BLOCK_SHIFT)
        offsets = pl.sub(lanes, pl.shls(groups, CANDIDATE_BLOCK_SHIFT))
        invalid = pl.reinterpret_view(pl.tile.full([1, 256], dtype=pl.INT32, value=-8388608), pl.FP32)
        floor = pl.tile.fillpad(invalid, pad_value=pl.PadValue.zero)
        tmp = pl.create_tile([1, 256], dtype=pl.INT32)
        for token in pl.range(worker, num_tokens, workers):
            source_row = score_row + token
            raw = pl.load(scores, [source_row, 0], [1, TOPK_ORDER_WIDTH],
                          valid_shape=[1, pl.min(width, TOPK_ORDER_WIDTH)])
            if bf_scores:
                row = pl.tile.fillpad(pl.cast(raw, pl.FP32), pad_value=pl.PadValue.min)
            else:
                row = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
            if two_bands:
                raw_upper = pl.load(scores, [source_row, TOPK_ORDER_WIDTH], [1, TOPK_ORDER_WIDTH],
                                    valid_shape=[1, width - TOPK_ORDER_WIDTH])
                if bf_scores:
                    upper = pl.tile.fillpad(pl.cast(raw_upper, pl.FP32), pad_value=pl.PadValue.min)
                else:
                    upper = pl.tile.fillpad(raw_upper, pad_value=pl.PadValue.min)
            pool_source_row = pool_row + token
            visible = pl.min(width, pl.max(0, pl.read(lengths, [pool_source_row])))
            count = pl.min(pl.tensor.dim(pool_ids, 1), pl.max(0, pl.read(counts, [pool_source_row])))
            for slot in pl.range(0, count, 32):
                batch = pl.min(32, count - slot)
                ids = pl.load(pool_ids, [pool_source_row, slot], [1, 32], valid_shape=[1, batch])
                ids = pl.tile.fillpad(ids, pad_value=pl.PadValue.zero)
                blocks = pl.tile.gather(ids, groups, tmp)
                logical = pl.add(pl.shls(blocks, CANDIDATE_BLOCK_SHIFT), offsets)
                safe = pl.minimum(pl.maximum(logical, 0), pl.cast(width - 1, pl.INT32))
                if two_bands:
                    lo = pl.tile.gather(row, pl.minimum(safe, TOPK_ORDER_WIDTH - 1), tmp)
                    hi = pl.tile.gather(upper, pl.maximum(pl.sub(safe, TOPK_ORDER_WIDTH), 0), tmp)
                    higher = pl.tile.cmps(pl.cast(safe, pl.FP32), TOPK_ORDER_WIDTH * 1.0, cmp_type=5)
                    gathered_scores = pl.tile.select(higher, hi, lo)
                else:
                    gathered_scores = pl.tile.gather(row, safe, tmp)
                selected = pl.tile.fillpad(gathered_scores, pad_value=pl.PadValue.zero)
                from_end = pl.add(pl.mul(logical, -1), pl.cast(visible - 1, pl.INT32))
                valid = pl.minimum(logical, from_end)
                mask = pl.tile.cmps(pl.cast(valid, pl.FP32), 0.0, cmp_type=5)
                values = pl.tile.select(mask, selected, floor)
                pl.store(pl.set_validshape(values, 1, batch * CANDIDATE_BLOCK_SIZE),
                         [compact_row + token, slot * CANDIDATE_BLOCK_SIZE], compact)
    return gathered


@pl.jit.inline(auto_scope=False)
def _gather_wide_pool_scores(
    scores: pl.Tensor,
    score_row: pl.Scalar[pl.INDEX],
    pool_ids: pl.Tensor,
    pool_row: pl.Scalar[pl.INDEX],
    counts: pl.Tensor,
    lengths: pl.Tensor,
    compact: pl.Tensor,
    compact_row: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    extra_band: pl.constexpr,
):
    """Gather candidate scores from two 32K BF16 banks and an optional 8K tail."""
    width = pl.tensor.dim(scores, 1)
    workers = pl.min(num_tokens, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_pool_pair_scores", deps=[ready]) as gathered:
        worker = pl.tile.get_block_idx()
        pairs = pl.tile.arange(0, [1, 512], dtype=pl.INT32)
        block_lanes = pl.shrs(pairs, 2)
        pair_offsets = pl.sub(pairs, pl.shls(block_lanes, 2))
        lanes = pl.tile.arange(0, [1, 1024], dtype=pl.INT32)
        pair_lanes = pl.shrs(lanes, 1)
        offsets = pl.sub(lanes, pl.shls(pair_lanes, 1))
        pair_tmp = pl.create_tile([1, 512], dtype=pl.INT32)
        key_tmp = pl.create_tile([1, 1024], dtype=pl.INT32)
        floor = pl.reinterpret_view(pl.tile.full([1, 1024], dtype=pl.INT32, value=-8388608), pl.FP32)
        floor = pl.tile.fillpad(floor, pad_value=pl.PadValue.zero)
        for token in pl.range(worker, num_tokens, workers):
            source_row = score_row + token
            first_bank = pl.load(scores, [source_row, 0], [1, 2 * TOPK_ORDER_WIDTH])
            second_bank = pl.load(scores, [source_row, 2 * TOPK_ORDER_WIDTH], [1, 2 * TOPK_ORDER_WIDTH],
                                  valid_shape=[1, pl.min(2 * TOPK_ORDER_WIDTH, width - 2 * TOPK_ORDER_WIDTH)])
            lo = pl.reinterpret_view(first_bank, pl.INT32, shape=[1, TOPK_ORDER_WIDTH])
            hi = pl.reinterpret_view(pl.tile.fillpad(second_bank, pad_value=pl.PadValue.zero),
                                     pl.INT32, shape=[1, TOPK_ORDER_WIDTH])
            if extra_band:
                tail_bank = pl.load(scores, [source_row, WIDE_POOL_BASE_KEYS], [1, WIDE_POOL_TAIL_KEYS],
                                    valid_shape=[1, width - WIDE_POOL_BASE_KEYS])
                tail = pl.reinterpret_view(pl.tile.fillpad(tail_bank, pad_value=pl.PadValue.zero),
                                           pl.INT32, shape=[1, WIDE_POOL_TAIL_KEYS // 2])
            pool_source_row = pool_row + token
            count = pl.min(pl.tensor.dim(pool_ids, 1), pl.max(0, pl.read(counts, [pool_source_row])))
            visible = pl.min(width, pl.max(0, pl.read(lengths, [pool_source_row])))
            for first in pl.range(0, count, 128):
                size = pl.min(128, count - first)
                raw = pl.load(pool_ids, [pool_source_row, first], [1, 128], valid_shape=[1, size])
                ids = pl.tile.fillpad(raw, pad_value=pl.PadValue.zero)
                blocks = pl.tile.gather(ids, block_lanes, pair_tmp)
                src = pl.add(pl.shls(blocks, 2), pair_offsets)
                safe = pl.minimum(pl.maximum(src, 0), pl.cast(width // 2 - 1, pl.INT32))
                bank_index = pl.sub(safe, pl.shls(pl.shrs(safe, TOPK_ORDER_BITS), TOPK_ORDER_BITS))
                lower = pl.tile.fillpad(pl.tile.gather(lo, bank_index, pair_tmp), pad_value=pl.PadValue.zero)
                upper = pl.tile.fillpad(pl.tile.gather(hi, bank_index, pair_tmp), pad_value=pl.PadValue.zero)
                high = pl.tile.cmps(pl.cast(safe, pl.FP32), TOPK_ORDER_WIDTH * 1.0, cmp_type=5)
                packed = pl.tile.select(high, upper, lower)
                if extra_band:
                    tail_index = pl.maximum(pl.sub(safe, WIDE_POOL_BASE_KEYS // 2), 0)
                    last = pl.tile.fillpad(pl.tile.gather(tail, tail_index, pair_tmp), pad_value=pl.PadValue.zero)
                    in_tail = pl.tile.cmps(pl.cast(safe, pl.FP32), WIDE_POOL_BASE_KEYS * 0.5, cmp_type=5)
                    packed = pl.tile.select(in_tail, last, packed)
                selected = pl.reinterpret_view(packed, pl.BF16, shape=[1, 1024])
                logical = pl.add(pl.shls(pl.tile.gather(src, pair_lanes, key_tmp), 1), offsets)
                room = pl.add(pl.mul(logical, -1), pl.cast(visible - 1, pl.INT32))
                valid = pl.tile.cmps(pl.cast(pl.minimum(logical, room), pl.FP32), 0.0, cmp_type=5)
                chosen = pl.tile.fillpad(pl.cast(selected, pl.FP32), pad_value=pl.PadValue.zero)
                pl.store(pl.set_validshape(pl.tile.select(valid, chosen, floor), 1, size * CANDIDATE_BLOCK_SIZE),
                         [compact_row + token, first * CANDIDATE_BLOCK_SIZE], compact)
    return gathered


@pl.jit.inline(auto_scope=False)
def _shared_pool_quartets(
    ids: pl.Tensor,
    lengths: pl.Tensor,
    first: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INT32],
    history: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Prove K reuse is safe; Top-K clips the final candidate against each row's causal limit."""
    groups = count // 4
    workers = pl.min(groups, pl.system.available_aiv_count())
    capacity = pl.min(pl.tensor.dim(ids, 1), CANDIDATE_TOPK_BLOCKS)
    flags = pl.create_tensor([workers, 8], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="prefill_pool_check_quartets", deps=[ready]):
        worker = pl.tile.get_block_idx()
        mismatch = pl.cast(0, pl.INT32)
        for group in pl.range(worker, groups, workers):
            row = first + group * 4
            ref = pl.tile.fillpad(pl.load(ids, [row, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, capacity]),
                                  pad_value=pl.PadValue.zero)
            visible = pl.min(history, pl.read(lengths, [row]))
            # Subtract in INT32 first. Every differing pair has a nonzero difference,
            # including inputs outside the exact integer range of FP32.
            error = pl.maximum(pl.mul(pl.cast(ref, pl.FP32), -1.0), 0.0)
            for other in pl.unroll(3):
                alt = pl.tile.fillpad(pl.load(ids, [row + 1 + other, 0], [1, CANDIDATE_TOPK_BLOCKS],
                                              valid_shape=[1, capacity]), pad_value=pl.PadValue.zero)
                visible = pl.min(visible, pl.read(lengths, [row + 1 + other]))
                error = pl.maximum(error, pl.abs(pl.cast(pl.sub(ref, alt), pl.FP32)))
            last_full = pl.cast(visible // CANDIDATE_BLOCK_SIZE - 1, pl.INT32)
            excess = pl.sub(pl.cast(ref, pl.FP32), pl.cast(last_full, pl.FP32))
            # The final slot may straddle the causal tail, but its K load must stay inside the decoded cache.
            pl.tile.write(excess, [0, CANDIDATE_TOPK_BLOCKS - 1], 0.0)
            if pl.tile.read(ref, [0, CANDIDATE_TOPK_BLOCKS - 1]) >= history // CANDIDATE_BLOCK_SIZE:
                mismatch = pl.cast(1, pl.INT32)
            error = pl.minimum(pl.maximum(error, excess), 1.0)
            maxima = pl.col_max(pl.reshape(error, [CANDIDATE_TOPK_BLOCKS // 8, 8]))
            for lane in pl.unroll(8):
                mismatch = pl.max(mismatch, pl.cast(pl.tile.read(maxima, [0, lane]), pl.INT32))
        flag = pl.tile.full([1, 8], dtype=pl.INT32, value=0)
        pl.tile.write(flag, [0, 0], mismatch)
        pl.store(flag, [worker, 0], flags)
    shared = True
    for worker_id in pl.range(workers):
        if pl.read(flags, [worker_id, 0]) != 0:
            shared = False
    return shared


@pl.jit.inline(auto_scope=False)
def _score_sparse_pool(
    query: pl.Tensor,
    weights: pl.Tensor,
    decoded: pl.Tensor,
    table: pl.Tensor,
    pool_ids: pl.Tensor,
    counts: pl.Tensor,
    lengths: pl.Tensor,
    output: pl.Tensor,
    owner: pl.Scalar[pl.INDEX],
    physical_pages: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    skewed: pl.Scalar[pl.BOOL],
):
    """Assemble only the selected eight-key blocks in L1 from a shared request-local cache."""
    width = pl.tensor.dim(output, 1)
    slots = width // CANDIDATE_BLOCK_SIZE
    blocks = pl.create_tensor([num_tokens, slots], dtype=pl.INT32)
    table_pages = pl.min(pl.tensor.dim(table, 1), TOPK_CACHED_PAGES)
    prep_workers = pl.min(num_tokens, pl.system.available_aiv_count())
    with pl.spmd(prep_workers, name_hint="prefill_pool_resolve_blocks", deps=[ready]) as resolved:
        raw = pl.load(table, [owner, 0], [1, TOPK_CACHED_PAGES], valid_shape=[1, table_pages])
        pages = pl.tile.fillpad(raw, pad_value=pl.PadValue.zero)
        scratch = pl.create_tile([1, 128], dtype=pl.INT32)
        for row in pl.range(pl.tile.get_block_idx(), num_tokens, prep_workers):
            count = pl.min(slots, pl.max(0, pl.read(counts, [row])))
            visible = pl.min(pl.read(lengths, [row]), table_pages * 128)
            # The Cube reads 16 blocks at a time, including the final partial panel.
            # Publish -1 for those final inactive lanes, even on scratch reuse.
            used = (count + 15) // 16 * 16
            if count * CANDIDATE_BLOCK_SIZE <= INDEX_TOPK:
                used = pl.cast(0, pl.INDEX)
            for first in pl.range(0, used, 128):
                live = pl.min(128, used - first)
                raw_ids = pl.load(pool_ids, [row, first], [1, 128], valid_shape=[1, pl.min(128, count - first)])
                ids = pl.tile.fillpad(raw_ids, pad_value=pl.PadValue.zero)
                safe = pl.minimum(pl.maximum(pl.shrs(ids, 4), 0), pl.cast(table_pages - 1, pl.INT32))
                page = pl.tile.gather(pages, safe, scratch)
                room = pl.add(pl.mul(page, -1), pl.cast(physical_pages - 1, pl.INT32))
                last = pl.add(pl.mul(ids, -1), pl.cast((visible + 7) // 8 - 1, pl.INT32))
                bounds = pl.minimum(pl.minimum(page, room), pl.minimum(ids, last))
                positions = pl.tile.arange(0, [1, 128], dtype=pl.INT32)
                bounds = pl.minimum(bounds, pl.add(pl.mul(positions, -1), pl.cast(count - first - 1, pl.INT32)))
                valid = pl.tile.cmps(pl.cast(bounds, pl.FP32), 0.0, cmp_type=5)
                pl.store(pl.set_validshape(pl.tile.select(valid, ids, -1), 1, live), [row, first], blocks)
    panels = width // 128
    flat = pl.reshape(query, [pl.tensor.dim(query, 0) * INDEX_H, INDEX_DIM])
    workers = pl.min(num_tokens * panels, pl.system.available_cluster_count())
    row_groups = pl.min(num_tokens, workers)
    if skewed:
        # Share each heavy row across Cubes. Its input row index can be arbitrarily
        # correlated with the usual round-robin core assignment.
        row_groups = pl.cast(1, pl.INDEX)
    with pl.spmd(workers, name_hint="prefill_pool_candidate_scores", deps=[resolved],
                 optimizations=[pl.cross_core_slot(slot_num=2, local_slot_num=1)]) as scored:
        worker = pl.tile.get_block_idx()
        first_row = worker % row_groups
        stripe = worker // row_groups
        stride = (workers + row_groups - 1 - first_row) // row_groups
        next_stripe = stripe
        for row in pl.range(first_row, num_tokens, row_groups):
            count = pl.min(slots, pl.max(0, pl.read(counts, [row])))
            limit = (count + 15) // 16
            if count * CANDIDATE_BLOCK_SIZE <= INDEX_TOPK:
                limit = pl.cast(0, pl.INDEX)
            # Carry the first panel assigned to this core across row boundaries.
            # Over the whole chunk each Cube gets floor(P/N) or ceil(P/N) panels.
            start = next_stripe
            if skewed:
                next_stripe = (start + stride - limit % stride) % stride
            if start < limit:
                row_length = pl.read(lengths, [row])
                q = pl.load(flat, [row * INDEX_H, 0], [INDEX_H, INDEX_DIM], target_memory=pl.Mem.Mat)
                lhs = pl.move(q, target_memory=pl.Mem.Left)
                for _ in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                    w = pl.load(weights, [row, 0], [1, INDEX_H])
                    factors = pl.reshape(pl.cast(_scale_index_weights(w), pl.FP32), [INDEX_H, 1])
                    lanes = pl.tile.arange(0, [1, 64], dtype=pl.INT32)
                    groups = pl.shrs(lanes, CANDIDATE_BLOCK_SHIFT)
                    offsets = pl.sub(lanes, pl.shls(groups, CANDIDATE_BLOCK_SHIFT))
                    invalid = pl.reinterpret_view(pl.tile.full([1, 64], dtype=pl.INT32, value=-8388608), pl.FP32)
                for step in pl.pipeline((limit - start + stride - 1) // stride, stage=2):
                    panel = start + step * stride
                    slot = panel * 16
                    # L1 subtiles start at 16-row boundaries. Only the first eight
                    # rows of each subtile participate in the candidate score.
                    keys = pl.create_tile([256, INDEX_DIM], dtype=pl.BF16, target_memory=pl.Mem.Mat)
                    for part in pl.unroll(16):
                        block = pl.max(0, pl.read(blocks, [row, slot + part]))
                        keys = pl.gather_row(keys, decoded, [part * 16, 0], [block * 8, 0],
                                             [16, INDEX_DIM], valid_shape=[8, INDEX_DIM])
                    product = pl.matmul(lhs, pl.tile.transpose_view(keys), out_dtype=pl.FP32)
                    for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                        dot = pl.aiv_shard(product)
                        relu = pl.maximum(pl.cast(pl.cast(dot, pl.BF16, mode="rint"), pl.FP32), 0.0)
                        weighted = pl.row_expand_mul(relu, factors)
                        rounded = pl.cast(pl.cast(weighted, pl.BF16, mode="rint"), pl.FP32)
                        reduce_tmp = pl.create_tile([INDEX_H, 128], dtype=pl.FP32)
                        # Gathering and masking do not depend on the sum's precision;
                        # round once when publishing the compact BF16 score.
                        scores = pl.col_sum(rounded, tmp_tile=reduce_tmp)
                        selected = pl.load(blocks, [row, slot + lane * 8], [1, 8])
                        gather_tmp = pl.create_tile([1, 64], dtype=pl.INT32)
                        block_ids = pl.tile.gather(selected, groups, gather_tmp)
                        logical = pl.add(pl.shls(block_ids, 3), offsets)
                        aligned = pl.add(pl.shls(groups, 4), offsets)
                        chosen = pl.tile.gather(scores, aligned, gather_tmp)
                        remaining = pl.add(pl.mul(logical, -1), pl.cast(row_length - 1, pl.INT32))
                        mask = pl.tile.cmps(pl.cast(pl.minimum(logical, remaining), pl.FP32), 0.0, cmp_type=5)
                        compact = pl.cast(pl.tile.select(mask, chosen, invalid), pl.BF16, mode="rint")
                        pl.store(compact, [row, panel * 128 + lane * 64], output)
    return scored


@pl.jit.inline
def _index_score_panels(
    lengths: pl.Tensor,
    group: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    key_begin: pl.Scalar[pl.INDEX],
    query_tile: pl.constexpr,
    tile_n: pl.constexpr,
    skip_short: pl.constexpr,
):
    """Count the visible panels for one query group."""
    visible = pl.cast(0, pl.INDEX)
    for row in pl.unroll(query_tile):
        token = group * query_tile + row
        if token < num_tokens:
            length = pl.cast(pl.max(0, pl.read(lengths, [token])), pl.INDEX)
            if skip_short and length <= INDEX_TOPK:
                length = pl.cast(0, pl.INDEX)
            visible = pl.max(visible, pl.min(length - key_begin, width))
    return (visible + tile_n - 1) // tile_n


@pl.jit.inline
def _pair_max(values: pl.Tile[[1, INDEX_SCORE_POSITIONS_DYN], pl.FP32]):
    even = pl.tile.gather_mask(values, mask_pattern=pl.tile.MaskPattern.P0101)
    odd = pl.tile.gather_mask(values, mask_pattern=pl.tile.MaskPattern.P1010)
    return pl.maximum(even, odd)


@pl.jit.inline(auto_scope=False)
def _prefill_index_scores(
    query: pl.Tensor,
    weights: pl.Tensor,
    decoded_keys: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    output: pl.Tensor,
    auxiliary: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    tile_n: pl.constexpr,
    query_tile: pl.constexpr,
    skip_short: pl.constexpr,
    head_rows: pl.constexpr,
    materialize_padding: pl.constexpr,
    ordered_keys: pl.constexpr,
    physical_pages: pl.Scalar[pl.INDEX],
    key_begin: pl.Scalar[pl.INDEX],
    compact: pl.constexpr,
    collect_blocks: pl.constexpr,
    packed_pages: pl.constexpr = False,
):
    """Score contiguous paged MX index keys."""
    groups = pl.cast((num_tokens + query_tile - 1) // query_tile, pl.INDEX)
    width = pl.tensor.dim(output, 1)
    score_width = width
    if ordered_keys:
        key_limit = pl.tensor.dim(decoded_keys, 0)
        if packed_pages:
            key_limit = key_limit // pl.tensor.dim(block_table, 0)
        score_width = pl.min(width, key_limit)
    table_width = pl.tensor.dim(block_table, 1)
    cache_pages = pl.tensor.dim(decoded_keys, 0) // 128
    if ordered_keys:
        cache_pages = physical_pages
    clear_deps = pl.array.create(1, pl.TASK_ID)
    clear_deps[0] = ready
    if materialize_padding and not skip_short:
        # Scores beyond the last scheduled panel are observable in the dense score ABI.
        clear_workers = pl.max(1, pl.min(pl.min(num_tokens, 32), pl.system.available_aiv_count()))
        with pl.spmd(clear_workers, name_hint="prefill_index_score_clear", deps=[ready]) as clear_tid:
            worker = pl.tile.get_block_idx()
            floor_bits = pl.tile.full([1, 128], dtype=pl.INT32, value=-8388608)
            floor = pl.reinterpret_view(floor_bits, pl.FP32)
            for token in pl.range(worker, num_tokens, clear_workers):
                group = token // query_tile
                panels = _index_score_panels(lengths, group, score_width, num_tokens, key_begin, query_tile, tile_n, skip_short)
                for begin in pl.range(panels * tile_n, width, 128):
                    pl.store(pl.set_validshape(floor, 1, pl.min(128, width - begin)), [token, begin], output)
        clear_deps[0] = clear_tid

    query_rows = pl.tensor.dim(query, 0) * INDEX_H
    query_bf16 = pl.reshape(query, [query_rows, INDEX_DIM])
    requests = pl.tensor.dim(block_table, 0)
    lane_cols = tile_n // 2
    score_workers = pl.max(1, pl.min(pl.min(groups * ((score_width + tile_n - 1) // tile_n), INDEX_SCORE_WORKERS), pl.system.available_cluster_count()))
    with pl.spmd(score_workers, name_hint="prefill_index_mx_scores", deps=[clear_deps[0]],
                 optimizations=[pl.cross_core_slot(slot_num=2, local_slot_num=1)]) as score_tid:
        worker = pl.tile.get_block_idx()
        active_groups = pl.max(groups, 1)
        first_group = worker % active_groups
        panel_lane = worker // active_groups
        panel_stride = (score_workers + active_groups - 1 - first_group) // active_groups
        for _ in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
            lanes = pl.cast(pl.tile.arange(0, [1, tile_n // 2], dtype=pl.INT32), pl.FP32)
            invalid_bits = pl.tile.full([1, tile_n // 2], dtype=pl.INT32, value=-8388608)
            invalid = pl.reinterpret_view(invalid_bits, pl.FP32)
        for group in pl.range(first_group, groups, score_workers):
            panels = _index_score_panels(lengths, group, score_width, num_tokens, key_begin, query_tile, tile_n, skip_short)
            if panel_lane < panels:
                token = group * query_tile
                request = pl.cast(0, pl.INT32)
                if query_tile == 1 or ordered_keys:
                    request = pl.read(request_ids, [token])
                safe_request = pl.cast(pl.min(requests - 1, pl.max(request, 0)), pl.INDEX)
                live = pl.min(query_tile, num_tokens - token)
                query_panel = pl.load(query_bf16, [token * INDEX_H, 0], [query_tile * INDEX_H, INDEX_DIM],
                                      target_memory=pl.MemorySpace.Mat)
                for _ in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                    weight_rows = pl.load(weights, [token, 0], [query_tile, INDEX_H], valid_shape=[live, INDEX_H])
                    weight_rows = pl.tile.fillpad(weight_rows, pad_value=pl.PadValue.zero)
                    scaled_weights = _scale_index_weights(weight_rows)
                    head_weights = pl.reshape(pl.cast(scaled_weights, pl.FP32), [query_tile * INDEX_H, 1])
                panel_count = (panels - panel_lane + panel_stride - 1) // panel_stride
                for panel in pl.pipeline(panel_count, stage=2):
                    macro = panel_lane + panel * panel_stride
                    offset = macro * tile_n
                    begin = key_begin + offset
                    first_page = begin // 128
                    if ordered_keys:
                        key_row = offset
                        if packed_pages:
                            key_row = safe_request * (pl.tensor.dim(decoded_keys, 0) // requests) + offset
                        key_panel = pl.load(decoded_keys, [key_row, 0], [tile_n, INDEX_DIM],
                                            target_memory=pl.MemorySpace.Mat)
                    elif tile_n == 128:
                        page = pl.read(block_table, [safe_request, pl.min(table_width - 1, first_page)])
                        physical = pl.min(cache_pages - 1, pl.max(page, 0))
                        key_panel = pl.load(decoded_keys, [physical * 128, 0], [tile_n, INDEX_DIM],
                                            target_memory=pl.MemorySpace.Mat)
                    else:
                        key_panel = pl.create_tile([tile_n, INDEX_DIM], dtype=pl.BF16, target_memory=pl.MemorySpace.Mat)
                        for part in pl.unroll(tile_n // 128):
                            safe_page = pl.min(table_width - 1, first_page + part)
                            part_page = pl.read(block_table, [safe_request, safe_page])
                            part_row = pl.min(cache_pages - 1, pl.max(part_page, 0)) * 128
                            key_panel = pl.gather_row(
                                key_panel, decoded_keys, [part * 128, 0], [part_row, 0], [128, INDEX_DIM],
                            )
                    key_rhs = pl.tile.transpose_view(key_panel)
                    if query_tile == INDEX_SCORE_SHARED_QUERIES:
                        # The two query pairs share one resident key tile in L0B.
                        key_rhs = pl.move(key_rhs, target_memory=pl.MemorySpace.Right)
                    for part in pl.range(query_tile * INDEX_H // head_rows):
                        lhs = query_panel
                        if query_tile == INDEX_SCORE_SHARED_QUERIES:
                            lhs = pl.tile.extract(query_panel, part * head_rows, 0, [head_rows, INDEX_DIM],
                                                  target_memory=pl.MemorySpace.Left)
                        product = pl.matmul(lhs, key_rhs, out_dtype=pl.FP32)
                        for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                            dot = pl.aiv_shard(product)
                            lane_offset = offset + lane * lane_cols
                            lane_begin = key_begin + lane_offset
                            logical_page = lane_begin // 128
                            safe_page_slot = pl.min(table_width - 1, logical_page)
                            output_page = pl.read(block_table, [safe_request, safe_page_slot])
                            part_weights = head_weights
                            if query_tile == INDEX_SCORE_SHARED_QUERIES:
                                part_weights = pl.tile.slice(head_weights, [head_rows, 1], [part * head_rows, 0])
                            rounded = pl.cast(dot, pl.BF16, mode="rint")
                            relu = pl.maximum(pl.cast(rounded, pl.FP32), 0.0)
                            weighted = pl.row_expand_mul(relu, part_weights)
                            weighted = pl.cast(pl.cast(weighted, pl.BF16, mode="rint"), pl.FP32)
                            for row in pl.unroll(head_rows // INDEX_H):
                                row_token = token + part * (head_rows // INDEX_H) + row
                                if row_token < num_tokens and lane_offset < score_width:
                                    heads = pl.tile.slice(weighted, [INDEX_H, tile_n // 2], [row * INDEX_H, 0])
                                    sum_tmp = pl.create_tile([INDEX_H, tile_n // 2], dtype=pl.FP32)
                                    sums = pl.cast(pl.col_sum(heads, tmp_tile=sum_tmp), pl.BF16, mode="rint")
                                    reduced_scores = pl.cast(sums, pl.FP32)
                                    masked = invalid
                                    if request >= 0 and request < requests and logical_page < table_width:
                                        if output_page >= 0 and output_page < cache_pages:
                                            if ordered_keys:
                                                masked = reduced_scores
                                            else:
                                                row_length = pl.read(lengths, [row_token])
                                                if query_tile > 1 and pl.read(request_ids, [row_token]) != 0:
                                                    row_length = pl.cast(0, pl.INT32)
                                                if skip_short and row_length <= INDEX_TOPK:
                                                    row_length = pl.cast(0, pl.INT32)
                                                edge = pl.cast(pl.cast(row_length - lane_begin, pl.INT32), pl.FP32)
                                                visible_mask = pl.tile.cmps(lanes, edge, cmp_type=2)
                                                masked = pl.tile.select(visible_mask, reduced_scores, invalid)
                                    if compact:
                                        live_keys = pl.load(auxiliary, [row_token, lane_offset], [1, tile_n // 2])
                                        keep = pl.tile.cmps(live_keys, 0.0, cmp_type=4)
                                        masked = pl.tile.select(keep, masked, invalid)
                                    if collect_blocks:
                                        visible_keys = pl.read(lengths, [row_token])
                                        live_cols = pl.min(tile_n // 2, visible_keys - lane_begin)
                                        if live_cols > 0:
                                            valid_scores = pl.set_validshape(masked, 1, live_cols)
                                            padded_scores = pl.tile.fillpad(valid_scores, pad_value=pl.PadValue.min)
                                            pairs = _pair_max(padded_scores)
                                            quads = _pair_max(pairs)
                                            peaks = _pair_max(quads)
                                            blocks = (live_cols + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                                            if visible_keys <= lane_begin + tile_n // 2:
                                                pl.tile.write(peaks, [0, blocks - 1], 1e30)
                                            pl.store(pl.set_validshape(peaks, 1, blocks),
                                                     [row_token, lane_offset // CANDIDATE_BLOCK_SIZE], auxiliary)
                                    cols = pl.min(lane_cols, score_width - lane_offset)
                                    pl.store(pl.set_validshape(masked, 1, cols), [row_token, lane_offset], output)
    return score_tid


@pl.jit.inline(auto_scope=False)
def _prepare_band_weights(
    weights: pl.Tensor, coefficients: pl.Tensor, reducer: pl.Tensor,
    count: pl.Scalar[pl.INT32], ready: pl.Scalar[pl.TASK_ID], paired: pl.constexpr = False,
):
    """Pack the four head diagonals and selector once for every query group."""
    groups = (count + 3) // 4
    prep_workers = pl.min(count, pl.system.available_aiv_count())
    with pl.spmd(prep_workers, name_hint="prefill_index_score_coefficients", deps=[ready]) as prepared:
        worker = pl.tile.get_block_idx()
        if paired:
            pixels = pl.tile.arange(0, [1, 4 * INDEX_H * INDEX_H], dtype=pl.INT32)
            row_id = pl.shrs(pixels, 6)
            col_id = pl.sub(pixels, pl.shls(row_id, 6))
            keep = pl.tile.cmps(pl.cast(pl.sub(row_id, col_id), pl.FP32), 0.0, cmp_type=0)
            ones = pl.tile.full([2 * INDEX_H, 2 * INDEX_H], dtype=pl.FP32, value=1.0)
            for pair in pl.range(worker, groups * 2, prep_workers):
                token = pair * 2
                safe_token = pl.min(token, count - 1)
                raw = pl.load(weights, [safe_token, 0], [2, INDEX_H], valid_shape=[pl.min(2, count - safe_token), INDEX_H])
                padded = pl.set_validshape(pl.tile.fillpad(raw, pad_value=pl.PadValue.zero), 2, INDEX_H)
                factors = pl.reshape(pl.cast(_scale_index_weights(padded), pl.FP32), [2 * INDEX_H, 1])
                expanded = pl.reshape(pl.row_expand_mul(ones, factors), [1, 4 * INDEX_H * INDEX_H])
                matrix = pl.reshape(pl.tile.select(keep, expanded, 0.0), [2 * INDEX_H, 2 * INDEX_H])
                pl.store(pl.cast(matrix, pl.BF16), [token * INDEX_H, 0], coefficients)
        else:
            ids = pl.tile.arange(0, [1, INDEX_H * INDEX_H], dtype=pl.INT32)
            diagonal = pl.sub(ids, pl.mul(pl.shrs(ids, 5), INDEX_H + 1))
            keep = pl.tile.cmps(pl.cast(diagonal, pl.FP32), 0.0, cmp_type=0)
            ones = pl.tile.full([INDEX_H, INDEX_H], dtype=pl.FP32, value=1.0)
            for token in pl.range(worker, groups * 4, prep_workers):
                row_factors = pl.tile.full([1, INDEX_H], dtype=pl.FP32, value=0.0)
                if token < count:
                    row_factors = pl.cast(_scale_index_weights(pl.load(weights, [token, 0], [1, INDEX_H])), pl.FP32)
                expanded = pl.reshape(pl.col_expand_mul(ones, row_factors), [1, INDEX_H * INDEX_H])
                matrix = pl.reshape(pl.tile.select(keep, expanded, 0.0), [INDEX_H, INDEX_H])
                pl.store(pl.cast(matrix, pl.BF16), [token * INDEX_H, 0], coefficients)
        if worker == 0:
            cells = pl.tile.arange(0, [1, 16 * 4 * INDEX_H], dtype=pl.INT32)
            selector_row = pl.shrs(cells, 7)
            selector_group = pl.shrs(pl.sub(cells, pl.shls(selector_row, 7)), 5)
            active = pl.tile.cmps(pl.cast(pl.sub(selector_group, selector_row), pl.FP32), 0.0, cmp_type=0)
            full = pl.tile.full([1, 16 * 4 * INDEX_H], dtype=pl.FP32, value=1.0)
            selector = pl.reshape(pl.tile.select(active, full, 0.0), [16, 4 * INDEX_H])
            pl.store(pl.cast(selector, pl.BF16), [0, 0], reducer)
    return prepared


@pl.jit.inline(auto_scope=False)
def _score_dense_band(
    query: pl.Tensor,
    coefficients: pl.Tensor,
    reducer: pl.Tensor,
    keys: pl.Tensor,
    owners: pl.Tensor,
    lengths: pl.Tensor,
    scores: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    key_stride: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    key_begin: pl.Scalar[pl.INDEX],
    skip_short: pl.constexpr,
    packed: pl.constexpr,
    paired: pl.constexpr = False,
    stagger: pl.constexpr = False,
    pool_keys: pl.constexpr = False,
):
    """Keep query and diagonal weights in L0 while streaming ordered key panels."""
    groups = (count + 3) // 4
    width = pl.tensor.dim(scores, 1)
    score_width = width
    if not pool_keys and not packed:
        score_width = pl.min(width, pl.tensor.dim(keys, 0))
    query_heads = pl.tensor.dim(query, 0) * INDEX_H
    flat = pl.reshape(query, [query_heads, INDEX_DIM])
    workers = pl.min(pl.min(groups * ((score_width + 255) // 256), INDEX_SCORE_WORKERS), pl.system.available_cluster_count())
    entry = pl.array.create(1, pl.TASK_ID)
    entry[0] = ready
    with pl.spmd(workers, name_hint="prefill_index_cube_scores", deps=[entry[0]]) as calculated:
        worker = pl.tile.get_block_idx()
        first = worker % groups
        stripe = worker // groups
        stride = (workers + groups - 1 - first) // groups
        reduction = pl.load(reducer, [0, 0], [16, 4 * INDEX_H], target_memory=pl.Mem.Mat)
        reduction_left = pl.move(reduction, target_memory=pl.Mem.Left)
        for group in pl.range(first, groups, workers):
            if pool_keys:
                panels = width // 256
            else:
                panels = _index_score_panels(lengths, group, score_width, count, key_begin, 4, 256, skip_short)
            if stripe < panels:
                token = group * 4
                key_base = pl.cast(0, pl.INDEX)
                if packed:
                    key_base = pl.cast(pl.read(owners, [token]), pl.INDEX) * key_stride
                q = pl.load(flat, [token * INDEX_H, 0], [4 * INDEX_H, INDEX_DIM], target_memory=pl.Mem.Mat)
                q_left = pl.move(q, target_memory=pl.Mem.Left)
                if paired:
                    pair_diagonals = pl.load(coefficients, [token * INDEX_H, 0], [4 * INDEX_H, 2 * INDEX_H], target_memory=pl.Mem.Mat)
                    pair_weight0 = pl.tile.extract(pair_diagonals, 0, 0, [2 * INDEX_H, 2 * INDEX_H], target_memory=pl.Mem.Left)
                    pair_weight1 = pl.tile.extract(pair_diagonals, 2 * INDEX_H, 0, [2 * INDEX_H, 2 * INDEX_H], target_memory=pl.Mem.Left)
                else:
                    factors = pl.load(coefficients, [token * INDEX_H, 0], [4 * INDEX_H, INDEX_H], target_memory=pl.Mem.Mat)
                    f0 = pl.tile.extract(factors, 0, 0, [INDEX_H, INDEX_H], target_memory=pl.Mem.Left)
                    f1 = pl.tile.extract(factors, INDEX_H, 0, [INDEX_H, INDEX_H], target_memory=pl.Mem.Left)
                    f2 = pl.tile.extract(factors, 2 * INDEX_H, 0, [INDEX_H, INDEX_H], target_memory=pl.Mem.Left)
                    f3 = pl.tile.extract(factors, 3 * INDEX_H, 0, [INDEX_H, INDEX_H], target_memory=pl.Mem.Left)
                rounds = (panels - stripe + stride - 1) // stride
                for step in pl.pipeline(rounds, stage=2):
                    offset = (stripe + step * stride) * 256
                    if stagger:
                        # Stage both adjacent K panels with one contiguous read, keeping the two
                        # independent 128-column accumulators and the original BF16 rounding points.
                        if pool_keys:
                            key_pair = pl.create_tile([256, INDEX_DIM], dtype=pl.BF16, target_memory=pl.Mem.Mat)
                            for part in pl.unroll(16):
                                block = pl.read(owners, [token, offset // 16 + part])
                                key_pair = pl.gather_row(key_pair, keys, [part * 16, 0], [block * 8, 0],
                                                         [16, INDEX_DIM], valid_shape=[8, INDEX_DIM])
                        else:
                            key_pair = pl.load(keys, [key_base + offset, 0], [256, INDEX_DIM], target_memory=pl.Mem.Mat)
                        kt = pl.tile.transpose_view(key_pair)
                        k0 = pl.tile.extract(kt, 0, 0, [INDEX_DIM, 128], target_memory=pl.Mem.Right)
                        k1 = pl.tile.extract(kt, 0, 128, [INDEX_DIM, 128], target_memory=pl.Mem.Right)
                        dot0 = pl.matmul(q_left, k0, out_dtype=pl.FP32)
                        dot1 = pl.matmul(q_left, k1, out_dtype=pl.FP32)
                        pos0 = pl.tile.create([4 * INDEX_H, 128], pl.BF16, target_memory=pl.Mem.Mat)
                        pos1 = pl.tile.create([4 * INDEX_H, 128], pl.BF16, target_memory=pl.Mem.Mat)
                        pos0 = pl.tile.assemble(pos0, dot0, [0, 0], pre_relu=True)
                        pos1 = pl.tile.assemble(pos1, dot1, [0, 0], pre_relu=True)
                        product0 = pl.tile.create([4 * INDEX_H, 128], pl.BF16, target_memory=pl.Mem.Mat)
                        product1 = pl.tile.create([4 * INDEX_H, 128], pl.BF16, target_memory=pl.Mem.Mat)
                        for half in pl.unroll(2):
                            head0 = pl.tile.extract(pos0, half * 2 * INDEX_H, 0, [2 * INDEX_H, 128], target_memory=pl.Mem.Right)
                            head1 = pl.tile.extract(pos1, half * 2 * INDEX_H, 0, [2 * INDEX_H, 128], target_memory=pl.Mem.Right)
                            if half == 0:
                                term0 = pl.matmul(pair_weight0, head0, out_dtype=pl.FP32)
                                term1 = pl.matmul(pair_weight0, head1, out_dtype=pl.FP32)
                            else:
                                term0 = pl.matmul(pair_weight1, head0, out_dtype=pl.FP32)
                                term1 = pl.matmul(pair_weight1, head1, out_dtype=pl.FP32)
                            product0 = pl.tile.assemble(product0, term0, [half * 2 * INDEX_H, 0])
                            product1 = pl.tile.assemble(product1, term1, [half * 2 * INDEX_H, 0])
                        reduced0 = pl.matmul(reduction_left, product0, out_dtype=pl.FP32)
                        reduced1 = pl.matmul(reduction_left, product1, out_dtype=pl.FP32)
                        pl.store(pl.set_validshape(reduced0, 4, 128), [token, offset], scores)
                        pl.store(pl.set_validshape(reduced1, 4, 128), [token, offset + 128], scores)
                    else:
                        k = pl.load(keys, [key_base + offset, 0], [256, INDEX_DIM], target_memory=pl.Mem.Mat)
                        dots = pl.matmul(q_left, pl.tile.transpose_view(k), out_dtype=pl.FP32)
                        positive = pl.tile.create([4 * INDEX_H, 256], pl.BF16, target_memory=pl.Mem.Mat)
                        positive = pl.tile.assemble(positive, dots, [0, 0], pre_relu=True)
                        weighted = pl.tile.create([4 * INDEX_H, 256], pl.BF16, target_memory=pl.Mem.Mat)
                        if paired:
                            pair_heads0 = pl.tile.extract(positive, 0, 0, [2 * INDEX_H, 256], target_memory=pl.Mem.Right)
                            weighted = pl.tile.assemble(weighted, pl.matmul(pair_weight0, pair_heads0, out_dtype=pl.FP32), [0, 0])
                            pair_heads1 = pl.tile.extract(positive, 2 * INDEX_H, 0, [2 * INDEX_H, 256], target_memory=pl.Mem.Right)
                            weighted = pl.tile.assemble(weighted, pl.matmul(pair_weight1, pair_heads1, out_dtype=pl.FP32), [2 * INDEX_H, 0])
                        else:
                            h0 = pl.tile.extract(positive, 0, 0, [INDEX_H, 256], target_memory=pl.Mem.Right)
                            weighted = pl.tile.assemble(weighted, pl.matmul(f0, h0, out_dtype=pl.FP32), [0, 0])
                            h1 = pl.tile.extract(positive, INDEX_H, 0, [INDEX_H, 256], target_memory=pl.Mem.Right)
                            weighted = pl.tile.assemble(weighted, pl.matmul(f1, h1, out_dtype=pl.FP32), [INDEX_H, 0])
                            h2 = pl.tile.extract(positive, 2 * INDEX_H, 0, [INDEX_H, 256], target_memory=pl.Mem.Right)
                            weighted = pl.tile.assemble(weighted, pl.matmul(f2, h2, out_dtype=pl.FP32), [2 * INDEX_H, 0])
                            h3 = pl.tile.extract(positive, 3 * INDEX_H, 0, [INDEX_H, 256], target_memory=pl.Mem.Right)
                            weighted = pl.tile.assemble(weighted, pl.matmul(f3, h3, out_dtype=pl.FP32), [3 * INDEX_H, 0])
                        reduced = pl.matmul(reduction_left, weighted, out_dtype=pl.FP32)
                        pl.store(pl.set_validshape(reduced, 4, 256), [token, offset], scores)
    return calculated


@pl.jit.inline(auto_scope=False)
def _score_ordered_index_queries(
    query: pl.Tensor,
    weights: pl.Tensor,
    decoded_keys: pl.Tensor,
    table: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    scores: pl.Tensor,
    block_scores: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    cache_pages: pl.Scalar[pl.INDEX],
    key_begin: pl.Scalar[pl.INDEX],
    c2a: pl.constexpr,
    collect_blocks: pl.constexpr,
):
    """Share ordered key panels across four, two, or one query."""
    done = pl.array.create(1, pl.TASK_ID)
    if count >= INDEX_SCORE_SHARED_QUERIES:
        done[0] = _prefill_index_scores(
            query, weights, decoded_keys, table, requests, lengths, scores, block_scores, count, ready,
            tile_n=256, query_tile=INDEX_SCORE_SHARED_QUERIES, skip_short=c2a,
            head_rows=INDEX_SCORE_QUERY_TILE * INDEX_H, materialize_padding=False,
            ordered_keys=True, physical_pages=cache_pages, key_begin=key_begin, compact=False, collect_blocks=collect_blocks, packed_pages=False,
        )
    elif count >= INDEX_SCORE_QUERY_TILE:
        done[0] = _prefill_index_scores(
            query, weights, decoded_keys, table, requests, lengths, scores, block_scores, count, ready,
            tile_n=256, query_tile=INDEX_SCORE_QUERY_TILE, skip_short=c2a,
            head_rows=INDEX_SCORE_QUERY_TILE * INDEX_H, materialize_padding=False,
            ordered_keys=True, physical_pages=cache_pages, key_begin=key_begin, compact=False, collect_blocks=collect_blocks, packed_pages=False,
        )
    else:
        done[0] = _prefill_index_scores(
            query, weights, decoded_keys, table, requests, lengths, scores, block_scores, count, ready,
            tile_n=128, query_tile=1, skip_short=c2a, head_rows=INDEX_H, materialize_padding=False,
            ordered_keys=True, physical_pages=cache_pages, key_begin=key_begin, compact=False, collect_blocks=collect_blocks, packed_pages=False,
        )
    return done[0]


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
    pairs = pl.tile.mrgsort(pairs, block_len=4096)
    top_pairs = pl.tile.slice(pairs, [1, TOPK_PAIR_WIDTH], [0, 0])
    pl.store(top_pairs, [output_slot, 0], arena)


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
    pool: pl.constexpr,
):
    """Select stable C1A Top-K physical rows."""
    tokens = pl.tensor.dim(scores, 0)
    width = pl.tensor.dim(scores, 1)
    groups_per_token = (width + TOPK_GROUP_LEAVES * TOPK_LEAF - 1) // (TOPK_GROUP_LEAVES * TOPK_LEAF)
    roots = tokens * groups_per_token
    arena_rows = roots + tokens * TOPK_GROUP_LEAVES
    arena = pl.create_tensor([arena_rows, TOPK_PAIR_WIDTH], dtype=pl.FP32)
    group_topk_tiles = num_tokens
    group_topk_workers = pl.max(1, pl.min(group_topk_tiles, pl.system.available_aiv_count()))
    with pl.spmd(group_topk_workers, name_hint="prefill_index_topk_groups", deps=[ready]) as group_tid:
        group_topk_worker = pl.tile.get_block_idx()
        for token in pl.range(group_topk_worker, group_topk_tiles, group_topk_workers):
            visible = pl.min(pl.max(pl.read(lengths, [token]), 0), width)
            if pool:
                visible = pl.min(pl.max(pl.read(pool_counts, [token]), 0) * 8, width)
            work_visible = pl.max(visible, 1)
            leaves = (work_visible + TOPK_LEAF - 1) // TOPK_LEAF
            group_count = (leaves + TOPK_GROUP_LEAVES - 1) // TOPK_GROUP_LEAVES
            scratch = roots + token * TOPK_GROUP_LEAVES
            for group in pl.range(group_count):
                leaf_begin = group * TOPK_GROUP_LEAVES
                count = pl.min(TOPK_GROUP_LEAVES, leaves - leaf_begin)
                root = token * groups_per_token + group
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
    merge_topk_tiles = num_tokens
    merge_topk_workers = pl.max(1, pl.min(merge_topk_tiles, pl.system.available_aiv_count()))
    with pl.spmd(merge_topk_workers, name_hint="prefill_index_topk_merge", deps=[group_tid]) as selected:
        merge_topk_worker = pl.tile.get_block_idx()
        for token in pl.range(merge_topk_worker, merge_topk_tiles, merge_topk_workers):
            visible = pl.min(pl.max(pl.read(lengths, [token]), 0), width)
            if pool:
                visible = pl.min(pl.max(pl.read(pool_counts, [token]), 0) * 8, width)
            count = (pl.max(visible, 1) + TOPK_GROUP_LEAVES * TOPK_LEAF - 1) // (TOPK_GROUP_LEAVES * TOPK_LEAF)
            base = token * groups_per_token
            for _ in pl.unroll(6):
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


@pl.jit.inline
def _store_short_index_row(
    table: pl.Tensor, output: pl.Tensor, token: pl.Scalar[pl.INDEX], request: pl.Scalar[pl.INT32],
    length: pl.Scalar[pl.INDEX], cache_pages: pl.Scalar[pl.INDEX],
):
    """Emit all present keys in causal order and pad the unused tail."""
    empty = pl.tile.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
    pl.store(empty, [token, 0], output)
    written = pl.cast(0, pl.INDEX)
    for part in pl.range(INDEX_TOPK // 128):
        begin = part * 128
        if begin < length and request >= 0 and request < pl.tensor.dim(table, 0):
            page = pl.read(table, [request, part])
            if page >= 0 and page < cache_pages:
                count = pl.min(128, length - begin)
                indices = pl.add(pl.tile.arange(0, [1, 128], dtype=pl.INT32), pl.cast(page * 128, pl.INT32))
                pl.store(pl.set_validshape(indices, 1, count), [token, written], output)
                written = written + count
    return output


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
):
    """Fold 2048-key leaves into the original running physical-row Top-K."""
    tokens = pl.tensor.dim(scores, 0)
    width = pl.tensor.dim(scores, 1)
    leaf_rows = pl.create_tensor([tokens, LEAF], dtype=pl.INT32)
    select_topk_tiles = num_tokens
    select_topk_workers = pl.max(1, pl.min(select_topk_tiles, pl.system.available_aiv_count()))
    with pl.spmd(select_topk_workers, name_hint="prefill_c2a_topk", deps=[ready]) as selected:
        select_topk_worker = pl.tile.get_block_idx()
        for token in pl.range(select_topk_worker, select_topk_tiles, select_topk_workers):
            request = pl.read(requests, [token])
            length = pl.min(pl.max(pl.read(lengths, [token]), 0), width)
            if length <= INDEX_TOPK:
                _store_short_index_row(table, output, token, request, length, cache_pages)
            else:
                running = pl.tile.full([1, TOPK_PAIR_WIDTH], dtype=pl.FP32, value=SORT_FLOOR)
                for leaf, (previous,) in pl.range((length + LEAF - 1) // LEAF, init_values=(running,)):
                    begin = leaf * LEAF
                    for part in pl.range(LEAF // 128):
                        logical = begin + part * 128
                        physical_rows = pl.tile.full([1, 128], dtype=pl.INT32, value=-1)
                        if logical < length and request >= 0 and request < pl.tensor.dim(table, 0):
                            page = pl.read(table, [request, logical // 128])
                            if page >= 0 and page < cache_pages:
                                row_offsets = pl.tile.arange(0, [1, 128], dtype=pl.INT32)
                                physical_rows = pl.add(row_offsets, pl.cast(page * 128, pl.INT32))
                        pl.store(physical_rows, [token, part * 128], leaf_rows)
                    raw = pl.load(scores, [token, begin], [1, LEAF], valid_shape=[1, pl.min(LEAF, length - begin)])
                    padded = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
                    values = pl.maximum(padded, SORT_FLOOR)
                    leaf_row_ids = pl.load(leaf_rows, [token, 0], [1, LEAF])
                    pairs = pl.tile.sort32(values, pl.reinterpret_view(leaf_row_ids, pl.UINT32))
                    pairs = pl.tile.mrgsort(pairs, block_len=64)
                    pairs = pl.tile.mrgsort(pairs, block_len=256)
                    pairs = pl.tile.mrgsort(pairs, block_len=1024)
                    merge_tmp = pl.tile.create([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
                    merged = pl.tile.mrgsort(previous, pl.tile.slice(pairs, [1, TOPK_PAIR_WIDTH], [0, 0]), tmp=merge_tmp)
                    running = pl.yield_(pl.tile.slice(merged, [1, TOPK_PAIR_WIDTH], [0, 0]))
                chosen_values = pl.tile.gather_mask(running, mask_pattern=pl.tile.MaskPattern.P0101)
                chosen = pl.tile.gather_mask(running, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                valid = pl.tile.cmps(chosen_values, -1e29, cmp_type=4)
                order_values = pl.tile.select(valid, pl.mul(pl.cast(chosen, pl.FP32), -1.0), SORT_FLOOR)
                order_rows = pl.tile.select(valid, chosen, -1)
                ordered = pl.tile.sort32(order_values, pl.reinterpret_view(order_rows, pl.UINT32))
                ordered = pl.tile.mrgsort(ordered, block_len=64)
                ordered = pl.tile.mrgsort(ordered, block_len=256)
                final = pl.tile.gather_mask(ordered, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                pl.store(final, [token, 0], output)
    return selected


@pl.jit.inline
def _rank_index_leaf_values(
    values: pl.Tile[[1, INDEX_SCORE_POSITIONS_DYN], pl.FP32],
    leaf_ids: pl.Tile[[1, INDEX_SCORE_POSITIONS_DYN], pl.INT32],
    leaf_priority: pl.Tile[[1, INDEX_SCORE_POSITIONS_DYN], pl.INT32], begin: pl.Scalar[pl.INDEX],
    logical_base: pl.Scalar[pl.INDEX], local_priority: pl.constexpr, leaf_size: pl.constexpr,
):
    values = pl.reshape(values, [1, leaf_size])
    leaf_ids = pl.reshape(leaf_ids, [1, leaf_size])
    leaf_priority = pl.reshape(leaf_priority, [1, leaf_size])
    base = pl.cast(begin, pl.INT32)
    indices = pl.add(leaf_ids, base + pl.cast(logical_base, pl.INT32))
    bf16_bits = pl.shrs(pl.reinterpret_view(values, pl.INT32), 16)
    sign = pl.shrs(bf16_bits, 15)
    positive_rank = pl.add(bf16_bits, 32768)
    negative_rank = pl.mul(bf16_bits, -1)
    rank = pl.add(positive_rank, pl.mul(sign, pl.sub(positive_rank, negative_rank)))
    priority = leaf_priority
    if not local_priority:
        priority = pl.sub(leaf_priority, base)
    key_bits = pl.add(pl.shls(rank, TOPK_ORDER_BITS), priority)
    finite = pl.tile.cmps(values, -1e29, cmp_type=4)
    keys = pl.tile.select(finite, pl.reinterpret_view(key_bits, pl.FP32), 0.0)
    pairs = pl.tile.sort32(keys, pl.reinterpret_view(indices, pl.UINT32))
    pairs = pl.tile.mrgsort(pairs, block_len=64)
    pairs = pl.tile.mrgsort(pairs, block_len=256)
    if leaf_size == TOPK_SHORT_LEAF:
        # Two 512-key runs remain after the 256-element merge.
        left = pl.tile.slice(pairs, [1, TOPK_PAIR_WIDTH], [0, 0])
        right = pl.tile.slice(pairs, [1, TOPK_PAIR_WIDTH], [0, TOPK_PAIR_WIDTH])
        merge_tmp = pl.create_tile([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
        pairs = pl.tile.mrgsort(left, right, tmp=merge_tmp)
    elif leaf_size == LEAF:
        pairs = pl.tile.mrgsort(pairs, block_len=1024)
    return pl.tile.slice(pairs, [1, TOPK_PAIR_WIDTH], [0, 0])


@pl.jit.inline
def _rank_index_live_leaf(
    values: pl.Tile[[1, INDEX_SCORE_POSITIONS_DYN], pl.FP32],
    leaf_ids: pl.Tile[[1, LEAF], pl.INT32], leaf_priority: pl.Tile[[1, LEAF], pl.INT32],
    begin: pl.Scalar[pl.INDEX], size: pl.Scalar[pl.INDEX], logical_base: pl.Scalar[pl.INDEX],
    local_priority: pl.constexpr, leaf_size: pl.constexpr,
):
    # A partial causal leaf needs only the 512/1024-position sort network.
    if size <= INDEX_TOPK:
        winners = _rank_index_leaf_values(
            pl.tile.slice(values, [1, INDEX_TOPK], [0, 0]), pl.tile.slice(leaf_ids, [1, INDEX_TOPK], [0, 0]),
            pl.tile.slice(leaf_priority, [1, INDEX_TOPK], [0, 0]), begin, logical_base, local_priority, INDEX_TOPK,
        )
    elif size <= TOPK_SHORT_LEAF:
        winners = _rank_index_leaf_values(
            pl.tile.slice(values, [1, TOPK_SHORT_LEAF], [0, 0]), pl.tile.slice(leaf_ids, [1, TOPK_SHORT_LEAF], [0, 0]),
            pl.tile.slice(leaf_priority, [1, TOPK_SHORT_LEAF], [0, 0]), begin, logical_base, local_priority, TOPK_SHORT_LEAF,
        )
    else:
        winners = _rank_index_leaf_values(
            values, pl.tile.slice(leaf_ids, [1, leaf_size], [0, 0]),
            pl.tile.slice(leaf_priority, [1, leaf_size], [0, 0]), begin, logical_base, local_priority, leaf_size,
        )
    return winners


@pl.jit.inline
def _rank_paged_topk_leaf(
    scores: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    begin: pl.Scalar[pl.INDEX],
    length: pl.Scalar[pl.INDEX],
    leaf_ids: pl.Tile[[1, LEAF], pl.INT32],
    leaf_priority: pl.Tile[[1, LEAF], pl.INT32],
    leaf_size: pl.constexpr,
    logical_base: pl.Scalar[pl.INDEX],
    local_priority: pl.constexpr,
    bf_scores: pl.constexpr,
    pool_pairs: pl.constexpr = False,
):
    cols = pl.min(leaf_size, length - begin)
    if pool_pairs:
        raw_pairs = pl.load(scores, [token, begin * 2], [1, leaf_size * 2])
        positions = pl.tile.arange(0, [1, leaf_size], dtype=pl.INT32)
        positions = pl.add(positions, pl.shls(pl.shrs(positions, 3), 3))
        scratch = pl.create_tile([1, leaf_size], dtype=pl.INT32)
        values = pl.tile.gather(pl.cast(raw_pairs, pl.FP32), positions, scratch)
        values = pl.tile.fillpad(pl.set_validshape(values, 1, cols), pad_value=pl.PadValue.min)
    else:
        raw = pl.load(scores, [token, begin], [1, leaf_size], valid_shape=[1, cols])
        if bf_scores:
            values = pl.tile.fillpad(pl.cast(raw, pl.FP32), pad_value=pl.PadValue.min)
        else:
            values = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
    return _rank_index_live_leaf(values, leaf_ids, leaf_priority, begin, cols, logical_base, local_priority, leaf_size)


@pl.jit.inline
def _store_index_rows(
    table: pl.Tensor,
    pool_ids: pl.Tensor,
    output: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    pool_token: pl.Scalar[pl.INDEX],
    request: pl.Scalar[pl.INDEX],
    cache_pages: pl.Scalar[pl.INDEX],
    chosen: pl.Tile[[1, INDEX_TOPK], pl.INT32],
    valid: pl.Tile[[1, INDEX_TOPK // 8], pl.UINT8],
    use_scores: pl.Scalar[pl.BOOL],
    max_pages: pl.constexpr,
    pool: pl.constexpr,
    c2a: pl.constexpr,
):
    """Map selected keys to physical rows and order the valid prefix."""
    cached_pages = pl.min(pl.tensor.dim(table, 1), max_pages)
    safe_ids = pl.tile.select(valid, chosen, 0)
    logical = safe_ids
    gather_tmp = pl.create_tile([1, INDEX_TOPK], dtype=pl.INT32)
    if pool:
        block_count = pl.tensor.dim(pool_ids, 1)
        raw_blocks = pl.load(pool_ids, [pool_token, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, block_count])
        blocks = pl.tile.fillpad(raw_blocks, pad_value=pl.PadValue.zero)
        block_lanes = pl.shrs(safe_ids, 3)
        block_ids = pl.tile.gather(blocks, block_lanes, gather_tmp)
        block_offsets = pl.sub(safe_ids, pl.shls(block_lanes, 3))
        logical = pl.add(pl.shls(block_ids, 3), block_offsets)
    page_slots = pl.shrs(logical, 7)
    max_page_slot = pl.cast(cached_pages - 1, pl.INT32)
    safe_slots = pl.minimum(pl.maximum(page_slots, 0), max_page_slot)
    raw_pages = pl.load(table, [request, 0], [1, max_pages], valid_shape=[1, cached_pages])
    pages = pl.tile.fillpad(raw_pages, pad_value=pl.PadValue.zero)
    page_ids = pl.tile.gather(pages, safe_slots, gather_tmp)
    cache_limit = pl.cast(cache_pages - 1, pl.INT32)
    from_end = pl.add(pl.mul(page_ids, -1), cache_limit)
    in_cache = pl.minimum(page_ids, from_end)
    page_valid = pl.tile.cmps(pl.cast(in_cache, pl.FP32), 0.0, cmp_type=5)
    offsets = pl.sub(logical, pl.shls(page_slots, 7))
    physical = pl.add(pl.shls(page_ids, 7), offsets)
    visible_rows = pl.tile.select(valid, physical, -1)
    physical_rows = pl.tile.select(page_valid, visible_rows, -1)
    order_ids = pl.tile.fillpad(safe_ids, pad_value=pl.PadValue.zero)
    if c2a:
        if use_scores:
            order_ids = pl.tile.fillpad(physical, pad_value=pl.PadValue.zero)
    order = pl.mul(pl.cast(order_ids, pl.FP32), -1.0)
    order = pl.tile.select(valid, order, SORT_FLOOR)
    order = pl.tile.select(page_valid, order, SORT_FLOOR)
    sorted_pairs = pl.tile.sort32(order, pl.reinterpret_view(physical_rows, pl.UINT32))
    sorted_pairs = pl.tile.mrgsort(sorted_pairs, block_len=64)
    sorted_pairs = pl.tile.mrgsort(sorted_pairs, block_len=256)
    rows = pl.tile.gather_mask(sorted_pairs, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
    pl.store(rows, [token, 0], output)


@pl.jit.inline
def _store_index_rows_direct(
    table: pl.Tensor,
    pool_ids: pl.Tensor,
    output: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    pool_token: pl.Scalar[pl.INDEX],
    request: pl.Scalar[pl.INDEX],
    cache_pages: pl.Scalar[pl.INDEX],
    chosen: pl.Tile[[1, INDEX_TOPK], pl.INT32],
    valid: pl.Tile[[1, INDEX_TOPK // 8], pl.UINT8],
    max_pages: pl.constexpr,
    visible: pl.Scalar[pl.INDEX],
):
    """Map a short candidate pool without the score/ranking path."""
    cached_pages = pl.min(pl.tensor.dim(table, 1), max_pages)
    logical = pl.tile.select(valid, chosen, 0)
    block_count = pl.tensor.dim(pool_ids, 1)
    short_blocks = INDEX_TOPK // CANDIDATE_BLOCK_SIZE
    raw_blocks = pl.load(
        pool_ids,
        [pool_token, 0],
        [1, short_blocks],
        valid_shape=[1, pl.min(short_blocks, block_count)],
    )
    blocks = pl.tile.fillpad(raw_blocks, pad_value=pl.PadValue.zero)
    gather_tmp = pl.create_tile([1, INDEX_TOPK], dtype=pl.INT32)
    block_lanes = pl.shrs(logical, 3)
    block_ids = pl.tile.gather(blocks, block_lanes, gather_tmp)
    block_offsets = pl.sub(logical, pl.shls(block_lanes, 3))
    logical = pl.add(pl.shls(block_ids, 3), block_offsets)
    page_slots = pl.shrs(logical, 7)
    max_page_slot = pl.cast(cached_pages - 1, pl.INT32)
    safe_slots = pl.minimum(pl.maximum(page_slots, 0), max_page_slot)
    raw_pages = pl.load(table, [request, 0], [1, max_pages], valid_shape=[1, cached_pages])
    pages = pl.tile.fillpad(raw_pages, pad_value=pl.PadValue.zero)
    page_ids = pl.tile.gather(pages, safe_slots, gather_tmp)
    cache_limit = pl.cast(cache_pages - 1, pl.INT32)
    from_end = pl.add(pl.mul(page_ids, -1), cache_limit)
    in_cache = pl.minimum(page_ids, from_end)
    end = pl.min(visible, cached_pages * 128)
    remaining = pl.add(pl.mul(logical, -1), pl.cast(end - 1, pl.INT32))
    in_cache = pl.minimum(in_cache, pl.minimum(logical, remaining))
    page_valid = pl.tile.cmps(pl.cast(in_cache, pl.FP32), 0.0, cmp_type=5)
    offsets = pl.sub(logical, pl.shls(page_slots, 7))
    physical = pl.add(pl.shls(page_ids, 7), offsets)
    visible_rows = pl.tile.select(valid, physical, -1)
    physical_rows = pl.tile.select(page_valid, visible_rows, -1)
    order_ids = pl.tile.fillpad(logical, pad_value=pl.PadValue.zero)
    order = pl.mul(pl.cast(order_ids, pl.FP32), -1.0)
    order = pl.tile.select(valid, order, SORT_FLOOR)
    order = pl.tile.select(page_valid, order, SORT_FLOOR)
    sorted_pairs = pl.tile.sort32(order, pl.reinterpret_view(physical_rows, pl.UINT32))
    sorted_pairs = pl.tile.mrgsort(sorted_pairs, block_len=64)
    sorted_pairs = pl.tile.mrgsort(sorted_pairs, block_len=256)
    rows = pl.tile.gather_mask(sorted_pairs, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
    pl.store(rows, [token, 0], output)


@pl.jit.inline(auto_scope=False)
def _select_paged_topk(
    scores: pl.Tensor,
    score_row: pl.Scalar[pl.INDEX],
    lengths: pl.Tensor,
    length_row: pl.Scalar[pl.INDEX],
    requests: pl.Tensor,
    request_row: pl.Scalar[pl.INDEX],
    table: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_row: pl.Scalar[pl.INDEX],
    pool_counts: pl.Tensor,
    pool_count_row: pl.Scalar[pl.INDEX],
    cache_pages: pl.Scalar[pl.INDEX],
    output: pl.Tensor,
    output_row: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    pool: pl.constexpr,
    c2a: pl.constexpr,
    direct_short: pl.constexpr = False,
    bf_scores: pl.constexpr = False,
    pool_page_limit: pl.constexpr = 2 * TOPK_ORDER_WIDTH // 128,
    pool_pairs: pl.constexpr = False,
):
    """Select paged rows with stable BF16 score and logical-position keys."""
    width = pl.tensor.dim(scores, 1)
    if pool_pairs:
        width = width // 2
    request_count = pl.tensor.dim(table, 0)
    workers = pl.min(pl.min(48, num_tokens), pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_paged_topk", deps=[ready]) as selected:
        worker = pl.tile.get_block_idx()
        leaf_ids = pl.tile.arange(0, [1, LEAF], dtype=pl.INT32)
        # Bias the combined score and position into the positive normal FP32 range.
        leaf_priority = pl.add(pl.mul(leaf_ids, -1), TOPK_KEY_BIAS)
        output_ids = pl.tile.arange(0, [1, INDEX_TOPK], dtype=pl.INT32)
        for token in pl.range(worker, num_tokens, workers):
            score_token = score_row + token
            length_token = length_row + token
            request_token = request_row + token
            pool_token = pool_row + token
            pool_count_token = pool_count_row + token
            output_token = output_row + token
            request = pl.read(requests, [request_token])
            length = pl.min(pl.max(pl.read(lengths, [length_token]), 0), width)
            if pool:
                length = pl.min(pl.max(pl.read(pool_counts, [pool_count_token]), 0) * CANDIDATE_BLOCK_SIZE, width)
                if pool_pairs:
                    last_slot = pl.min(CANDIDATE_TOPK_BLOCKS, pl.tensor.dim(pool_ids, 1)) - 1
                    last_block = pl.read(pool_ids, [pool_token, last_slot])
                    live_tail = pl.min(CANDIDATE_BLOCK_SIZE, pl.max(0, pl.read(lengths, [length_token]) - last_block * CANDIDATE_BLOCK_SIZE))
                    length = length - CANDIDATE_BLOCK_SIZE + live_tail
            if request < 0 or request >= request_count:
                length = pl.cast(0, pl.INDEX)
            if length == 0:
                empty = pl.tile.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
                pl.store(empty, [output_token, 0], output)
            elif pool and length <= INDEX_TOPK:
                limit = pl.cast(pl.cast(length, pl.INT32), pl.FP32)
                valid = pl.tile.cmps(pl.cast(output_ids, pl.FP32), limit, cmp_type=2)
                visible_count = pl.read(lengths, [length_token])
                _store_index_rows_direct(
                    table, pool_ids, output, output_token, pool_token, request, cache_pages, output_ids, valid,
                    max_pages=pool_page_limit, visible=visible_count,
                )
            elif direct_short and length <= INDEX_TOPK:
                _store_short_index_row(table, output, output_token, request, length, cache_pages)
            else:
                chosen = output_ids
                limit = pl.cast(pl.cast(length, pl.INT32), pl.FP32)
                valid = pl.tile.cmps(pl.cast(output_ids, pl.FP32), limit, cmp_type=2)
                use_scores = True
                if c2a:
                    use_scores = length > INDEX_TOPK
                if use_scores:
                    if length <= TOPK_SHORT_LEAF:
                        initial = _rank_paged_topk_leaf(
                            scores, score_token, 0, length, leaf_ids, leaf_priority,
                            leaf_size=TOPK_SHORT_LEAF, logical_base=0, local_priority=False, bf_scores=bf_scores, pool_pairs=pool_pairs,
                        )
                    else:
                        initial = _rank_paged_topk_leaf(
                            scores, score_token, 0, length, leaf_ids, leaf_priority,
                            leaf_size=LEAF, logical_base=0, local_priority=False, bf_scores=bf_scores, pool_pairs=pool_pairs,
                        )
                    for begin, (previous,) in pl.range(LEAF, length, LEAF, init_values=(initial,)):
                        best = _rank_paged_topk_leaf(
                            scores, score_token, begin, length, leaf_ids, leaf_priority,
                            leaf_size=LEAF, logical_base=0, local_priority=False, bf_scores=bf_scores, pool_pairs=pool_pairs,
                        )
                        merge_tmp = pl.create_tile([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
                        merged = pl.tile.mrgsort(previous, best, tmp=merge_tmp)
                        running = pl.yield_(pl.tile.slice(merged, [1, TOPK_PAIR_WIDTH], [0, 0]))
                    top_keys = pl.tile.gather_mask(running, mask_pattern=pl.tile.MaskPattern.P0101)
                    chosen = pl.tile.gather_mask(running, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                    valid = pl.tile.cmps(top_keys, 0.0, cmp_type=4)

                if pool:
                    _store_index_rows(
                        table, pool_ids, output, output_token, pool_token, request, cache_pages, chosen, valid, use_scores,
                        max_pages=pool_page_limit, pool=True, c2a=c2a,
                    )
                else:
                    _store_index_rows(
                        table, pool_ids, output, output_token, pool_token, request, cache_pages, chosen, valid, use_scores,
                        max_pages=TOPK_ORDER_WIDTH // 128, pool=False, c2a=c2a,
                    )
    return selected


@pl.jit.inline
def _retie_topk_pairs(
    pairs: pl.Tile[[1, TOPK_PAIR_WIDTH], pl.FP32],
    priority: pl.Tile[[1, TOPK_PAIR_WIDTH], pl.INT32],
    key_lanes: pl.Tile[[1, TOPK_PAIR_WIDTH // 8], pl.UINT8],
):
    bits = pl.reinterpret_view(pairs, pl.INT32)
    rank = pl.shls(pl.shrs(bits, TOPK_ORDER_BITS), TOPK_ORDER_BITS)
    ordered = pl.add(rank, priority)
    live = pl.tile.cmps(pairs, 0.0, cmp_type=4)
    keys = pl.tile.select(live, ordered, 0)
    return pl.reinterpret_view(pl.tile.select(key_lanes, keys, bits), pl.FP32)


@pl.jit.inline(auto_scope=False)
def _stream_pool_row(
    maxima: pl.Tensor, pool_state: pl.Tensor, ids: pl.Tensor, row: pl.Scalar[pl.INDEX],
    begin: pl.Scalar[pl.INDEX], visible: pl.Scalar[pl.INDEX], final: pl.Scalar[pl.BOOL],
    band_blocks: pl.Scalar[pl.INDEX], variable_band: pl.constexpr,
):
    """Merge a band of block maxima with the earlier candidate winners."""
    capacity = pl.tensor.dim(ids, 1)
    lanes = pl.tile.arange(0, [1, CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32)
    total = (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
    block_begin = begin // CANDIDATE_BLOCK_SIZE
    count = pl.min(band_blocks, pl.max(0, total - block_begin))
    best = pl.tile.full([1, CANDIDATE_PAIR_WIDTH], dtype=pl.FP32, value=0.0)
    if begin > 0:
        best = pl.load(pool_state, [row, 0], [1, CANDIDATE_PAIR_WIDTH])
    if count > 0:
        raw = pl.load(maxima, [row, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, count])
        if variable_band:
            # Real missing blocks rank at -1e30. Padding from a short band must
            # rank below them so it cannot displace later logical block IDs.
            capped = pl.maximum(raw, -1e30)
            padded = pl.tile.fillpad(pl.set_validshape(capped, 1, count), pad_value=pl.PadValue.min)
            floor = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.FP32, value=SORT_FLOOR)
        else:
            padded = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
            floor = pl.tile.full([1, CANDIDATE_TOPK_BLOCKS], dtype=pl.FP32, value=-1e30)
        values = pl.maximum(floor, padded)
        if total > block_begin and total - block_begin <= band_blocks:
            pl.tile.write(values, [0, count - 1], 1e30)
        logical = pl.add(lanes, pl.cast(block_begin, pl.INT32))
        pairs = pl.tile.sort32(values, pl.reinterpret_view(logical, pl.UINT32))
        pairs = pl.tile.mrgsort(pairs, block_len=64)
        pairs = pl.tile.mrgsort(pairs, block_len=256)
        pairs = pl.tile.mrgsort(pairs, block_len=1024)
        if begin == 0:
            best = pairs
        else:
            tmp = pl.create_tile([1, 2 * CANDIDATE_PAIR_WIDTH], dtype=pl.FP32)
            merged = pl.tile.mrgsort(best, pairs, tmp=tmp)
            best = pl.tile.slice(merged, [1, CANDIDATE_PAIR_WIDTH], [0, 0])
    if final:
        chosen = pl.tile.gather_mask(best, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        limit = pl.cast(pl.cast(pl.min(capacity, total), pl.INT32), pl.FP32)
        live = pl.tile.cmps(pl.cast(lanes, pl.FP32), limit, cmp_type=2)
        order = pl.tile.select(live, pl.mul(pl.cast(chosen, pl.FP32), -1.0), SORT_FLOOR)
        logical_ids = pl.tile.select(live, chosen, -1)
        ordered = pl.tile.sort32(order, pl.reinterpret_view(logical_ids, pl.UINT32))
        ordered = pl.tile.mrgsort(ordered, block_len=64)
        ordered = pl.tile.mrgsort(ordered, block_len=256)
        ordered = pl.tile.mrgsort(ordered, block_len=1024)
        indices = pl.tile.gather_mask(ordered, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        pl.store(pl.set_validshape(indices, 1, capacity), [row, 0], ids)
    else:
        pl.store(best, [row, 0], pool_state)
    return ids


@pl.jit.inline(auto_scope=False)
def _update_stream_topk(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    state: pl.Tensor,
    maxima: pl.Tensor,
    pool_state: pl.Tensor,
    pool_ids: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    key_begin: pl.Scalar[pl.INDEX],
    positions: pl.Scalar[pl.INDEX],
    cache_pages: pl.Scalar[pl.INDEX],
    final: pl.Scalar[pl.BOOL],
    scored: pl.Scalar[pl.TASK_ID],
    previous: pl.Scalar[pl.TASK_ID],
    c2a: pl.constexpr,
    collect: pl.constexpr,
    bf_scores: pl.constexpr,
    variable_band: pl.constexpr = False,
    finish_visible: pl.constexpr = False,
):
    """Fold one band of paged scores into the per-query Top-K state."""
    width = pl.tensor.dim(scores, 1)
    workers = pl.min(48, num_tokens)
    with pl.spmd(workers, name_hint="prefill_index_stream_topk", deps=[scored, previous]) as updated:
        worker = pl.tile.get_block_idx()
        leaf_ids = pl.tile.arange(0, [1, LEAF], dtype=pl.INT32)
        leaf_priority = pl.add(pl.mul(leaf_ids, -1), TOPK_KEY_BIAS)
        pair_ids = pl.tile.arange(0, [1, TOPK_PAIR_WIDTH], dtype=pl.INT32)
        lanes = pl.shrs(pair_ids, 1)
        parity = pl.sub(pair_ids, pl.shls(lanes, 1))
        key_lanes = pl.tile.cmps(pl.cast(parity, pl.FP32), 0.0, cmp_type=0)
        # Earlier bands and leaves precede later ones on equal BF16 scores.
        earlier = pl.add(pl.mul(lanes, -1), TOPK_PAIR_WIDTH - 1)
        later = pl.sub(earlier, INDEX_TOPK)
        for token in pl.range(worker, num_tokens, workers):
            visible = pl.min(positions, pl.max(0, pl.read(lengths, [token])))
            # In a ragged batch each row can publish on its own last visible band.
            if not finish_visible or key_begin == 0 or visible > key_begin:
                row_final = final
                if finish_visible:
                    row_final = final or visible <= key_begin + width
                length = pl.min(width, pl.max(0, visible - key_begin))
                if c2a:
                    if visible <= INDEX_TOPK:
                        length = pl.cast(0, pl.INDEX)
                initial = pl.tile.full([1, TOPK_PAIR_WIDTH], dtype=pl.FP32, value=0.0)
                for begin, (prior,) in pl.range(0, length, LEAF, init_values=(initial,)):
                    if collect:
                        cols = pl.min(LEAF, length - begin)
                        samples = pl.load(scores, [token, begin], [1, LEAF], valid_shape=[1, cols])
                        expanded = pl.tile.fillpad(pl.cast(samples, pl.FP32), pad_value=pl.PadValue.min)
                        peaks = _pair_max(_pair_max(_pair_max(expanded)))
                        blocks = (cols + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                        pl.store(pl.set_validshape(peaks, 1, blocks), [token, begin // CANDIDATE_BLOCK_SIZE], maxima)
                        fresh = _rank_index_live_leaf(expanded, leaf_ids, leaf_priority, begin, cols, key_begin, False, LEAF)
                    else:
                        fresh = _rank_paged_topk_leaf(
                            scores, token, begin, length, leaf_ids, leaf_priority,
                            leaf_size=LEAF, logical_base=key_begin, local_priority=False, bf_scores=bf_scores, pool_pairs=False,
                        )
                    # All positions in this band fit the 14-bit secondary key.
                    # Preserve that key while merging leaves, including ties.
                    temporary = pl.create_tile([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
                    merged = pl.tile.mrgsort(prior, fresh, tmp=temporary)
                    band_best = pl.yield_(pl.tile.slice(merged, [1, TOPK_PAIR_WIDTH], [0, 0]))
                running = band_best
                if key_begin > 0:
                    prior = pl.load(state, [token, 0], [1, TOPK_PAIR_WIDTH])
                    left = _retie_topk_pairs(prior, earlier, key_lanes)
                    right = _retie_topk_pairs(band_best, later, key_lanes)
                    temporary = pl.create_tile([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
                    merged = pl.tile.mrgsort(left, right, tmp=temporary)
                    running = pl.tile.slice(merged, [1, TOPK_PAIR_WIDTH], [0, 0])
                if row_final:
                    _publish_stream_row(running, table, requests, output, token, visible, cache_pages, c2a=c2a)
                else:
                    pl.store(running, [token, 0], state)
                if not c2a:
                    blocks_per_band = CANDIDATE_TOPK_BLOCKS
                    if variable_band:
                        blocks_per_band = pl.min(CANDIDATE_TOPK_BLOCKS, width // CANDIDATE_BLOCK_SIZE)
                    _stream_pool_row(maxima, pool_state, pool_ids, token, key_begin, visible, row_final, blocks_per_band, variable_band)
    return updated


@pl.jit.inline
def _publish_stream_row(
    pairs: pl.Tile[[1, TOPK_PAIR_WIDTH], pl.FP32],
    table: pl.Tensor,
    requests: pl.Tensor,
    output: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    length: pl.Scalar[pl.INDEX],
    cache_pages: pl.Scalar[pl.INDEX],
    c2a: pl.constexpr,
):
    """Map the final band winners directly from the ranking tile to physical rows."""
    request = pl.read(requests, [token])
    if length == 0 or request < 0 or request >= pl.tensor.dim(table, 0):
        empty = pl.tile.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
        pl.store(empty, [token, 0], output)
    else:
        lanes = pl.tile.arange(0, [1, INDEX_TOPK], dtype=pl.INT32)
        chosen = lanes
        limit = pl.cast(pl.cast(length, pl.INT32), pl.FP32)
        valid = pl.tile.cmps(pl.cast(lanes, pl.FP32), limit, cmp_type=2)
        use_scores = True
        if c2a:
            use_scores = length > INDEX_TOPK
        if use_scores:
            keys = pl.tile.gather_mask(pairs, mask_pattern=pl.tile.MaskPattern.P0101)
            chosen = pl.tile.gather_mask(pairs, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
            valid = pl.tile.cmps(keys, 0.0, cmp_type=4)
        _store_index_rows(
            table, output, output, token, token, request, cache_pages, chosen, valid, use_scores,
            max_pages=TOPK_CACHED_PAGES, pool=False, c2a=c2a,
        )
    return output


@pl.jit.inline
def prefill_index_key_project(
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    weight: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    output: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    pool_ready: pl.Scalar[pl.TASK_ID],
):
    """Project C2A keys, then normalize after the compressor pool_ready dependency."""
    tokens = pl.tensor.dim(latent, 0)
    projected = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    projection_ready = pl.system.task_dummy(deps=[])
    projected_result, projected_tid = gemm_bf16_to_bf16(
        latent, weight, projected, num_tokens, projection_ready,
        width=HEAD_DIM, output_width=INDEX_DIM, n_tile=INDEX_PROJ_N_TILE, k_tile=INDEX_PROJ_K_TILE,
        workers=2147483647, name_hint="prefill_index_key",
        source_col=0, output_col=0, ordered=False, row_tile=16, stages=1,
    )
    norm_blocks = (num_tokens + M_TILE - 1) // M_TILE
    norm_tiles = norm_blocks
    norm_workers = pl.max(1, pl.min(norm_tiles, pl.system.available_aiv_count()))
    with pl.spmd(norm_workers, name_hint="prefill_c2a_index_norm", deps=[pool_ready]) as norm_tid:
        norm_worker = pl.tile.get_block_idx()
        for norm_tile in pl.range(norm_worker, norm_tiles, norm_workers):
            t0 = norm_tile * M_TILE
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
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // 2], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8],
    num_tokens: pl.Scalar[pl.INT32],
):
    tokens = pl.tensor.dim(compressed_latent, 0)
    index_projection = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    projection_ready = pl.system.task_dummy(deps=[])
    projected_result, projected_tid = gemm_bf16_to_bf16(
        compressed_latent, index_wk, index_projection, num_tokens, projection_ready,
        width=HEAD_DIM, output_width=INDEX_DIM, n_tile=INDEX_PROJ_N_TILE, k_tile=INDEX_PROJ_K_TILE,
        workers=2147483647, name_hint="prefill_index_key",
        source_col=0, output_col=0, ordered=False, row_tile=16, stages=1,
    )
    index_normalized = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    norm_blocks = (num_tokens + 7) // 8
    norm_workers = pl.max(1, pl.min(norm_blocks, pl.system.available_aiv_count()))
    for norm_worker in pl.spmd(norm_workers, name_hint="attention_rmsnorm"):
        for norm_block in pl.range(norm_worker, norm_blocks, norm_workers):
            rms_norm(index_projection, index_norm_weight, index_normalized, norm_block, num_tokens, width=INDEX_DIM)
    index_rotated = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    _index_rope(
        index_normalized, compressed_rope_cos, compressed_rope_sin, index_rotated, num_tokens,
        heads=1, max_workers=2147483647,
    )
    cache_ready = pl.system.task_dummy(deps=[])
    index_ready = publish_index_cache(
        index_rotated, compressed_slots, index_cache, index_cache_scale, num_tokens, cache_ready,
    )
    return index_ready


@pl.jit.inline(auto_scope=False)
def publish_c2a_index_key(
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, IDX_PACKED], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, IDX_SCALES], pl.UINT8],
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
        heads=1, max_workers=2147483647,
    )
    index_publish_tid = publish_index_cache(
        rotated_key, compressed_slots, index_cache, index_cache_scale, num_tokens, cache_ready
    )
    return index_publish_tid


@pl.jit.inline(auto_scope=False)
def clear_inactive_index_pool(
    ids: pl.Tensor,
    counts: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Clear candidate IDs and counts beyond the active token rows."""
    rows = pl.tensor.dim(ids, 0)
    width = pl.tensor.dim(ids, 1)
    first = pl.cast(pl.max(num_tokens, 0), pl.INDEX)
    tiles = (width + 127) // 128
    clear_workers = pl.max(1, pl.min(pl.min((rows - first) * tiles, 32), pl.system.available_aiv_count()))
    with pl.spmd(clear_workers, name_hint="prefill_inactive_pool_ids", deps=[ready]) as ids_tid:
        worker = pl.tile.get_block_idx()
        for work in pl.range(worker, (rows - first) * tiles, clear_workers):
            row = first + work // tiles
            column = work % tiles * 128
            invalid = pl.tile.full([1, 128], dtype=pl.INT32, value=-1)
            pl.store(pl.set_validshape(invalid, 1, pl.min(128, width - column)), [row, column], ids)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_inactive_pool_counts", deps=[ids_tid]) as counts_tid:
        for row in pl.range(first, rows):
            pl.write(counts, [row], pl.cast(0, pl.INT32))
    return counts_tid


@pl.jit.inline(auto_scope=False)
def _stream_ordered_index(
    query: pl.Tensor,
    weights: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    decoded_keys: pl.Tensor,
    table: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    output: pl.Tensor,
    count: pl.Scalar[pl.INT32],
    width: pl.Scalar[pl.INDEX],
    maximum_visible: pl.Scalar[pl.INDEX],
    cache_pages: pl.Scalar[pl.INDEX],
    request: pl.Scalar[pl.INDEX],
    decoded_until: pl.Scalar[pl.INDEX],
    prefix_ready: pl.Scalar[pl.TASK_ID],
    cache_ready: pl.Scalar[pl.TASK_ID],
    ready: pl.Scalar[pl.TASK_ID],
    c2a: pl.constexpr,
    dense_scores: pl.constexpr,
    score_type: pl.constexpr,
):
    """Pipeline score bands and retain Top-K state and block maxima."""
    rows = pl.tensor.dim(weights, 0)
    bank_rows = rows
    if dense_scores:
        bank_rows = (rows + 3) // 4 * 4
    band_cols = pl.min(width, INDEX_BAND_TILE)
    if dense_scores:
        band_cols = (band_cols + 255) // 256 * 256
    scores = pl.create_tensor([2 * bank_rows, band_cols], dtype=score_type)
    state = pl.create_tensor([rows, TOPK_PAIR_WIDTH], dtype=pl.FP32)
    block_cols = 1
    pair_cols = 1
    if not c2a:
        block_cols = INDEX_BAND_TILE // CANDIDATE_BLOCK_SIZE
        pair_cols = CANDIDATE_PAIR_WIDTH
    block_scores = pl.create_tensor([2 * rows, block_cols], dtype=pl.FP32)
    pool_state = pl.create_tensor([rows, pair_cols], dtype=pl.FP32)
    bank_ready = pl.array.create(2, pl.TASK_ID)
    bank_ready[0] = ready
    bank_ready[1] = ready
    rank_ready = pl.array.create(1, pl.TASK_ID)
    rank_ready[0] = ready
    decode_ready = pl.array.create(1, pl.TASK_ID)
    decode_ready[0] = prefix_ready
    coefficients = pl.create_tensor([bank_rows * INDEX_H, INDEX_H], dtype=pl.BF16)
    reducer = pl.create_tensor([16, 4 * INDEX_H], dtype=pl.BF16)
    if dense_scores:
        factors_ready = _prepare_band_weights(weights, coefficients, reducer, count, ready, paired=False)
        bank_ready[0] = factors_ready
        bank_ready[1] = factors_ready
    for key_begin in pl.range(0, pl.max(1, maximum_visible), INDEX_BAND_TILE):
        with pl.scope():
            slot = key_begin // INDEX_BAND_TILE % 2
            band = scores[slot * bank_rows : slot * bank_rows + bank_rows, :]
            active_band = band[:rows, :]
            maxima = pl.slice(block_scores, [rows, block_cols], [slot * rows, 0])
            key_rows = pl.min(INDEX_BAND_TILE, pl.tensor.dim(decoded_keys, 0) - key_begin)
            keys = pl.slice(decoded_keys, [key_rows, INDEX_DIM], [key_begin, 0])
            bank_entry = bank_ready[slot]
            prior_rank = rank_ready[0]
            decoded = decode_ready[0]
            band_ready = pl.system.task_dummy(deps=[bank_entry, decoded])
            if dense_scores:
                scored = _score_dense_band(query, coefficients, reducer, keys, requests, lengths, band, count,
                                           0, band_ready, key_begin, skip_short=c2a, packed=False, paired=False, stagger=False, pool_keys=False)
            else:
                scored = _score_ordered_index_queries(
                    query, weights, keys, table, requests, lengths, active_band, maxima,
                    count, band_ready, cache_pages, key_begin, c2a=c2a, collect_blocks=not c2a,
                )
            next_begin = key_begin + INDEX_BAND_TILE
            if next_begin < maximum_visible and next_begin >= decoded_until:
                next_rows = pl.min(INDEX_BAND_TILE, pl.tensor.dim(decoded_keys, 0) - next_begin)
                destination = pl.slice(decoded_keys, [next_rows, INDEX_DIM], [next_begin, 0])
                decode_ready[0] = _decode_index_pages(cache, cache_scale, table, destination, next_begin, cache_ready, 1, request, packed_pages=False, packed_slots=0)
            ranked = _update_stream_topk(
                active_band, lengths, state, maxima, pool_state, pool_ids, requests, table, output,
                count, key_begin, width, cache_pages, next_begin >= maximum_visible, scored, prior_rank, c2a=c2a,
                collect=dense_scores and not c2a, bf_scores=dense_scores, variable_band=False, finish_visible=False,
            )
            rank_ready[0] = ranked
            bank_ready[slot] = ranked
    final_rank = rank_ready[0]
    selected = final_rank
    if not c2a:
        selected = _publish_pool_counts(lengths, pool_counts, rows, count, width, pl.tensor.dim(pool_ids, 1), final_rank)
    return selected


@pl.jit.inline(auto_scope=False)
def _scan_request_lengths(lengths: pl.Tensor, first: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INT32],
                          limit: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID]):
    """Reduce each tile to its maximum history and first query needing scores."""
    tiles = (rows + 255) // 256
    summary = pl.create_tensor([tiles, 16], dtype=pl.INT32)
    flat = pl.reshape(lengths, [1, pl.tensor.dim(lengths, 0)])
    workers = pl.min(tiles, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_request_lengths", deps=[ready]):
        priorities = pl.sub(pl.tile.full([1, 256], dtype=pl.FP32, value=256.0),
                            pl.cast(pl.tile.arange(0, [1, 256], dtype=pl.INT32), pl.FP32))
        for tile in pl.range(pl.tile.get_block_idx(), tiles, workers):
            begin = tile * 256
            valid = pl.min(256, rows - begin)
            raw = pl.load(flat, [0, first + begin], [1, 256], valid_shape=[1, valid])
            values = pl.cast(pl.tile.fillpad(raw, pad_value=pl.PadValue.zero), pl.FP32)
            peaks = pl.col_max(pl.reshape(values, [32, 8]))
            ranked = pl.tile.cmps(values, pl.cast(pl.cast(limit, pl.INT32), pl.FP32), cmp_type=4)
            ranks = pl.col_max(pl.reshape(pl.tile.select(ranked, priorities, 0.0), [32, 8]))
            max_len = pl.cast(0, pl.INT32)
            rank = pl.cast(0, pl.INT32)
            for lane in pl.unroll(8):
                max_len = pl.max(max_len, pl.cast(pl.tile.read(peaks, [0, lane]), pl.INT32))
                rank = pl.max(rank, pl.cast(pl.tile.read(ranks, [0, lane]), pl.INT32))
            prefix = 256 - rank
            # Each worker publishes one complete cache line for its tile.
            record = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
            pl.tile.write(record, [0, 0], max_len)
            pl.tile.write(record, [0, 1], pl.cast(begin + prefix, pl.INT32))
            pl.store(record, [tile, 0], summary)
    maximum = pl.cast(0, pl.INDEX)
    short_rows = pl.cast(rows, pl.INDEX)
    for tile in pl.range(tiles):
        maximum = pl.max(maximum, pl.read(summary, [tile, 0]))
        candidate = pl.read(summary, [tile, 1])
        if candidate < (tile + 1) * 256:
            short_rows = pl.min(short_rows, candidate)
    return maximum, short_rows


@pl.jit.inline(auto_scope=False)
def _score_chunk_peaks(
    lengths: pl.Tensor,
    first: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INDEX],
    chunk: pl.Scalar[pl.INDEX],
    parts: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Publish one maximum visible length per score chunk, including an unaligned suffix."""
    peaks = pl.create_tensor([pl.max(1, parts), 16], dtype=pl.INT32)
    if parts > 0:
        flat = pl.reshape(lengths, [1, pl.tensor.dim(lengths, 0)])
        workers = pl.min(parts, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_index_chunk_peaks", deps=[ready]):
            for part in pl.range(pl.tile.get_block_idx(), parts, workers):
                start = part * chunk
                count = pl.min(chunk, active - start)
                lanes = pl.tile.full([1, 256], dtype=pl.FP32, value=0.0)
                for offset in pl.range(0, count, 256):
                    valid = pl.min(256, count - offset)
                    raw = pl.load(flat, [0, first + start + offset], [1, 256], valid_shape=[1, valid])
                    values = pl.cast(pl.tile.fillpad(raw, pad_value=pl.PadValue.zero), pl.FP32)
                    lanes = pl.maximum(lanes, values)
                reduced = pl.col_max(pl.reshape(lanes, [32, 8]))
                peak = pl.cast(0, pl.INT32)
                for lane in pl.unroll(8):
                    peak = pl.max(peak, pl.cast(pl.tile.read(reduced, [0, lane]), pl.INT32))
                # Give each writer its own cache line.
                record = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
                pl.tile.write(record, [0, 0], peak)
                pl.store(record, [part, 0], peaks)
    return peaks


@pl.jit.inline(auto_scope=False)
def published_pool_covers_history(lengths: pl.Tensor, count: pl.Scalar[pl.INT32],
                                 table_pages: pl.Scalar[pl.INDEX], pool_cols: pl.Scalar[pl.INDEX]):
    """Check coverage for a candidate pool published by the full indexer in this replay."""
    limit = pl.min(pool_cols, CANDIDATE_TOPK_BLOCKS) * CANDIDATE_BLOCK_SIZE
    covers = table_pages * 128 <= limit
    if not covers and count > 0:
        scan_entry = pl.system.task_dummy(deps=[])
        maximum, first_long = _scan_request_lengths(lengths, 0, count, limit, scan_entry)
        covers = maximum <= limit
    return covers


@pl.jit.inline(auto_scope=False)
def _index_request_run(
    x: pl.Tensor,
    latent_payload: pl.Tensor,
    latent_scales: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    query_weight: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    query_weight_scale: pl.Tensor,
    weight_projection: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    first: pl.Scalar[pl.INDEX],
    request: pl.Scalar[pl.INDEX],
    request_max: pl.Scalar[pl.INT32],
    pool_max: pl.Scalar[pl.INT32],
    pool_total: pl.Scalar[pl.INT32],
    pool: pl.constexpr,
    c2a: pl.constexpr,
):
    """Prepare queries, score bounded chunks, and select sparse cache rows."""
    request_slots = pl.tensor.dim(table, 0)
    pages = pl.tensor.dim(table, 1)
    candidate_capacity = pl.min(pl.tensor.dim(pool_ids, 1), CANDIDATE_TOPK_BLOCKS)
    short_limit = pl.cast(INDEX_TOPK, pl.INDEX)
    if not c2a:
        short_limit = pl.min(short_limit, candidate_capacity * CANDIDATE_BLOCK_SIZE)
    short_count = pl.cast(0, pl.INDEX)
    visible = pages * 128
    if request_slots > 1 or pages > INDEX_STREAM_KEYS // 128 or (not pool and pages * 128 > short_limit):
        # A graph sized for 1M may be serving the first short prompt chunk.
        # Decode and rank only the page prefix visible to at least one active query.
        visible = pl.cast(0, pl.INDEX)
        if not pool:
            short_count = pl.cast(num_tokens, pl.INDEX)
        # The packed-request pass already knows the peak. If every row
        # bypasses scoring, it also determines the entire short prefix.
        if request_slots > 1 and (pool or request_max <= short_limit):
            visible = pl.cast(request_max, pl.INDEX)
        elif not pool and num_tokens >= 256:
            visible, short_count = _scan_request_lengths(lengths, first, num_tokens, short_limit, ready)
        else:
            for token in pl.range(first, first + num_tokens):
                row_length = pl.read(lengths, [token])
                visible = pl.max(visible, row_length)
                if not pool:
                    if row_length > short_limit:
                        short_count = pl.min(short_count, token - first)
        pages = pl.max(1, pl.min(pages, (visible + 127) // 128))
    history_width = pages * 128
    if not pool and history_width <= short_limit:
        short_count = pl.cast(num_tokens, pl.INDEX)
    width = history_width
    reuse_scores = pl.cast(False, pl.BOOL)
    wide_pool = pl.cast(False, pl.BOOL)
    sparse_pool = pl.cast(False, pl.BOOL)
    shared_pool = pl.cast(False, pl.BOOL)
    skewed_pool = pl.cast(False, pl.BOOL)
    direct_only = pl.cast(False, pl.BOOL)
    if pool:
        slots = pl.tensor.dim(pool_ids, 1)
        max_blocks = pl.cast(pl.max(0, pool_max), pl.INDEX)
        total_blocks = pl.cast(pool_total, pl.INDEX)
        if pool_max < 0:
            for token in pl.range(first, first + num_tokens):
                blocks = pl.min(slots, pl.max(0, pl.read(pool_counts, [token])))
                max_blocks = pl.max(max_blocks, blocks)
                total_blocks = total_blocks + blocks
        width = pl.max(1, max_blocks) * CANDIDATE_BLOCK_SIZE
        total_keys = total_blocks * CANDIDATE_BLOCK_SIZE
        padded_keys = width * num_tokens
        cached = pages <= TOPK_CACHED_PAGES
        direct_only = cached and max_blocks * CANDIDATE_BLOCK_SIZE <= INDEX_TOPK
        skewed_pool = (cached and num_tokens >= INDEX_SCORE_SHARED_QUERIES and max_blocks > 0
                       and total_blocks * 4 <= max_blocks * num_tokens)
        reuse_scores = history_width <= TOPK_ORDER_WIDTH and width * num_tokens >= history_width
        # When candidates cover at least half of a two-band history, share decoded keys
        # across queries. Materializing the same BF16 key per candidate per row costs more.
        if TOPK_ORDER_WIDTH < history_width and history_width <= 2 * TOPK_ORDER_WIDTH:
            reuse_scores = num_tokens >= INDEX_POOL_QUERY_TILE and width * 2 >= history_width
        if 2 * TOPK_ORDER_WIDTH < history_width and pages <= TOPK_CACHED_PAGES:
            # Four queries share the scan at quarter coverage. A full pool also amortizes
            # the next 8K of history; the gather has exactly that much extra capacity.
            full_pool = max_blocks == CANDIDATE_TOPK_BLOCKS and total_keys == padded_keys
            wide_pool = (num_tokens >= INDEX_SCORE_SHARED_QUERIES
                         and history_width <= WIDE_POOL_BASE_KEYS + WIDE_POOL_TAIL_KEYS
                         and (total_keys * 4 >= history_width * num_tokens or full_pool))
            sparse_pool = (not wide_pool and num_tokens >= INDEX_SCORE_SHARED_QUERIES
                           and padded_keys >= history_width)
            reuse_scores = wide_pool or sparse_pool
            if reuse_scores and num_tokens >= 32 and num_tokens % 4 == 0 and full_pool:
                # A difference rejects reuse cheaply. Only the full device check may enable it.
                middle = pl.min(CANDIDATE_TOPK_BLOCKS // 2, slots - 1)
                late = pl.min(CANDIDATE_TOPK_BLOCKS - 2, slots - 1)
                if (pl.read(pool_ids, [first, middle]) == pl.read(pool_ids, [first + 1, middle])
                        and pl.read(pool_ids, [first, late]) == pl.read(pool_ids, [first + 3, late])):
                    shared_pool = _shared_pool_quartets(pool_ids, lengths, first, num_tokens, history_width, ready)
        elif skewed_pool and padded_keys >= history_width:
            sparse_pool = True
            reuse_scores = True
    width = (width + 127) // 128 * 128
    completion = pl.array.create(1, pl.TASK_ID)
    completion[0] = ready
    if pool and direct_only and num_tokens > 0:
        workers = pl.min(num_tokens, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_pool_direct_rows", deps=[ready]) as mapped:
            lanes = pl.tile.arange(0, [1, INDEX_TOPK], dtype=pl.INT32)
            for row in pl.range(first + pl.tile.get_block_idx(), first + num_tokens, workers):
                owner = pl.read(request_ids, [row])
                blocks = pl.min(pl.tensor.dim(pool_ids, 1), pl.max(0, pl.read(pool_counts, [row])))
                if blocks > 0 and owner >= 0 and owner < pl.tensor.dim(table, 0):
                    limit = pl.cast(pl.cast(blocks * CANDIDATE_BLOCK_SIZE, pl.INT32), pl.FP32)
                    valid = pl.tile.cmps(pl.cast(lanes, pl.FP32), limit, cmp_type=2)
                    _store_index_rows_direct(
                        table, pool_ids, output, row, row, owner, pl.tensor.dim(cache, 0), lanes, valid,
                        max_pages=TOPK_CACHED_PAGES, visible=pl.read(lengths, [row]),
                    )
                else:
                    pl.store(pl.tile.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1), [row, 0], output)
        completion[0] = mapped
    direct_pool = pl.array.create(1, pl.TASK_ID)
    direct_pool[0] = ready
    short_output = pl.array.create(1, pl.TASK_ID)
    short_output[0] = ready
    all_blocks_fit = width <= candidate_capacity * CANDIDATE_BLOCK_SIZE
    if not pool and not c2a:
        if num_tokens > 0 and all_blocks_fit:
            direct_pool[0] = _publish_all_candidate_blocks(lengths, pool_ids, pool_counts, num_tokens, width, ready, first)
    if not pool and short_count > 0:
        workers = pl.min(short_count, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_index_short_rows", deps=[ready]) as short_ready:
            for relative in pl.range(pl.tile.get_block_idx(), short_count, workers):
                token = first + relative
                slot = pl.read(request_ids, [token])
                length = pl.min(history_width, pl.max(0, pl.read(lengths, [token])))
                _store_short_index_row(table, output, token, slot, length, pl.tensor.dim(cache, 0))
        short_output[0] = short_ready
        if not c2a:
            if not all_blocks_fit:
                direct_pool[0] = _publish_all_candidate_blocks(
                    lengths, pool_ids, pool_counts, pl.cast(short_count, pl.INT32), short_limit, ready, first,
                )
    if num_tokens > short_count and not direct_only:
        streaming = width > INDEX_STREAM_KEYS and width <= TOPK_CACHED_PAGES * 128
        cache_pages = pl.tensor.dim(cache, 0)
        clean_pages = False
        if shared_pool or (not pool and streaming) or (pool and reuse_scores and not sparse_pool and history_width > TOPK_ORDER_WIDTH):
            clean_pages = True
            for page_slot in pl.range(pages):
                page_id = pl.read(table, [request, page_slot])
                if page_id < 0 or page_id >= cache_pages:
                    clean_pages = False
            if request_slots == 1:
                for row_check in pl.range(first, first + num_tokens):
                    if pl.read(request_ids, [row_check]) != request:
                        clean_pages = False
            elif pl.read(request_ids, [first]) != request:
                clean_pages = False
        shared_pool = shared_pool and clean_pages
        decoded_rows = (pages + 1) // 2 * 256
        if pool and not reuse_scores:
            decoded_rows = 1
        decoded_keys = pl.create_tensor([decoded_rows, INDEX_DIM], dtype=pl.BF16)
        if (not pool and not streaming) or reuse_scores:
            decode_entry = completion[0]
            completion[0] = _decode_index_pages(cache, cache_scale, table, decoded_keys, 0, decode_entry, 1, request, packed_pages=False, packed_slots=0)
        decoded_until = pl.cast(0, pl.INDEX)
        prefix = pl.array.create(1, pl.TASK_ID)
        prefix[0] = ready
        if not pool and streaming:
            prefix_rows = pl.min(INDEX_BAND_TILE, decoded_rows)
            prefix_keys = pl.slice(decoded_keys, [prefix_rows, INDEX_DIM], [0, 0])
            prefix[0] = _decode_index_pages(cache, cache_scale, table, prefix_keys, 0, ready, 1, request, packed_pages=False, packed_slots=0)
            decoded_until = pl.cast(INDEX_BAND_TILE, pl.INDEX)
        active = pl.cast(num_tokens, pl.INDEX) - short_count
        score_width = width
        chunk = pl.min(active, pl.max(1, INDEX_MAX_LOGITS_BYTES // (score_width * 4)))
        if not pool and streaming:
            chunk = pl.min(active, INDEX_STREAM_QUERIES)
            score_width = TOPK_PAIR_WIDTH
        elif pool:
            chunk = pl.min(chunk, INDEX_POOL_QUERY_TILE)
            if shared_pool:
                chunk = pl.min(active, INDEX_MAX_LOGITS_BYTES // (width * 4) // 4 * 4)
                score_width = 1
            elif sparse_pool:
                # The scorer already rounds the head sum to BF16 for ranking.
                chunk = pl.min(active, pl.max(4, INDEX_MAX_LOGITS_BYTES // (width * 2) // 4 * 4))
                score_width = 1
            elif clean_pages or wide_pool:
                # Bound the compact FP32 ranks and the dense BF16 scores together.
                score_bytes = width * 4 + decoded_rows * 2
                chunk = pl.min(active, INDEX_MAX_LOGITS_BYTES // score_bytes // 4 * 4)
        elif chunk < active and chunk >= INDEX_SCORE_SHARED_QUERIES:
            # Align full score chunks to the shared-query tile.
            chunk = chunk // INDEX_SCORE_SHARED_QUERIES * INDEX_SCORE_SHARED_QUERIES
        # The score Cube can start the next chunk while the AIVs gather and rank this one.
        # Both chunks read resident Q and K, and each owns a dense/compact scratch bank.
        overlap = (pool and (wide_pool or sparse_pool) and not shared_pool and chunk < active
                   and 128 <= active and active <= INDEX_RESIDENT_QUERY_ROWS)
        bank_rows = chunk
        bank_columns = pl.cast(1, pl.INDEX)
        dense_rows = pl.cast(1, pl.INDEX)
        if pool and (wide_pool or clean_pages) and not shared_pool:
            dense_rows = (chunk + 3) // 4 * 4
            bank_columns = decoded_rows
        if overlap:
            # Balance the final chunk and keep both banks together inside the usual logits budget.
            capacity_per_bank = pl.max(4, INDEX_MAX_LOGITS_BYTES // (width * 4 + decoded_rows * 2) // 8 * 4)
            if sparse_pool:
                capacity_per_bank = pl.max(4, INDEX_MAX_LOGITS_BYTES // (width * 2) // 8 * 4)
            parts = (active + capacity_per_bank - 1) // capacity_per_bank
            chunk = ((active + parts - 1) // parts + 3) // 4 * 4
            bank_rows = chunk * 2
            if not sparse_pool:
                dense_rows = bank_rows
                bank_columns = decoded_rows
        if pool and sparse_pool and not shared_pool:
            dense_rows = bank_rows
            bank_columns = width
        peak_parts = pl.cast(0, pl.INDEX)
        if c2a or (not pool and streaming):
            if pool or chunk < active:
                parts = (active + chunk - 1) // chunk
                if streaming or pool:
                    peak_parts = parts
                else:
                    # Dense C2A only asks whether a chunk contains any row longer than Top-K.
                    # A long first row proves it does; a short one needs the exact reduction.
                    for part in pl.range(parts):
                        if pl.read(lengths, [first + short_count + part * chunk]) <= INDEX_TOPK:
                            peak_parts = parts
        chunk_peaks = _score_chunk_peaks(lengths, first + short_count, active, chunk, peak_parts, ready)
        scores = pl.create_tensor([bank_rows, score_width], dtype=pl.FP32)
        dense_banks = pl.create_tensor([dense_rows, bank_columns], dtype=pl.BF16)
        bank_free = pl.array.create(2, pl.TASK_ID)
        bank_free[0] = completion[0]
        bank_free[1] = completion[0]
        # The history width can split one request into several score chunks.
        # Reuse its Q and head weights across those chunks when the scratch fits.
        resident = (not pool or reuse_scores) and chunk < active and 128 <= active and active <= INDEX_RESIDENT_QUERY_ROWS
        prepared_rows = chunk
        if resident:
            prepared_rows = active
        padded_rows = (prepared_rows + INDEX_SCORE_SHARED_QUERIES - 1) // INDEX_SCORE_SHARED_QUERIES * INDEX_SCORE_SHARED_QUERIES
        query_buffer = pl.create_tensor([padded_rows, INDEX_QUERY_WIDTH], dtype=pl.BF16)
        weight_buffer = pl.create_tensor([prepared_rows, INDEX_H], dtype=pl.BF16)
        query_ready = pl.array.create(1, pl.TASK_ID)
        query_ready[0] = ready
        if resident:
            start = first + short_count
            resident_query = pl.slice(query_buffer, [active, INDEX_QUERY_WIDTH], [0, 0])
            resident_q_tid, resident_w_tid = prepare_prefill_index_query(
                pl.slice(x, [active, D], [start, 0]), pl.slice(latent_payload, [active, Q_LORA], [start, 0]),
                pl.slice(latent_scales, [active, 1], [start, 0]), query_weight, query_weight_scale, weight_projection,
                pl.slice(cos, [active, ROPE_DIM // 2], [start, 0]), pl.slice(sin, [active, ROPE_DIM // 2], [start, 0]),
                resident_query, pl.slice(weight_buffer, [active, INDEX_H], [0, 0]), pl.cast(active, pl.INT32), ready,
                large_batch=True,
            )
            query_ready[0] = pl.system.task_dummy(deps=[resident_q_tid, resident_w_tid])
        for offset in pl.range(0, active, chunk):
            with pl.scope():
                begin = first + short_count + offset
                rows = pl.min(chunk, active - offset)
                count = pl.cast(rows, pl.INT32)
                chunk_requests = pl.slice(request_ids, [rows], [begin])
                chunk_lengths = pl.slice(lengths, [rows], [begin])
                capacity = pl.tensor.dim(pool_ids, 1)
                chunk_pool = pl.slice(pool_ids, [rows, capacity], [begin, 0])
                chunk_counts = pl.slice(pool_counts, [rows], [begin])
                chunk_output = pl.slice(output, [rows, INDEX_TOPK], [begin, 0])
                bank = pl.cast(0, pl.INDEX)
                if overlap:
                    bank = (offset // chunk) % 2
                chunk_scores = pl.slice(scores, [rows, score_width], [bank * chunk, 0])
                source_row = pl.cast(0, pl.INDEX)
                if resident:
                    source_row = offset
                query_rows = (rows + INDEX_SCORE_SHARED_QUERIES - 1) // INDEX_SCORE_SHARED_QUERIES * INDEX_SCORE_SHARED_QUERIES
                query = pl.slice(query_buffer, [query_rows, INDEX_QUERY_WIDTH], [source_row, 0])
                weights = pl.slice(weight_buffer, [rows, INDEX_H], [source_row, 0])
                maximum_visible = pl.cast(0, pl.INDEX)
                if c2a or (not pool and streaming):
                    maximum_visible = visible
                    if peak_parts > 0:
                        maximum_visible = pl.cast(pl.read(chunk_peaks, [offset // chunk, 0]), pl.INDEX)
                    maximum_visible = pl.min(maximum_visible, width)
                chunk_ready = completion[0]
                if overlap:
                    chunk_ready = bank_free[bank]
                scoring = pl.array.create(1, pl.TASK_ID)
                scoring[0] = chunk_ready
                if not c2a or maximum_visible > INDEX_TOPK:
                    if not resident:
                        live_query = pl.slice(query, [rows, INDEX_QUERY_WIDTH], [0, 0])
                        query_tid, weights_tid = prepare_prefill_index_query(
                            pl.slice(x, [rows, D], [begin, 0]), pl.slice(latent_payload, [rows, Q_LORA], [begin, 0]),
                            pl.slice(latent_scales, [rows, 1], [begin, 0]), query_weight, query_weight_scale,
                            weight_projection, pl.slice(cos, [rows, ROPE_DIM // 2], [begin, 0]),
                            pl.slice(sin, [rows, ROPE_DIM // 2], [begin, 0]), live_query, weights, count, chunk_ready,
                            large_batch=False,
                        )
                        query_ready[0] = pl.system.task_dummy(deps=[query_tid, weights_tid])
                    prepared = pl.system.task_dummy(deps=[query_ready[0], chunk_ready])
                    if not pool and streaming:
                        if clean_pages and count >= 4:
                            scoring[0] = _stream_ordered_index(
                                query, weights, cache, cache_scale, decoded_keys, table, chunk_requests, chunk_lengths,
                                chunk_pool, chunk_counts, chunk_output, count, width, maximum_visible, cache_pages,
                                request, decoded_until, prefix[0], ready, prepared, c2a=c2a, dense_scores=True, score_type=pl.BF16,
                            )
                        else:
                            scoring[0] = _stream_ordered_index(
                                query, weights, cache, cache_scale, decoded_keys, table, chunk_requests, chunk_lengths,
                                chunk_pool, chunk_counts, chunk_output, count, width, maximum_visible, cache_pages,
                                request, decoded_until, prefix[0], ready, prepared, c2a=c2a, dense_scores=False, score_type=pl.FP32,
                            )
                    elif pool:
                        if shared_pool:
                            pair_scores = pl.create_tensor([rows, 2 * width], dtype=pl.BF16)
                            coefficients = pl.create_tensor([query_rows * INDEX_H, 2 * INDEX_H], dtype=pl.BF16)
                            reducer = pl.create_tensor([16, 4 * INDEX_H], dtype=pl.BF16)
                            factors = _prepare_band_weights(weights, coefficients, reducer, count, prepared, paired=True)
                            scored = _score_dense_band(
                                query, coefficients, reducer, decoded_keys, chunk_pool, chunk_lengths, pair_scores, count,
                                decoded_rows, factors, 0, skip_short=False, packed=False, paired=True, stagger=True, pool_keys=True,
                            )
                            scoring[0] = _select_paged_topk(
                                pair_scores, 0, lengths, begin, request_ids, begin, table, pool_ids, begin, pool_counts, begin,
                                cache_pages, output, begin, count, scored, pool=True, c2a=False, direct_short=False, bf_scores=True,
                                pool_page_limit=TOPK_CACHED_PAGES, pool_pairs=True,
                            )
                        elif sparse_pool:
                            candidate_scores = pl.slice(dense_banks, [rows, width], [bank * chunk, 0])
                            sparse_scored = _score_sparse_pool(
                                query, weights, decoded_keys, table, chunk_pool, chunk_counts, chunk_lengths,
                                candidate_scores, request, cache_pages, count, prepared, skewed_pool,
                            )
                            scoring[0] = _select_paged_topk(
                                dense_banks, bank * chunk, lengths, begin, request_ids, begin, table, pool_ids, begin,
                                pool_counts, begin, cache_pages, output, begin, count, sparse_scored,
                                pool=True, c2a=False, direct_short=False, bf_scores=True,
                                pool_page_limit=TOPK_CACHED_PAGES, pool_pairs=False,
                            )
                        elif wide_pool or (clean_pages and rows % INDEX_SCORE_SHARED_QUERIES == 0):
                            band_scores = pl.slice(dense_banks, [query_rows, decoded_rows], [bank * chunk, 0])
                            coefficients = pl.create_tensor([query_rows * INDEX_H, 2 * INDEX_H], dtype=pl.BF16)
                            reducer = pl.create_tensor([16, 4 * INDEX_H], dtype=pl.BF16)
                            factors = _prepare_band_weights(weights, coefficients, reducer, count, prepared, paired=True)
                            band_ready = _score_dense_band(
                                query, coefficients, reducer, decoded_keys, chunk_requests, chunk_lengths, band_scores, count,
                                decoded_rows, factors, 0, skip_short=False, packed=False, paired=True, stagger=True, pool_keys=False,
                            )
                            if wide_pool:
                                if not clean_pages:
                                    owner_table = pl.slice(table, [1, pages], [request, 0])
                                    band_ready = _mask_missing_score_pages(
                                        band_scores, owner_table, chunk_requests, cache_pages, 0, query_rows, 0, band_ready, False,
                                    )
                                if decoded_rows > WIDE_POOL_BASE_KEYS:
                                    scoring[0] = _gather_wide_pool_scores(
                                        dense_banks, bank * chunk, pool_ids, begin, pool_counts, lengths, scores, bank * chunk,
                                        count, band_ready,
                                        extra_band=True,
                                    )
                                else:
                                    scoring[0] = _gather_wide_pool_scores(
                                        dense_banks, bank * chunk, pool_ids, begin, pool_counts, lengths, scores, bank * chunk,
                                        count, band_ready,
                                        extra_band=False,
                                    )
                            else:
                                scoring[0] = _gather_pool_scores(
                                    dense_banks, bank * chunk, pool_ids, begin, pool_counts, lengths, scores, bank * chunk,
                                    count, band_ready,
                                    two_bands=True, bf_scores=True,
                                )
                        elif reuse_scores:
                            dense = pl.create_tensor([rows, history_width], dtype=pl.FP32)
                            dense_ready = _score_ordered_index_queries(
                                query, weights, decoded_keys, table, chunk_requests, chunk_lengths, dense, dense,
                                count, prepared, cache_pages, 0, c2a=False, collect_blocks=False,
                            )
                            if history_width > TOPK_ORDER_WIDTH:
                                scoring[0] = _gather_pool_scores(
                                    dense, 0, pool_ids, begin, pool_counts, lengths, scores, bank * chunk,
                                    count, dense_ready,
                                    two_bands=True, bf_scores=False,
                                )
                            else:
                                scoring[0] = _gather_pool_scores(
                                    dense, 0, pool_ids, begin, pool_counts, lengths, scores, bank * chunk,
                                    count, dense_ready,
                                    two_bands=False, bf_scores=False,
                                )
                        else:
                            compact_pages = width // 128
                            valid_keys = pl.create_tensor([rows, width], dtype=pl.FP32)
                            compact = pl.create_tensor([rows * compact_pages * 128, INDEX_DIM], dtype=pl.BF16)
                            compact_table = pl.create_tensor([rows, compact_pages], dtype=pl.INT32)
                            compact_requests = pl.create_tensor([rows], dtype=pl.INT32)
                            compact_lengths = pl.create_tensor([rows], dtype=pl.INT32)
                            compact_ready = _compact_pool_cache(
                                cache, cache_scale, table, chunk_requests, chunk_lengths, chunk_pool, chunk_counts,
                                compact, valid_keys, compact_table, compact_requests, compact_lengths, count, prepared, skewed_pool,
                            )
                            general_tid = _prefill_index_scores(
                                query, weights, compact, compact_table,
                                compact_requests, compact_lengths, chunk_scores, valid_keys,
                                count, compact_ready,
                                tile_n=128, query_tile=1, skip_short=False, head_rows=INDEX_H,
                                materialize_padding=False,
                                ordered_keys=False, physical_pages=0, key_begin=0, compact=True, collect_blocks=False, packed_pages=False,
                            )
                            scoring[0] = general_tid
                    else:
                        scoring[0] = _score_ordered_index_queries(
                            query, weights, decoded_keys, table, chunk_requests, chunk_lengths,
                            chunk_scores, chunk_scores, count, prepared, cache_pages, 0, c2a=c2a, collect_blocks=False,
                        )
                score_ready = scoring[0]
                selection = pl.array.create(1, pl.TASK_ID)
                selection[0] = score_ready
                if pool and (shared_pool or sparse_pool):
                    selection[0] = score_ready
                elif not pool and streaming:
                    if c2a and maximum_visible <= INDEX_TOPK:
                        selection[0] = _select_paged_topk(
                            scores, bank * chunk, lengths, begin, request_ids, begin, table, pool_ids, begin, pool_counts, begin,
                            cache_pages, output, begin, count, score_ready, pool=False, c2a=True, direct_short=False,
                            bf_scores=False, pool_page_limit=2 * TOPK_ORDER_WIDTH // 128, pool_pairs=False,
                        )
                elif pool and (wide_pool or skewed_pool):
                    selection[0] = _select_paged_topk(
                        scores, bank * chunk, lengths, begin, request_ids, begin, table, pool_ids, begin, pool_counts, begin,
                        cache_pages, output, begin, count, score_ready, pool=True, c2a=False, direct_short=False, bf_scores=False,
                        pool_page_limit=TOPK_CACHED_PAGES, pool_pairs=False,
                    )
                elif width <= TOPK_ORDER_WIDTH and (pages <= TOPK_ORDER_WIDTH // 128
                                                    or (pool and pages <= 2 * TOPK_ORDER_WIDTH // 128)):
                    # Compact candidate offsets fit 14 bits even when their physical mapping
                    # needs a second band of logical pages.
                    selected = _select_paged_topk(
                        scores, bank * chunk, lengths, begin, request_ids, begin, table, pool_ids, begin, pool_counts, begin,
                        pl.tensor.dim(cache, 0), output, begin, count, score_ready, pool=pool, c2a=c2a,
                        direct_short=False, bf_scores=False, pool_page_limit=2 * TOPK_ORDER_WIDTH // 128, pool_pairs=False,
                    )
                    selection[0] = selected
                elif c2a:
                    selected = _select_c2a_topk(chunk_scores, chunk_lengths, chunk_requests,
                                              table, pl.tensor.dim(cache, 0), chunk_output, count, score_ready)
                    selection[0] = selected
                else:
                    selected = _select_c1a_topk(
                        chunk_scores, chunk_lengths, chunk_requests, table,
                        chunk_pool, chunk_counts, chunk_output, count, score_ready, pool=pool,
                    )
                    selection[0] = selected
                if not pool and streaming:
                    decoded_bands = (maximum_visible + INDEX_BAND_TILE - 1) // INDEX_BAND_TILE
                    if not c2a or maximum_visible > INDEX_TOPK:
                        decoded_until = pl.max(decoded_until, decoded_bands * INDEX_BAND_TILE)
                topk_ready = selection[0]
                completion[0] = topk_ready
                if overlap:
                    bank_free[bank] = topk_ready
                if not pool and not c2a:
                    if not streaming and not all_blocks_fit:
                        sorted_pool = select_candidate_block_pool(chunk_scores, chunk_lengths, chunk_pool,
                                                                  chunk_counts, count, score_ready)
                        completion[0] = pl.system.task_dummy(deps=[topk_ready, sorted_pool])
        if overlap:
            completion[0] = pl.system.task_dummy(deps=[bank_free[0], bank_free[1]])
    if not pool:
        if short_count > 0:
            completion[0] = pl.system.task_dummy(deps=[completion[0], short_output[0]])
        if not c2a and (all_blocks_fit or short_count > 0):
            completion[0] = pl.system.task_dummy(deps=[completion[0], direct_pool[0]])
    return completion[0]


@pl.jit.inline(auto_scope=False)
def _index_fragmented_request(
    x: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wq: pl.Tensor,
    wscale: pl.Tensor,
    wp: pl.Tensor,
    ids: pl.Tensor,
    counts: pl.Tensor,
    output: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    first: pl.Scalar[pl.INDEX],
    end: pl.Scalar[pl.INDEX],
    request: pl.Scalar[pl.INDEX],
    slots: pl.Scalar[pl.INDEX],
    request_max: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    pool: pl.constexpr,
    c2a: pl.constexpr,
):
    """Score the noncontiguous rows of one request in stable packed order."""
    capacity = pl.tensor.dim(ids, 1)
    row_map = pl.create_tensor([rows], dtype=pl.INT32)
    packed_requests = pl.create_tensor([rows], dtype=pl.INT32)
    packed_lengths = pl.create_tensor([rows], dtype=pl.INT32)
    packed_scales = pl.create_tensor([rows, 1], dtype=pl.FP32)
    packed_counts = pl.create_tensor([rows], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_index_request_map", deps=[ready]) as mapped:
        dest = pl.cast(0, pl.INDEX)
        for source in pl.range(first, end):
            slot = pl.read(requests, [source])
            if slot == request or (request == slots and (slot < 0 or slot >= slots)):
                pl.write(row_map, [dest], pl.cast(source, pl.INT32))
                pl.write(packed_requests, [dest], slot)
                pl.write(packed_lengths, [dest], pl.read(lengths, [source]))
                pl.write(packed_scales, [dest, 0], pl.read(scales, [source, 0]))
                if pool:
                    pl.write(packed_counts, [dest], pl.read(counts, [source]))
                dest = dest + 1
    packed_x = pl.create_tensor([rows, D], dtype=pl.BF16)
    packed_payload = pl.create_tensor([rows, Q_LORA], dtype=pl.INT8)
    packed_cos = pl.create_tensor([rows, ROPE_DIM // 2], dtype=pl.FP32)
    packed_sin = pl.create_tensor([rows, ROPE_DIM // 2], dtype=pl.FP32)
    packed_ids = pl.create_tensor([rows, capacity], dtype=pl.INT32)
    workers = pl.min(48, rows)
    with pl.spmd(workers, name_hint="prefill_index_request_gather", deps=[mapped]) as gathered:
        for row in pl.range(pl.tile.get_block_idx(), rows, workers):
            source = pl.cast(pl.read(row_map, [row]), pl.INDEX)
            pl.store(pl.load(x, [source, 0], [1, D]), [row, 0], packed_x)
            pl.store(pl.load(payload, [source, 0], [1, Q_LORA]), [row, 0], packed_payload)
            pl.store(pl.load(cos, [source, 0], [1, ROPE_DIM // 2]), [row, 0], packed_cos)
            pl.store(pl.load(sin, [source, 0], [1, ROPE_DIM // 2]), [row, 0], packed_sin)
            if pool:
                block_ids = pl.load(ids, [source, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, capacity])
                pl.store(block_ids, [row, 0], packed_ids)
    selected = pl.create_tensor([rows, INDEX_TOPK], dtype=pl.INT32)
    finished = _index_request_run(
        packed_x, packed_payload, packed_scales, packed_requests, packed_lengths, cache, cache_scale, table,
        packed_cos, packed_sin, wq, wscale, wp, packed_ids, packed_counts, selected,
        pl.cast(rows, pl.INT32), gathered, 0, pl.min(request, slots - 1), request_max, -1, 0, pool=pool, c2a=c2a,
    )
    return _restore_index_rows(
        row_map, selected, packed_ids, packed_counts, output, ids, counts, rows, finished,
        publish_pool=not pool and not c2a,
    )


@pl.jit.inline(auto_scope=False)
def _restore_index_rows(
    row_map: pl.Tensor, selected: pl.Tensor, selected_ids: pl.Tensor, selected_counts: pl.Tensor,
    output: pl.Tensor, ids: pl.Tensor, counts: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID], publish_pool: pl.constexpr,
):
    """Scatter physical indices and published candidate rows to their packed-batch positions."""
    capacity = pl.tensor.dim(ids, 1)
    workers = pl.min(48, rows)
    with pl.spmd(workers, name_hint="prefill_index_request_scatter", deps=[ready]) as scattered:
        for row in pl.range(pl.tile.get_block_idx(), rows, workers):
            dest = pl.read(row_map, [row])
            pl.store(pl.load(selected, [row, 0], [1, INDEX_TOPK]), [dest, 0], output)
            if publish_pool:
                block_ids = pl.load(selected_ids, [row, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, capacity])
                pl.store(block_ids, [dest, 0], ids)
    if publish_pool:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_index_request_counts", deps=[scattered]) as published:
            for row in pl.range(rows):
                dest = pl.read(row_map, [row])
                pl.write(counts, [dest], pl.read(selected_counts, [row]))
        scattered = published
    return scattered


@pl.jit.inline(auto_scope=False)
def _packed_pages_present(table: pl.Tensor, pages: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX],
                          ready: pl.Scalar[pl.TASK_ID], slots: pl.Scalar[pl.INDEX]):
    visible = width // 128
    panels = (visible + 255) // 256
    work = slots * panels
    flags = pl.create_tensor([work, 8], dtype=pl.INT32)
    workers = pl.min(work, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_verify_pages", deps=[ready]):
        for item in pl.range(pl.tile.get_block_idx(), work, workers):
            page = item % panels * 256
            raw = pl.load(table, [item // panels, page], [1, 256], valid_shape=[1, pl.min(256, visible - page)])
            safe = pl.tile.fillpad(raw, pad_value=pl.PadValue.zero)
            safe = pl.set_validshape(safe, 1, 256)
            clipped = pl.minimum(pl.maximum(safe, 0), pl.cast(pages - 1, pl.INT32))
            diff = pl.abs(pl.sub(pl.cast(safe, pl.FP32), pl.cast(clipped, pl.FP32)))
            maxima = pl.col_max(pl.reshape(diff, [32, 8]))
            maximum = pl.cast(0, pl.INT32)
            for lane in pl.unroll(8):
                maximum = pl.max(maximum, pl.cast(pl.tile.read(maxima, [0, lane]), pl.INT32))
            record = pl.tile.full([1, 8], dtype=pl.INT32, value=0)
            pl.tile.write(record, [0, 0], maximum)
            pl.store(record, [item, 0], flags)
    present = True
    for item in pl.range(work):
        if pl.read(flags, [item, 0]) != 0:
            present = False
    return present


@pl.jit.inline(auto_scope=False)
def _ragged_index_pages(table: pl.Tensor, requests: pl.Tensor, lengths: pl.Tensor, pages: pl.Scalar[pl.INDEX],
                        slots: pl.Scalar[pl.INDEX], run: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX],
                        ready: pl.Scalar[pl.TASK_ID]):
    """Build the live page table for equal-sized packed runs, in their original slot order."""
    logical_pages = width // 128
    columns = (logical_pages + 15) // 16 * 16
    packed = pl.create_tensor([slots, columns], dtype=pl.INT32)
    flags = pl.create_tensor([slots, 16], dtype=pl.INT32)
    lens = pl.reshape(lengths, [1, pl.tensor.dim(lengths, 0)])
    workers = pl.min(slots, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_live_pages", deps=[ready]) as prepared:
        unused = pl.tile.full([1, 256], pl.INT32, 2147483647)
        for group in pl.range(pl.tile.get_block_idx(), slots, workers):
            owner = pl.read(requests, [group * run])
            peak = pl.cast(0, pl.INT32)
            for row in pl.range(0, run, 256):
                raw_lengths = pl.load(lens, [0, group * run + row], [1, 256], valid_shape=[1, pl.min(256, run - row)])
                live = pl.tile.fillpad(raw_lengths, pad_value=pl.PadValue.zero)
                maxima = pl.col_max(pl.reshape(pl.cast(live, pl.FP32), [32, 8]))
                for i in pl.unroll(8):
                    peak = pl.max(peak, pl.cast(pl.tile.read(maxima, [0, i]), pl.INT32))
            count = pl.min(logical_pages, (pl.cast(peak, pl.INDEX) + 127) // 128)
            bad = pl.cast(0, pl.INT32)
            for first in pl.range(0, columns, 256):
                if first < count:
                    raw_pages = pl.load(table, [owner, first], [1, 256], valid_shape=[1, pl.min(256, count - first)])
                    safe = pl.set_validshape(pl.tile.fillpad(raw_pages, pad_value=pl.PadValue.zero), 1, 256)
                    bounded = pl.minimum(pl.maximum(safe, 0), pl.cast(pages - 1, pl.INT32))
                    errors = pl.minimum(pl.abs(pl.sub(pl.cast(safe, pl.FP32), pl.cast(bounded, pl.FP32))), 1.0)
                    errors_by_lane = pl.col_max(pl.reshape(errors, [32, 8]))
                    for i in pl.unroll(8):
                        bad = pl.max(bad, pl.cast(pl.tile.read(errors_by_lane, [0, i]), pl.INT32))
                    mapped = pl.set_validshape(pl.tile.fillpad(raw_pages, pad_value=pl.PadValue.max), 1, 256)
                    # The scorer reads two pages per panel. Give an odd tail a safe second page.
                    if count % 2 != 0 and count < first + 256:
                        pl.tile.write(mapped, [0, count - first], pl.cast(0, pl.INT32))
                    pl.store(pl.set_validshape(mapped, 1, pl.min(256, columns - first)), [owner, first], packed)
                else:
                    pl.store(pl.set_validshape(unused, 1, pl.min(256, columns - first)), [owner, first], packed)
            record = pl.tile.full([1, 16], pl.INT32, 0)
            pl.tile.write(record, [0, 0], bad)
            pl.store(record, [group, 0], flags)
    present = True
    for group in pl.range(slots):
        if pl.read(flags, [group, 0]) != 0:
            present = False
    return packed, present, prepared


@pl.jit.inline(auto_scope=False)
def _decode_request_band(cache: pl.Tensor, cache_scale: pl.Tensor, table: pl.Tensor, keys: pl.Tensor,
                         first: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID],
                         crop_pages: pl.constexpr = False):
    cache_rows = pl.tensor.dim(cache, 0) * 128
    packed = pl.reshape(cache, [cache_rows, IDX_PACKED])
    scales = pl.reshape(cache_scale, [1, cache_rows * IDX_SCALES])
    work = pl.tensor.dim(keys, 0) // 128
    workers = pl.min(work, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_decode_request_band", deps=[ready]) as decoded:
        pairs = _index_fp4_pairs()
        for part in pl.range(pl.tile.get_block_idx(), work, workers):
            row = part * 128
            owner = row // width
            logical = first + row % width
            page = pl.min(logical // 128, pl.tensor.dim(table, 1) - 1)
            physical = pl.read(table, [owner, page])
            if not crop_pages or physical < pl.tensor.dim(cache, 0):
                safe_page = pl.min(pl.max(physical, 0), pl.tensor.dim(cache, 0) - 1)
                for half in pl.unroll(2):
                    values = _decode_index_tile(packed, scales, safe_page * 128 + half * 64, pairs, tile_rows=64)
                    pl.store(values, [row + half * 64, 0], keys)
    return decoded


@pl.jit.inline(auto_scope=False)
def _mask_missing_score_pages(
    scores: pl.Tensor,
    table: pl.Tensor,
    owners: pl.Tensor,
    cache_pages: pl.Scalar[pl.INDEX],
    row_begin: pl.Scalar[pl.INDEX],
    rows_per_slot: pl.Scalar[pl.INDEX],
    key_begin: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    permuted_runs: pl.constexpr,
):
    """Mask a missing logical page for all its queries before ranking scores or candidate blocks."""
    rows = pl.tensor.dim(scores, 0)
    run = rows_per_slot
    if permuted_runs:
        # The caller proves that each owner has one contiguous, four-row-aligned run.
        # Use the actual owners when a 128-row window crosses a request boundary.
        run = pl.cast(128, pl.INDEX)
    first_slot = row_begin // run
    last_slot = (row_begin + rows - 1) // run
    first_page = key_begin // 128
    page_count = pl.min(pl.tensor.dim(scores, 1) // 128, pl.tensor.dim(table, 1) - first_page)
    work = (last_slot - first_slot + 1) * page_count
    workers = pl.min(work, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_mask_missing_pages", deps=[ready]) as masked:
        floor = pl.tile.full([4, 128], dtype=pl.BF16, value=-1e30)
        for item in pl.range(pl.tile.get_block_idx(), work, workers):
            slot = first_slot + item // page_count
            page = item % page_count
            first_row = pl.max(0, slot * run - row_begin)
            stop = pl.min(rows, (slot + 1) * run - row_begin)
            owner = slot
            mixed = False
            if permuted_runs:
                owner = pl.cast(pl.read(owners, [row_begin + first_row]), pl.INDEX)
                mixed = owner != pl.read(owners, [row_begin + stop - 1])
            if mixed:
                for row in pl.range(first_row, stop, 4):
                    row_owner = pl.read(owners, [row_begin + row])
                    physical = pl.read(table, [row_owner, first_page + page])
                    if physical < 0 or physical >= cache_pages:
                        pl.store(floor, [row, page * 128], scores)
            else:
                physical = pl.read(table, [owner, first_page + page])
                if physical < 0 or physical >= cache_pages:
                    for row in pl.range(first_row, stop, 4):
                        pl.store(floor, [row, page * 128], scores)
    return masked


@pl.jit.inline(auto_scope=False)
def _packed_long_bands(
    x: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wq: pl.Tensor,
    ws: pl.Tensor,
    wp: pl.Tensor,
    ids: pl.Tensor,
    counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    c2a: pl.constexpr,
    slots: pl.Scalar[pl.INDEX],
    variable_band: pl.constexpr = False,
    mask_holes: pl.Scalar[pl.BOOL] = False,
    permuted_runs: pl.constexpr = False,
    crop_pages: pl.constexpr = False,
):
    """Score one logical history band across all aligned request groups before decoding the next."""
    rows = pl.cast(num_tokens, pl.INDEX)
    pages = pl.tensor.dim(cache, 0)
    query = pl.create_tensor([rows, INDEX_QUERY_WIDTH], dtype=pl.BF16)
    weights = pl.create_tensor([rows, INDEX_H], dtype=pl.BF16)
    q_ready, w_ready = prepare_prefill_index_query(
        pl.slice(x, [rows, D], [0, 0]), pl.slice(payload, [rows, Q_LORA], [0, 0]),
        pl.slice(scales, [rows, 1], [0, 0]), wq, ws, wp, pl.slice(cos, [rows, ROPE_DIM // 2], [0, 0]),
        pl.slice(sin, [rows, ROPE_DIM // 2], [0, 0]), query, weights, num_tokens, ready,
        large_batch=True,
    )
    coefficients = pl.create_tensor([rows * INDEX_H, 2 * INDEX_H], dtype=pl.BF16)
    reducer = pl.create_tensor([16, 4 * INDEX_H], dtype=pl.BF16)
    factors = _prepare_band_weights(weights, coefficients, reducer, num_tokens, w_ready, paired=True)
    prepared = pl.system.task_dummy(deps=[q_ready, factors])
    # Four 384-row score buffers let Cube advance while Vector ranks earlier
    # chunks, using the same space as two 768-row buffers. A single small
    # chunk only needs two buffers across successive K bands.
    chunk = pl.min(rows, INDEX_PACKED_BAND_ROWS)
    score_banks = pl.cast(INDEX_PACKED_SCORE_BANKS, pl.INDEX)
    if rows < INDEX_PACKED_CHUNK_ROWS:
        chunk = rows
        score_banks = pl.cast(2, pl.INDEX)
    # Decode the next logical band while Cube consumes the preceding band.
    # Each half is released only after all of its readers have finished.
    band_width = INDEX_BAND_TILE
    if variable_band:
        # Keep the two decoded-key banks within their existing 256 MiB budget.
        band_width = pl.min(INDEX_BAND_TILE, INDEX_REQUEST_TILE * INDEX_BAND_TILE // slots // LEAF * LEAF)
    keys = pl.create_tensor([2 * slots * band_width, INDEX_DIM], dtype=pl.BF16)
    logits = pl.create_tensor([score_banks * chunk, band_width], dtype=pl.BF16)
    state = pl.create_tensor([rows, TOPK_PAIR_WIDTH], dtype=pl.FP32)
    block_cols = 1
    pair_cols = 1
    if not c2a:
        block_cols = CANDIDATE_TOPK_BLOCKS
        pair_cols = CANDIDATE_PAIR_WIDTH
    maxima = pl.create_tensor([score_banks * chunk, block_cols], dtype=pl.FP32)
    pool_state = pl.create_tensor([rows, pair_cols], dtype=pl.FP32)
    banks = pl.array.create(INDEX_PACKED_SCORE_BANKS, pl.TASK_ID)
    score_readers = pl.array.create(INDEX_PACKED_SCORE_BANKS, pl.TASK_ID)
    for bank in pl.unroll(INDEX_PACKED_SCORE_BANKS):
        banks[bank] = prepared
        score_readers[bank] = ready
    # Each query chunk updates disjoint Top-K and candidate rows across successive K bands.
    chunk_count = (rows + chunk - 1) // chunk
    last_rank = pl.array.create(INDEX_MAX_QUERY_CHUNKS, pl.TASK_ID)
    for segment in pl.range(chunk_count):
        last_rank[segment] = ready
    key_done = pl.array.create(2, pl.TASK_ID)
    key_done[0] = ready
    key_done[1] = ready
    capacity = pl.tensor.dim(ids, 1)
    for first in pl.range(0, width, band_width):
        stride = (pl.min(width - first, band_width) + 255) // 256 * 256
        key_bank = first // band_width % 2
        band_keys = pl.slice(keys, [slots * stride, INDEX_DIM], [key_bank * slots * band_width, 0])
        free_keys = key_done[key_bank]
        decoded = _decode_request_band(cache, cache_scale, table, band_keys, first, stride, free_keys, crop_pages)
        for begin in pl.range(0, rows, chunk):
            size = pl.min(chunk, rows - begin)
            live = pl.cast(size, pl.INT32)
            segment = begin // chunk
            # Continue rotating at band boundaries even when the final chunk is short.
            bank = (first // band_width * chunk_count + segment) % score_banks
            prior_rank = last_rank[segment]
            prior = banks[bank]
            entry = pl.system.task_dummy(deps=[decoded, prior])
            band = pl.slice(logits, [size, stride], [bank * chunk, 0])
            owners = pl.slice(requests, [size], [begin])
            visible = pl.slice(lengths, [size], [begin])
            scored = _score_dense_band(
                pl.slice(query, [size, INDEX_QUERY_WIDTH], [begin, 0]),
                pl.slice(coefficients, [size * INDEX_H, 2 * INDEX_H], [begin * INDEX_H, 0]), reducer,
                band_keys, owners, visible, band, live, stride, entry, first, skip_short=c2a, packed=True, paired=True, stagger=True, pool_keys=False,
            )
            score_readers[bank] = scored
            if (variable_band or permuted_runs) and mask_holes:
                scored = _mask_missing_score_pages(
                    band, table, requests, pages, begin, rows // slots, first, scored, permuted_runs=permuted_runs,
                )
            banks[bank] = _update_stream_topk(
                band, visible, pl.slice(state, [size, TOPK_PAIR_WIDTH], [begin, 0]),
                pl.slice(maxima, [size, block_cols], [bank * chunk, 0]),
                pl.slice(pool_state, [size, pair_cols], [begin, 0]), pl.slice(ids, [size, capacity], [begin, 0]),
                owners, table, pl.slice(output, [size, INDEX_TOPK], [begin, 0]), live, first, width,
                pages, first + band_width >= width, scored, prior_rank,
                c2a=c2a, collect=not c2a, bf_scores=True, variable_band=variable_band, finish_visible=crop_pages,
            )
            ranked = banks[bank]
            last_rank[segment] = ranked
        # Ranking reads logits only. The next decode can recycle keys after their last scorer.
        reader0 = score_readers[0]
        reader1 = score_readers[1]
        reader2 = score_readers[2]
        reader3 = score_readers[3]
        key_done[key_bank] = pl.system.task_dummy(deps=[reader0, reader1, reader2, reader3])
    rank0 = banks[0]
    rank1 = banks[1]
    rank2 = banks[2]
    rank3 = banks[3]
    complete = pl.system.task_dummy(deps=[rank0, rank1, rank2, rank3])
    selected = complete
    if not c2a:
        selected = _publish_pool_counts(lengths, counts, rows, num_tokens, width, capacity, complete)
    return selected


@pl.jit.inline(auto_scope=False)
def _prepare_packed_index_suffixes(
    x: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wq: pl.Tensor,
    ws: pl.Tensor,
    wp: pl.Tensor,
    query: pl.Tensor,
    weights: pl.Tensor,
    suffix: pl.Scalar[pl.INDEX],
    prefix: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Batch the score-bearing rows of all requests into one projection."""
    rows = pl.tensor.dim(query, 0)
    latent = pl.create_tensor([rows, Q_LORA], dtype=pl.INT8)
    factors = pl.create_tensor([rows, 1], dtype=pl.FP32)
    cosine = pl.create_tensor([rows, ROPE_DIM // 2], dtype=pl.FP32)
    sine = pl.create_tensor([rows, ROPE_DIM // 2], dtype=pl.FP32)
    source_scales = pl.reshape(scales, [1, pl.tensor.dim(scales, 0)])
    target_scales = pl.reshape(factors, [1, rows])
    # The request summary certifies whole 256-row tiles. Transfers of 16 rows
    # never straddle a request and own a complete cache line of activation scales.
    groups = rows // 16
    workers = pl.min(groups, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_suffix_inputs", deps=[ready]) as packed:
        for group in pl.range(pl.tile.get_block_idx(), groups, workers):
            dest = group * 16
            source = dest + (dest // suffix + 1) * prefix
            pl.store(pl.load(payload, [source, 0], [16, Q_LORA]), [dest, 0], latent)
            pl.store(pl.load(source_scales, [0, source], [1, 16]), [0, dest], target_scales)
            pl.store(pl.load(cos, [source, 0], [16, ROPE_DIM // 2]), [dest, 0], cosine)
            pl.store(pl.load(sin, [source, 0], [16, ROPE_DIM // 2]), [dest, 0], sine)
    live = pl.cast(rows, pl.INT32)
    q_ready = _project_index_query(latent, factors, wq, ws, cosine, sine, query, live, packed, large_batch=True)
    # Read hidden rows directly in the existing head-weight pack, independently of query prep.
    w_ready = _project_index_weights_cube(
        x, wp, weights, live, ready, compact=True, suffix=suffix, prefix=prefix,
    )
    return q_ready, w_ready


@pl.jit.inline(auto_scope=False)
def _packed_dense_waves(
    x: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wq: pl.Tensor,
    ws: pl.Tensor,
    wp: pl.Tensor,
    ids: pl.Tensor,
    counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    c2a: pl.constexpr,
    slots: pl.Scalar[pl.INDEX],
    compact: pl.constexpr,
    direct_prefix: pl.Scalar[pl.INDEX],
):
    """Use distinct banks so one query tile can rank while Cube scores the next."""
    rows = pl.cast(num_tokens, pl.INDEX)
    pool_ready = pl.array.create(1, pl.TASK_ID)
    pool_ready[0] = ready
    if not c2a:
        pool_ready[0] = _publish_all_candidate_blocks(lengths, ids, counts, num_tokens, width, ready, 0)
    stride = (width + 255) // 256 * 256
    pages = pl.tensor.dim(cache, 0)
    keys = pl.create_tensor([slots * stride, INDEX_DIM], dtype=pl.BF16)
    decoded = _decode_index_pages(cache, cache_scale, table, keys, 0, ready, 1, 0, packed_pages=True, packed_slots=slots)
    ranked_rows = rows
    suffix = rows
    direct_ready = pl.array.create(1, pl.TASK_ID)
    direct_ready[0] = ready
    if compact:
        run_rows = rows // slots
        suffix = run_rows - direct_prefix
        ranked_rows = slots * suffix
        workers = pl.min(slots * direct_prefix, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_index_direct_prefix", deps=[ready]) as copied:
            for pos in pl.range(pl.tile.get_block_idx(), slots * direct_prefix, workers):
                row = pos // direct_prefix * run_rows + pos % direct_prefix
                length = pl.cast(pl.max(0, pl.read(lengths, [row])), pl.INDEX)
                _store_short_index_row(table, output, row, pl.read(requests, [row]), length, pages)
        direct_ready[0] = copied
    query = pl.create_tensor([ranked_rows, INDEX_QUERY_WIDTH], dtype=pl.BF16)
    weights = pl.create_tensor([ranked_rows, INDEX_H], dtype=pl.BF16)
    if compact:
        queries_ready, weights_ready = _prepare_packed_index_suffixes(
            x, payload, scales, cos, sin, wq, ws, wp, query, weights, suffix, direct_prefix, ready,
        )
    else:
        queries_ready, weights_ready = prepare_prefill_index_query(
            pl.slice(x, [ranked_rows, D], [0, 0]), pl.slice(payload, [ranked_rows, Q_LORA], [0, 0]),
            pl.slice(scales, [ranked_rows, 1], [0, 0]), wq, ws, wp,
            pl.slice(cos, [ranked_rows, ROPE_DIM // 2], [0, 0]), pl.slice(sin, [ranked_rows, ROPE_DIM // 2], [0, 0]),
            query, weights, num_tokens, ready,
            large_batch=True,
        )
    coefficients = pl.create_tensor([ranked_rows * INDEX_H, 2 * INDEX_H], dtype=pl.BF16)
    reducer = pl.create_tensor([16, 4 * INDEX_H], dtype=pl.BF16)
    factors_ready = _prepare_band_weights(weights, coefficients, reducer, pl.cast(ranked_rows, pl.INT32), weights_ready, paired=True)
    prepared = pl.system.task_dummy(deps=[queries_ready, factors_ready, decoded])
    chunk = pl.min(ranked_rows, INDEX_PACKED_CHUNK_ROWS)
    if compact:
        # A score tile writes contiguous physical rows within a single request suffix.
        chunk = pl.min(suffix, INDEX_PACKED_CHUNK_ROWS)
        if suffix % chunk != 0:
            chunk = pl.cast(256, pl.INDEX)
            if suffix % 512 == 0:
                chunk = pl.cast(512, pl.INDEX)
    scores = pl.create_tensor([2 * chunk, stride], dtype=pl.BF16)
    banks = pl.array.create(2, pl.TASK_ID)
    banks[0] = prepared
    banks[1] = prepared
    for begin in pl.range(0, ranked_rows, chunk):
        source = begin
        if compact:
            source = begin + (begin // suffix + 1) * direct_prefix
        size = pl.min(chunk, ranked_rows - begin)
        live = pl.cast(size, pl.INT32)
        bank = begin // chunk % 2
        prior = banks[bank]
        owners = pl.slice(requests, [size], [source])
        visible = pl.slice(lengths, [size], [source])
        logits = pl.slice(scores, [size, stride], [bank * chunk, 0])
        scored = _score_dense_band(
            pl.slice(query, [size, INDEX_QUERY_WIDTH], [begin, 0]),
            pl.slice(coefficients, [size * INDEX_H, 2 * INDEX_H], [begin * INDEX_H, 0]),
            reducer, keys, owners, visible, logits, live, stride, prior, 0, skip_short=True, packed=True, paired=True, stagger=True, pool_keys=False,
        )
        banks[bank] = _select_paged_topk(
            scores, bank * chunk, lengths, source, requests, source, table, ids, source, counts, source, pages,
            output, source, live, scored, pool=False, c2a=c2a, direct_short=True, bf_scores=True,
            pool_page_limit=2 * TOPK_ORDER_WIDTH // 128, pool_pairs=False,
        )
    left = banks[0]
    right = banks[1]
    published = pool_ready[0]
    done = pl.system.task_dummy(deps=[left, right, published])
    if compact:
        prefix_ready = direct_ready[0]
        done = pl.system.task_dummy(deps=[done, prefix_ready])
    return done


@pl.jit.inline(auto_scope=False)
def _packed_index_queries(
    x: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wq: pl.Tensor,
    ws: pl.Tensor,
    wp: pl.Tensor,
    ids: pl.Tensor,
    counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    c2a: pl.constexpr,
    cube: pl.constexpr,
    score_type: pl.constexpr,
):
    """Share query projection and score launches across aligned short-history requests."""
    count = pl.cast(num_tokens, pl.INDEX)
    slots = pl.tensor.dim(table, 0)
    pages = pl.tensor.dim(cache, 0)
    done = pl.array.create(1, pl.TASK_ID)
    done[0] = ready
    if width <= INDEX_TOPK:
        workers = pl.min(num_tokens, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_index_packed_short", deps=[ready]) as copied:
            for token in pl.range(pl.tile.get_block_idx(), num_tokens, workers):
                slot = pl.read(requests, [token])
                length = pl.min(width, pl.max(0, pl.read(lengths, [token])))
                _store_short_index_row(table, output, token, slot, length, pages)
        done[0] = copied
    else:
        # Each request starts on a two-page boundary for the shared 256-key tile.
        stride = (width + 255) // 256 * 256
        keys = pl.create_tensor([slots * stride, INDEX_DIM], dtype=pl.BF16)
        decoded = _decode_index_pages(cache, cache_scale, table, keys, 0, ready, 1, 0, packed_pages=True, packed_slots=slots)
        score_width = width
        score_bytes = 4
        if cube:
            score_width = stride
            score_bytes = 2
        chunk = pl.min(count, INDEX_MAX_LOGITS_BYTES // (score_width * score_bytes) // INDEX_SCORE_SHARED_QUERIES * INDEX_SCORE_SHARED_QUERIES)
        scores = pl.create_tensor([chunk, score_width], dtype=score_type)
        query = pl.create_tensor([chunk, INDEX_QUERY_WIDTH], dtype=pl.BF16)
        weights = pl.create_tensor([chunk, INDEX_H], dtype=pl.BF16)
        for begin in pl.range(0, count, chunk):
            rows = pl.min(chunk, count - begin)
            live = pl.cast(rows, pl.INT32)
            current = done[0]
            q = pl.slice(query, [rows, INDEX_QUERY_WIDTH], [0, 0])
            w = pl.slice(weights, [rows, INDEX_H], [0, 0])
            q_ready, w_ready = prepare_prefill_index_query(
                pl.slice(x, [rows, D], [begin, 0]), pl.slice(payload, [rows, Q_LORA], [begin, 0]),
                pl.slice(scales, [rows, 1], [begin, 0]), wq, ws, wp,
                pl.slice(cos, [rows, ROPE_DIM // 2], [begin, 0]), pl.slice(sin, [rows, ROPE_DIM // 2], [begin, 0]),
                q, w, live, current, large_batch=False,
            )
            prepared = pl.system.task_dummy(deps=[q_ready, w_ready, decoded])
            owners = pl.slice(requests, [rows], [begin])
            visible = pl.slice(lengths, [rows], [begin])
            logits = pl.slice(scores, [rows, score_width], [0, 0])
            if cube:
                coefficients = pl.create_tensor([rows * INDEX_H, 2 * INDEX_H], dtype=pl.BF16)
                reducer = pl.create_tensor([16, 4 * INDEX_H], dtype=pl.BF16)
                factors_ready = _prepare_band_weights(w, coefficients, reducer, live, prepared, paired=True)
                scored = _score_dense_band(q, coefficients, reducer, keys, owners, visible, logits, live, stride,
                                           factors_ready, 0, skip_short=True, packed=True, paired=True, stagger=False, pool_keys=False)
            else:
                scored = _prefill_index_scores(
                    q, w, keys, table, owners, visible, logits, logits, live, prepared, tile_n=256,
                    query_tile=INDEX_SCORE_SHARED_QUERIES, skip_short=True, head_rows=INDEX_SCORE_QUERY_TILE * INDEX_H,
                    materialize_padding=False, ordered_keys=True, physical_pages=pages, key_begin=0, compact=False,
                    collect_blocks=False, packed_pages=True,
                )
            selected = _select_paged_topk(
                scores, 0, lengths, begin, requests, begin, table, ids, begin, counts, begin, pages,
                output, begin, live, scored, pool=False, c2a=c2a, direct_short=True, bf_scores=cube,
                pool_page_limit=2 * TOPK_ORDER_WIDTH // 128, pool_pairs=False,
            )
            done[0] = selected
    if not c2a:
        published = _publish_all_candidate_blocks(lengths, ids, counts, num_tokens, width, ready, 0)
        selected_rows = done[0]
        done[0] = pl.system.task_dummy(deps=[selected_rows, published])
    return done[0]


@pl.jit.inline(auto_scope=False)
def _summarize_request_tiles(
    requests: pl.Tensor,
    lengths: pl.Tensor,
    counts: pl.Tensor,
    tiles: pl.Scalar[pl.INDEX],
    capacity: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    pool: pl.constexpr,
):
    """Publish each uniform tile's owner, peak history and candidate workload."""
    # Only full, active request tiles reach this path. Keep that extent dynamic
    # when compiling small-capacity graphs where the branch is unreachable.
    rows = tiles * 256
    row_ids = pl.reshape(pl.slice(requests, [rows], [0]), [1, rows])
    row_lengths = pl.reshape(pl.slice(lengths, [rows], [0]), [1, rows])
    if pool:
        row_counts = pl.reshape(pl.slice(counts, [rows], [0]), [1, rows])
    summary = pl.create_tensor([tiles, 16], dtype=pl.INT32)
    workers = pl.min(tiles, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_request_tiles", deps=[ready]):
        zeros = pl.tile.full([1, 256], pl.FP32, 0.0)
        for tile in pl.range(pl.tile.get_block_idx(), tiles, workers):
            owners = pl.load(row_ids, [0, tile * 256], [1, 256])
            owner = pl.tile.read(owners, [0, 0])
            equal = pl.tile.cmps(pl.cast(owners, pl.FP32), pl.cast(owner, pl.FP32), cmp_type=0)
            bad = pl.tile.select(equal, zeros, 1.0)
            mismatches = pl.col_max(pl.reshape(bad, [32, 8]))
            raw = pl.cast(pl.load(row_lengths, [0, tile * 256], [1, 256]), pl.FP32)
            peaks = pl.col_max(pl.reshape(raw, [32, 8]))
            mismatch = pl.cast(0, pl.INT32)
            peak = pl.cast(0, pl.INT32)
            for lane in pl.unroll(8):
                mismatch = pl.max(mismatch, pl.cast(pl.tile.read(mismatches, [0, lane]), pl.INT32))
                peak = pl.max(peak, pl.cast(pl.tile.read(peaks, [0, lane]), pl.INT32))
            record = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
            if mismatch != 0:
                owner = pl.cast(-1, pl.INT32)
            pl.tile.write(record, [0, 0], owner)
            pl.tile.write(record, [0, 1], peak)
            if pool:
                raw_counts = pl.load(row_counts, [0, tile * 256], [1, 256])
                bounded = pl.minimum(pl.maximum(raw_counts, 0), pl.cast(capacity, pl.INT32))
                values = pl.reshape(pl.cast(bounded, pl.FP32), [32, 8])
                # Even a whole tile of full 2048-block pools sums exactly in FP32.
                sums = pl.col_sum(values)
                largest = pl.col_max(values)
                total = pl.cast(0, pl.INT32)
                maximum = pl.cast(0, pl.INT32)
                for lane in pl.unroll(8):
                    total = total + pl.cast(pl.tile.read(sums, [0, lane]), pl.INT32)
                    maximum = pl.max(maximum, pl.cast(pl.tile.read(largest, [0, lane]), pl.INT32))
                pl.tile.write(record, [0, 2], maximum)
                pl.tile.write(record, [0, 3], total)
            pl.store(record, [tile, 0], summary)
    return summary


@pl.jit.inline(auto_scope=False)
def _index_request_groups(
    x: pl.Tensor,
    latent_payload: pl.Tensor,
    latent_scales: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    query_weight: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    query_weight_scale: pl.Tensor,
    weight_projection: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    pool: pl.constexpr,
    c2a: pl.constexpr,
    contiguous_requests: pl.constexpr = False,
    max_tokens: pl.constexpr = 0,
):
    """Group packed queries by request and its maximum visible compressed history."""
    done = pl.array.create(1, pl.TASK_ID)
    done[0] = ready
    if not pool and not c2a:
        if num_tokens < pl.tensor.dim(x, 0):
            done[0] = clear_inactive_index_pool(pool_ids, pool_counts, num_tokens, ready)
    slots = pl.tensor.dim(table, 0)
    for base in pl.range(0, slots, INDEX_REQUEST_TILE):
        group_slots = pl.min(INDEX_REQUEST_TILE, slots - base)
        # Collect invalid requests with the final real slots in the same token scan.
        if slots > 1 and slots - base <= INDEX_REQUEST_TILE:
            group_slots = group_slots + 1
        sizes = pl.array.create(INDEX_REQUEST_TILE + 1, pl.INT32)
        starts = pl.array.create(INDEX_REQUEST_TILE + 1, pl.INT32)
        ends = pl.array.create(INDEX_REQUEST_TILE + 1, pl.INT32)
        maxima = pl.array.create(INDEX_REQUEST_TILE + 1, pl.INT32)
        pool_maxima = pl.array.create(INDEX_REQUEST_TILE + 1, pl.INT32)
        pool_totals = pl.array.create(INDEX_REQUEST_TILE + 1, pl.INT32)
        for lane in pl.range(group_slots):
            sizes[lane] = 0
            starts[lane] = num_tokens
            ends[lane] = 0
            maxima[lane] = 0
            if pool:
                pool_maxima[lane] = -1
                pool_totals[lane] = 0
        buckets = pl.cast(1, pl.INDEX)
        pipeline_requests = False
        if slots == 1:
            sizes[0] = num_tokens
            starts[0] = 0
            ends[0] = num_tokens
        else:
            buckets = pl.cast(3, pl.INDEX)
            scan_rows = pl.cast(num_tokens, pl.INDEX)
            direct_prefix = pl.cast(0, pl.INDEX)
            if slots <= INDEX_REQUEST_TILE and num_tokens >= 256 and num_tokens % 256 == 0:
                tiles = pl.cast(num_tokens // 256, pl.INDEX)
                per_slot = pl.max(1, tiles // slots)
                summary = _summarize_request_tiles(request_ids, lengths, pool_counts, tiles, pl.tensor.dim(pool_ids, 1), ready, pool)
                rectangular = tiles % slots == 0
                uniform_tiles = True
                first_long = pl.array.create(1, pl.INDEX)
                first_long[0] = per_slot
                for tile in pl.range(tiles):
                    tile_peak = pl.read(summary, [tile, 1])
                    owner = pl.read(summary, [tile, 0])
                    if owner < 0 or owner >= slots:
                        uniform_tiles = False
                    if owner != tile // per_slot or tile_peak > TOPK_CACHED_PAGES * 128:
                        rectangular = False
                    if tile_peak > INDEX_TOPK:
                        first_long[0] = pl.min(first_long[0], tile % per_slot)
                if uniform_tiles:
                    # Includes a DP advancing one late slot, permuted runs and
                    # repeated owners. A mixed tile retains the scalar fallback.
                    for tile in pl.range(tiles):
                        owner = pl.read(summary, [tile, 0])
                        sizes[owner] = sizes[owner] + 256
                        starts[owner] = pl.cast(pl.min(starts[owner], tile * 256), pl.INT32)
                        ends[owner] = pl.cast((tile + 1) * 256, pl.INT32)
                        maxima[owner] = pl.max(maxima[owner], pl.read(summary, [tile, 1]))
                        if pool:
                            pool_maxima[owner] = pl.max(pool_maxima[owner], pl.read(summary, [tile, 2]))
                            pool_totals[owner] = pool_totals[owner] + pl.read(summary, [tile, 3])
                    scan_rows = pl.cast(0, pl.INDEX)
                if rectangular:
                    span = pl.cast(per_slot * 256, pl.INT32)
                    # Two disjoint candidate consumers may overlap decode and ranking.
                    # Bound the two resident decoded caches to 64 MiB in total.
                    if pool and slots >= 2 and span <= 512 and pl.tensor.dim(table, 1) <= 1024:
                        pipeline_requests = True
                    for slot in pl.range(slots):
                        if pool and pipeline_requests:
                            capacity = pl.tensor.dim(pool_ids, 1)
                            row = slot * span
                            # Random full pools over a large history saturate the gather
                            # path on one request. Page locality is only a scheduling hint.
                            if (capacity > 1 and maxima[slot] > 4 * capacity * CANDIDATE_BLOCK_SIZE
                                    and pl.read(pool_counts, [row]) == capacity
                                    and pl.read(pool_counts, [row + 1]) == capacity):
                                middle = capacity // 2
                                late = capacity - 2
                                if (pl.read(pool_ids, [row, middle]) // 16 != pl.read(pool_ids, [row + 1, middle]) // 16
                                        and pl.read(pool_ids, [row, late]) // 16 != pl.read(pool_ids, [row + 1, late]) // 16):
                                    pipeline_requests = False
                    # Every row in each skipped tile fits in Top-K, including nonmonotonic histories.
                    prefix_tiles = first_long[0]
                    if prefix_tiles < per_slot and prefix_tiles * 4 >= per_slot:
                        direct_prefix = prefix_tiles * 256
            for token in pl.range(scan_rows):
                request_id = pl.read(request_ids, [token])
                if request_id < 0 or request_id >= slots:
                    request_id = pl.cast(slots, pl.INT32)
                lane = request_id - base
                if lane >= 0 and lane < group_slots:
                    sizes[lane] = sizes[lane] + 1
                    starts[lane] = pl.cast(pl.min(starts[lane], token), pl.INT32)
                    ends[lane] = pl.cast(token + 1, pl.INT32)
                    maxima[lane] = pl.cast(pl.max(maxima[lane], pl.read(lengths, [token])), pl.INT32)
            if not pool and slots <= INDEX_REQUEST_TILE and num_tokens >= 128:
                peak = pl.cast(0, pl.INDEX)
                lowest_peak = pl.tensor.dim(table, 1) * 128
                aligned = sizes[slots] == 0
                resident_slots = pl.cast(1, pl.INDEX)
                first_live_slot = pl.cast(slots, pl.INDEX)
                for lane in pl.range(slots):
                    if sizes[lane] > 0:
                        first_live_slot = pl.min(first_live_slot, lane)
                        resident_slots = lane + 1
                        peak = pl.max(peak, maxima[lane])
                        lowest_peak = pl.min(lowest_peak, maxima[lane])
                        if starts[lane] % INDEX_SCORE_SHARED_QUERIES != 0 or sizes[lane] % INDEX_SCORE_SHARED_QUERIES != 0 or ends[lane] - starts[lane] != sizes[lane]:
                            aligned = False
                width = pl.max(128, pl.min(pl.tensor.dim(table, 1) * 128, (peak + 127) // 128 * 128))
                # The prefix keeps request IDs intact and excludes empty tail slots from page checks and resident keys.
                # The aligned resident graph decodes at most 32 requests x 16K keys (128 MiB).
                # Reuse all projected queries when that window still fits in one exact score band.
                fits = width <= TOPK_ORDER_WIDTH and (slots * width <= 262144 or num_tokens <= INDEX_RESIDENT_QUERY_ROWS)
                if not c2a:
                    fits = fits and width <= pl.tensor.dim(pool_ids, 1) * CANDIDATE_BLOCK_SIZE
                long_batch = (aligned and width > INDEX_STREAM_KEYS and width <= TOPK_CACHED_PAGES * 128
                              and lowest_peak * 2 >= peak and num_tokens <= INDEX_RESIDENT_QUERY_ROWS)
                masks_needed = False
                if long_batch and first_live_slot > 0 and resident_slots == first_live_slot + 1:
                    # A DP may advance a whole chunk in a later slot while earlier requests
                    # are idle. Decode and score only the active request's logical pages.
                    local_owners = pl.create_tensor([num_tokens], dtype=pl.INT32)
                    local_table = pl.create_tensor([1, width // 128], dtype=pl.INT32)
                    source = done[0]
                    mapped = _copy_active_index_table(request_ids, table, local_owners, local_table, first_live_slot, source)
                    present = _packed_pages_present(local_table, pl.tensor.dim(cache, 0), width, mapped, 1)
                    done[0] = _packed_long_bands(
                        x, latent_payload, latent_scales, local_owners, lengths, cache, cache_scale, local_table, cos, sin,
                        query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts, output,
                        num_tokens, width, mapped, c2a=c2a, slots=1, variable_band=True,
                        mask_holes=not present, permuted_runs=False, crop_pages=False,
                    )
                    buckets = pl.cast(0, pl.INDEX)
                    long_batch = False
                if long_batch:
                    long_batch = _packed_pages_present(table, pl.tensor.dim(cache, 0), width, ready, resident_slots)
                    if c2a and not long_batch:
                        masks_needed = True
                        long_batch = True
                if long_batch:
                    packed_entry = done[0]
                    done[0] = _packed_long_bands(
                        x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, table, cos, sin,
                        query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts, output,
                        num_tokens, width, packed_entry, c2a=c2a, slots=resident_slots, variable_band=False,
                        mask_holes=masks_needed, permuted_runs=c2a, crop_pages=False,
                    )
                    buckets = pl.cast(0, pl.INDEX)
                elif (aligned and width > INDEX_STREAM_KEYS and width <= TOPK_CACHED_PAGES * 128
                      and lowest_peak * 2 < peak and num_tokens <= INDEX_RESIDENT_QUERY_ROWS):
                    equal_runs = True
                    for lane in pl.range(resident_slots):
                        if sizes[lane] * resident_slots != num_tokens:
                            equal_runs = False
                    if equal_runs:
                        entry = done[0]
                        live_table, present, planned = _ragged_index_pages(
                            table, request_ids, lengths, pl.tensor.dim(cache, 0), resident_slots,
                            pl.cast(num_tokens // resident_slots, pl.INDEX), width, entry,
                        )
                        if present:
                            done[0] = _packed_long_bands(
                                x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, live_table,
                                cos, sin, query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts,
                                output, num_tokens, width, planned, c2a=c2a, slots=resident_slots,
                                variable_band=False, mask_holes=False, permuted_runs=False, crop_pages=True,
                            )
                            buckets = pl.cast(0, pl.INDEX)
                elif aligned and fits and (width <= INDEX_TOPK or lowest_peak * 2 >= peak):
                    packed_entry = done[0]
                    clean = width > INDEX_TOPK
                    if clean:
                        clean = _packed_pages_present(table, pl.tensor.dim(cache, 0), width, ready, resident_slots)
                    if clean and num_tokens <= INDEX_RESIDENT_QUERY_ROWS:
                        if direct_prefix > 0 and width <= LEAF:
                            done[0] = _packed_dense_waves(
                                x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, table, cos, sin,
                                query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts, output,
                                num_tokens, width, packed_entry, c2a=c2a, slots=resident_slots, compact=True, direct_prefix=direct_prefix,
                            )
                        else:
                            done[0] = _packed_dense_waves(
                                x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, table, cos, sin,
                                query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts, output,
                                num_tokens, width, packed_entry, c2a=c2a, slots=resident_slots, compact=False, direct_prefix=0,
                            )
                    elif clean and (max_tokens == 0 or max_tokens > INDEX_RESIDENT_QUERY_ROWS):
                        done[0] = _packed_index_queries(
                            x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, table, cos, sin,
                            query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts, output,
                            num_tokens, width, packed_entry, c2a=c2a, cube=True, score_type=pl.BF16,
                        )
                    else:
                        done[0] = _packed_index_queries(
                            x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, table, cos, sin,
                            query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts, output,
                            num_tokens, width, packed_entry, c2a=c2a, cube=False, score_type=pl.FP32,
                        )
                    buckets = pl.cast(0, pl.INDEX)
        outstanding = pl.array.create(2, pl.TASK_ID)
        outstanding[0] = done[0]
        outstanding[1] = done[0]
        for bucket in pl.range(buckets):
            for lane in pl.range(group_slots):
                visible = maxima[lane]
                kind = pl.cast(visible > TOPK_ORDER_WIDTH, pl.INT32) + pl.cast(visible > INDEX_STREAM_KEYS, pl.INT32)
                if sizes[lane] > 0 and kind == bucket:
                    with pl.scope():
                        rows = pl.cast(sizes[lane], pl.INDEX)
                        first = pl.cast(starts[lane], pl.INDEX)
                        end = pl.cast(ends[lane], pl.INDEX)
                        request = base + lane
                        entry = done[0]
                        if pipeline_requests:
                            entry = outstanding[lane % 2]
                        safe_request = pl.min(request, slots - 1)
                        count = pl.cast(rows, pl.INT32)
                        if contiguous_requests or end - first == rows:
                            maximum_blocks = pl.cast(-1, pl.INT32)
                            total_blocks = pl.cast(0, pl.INT32)
                            if pool:
                                maximum_blocks = pool_maxima[lane]
                                total_blocks = pool_totals[lane]
                            done[0] = _index_request_run(
                                x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, table,
                                cos, sin, query_weight, query_weight_scale, weight_projection,
                                pool_ids, pool_counts, output, count, entry, first, safe_request, visible,
                                maximum_blocks, total_blocks, pool=pool, c2a=c2a,
                            )
                        else:
                            done[0] = _index_fragmented_request(
                                x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, table,
                                cos, sin, query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts,
                                output, rows, first, end, request, slots, visible, entry, pool=pool, c2a=c2a,
                            )
                        if pipeline_requests:
                            outstanding[lane % 2] = done[0]
        if pipeline_requests:
            joined0 = outstanding[0]
            joined1 = outstanding[1]
            done[0] = pl.system.task_dummy(deps=[joined0, joined1])
    return done[0]


@pl.jit.inline(auto_scope=False)
def _active_index_extent(requests: pl.Tensor, lengths: pl.Tensor, rows: pl.Scalar[pl.INT32],
                         slots: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID]):
    """Reduce active rows only. Each tile owns one complete metadata cache line."""
    panels = (rows + 255) // 256
    ids = pl.reshape(requests, [1, pl.tensor.dim(requests, 0)])
    lens = pl.reshape(lengths, [1, pl.tensor.dim(lengths, 0)])
    records = pl.create_tensor([panels, 16], dtype=pl.INT32)
    workers = pl.min(pl.system.available_aiv_count(), panels)
    with pl.spmd(workers, name_hint="prefill_index_active_extent", deps=[ready]):
        for panel in pl.range(pl.tile.get_block_idx(), panels, workers):
            first = panel * 256
            live = pl.min(256, rows - first)
            owners = pl.load(ids, [0, first], [1, 256], valid_shape=[1, live])
            owners = pl.cast(pl.minimum(pl.maximum(owners, -1), pl.cast(slots, pl.INT32)), pl.FP32)
            low_pad = pl.minimum(pl.tile.fillpad(owners, pad_value=pl.PadValue.max), pl.cast(pl.cast(slots, pl.INT32), pl.FP32))
            high_pad = pl.maximum(pl.tile.fillpad(owners, pad_value=pl.PadValue.min), -1.0)
            low_lanes = pl.col_min(pl.reshape(low_pad, [32, 8]))
            high_lanes = pl.col_max(pl.reshape(high_pad, [32, 8]))
            raw = pl.load(lens, [0, first], [1, 256], valid_shape=[1, live])
            peaks = pl.col_max(pl.reshape(pl.cast(pl.tile.fillpad(raw, pad_value=pl.PadValue.zero), pl.FP32), [32, 8]))
            low = pl.cast(slots, pl.INT32)
            high = pl.cast(-1, pl.INT32)
            peak = pl.cast(0, pl.INT32)
            for lane in pl.unroll(8):
                low = pl.min(low, pl.cast(pl.tile.read(low_lanes, [0, lane]), pl.INT32))
                high = pl.max(high, pl.cast(pl.tile.read(high_lanes, [0, lane]), pl.INT32))
                peak = pl.max(peak, pl.cast(pl.tile.read(peaks, [0, lane]), pl.INT32))
            record = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
            pl.tile.write(record, [0, 0], low)
            pl.tile.write(record, [0, 1], high)
            pl.tile.write(record, [0, 2], peak)
            pl.store(record, [panel, 0], records)
    low = pl.cast(slots, pl.INT32)
    high = pl.cast(-1, pl.INT32)
    peak = pl.cast(0, pl.INT32)
    for panel in pl.range(panels):
        low = pl.min(low, pl.read(records, [panel, 0]))
        high = pl.max(high, pl.read(records, [panel, 1]))
        peak = pl.max(peak, pl.read(records, [panel, 2]))
    return low, high, peak


@pl.jit.inline(auto_scope=False)
def _copy_active_index_table(requests: pl.Tensor, table: pl.Tensor, owners: pl.Tensor, pages: pl.Tensor,
                             first_slot: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID]):
    rows = pl.tensor.dim(owners, 0)
    slots = pl.tensor.dim(pages, 0)
    width = pl.tensor.dim(pages, 1)
    panels = (width + 255) // 256
    ids_in = pl.reshape(requests, [1, pl.tensor.dim(requests, 0)])
    ids_out = pl.reshape(owners, [1, rows])
    workers = pl.min(pl.system.available_aiv_count(), pl.max((rows + 255) // 256, slots * panels))
    with pl.spmd(workers, name_hint="prefill_index_active_table", deps=[ready]) as mapped:
        worker = pl.tile.get_block_idx()
        for part in pl.range(worker, (rows + 255) // 256, workers):
            begin = part * 256
            ids = pl.load(ids_in, [0, begin], [1, 256], valid_shape=[1, pl.min(256, rows - begin)])
            pl.store(pl.sub(ids, pl.cast(first_slot, pl.INT32)), [0, begin], ids_out)
        for part in pl.range(worker, slots * panels, workers):
            slot = part // panels
            page = part % panels * 256
            physical = pl.load(table, [first_slot + slot, page], [1, 256], valid_shape=[1, pl.min(256, width - page)])
            pl.store(physical, [slot, page], pages)
    return mapped


@pl.jit.inline(auto_scope=False)
def _regular_index_batch(requests: pl.Tensor, lengths: pl.Tensor, slots: pl.Scalar[pl.INDEX],
                         first: pl.Scalar[pl.INT32], run: pl.Scalar[pl.INDEX],
                         peak: pl.Scalar[pl.INT32], ready: pl.Scalar[pl.TASK_ID]):
    """Prove each query quartet shares its key cache and the histories are comparable."""
    panels = (run + 255) // 256
    work = slots * panels
    ids = pl.reshape(requests, [1, pl.tensor.dim(requests, 0)])
    lens = pl.reshape(lengths, [1, pl.tensor.dim(lengths, 0)])
    flags = pl.create_tensor([work, 16], dtype=pl.INT32)
    workers = pl.min(work, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_index_regular_runs", deps=[ready]):
        for part in pl.range(pl.tile.get_block_idx(), work, workers):
            slot = part // panels
            offset = part % panels * 256
            begin = slot * run + offset
            live = pl.min(256, run - offset)
            expected = pl.cast(first + slot, pl.INT32)
            owners = pl.load(ids, [0, begin], [1, 256], valid_shape=[1, live])
            visible = pl.load(lens, [0, begin], [1, 256], valid_shape=[1, live])
            owner_error = pl.abs(pl.cast(pl.sub(owners, expected), pl.FP32))
            delta = pl.cast(pl.sub(visible, pl.cast(peak // 2, pl.INT32)), pl.FP32)
            shortfall = pl.maximum(pl.mul(delta, -1.0), 0.0)
            errors = pl.tile.fillpad(pl.maximum(owner_error, shortfall), pad_value=pl.PadValue.zero)
            lanes = pl.col_max(pl.reshape(errors, [32, 8]))
            invalid = pl.cast(0, pl.INT32)
            for lane in pl.unroll(8):
                invalid = pl.max(invalid, pl.cast(pl.tile.read(lanes, [0, lane]), pl.INT32))
            record = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
            pl.tile.write(record, [0, 0], invalid)
            pl.store(record, [part, 0], flags)
    regular = True
    for part in pl.range(work):
        if pl.read(flags, [part, 0]) != 0:
            regular = False
    return regular


@pl.jit.inline(auto_scope=False)
def prefill_indexer(
    x: pl.Tensor,
    latent_payload: pl.Tensor,
    latent_scales: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    query_weight: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    query_weight_scale: pl.Tensor,
    weight_projection: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    pool: pl.constexpr,
    c2a: pl.constexpr,
):
    """Dispatch a wide page table using the visible history and slot extent of the active queries."""
    slots = pl.tensor.dim(table, 0)
    done = pl.array.create(1, pl.TASK_ID)
    done[0] = ready
    handled = False
    probe = not pool and slots > INDEX_REQUEST_TILE and num_tokens >= 128
    if probe and num_tokens < 512:
        # Two distant live owners already rule out a single resident window. A long
        # endpoint also rules out direct Top-K; avoid launching the metadata scan.
        first_id = pl.read(request_ids, [0])
        last_id = pl.read(request_ids, [num_tokens - 1])
        if pl.max(first_id, last_id) - pl.min(first_id, last_id) >= INDEX_REQUEST_TILE:
            if pl.max(pl.read(lengths, [0]), pl.read(lengths, [num_tokens - 1])) > INDEX_TOPK:
                probe = False
    if probe:
        low, high, peak = _active_index_extent(request_ids, lengths, num_tokens, slots, ready)
        width = pl.tensor.dim(table, 1) * 128
        direct = pl.min(width, INDEX_TOPK)
        if not c2a:
            direct = pl.min(direct, pl.tensor.dim(pool_ids, 1) * CANDIDATE_BLOCK_SIZE)
        if peak <= direct and low >= 0 and high < slots:
            workers = pl.min(num_tokens, pl.system.available_aiv_count())
            with pl.spmd(workers, name_hint="prefill_index_direct_batch", deps=[ready]) as selected:
                for row in pl.range(pl.tile.get_block_idx(), num_tokens, workers):
                    length = pl.min(direct, pl.max(0, pl.read(lengths, [row])))
                    _store_short_index_row(table, output, row, pl.read(request_ids, [row]), length, pl.tensor.dim(cache, 0))
            done[0] = selected
            if not c2a:
                published = _publish_all_candidate_blocks(lengths, pool_ids, pool_counts, num_tokens, direct, ready, 0)
                done[0] = pl.system.task_dummy(deps=[selected, published])
                if num_tokens < pl.tensor.dim(x, 0):
                    joined = done[0]
                    done[0] = clear_inactive_index_pool(pool_ids, pool_counts, num_tokens, joined)
            handled = True
        elif low >= 0 and high < slots and high - low + 1 <= INDEX_REQUEST_TILE:
            rows = pl.cast(num_tokens, pl.INDEX)
            pages = pl.max(1, pl.min(pl.tensor.dim(table, 1), (pl.cast(peak, pl.INDEX) + 127) // 128))
            local_table = pl.create_tensor([pl.cast(high - low + 1, pl.INDEX), pages], dtype=pl.INT32)
            owners = pl.create_tensor([rows], dtype=pl.INT32)
            mapped = _copy_active_index_table(request_ids, table, owners, local_table, pl.cast(low, pl.INDEX), ready)
            done[0] = _index_request_groups(
                x, latent_payload, latent_scales, owners, lengths, cache, cache_scale, local_table, cos, sin,
                query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts, output,
                num_tokens, mapped, pool=False, c2a=c2a, contiguous_requests=False, max_tokens=0,
            )
            handled = True
        elif low >= 0 and high < slots and num_tokens >= 512 and num_tokens <= INDEX_RESIDENT_QUERY_ROWS:
            span = pl.cast(high - low + 1, pl.INDEX)
            pages = pl.min(pl.tensor.dim(table, 1), (pl.cast(peak, pl.INDEX) + 127) // 128)
            visible = pages * 128
            # Dense decode uses one key bank. Streaming can shrink its two bands down to a ranking leaf.
            key_budget = INDEX_REQUEST_TILE * INDEX_BAND_TILE
            dense = visible <= TOPK_ORDER_WIDTH and span * ((visible + 255) // 256 * 256) <= 2 * key_budget
            if not c2a:
                dense = dense and visible <= pl.tensor.dim(pool_ids, 1) * CANDIDATE_BLOCK_SIZE
            stream = visible > INDEX_STREAM_KEYS and visible <= TOPK_CACHED_PAGES * 128 and span <= key_budget // LEAF
            if (dense or stream) and num_tokens % (span * INDEX_SCORE_SHARED_QUERIES) == 0:
                rows = pl.cast(num_tokens, pl.INDEX)
                if _regular_index_batch(request_ids, lengths, span, low, rows // span, peak, ready):
                    packed_table = pl.create_tensor([span, pages], dtype=pl.INT32)
                    packed_owners = pl.create_tensor([rows], dtype=pl.INT32)
                    packed_ready = _copy_active_index_table(request_ids, table, packed_owners, packed_table, pl.cast(low, pl.INDEX), ready)
                    present = _packed_pages_present(packed_table, pl.tensor.dim(cache, 0), visible, packed_ready, span)
                    if stream or (not present and span <= key_budget // LEAF):
                        done[0] = _packed_long_bands(
                            x, latent_payload, latent_scales, packed_owners, lengths, cache, cache_scale, packed_table,
                            cos, sin, query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts,
                            output, num_tokens, visible, packed_ready, c2a=c2a, slots=span, variable_band=True,
                            mask_holes=not present, permuted_runs=False, crop_pages=False,
                        )
                        handled = True
                    elif present:
                        done[0] = _packed_dense_waves(
                            x, latent_payload, latent_scales, packed_owners, lengths, cache, cache_scale, packed_table,
                            cos, sin, query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts,
                            output, num_tokens, visible, packed_ready, c2a=c2a, slots=span, compact=False, direct_prefix=0,
                        )
                        handled = True
                    if handled and not c2a and num_tokens < pl.tensor.dim(x, 0):
                        published = done[0]
                        done[0] = clear_inactive_index_pool(pool_ids, pool_counts, num_tokens, published)
    if not handled:
        done[0] = _index_request_groups(
            x, latent_payload, latent_scales, request_ids, lengths, cache, cache_scale, table, cos, sin,
            query_weight, query_weight_scale, weight_projection, pool_ids, pool_counts, output,
            num_tokens, ready, pool=pool, c2a=c2a, contiguous_requests=False, max_tokens=0,
        )
    return done[0]


@pl.jit.inline(auto_scope=False)
def _prefill_indexer_narrow(
    x: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wq: pl.Tensor,
    ws: pl.Tensor,
    wp: pl.Tensor,
    ids: pl.Tensor,
    counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    pool: pl.constexpr,
    c2a: pl.constexpr,
):
    return _index_request_groups(
        x, payload, scales, requests, lengths, cache, cache_scale, table, cos, sin, wq, ws, wp,
        ids, counts, output, num_tokens, ready, pool=pool, c2a=c2a,
        contiguous_requests=False, max_tokens=0,
    )


@pl.jit.inline(auto_scope=False)
def prefill_fwd_indexer(
    x: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wq: pl.Tensor,
    ws: pl.Tensor,
    wp: pl.Tensor,
    ids: pl.Tensor,
    counts: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    pool: pl.constexpr,
    c2a: pl.constexpr,
    max_tokens: pl.constexpr,
):
    """Packed-model indexer assuming contiguous per-request spans (query_start_loc contract)."""
    return _index_request_groups(
        x, payload, scales, requests, lengths, cache, cache_scale, table, cos, sin, wq, ws, wp,
        ids, counts, output, num_tokens, ready, pool=pool, c2a=c2a,
        contiguous_requests=True, max_tokens=max_tokens,
    )


def prefill_indexer_for_capacity(slots_per_dp):
    """Choose the graph at build time when the model knows its per-DP slot capacity."""
    return _prefill_indexer_narrow if 0 < slots_per_dp <= INDEX_REQUEST_TILE else prefill_indexer


# Omit the wide-table dispatch from the model graph when no request can reach it.
model_prefill_indexer = prefill_indexer_for_capacity(MAX_BATCH_PER_DP)


def golden_prefill_indexer(
    x, qr, request_ids, index_cache, block_table, compressed_lens,
    wq_b, wq_b_scale, weights_proj, cos, sin, *,
    pool_block_ids=None, pool_block_counts=None, c2a=False, topk=INDEX_TOPK,
):
    """Reference logical FP4 queries, BF16 rounding, and sparse physical-row selection."""
    tokens = x.shape[0]
    width = int(compressed_lens.max()) if tokens else 0
    scores = torch.full((tokens, width), -torch.inf, dtype=torch.float32)
    selected = torch.full((tokens, topk), -1, dtype=torch.int32)
    query = golden_dynamic_int8(qr, wq_b, wq_b_scale).reshape(tokens, INDEX_H, INDEX_DIM)
    query = golden_rope_tail(query, cos, sin)
    query = golden_index_query_fp4(query)
    weights = (x.float() @ weights_proj.float()).bfloat16()
    weights = (weights.float() * INDEX_SCORE_SCALE).bfloat16()
    keys = index_cache.flatten(0, 1).squeeze(-2)
    for token in range(tokens):
        length = max(0, int(compressed_lens[token]))
        positions = torch.arange(length)
        if pool_block_ids is not None:
            count = int(pool_block_counts[token])
            positions = (pool_block_ids[token, :count, None].long() * 8 + torch.arange(8)).flatten()
            positions = positions[(positions >= 0) & (positions < length)]
        if not positions.numel():
            continue
        pages = block_table[int(request_ids[token]), positions // 128]
        present = (pages >= 0) & (pages < index_cache.shape[0])
        positions, pages = positions[present], pages[present]
        physical = pages.long() * 128 + positions % 128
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
    return scores, selected


def golden_prefill_index_scores(mode, rank, cache_outputs, inputs):
    """Use the same Prefill profile for the existing cutoff comparator."""
    from qkv_proj_rope import golden_qkv_proj_rope

    payload = cache_outputs["index_cache"] if mode == "full" else inputs["index_cache"]
    scales = cache_outputs["index_cache_scale"] if mode == "full" else inputs["index_cache_scale"]
    keys = dequantize_mxfp4_cache(payload[rank], scales[rank], 32, "e8m0").bfloat16()
    _, _, latent = golden_qkv_proj_rope(
        inputs["x"][rank], inputs["wq_a"][rank], inputs["wq_a_scale"][rank], inputs["q_norm_weight"][rank],
        inputs["wq_b"][rank], inputs["wq_b_scale"][rank], inputs["wkv"][rank], inputs["wkv_scale"][rank],
        inputs["kv_norm_weight"][rank], inputs["rope_cos"][rank], inputs["rope_sin"][rank],
    )
    pool = {} if mode == "full" else {name: inputs[name][rank] for name in ("pool_block_ids", "pool_block_counts")}
    scores, _ = golden_prefill_indexer(
        inputs["x"][rank], latent, inputs["request_ids"][rank], keys, inputs["index_block_table"][rank],
        inputs["compressed_lens"][rank], inputs["index_wq_b"][rank], inputs["index_wq_b_scale"][rank],
        inputs["index_weights_proj"][rank], inputs["rope_cos"][rank], inputs["rope_sin"][rank], **pool,
    )
    return scores


@pl.jit(auto_scope=False)
def l2_prefill_indexer_validation(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    latent: pl.Tensor[[T_DYN, Q_LORA], pl.BF16],
    query_weight: pl.Tensor[[Q_LORA, INDEX_QUERY_WIDTH], pl.INT8],
    query_weight_scale: pl.Tensor[[1, INDEX_QUERY_WIDTH], pl.FP32],
    weight_projection: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // 2], pl.UINT8],
    cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, 4], pl.UINT8],
    table: pl.Tensor,
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    query: pl.InOut[pl.Tensor[[T_DYN, INDEX_QUERY_WIDTH], pl.BF16]],
    weights: pl.InOut[pl.Tensor[[T_DYN, INDEX_H], pl.BF16]],
    scores: pl.InOut[pl.Tensor[[T_DYN, INDEX_SCORE_POSITIONS_DYN], pl.FP32]],
    c1a: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    c2a: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    pool_ids: pl.InOut[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    pool_counts: pl.InOut[pl.Tensor[[T_DYN], pl.INT32]],
    pool_scores: pl.InOut[pl.Tensor[[T_DYN, INDEX_POOL_SCORE_DYN], pl.FP32]],
    pool_topk: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    stream_c1a: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
):
    entry = pl.system.task_dummy(deps=[])
    raw_weights = pl.create_tensor([pl.tensor.dim(weights, 0), INDEX_H], dtype=pl.BF16)
    latent_payload, latent_scales = quantize_projection_activation_1280(latent, num_tokens, True, True)
    query_tid, weight_tid = prepare_prefill_index_query(
        x, latent_payload, latent_scales, query_weight, query_weight_scale, weight_projection,
        cos, sin, query, raw_weights, num_tokens, entry, large_batch=False,
    )
    weight_tiles = (num_tokens + M_TILE - 1) // M_TILE
    weight_workers = pl.max(1, pl.min(weight_tiles, pl.system.available_aiv_count()))
    with pl.spmd(weight_workers, name_hint="index_weights_validation", deps=[weight_tid]):
        weight_worker = pl.tile.get_block_idx()
        for weight_tile in pl.range(weight_worker, weight_tiles, weight_workers):
            token = weight_tile * M_TILE
            rows = pl.min(M_TILE, num_tokens - token)
            weight_rows = pl.load(raw_weights, [token, 0], [M_TILE, INDEX_H], valid_shape=[rows, INDEX_H])
            scaled = _scale_index_weights(weight_rows)
            pl.store(pl.set_validshape(scaled, rows, INDEX_H), [token, 0], weights)
    prepared = pl.system.task_dummy(deps=[query_tid, weight_tid])
    decoded_keys = pl.create_tensor([pl.tensor.dim(cache, 0) * 128, INDEX_DIM], dtype=pl.BF16)
    decode_tid = _decode_index_pages(cache, cache_scale, table, decoded_keys, 0, prepared, 0, 0, packed_pages=False, packed_slots=0)
    scored = _prefill_index_scores(
        query, raw_weights, decoded_keys, table,
        request_ids, lengths, scores, scores, num_tokens, decode_tid,
        tile_n=128, query_tile=1, skip_short=False, head_rows=INDEX_H, materialize_padding=True,
        ordered_keys=False, physical_pages=0, key_begin=0, compact=False, collect_blocks=False, packed_pages=False,
    )
    _select_paged_topk(
        scores, 0, lengths, 0, request_ids, 0, table, pool_ids, 0, pool_counts, 0, pl.tensor.dim(cache, 0),
        c1a, 0, num_tokens, scored, pool=False, c2a=False, direct_short=False, bf_scores=False,
        pool_page_limit=2 * TOPK_ORDER_WIDTH // 128, pool_pairs=False,
    )
    _select_paged_topk(
        scores, 0, lengths, 0, request_ids, 0, table, pool_ids, 0, pool_counts, 0, pl.tensor.dim(cache, 0),
        c2a, 0, num_tokens, scored, pool=False, c2a=True, direct_short=False, bf_scores=False,
        pool_page_limit=2 * TOPK_ORDER_WIDTH // 128, pool_pairs=False,
    )
    pool_ready = select_candidate_block_pool(scores, lengths, pool_ids, pool_counts, num_tokens, scored)
    pool_tokens = pl.tensor.dim(pool_ids, 0)
    compact_pages = pl.tensor.dim(pool_ids, 1) // 16
    compact = pl.create_tensor([pool_tokens * compact_pages * 128, INDEX_DIM], dtype=pl.BF16)
    compact_table = pl.create_tensor([pool_tokens, compact_pages], dtype=pl.INT32)
    compact_requests = pl.create_tensor([pool_tokens], dtype=pl.INT32)
    compact_lengths = pl.create_tensor([pool_tokens], dtype=pl.INT32)
    valid_keys = pl.create_tensor([pool_tokens, compact_pages * 128], dtype=pl.FP32)
    compact_ready = _compact_pool_cache(
        cache, cache_scale, table, request_ids, lengths, pool_ids, pool_counts,
        compact, valid_keys, compact_table, compact_requests, compact_lengths, num_tokens, pool_ready, skewed=False,
    )
    rescored = _prefill_index_scores(
        query, raw_weights, compact, compact_table,
        compact_requests, compact_lengths, pool_scores, valid_keys, num_tokens, compact_ready,
        tile_n=128, query_tile=1, skip_short=False, head_rows=INDEX_H, materialize_padding=True,
        ordered_keys=False, physical_pages=0, key_begin=0, compact=True, collect_blocks=False, packed_pages=False,
    )
    _select_c1a_topk(
        pool_scores, lengths, request_ids, table, pool_ids, pool_counts, pool_topk,
        num_tokens, rescored, pool=True,
    )
    stream_pages = pl.tensor.dim(table, 1)
    stream_width = stream_pages * 128
    stream_decoded_rows = (stream_pages + 1) // 2 * 256
    stream_keys = pl.create_tensor([stream_decoded_rows, INDEX_DIM], dtype=pl.BF16)
    stream_decoded = _decode_index_pages(
        cache, cache_scale, table, stream_keys, 0, prepared, 1, 0, packed_pages=False, packed_slots=0,
    )
    stream_pool_ids = pl.create_tensor([pl.tensor.dim(pool_ids, 0), pl.tensor.dim(pool_ids, 1)], dtype=pl.INT32)
    stream_pool_counts = pl.create_tensor([pl.tensor.dim(pool_counts, 0)], dtype=pl.INT32)
    _stream_ordered_index(
        query, raw_weights, cache, cache_scale, stream_keys, table, request_ids, lengths,
        stream_pool_ids, stream_pool_counts, stream_c1a,
        num_tokens, stream_width, stream_width, pl.tensor.dim(cache, 0), 0, stream_width,
        stream_decoded, prepared, prepared, c2a=False, dense_scores=False, score_type=pl.FP32,
    )
    return query, weights, scores, c1a, c2a, pool_ids, pool_counts, pool_scores, pool_topk, stream_c1a


@pl.jit
def l2_index_cache_validation(
    source: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // 2], pl.UINT8]],
    scales: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, IDX_SCALES], pl.UINT8]],
    num_tokens: pl.Scalar[pl.INT32],
):
    ready = pl.system.task_dummy(deps=[])
    publish_index_cache(source, slots, cache, scales, num_tokens, ready)
    return cache, scales


def golden_index_cache_validation(tensors):
    """Check exact FP4 midpoint codes, small scales, page boundaries and preserved rows."""
    count = int(tensors["num_tokens"])
    source = tensors["source"][:count]
    payload, scales = quantize_mxfp4_cache(source, 32, "e8m0", round_to_even=True)
    slots = tensors["slots"][:count]
    valid = slots >= 0
    for name, value in (("cache", payload), ("scales", scales)):
        target = tensors[name].reshape(-1, value.shape[-1])
        target[slots[valid].long()] = value[valid]


def golden_prefill_indexer_validation(tensors):
    """Check rounded queries, scores, physical TopK and candidate-pool membership."""
    from lightning_indexer import indexer_reference

    reference = indexer_reference(tensors)
    active = int(tensors["num_tokens"])
    tensors["query"][:active] = reference["query"][:active]
    tensors["weights"][:active] = reference["weights"][:active]
    tensors["scores"][:active] = reference["scores"][:active]
    tensors["c1a"][:active] = reference["c1a"][:active]
    tensors["c2a"][:active] = reference["c2a"][:active]
    ids, counts = golden_select_candidate_block_pool(reference["scores"], tensors["lengths"], num_tokens=active)
    tensors["pool_ids"][:active] = ids[:active]
    tensors["pool_counts"][:active] = counts[:active]
    tensors["pool_scores"][:active] = -torch.inf
    for token in range(active):
        blocks = ids[token, :int(counts[token])].long()
        positions = (blocks[:, None] * 8 + torch.arange(8)).flatten()
        present = positions < int(tensors["lengths"][token])
        compact = torch.arange(positions.numel())[present]
        tensors["pool_scores"][token, compact] = reference["scores"][token, positions[present]]
    tensors["pool_topk"][:active] = reference["c1a"][:active]
    tensors["stream_c1a"][:active] = reference["c1a"][:active]


# Logical table capacity, followed by (request slot, visible compressed keys) for each query.
CASES = {
    "packed-short": (1048576, [(2, n) for n in (0, 1, 511, 512, 513, 1023, 1024, 1025)]),
    "packed-mixed": (1048576, [(2, n) for n in (32767, 32768, 32769, 33005)] +
                     [(0, n) for n in (511, 512, 513, 2047, 2048, 2049)]),
    "interleaved": (4096, [(1, 2047), (0, 2048), (1, 2049), (2, 4095), (0, 1025), (1, 1)]),
    "scan-tail": (4096, [(1, 100)] * 256 + [(1, 3500), (1, 1005)] +
                  [(0, 660)] + [(0, 72)] * 255 + [(0, 2305)]),
    "same-bucket": (65536, [(slot, n + slot) for n in (1023, 1024, 2048, 4095) for slot in (2, 0)]),
    "mixed-buckets": (65536, [(1, 0), (0, 65535), (2, 16383), (1, 512), (0, 65536),
                              (2, 16384), (1, 513), (2, 16385), (0, 32769)]),
    "c2a-mixed-buckets": (65536, [(2, 511), (1, 16385), (0, 32769), (2, 512),
                                  (0, 32768), (1, 16384), (2, 513), (0, 65025)]),
    "pool-interleaved": (65536, [(2, 65535), (0, 513), (2, 65536), (0, 1025), (2, 32769)]),
    "c2a-packed": (524288, [(2, n) for n in (0, 1, 511, 512, 513)] + [(1, 32768), (1, 32769)]),
    "pool-sparse": (1048576, [(1, 33005), (1, 33117), (0, 1048573), (0, 1048576)]),
    "pool-holes": (1048576, [(2, 0), (2, 513), (2, 32769), (1, 1048573)]),
    "pool-dense": (8192, [(1, 511), (1, 513), (1, 8001), (0, 8192)]),
    # A dense filtered consumer straddles the score-bank boundary. Keep dirty inactive rows.
    "pool-two-bands": (32768, [(0, 16383), (0, 16384), (0, 16385)] +
                       [(0, 32643 + i) for i in range(126)]),
    "pool-two-bands-clean": (32768, [(0, 24449 + i) for i in range(128)]),
    # The consumer sees a different candidate list per row on the same compiled page table.
    "pool-long-boundaries": (1048576, [(2, n) for n in (32767, 32768, 32769, 40955, 40960)] +
                             [(0, n) for n in (65535, 65536, 65537, 131071, 131072, 131073)]),
    "pool-long-holes": (131072, [(1, n) for n in (65533, 65535, 65536, 65537, 65538)] +
                        [(0, n) for n in (40953, 40954, 40955, 40956, 40957, 40958)]),
    "pool-long-sparse": (1048576, [(2, 40921 + i) for i in range(32)] +
                         [(1, 1048513 + i) for i in range(64)]),
    # One request has a single full pool among short and partial panels. Another
    # has only short pools on the same graph and must bypass query preparation.
    "pool-row-skew": (131072, [(2, 40921 + i) for i in range(19)] +
                      [(1, 131045 + i) for i in range(11)]),
    "pool-row-skew-far": (1048576, [(0, 1048557 + i) for i in range(16)]),
    "pool-short-only": (131072, [(0, 131057 + i) for i in range(8)]),
    # The first quartet has enough candidates but less history than the 32K padded score buffer.
    "pool-quartets": (131072, [(1, 20001 + i) for i in range(4)] + [(1, 131039 + i) for i in range(28)]),
    "pool-quartets-delta": (131072, [(1, 131039 + i) for i in range(32)]),
    "pool-quartets-tail": (131072, [(1, 131039 + i) for i in range(33)]),
    # Reuse both dense/compact scratch banks with holes, a partial key block and an odd query tail.
    "pool-bank-tail": (65536, [(1, 65020 + i) for i in range(517)]),
    # Three requests span a partial 8K score bank, its final key, and the first page beyond it.
    "pool-bank-extension": (131072, [(0, 65537 + i) for i in range(5)] +
                            [(1, 73724 + i) for i in range(5)] + [(2, 73729 + i) for i in range(5)]),
    "published-covered": (32768, [(0, 512), (0, 16383), (0, 16384)]),
    "published-partial": (32768, [(0, 16384), (1, 16385)]),
    "published-pool": (65536, [(2, 32767), (2, 32768), (2, 32769), (1, 1025), (1, 513)]),
    "published-long-reindex": (131072, [(2, 40955 + i) for i in range(5)] +
                              [(0, 131067 + i) for i in range(5)]),
    "published-interleaved": (65536, [(2, 32769), (1, 512), (2, 33005), (1, 1025), (2, 65535)]),
    "many-slots": (65536, [(32, 32769), (1, 1025), (31, 16385), (32, 33005), (34, 0), (1, 513)]),
    "request-tile-boundary": (65536, [(31, 512), (-1, 0), (0, 129), (31, 513), (-1, 0), (30, 512)]),
    "stream-ties": (65536, [(1, 32767), (1, 32768), (1, 32769), (1, 33280)]),
    "band-ties": (131072, [(2, 65535), (0, 16383), (2, 65536), (0, 16384), (2, 65537)]),
    # One request spans multiple score bands. Seven rows exercise a partial
    # four-query group, and adjacent rows use a partial page followed by a full page.
    "dense-page-tail": (65536, [(1, n) for n in (16401, 32768, 32769, 33024, 49151, 49281, 49391)]),
    "c2a-dense-page-tail": (65536, [(1, n) for n in (16401, 32768, 32769, 33024, 49151, 49281, 49391)]),
    "dense-band-ties": (65536, [(1, n) for n in (32769, 33023, 33024, 49153, 49281)]),
    "stream-empty-prefix": (65536, [(1, 0)] * 64 + [(1, 32769)]),
    "c2a-stream-short-prefix": (65536, [(1, 512)] * 64 + [(1, 32769)]),
    "c1a-million": (1048576, [(1, 1048575), (1, 1048576)]),
    "c2a-million": (524288, [(2, 512), (1, 524287), (1, 524288)]),
    "empty": (4096, []),
}
# Four contiguous runs cross a 16K score band with a partial last page.
# Permuting the request order also checks the per-request decoded-key offsets.
PACKED_LONG_CASES = {
    f"{mode}-packed-long-{kind}": (32768, [(slot, 16417 + 129 * slot + i) for slot in (2, 0, 1, 3) for i in range(32)])
    for mode in ("c1a", "c2a") for kind in ("balanced", "ties", "hole")
}
# Two 128-row windows cross owner boundaries. Slot 1 is idle and short rows
# exercise direct mapping while other rows of the same request need scoring.
for name, spans in (
    ("unequal", ((3, 124), (0, 12), (2, 124))),
    ("fragmented", ((3, 60), (0, 12), (3, 64), (2, 124))),
):
    PACKED_LONG_CASES[f"c2a-packed-{name}-hole"] = (
        32768, [(slot, (0, 128, 512, 513)[row] if row < 4 else 16513 + slot + row)
                for slot, count in spans for row in range(count)],
    )
# The second dense C2A chunk starts with a short row but still needs scoring.
PACKED_LONG_CASES["c2a-dense-chunk-peaks-tail"] = (
    16384, [(0, 9), (0, 16384)] + [(0, 255)] * 1023
    + [(0, 33), (0, 1025), (0, 129), (0, 1)],
)

# Cover an odd number of bands, buffer reuse on a fourth band, and the
# 32-request window that fits in a single 16K score band. All have a page tail.
for mode in ("c1a", "c2a"):
    # One short prefix row, two 384-row score chunks and a four-row tail.
    # The middle chunk is all short. Both long peaks precede their chunk's end.
    PACKED_LONG_CASES[f"{mode}-chunk-peaks-tail"] = (
        32768, [(0, 33), (0, 16385)] + [(0, 255)] * 383 + [(0, 511)] * 384
        + [(0, 0), (0, 24577), (0, 129), (0, 1)],
    )
    # A full tile fits in Top-K only when its maximum does. One request has a
    # 513-key outlier between two short rows; the other requests can skip more.
    prefix_runs = [(slot, 513 if slot == 1 and row == 300 else
                    (min(512, row + 1) if row < 512 else 513 + row - 512))
                   for slot in range(3) for row in range(1024)]
    PACKED_LONG_CASES[f"{mode}-workload-short-prefix"] = (2048, prefix_runs)
    PACKED_LONG_CASES[f"{mode}-workload-short-prefix-hole"] = (2048, prefix_runs)
    for batch, visible, case_name in ((8, 33025, "three-bands"), (16, 49281, "four-bands-ties"),
                                      (32, 12289, "one-band")):
        runs = [(slot, visible + 3 * slot + i) for slot in reversed(range(batch)) for i in range(128 // batch)]
        table_width = (visible + 3 * batch + 128 // batch + 127) // 128 * 128
        PACKED_LONG_CASES[f"{mode}-b{batch}-{case_name}"] = (table_width, runs)
# Cover packed C2A requests with different cache scales, a partial batch,
# score ties, an unused page after an odd live page count, and logical ID 65535.
C2A_INTERVAL_CASES = {
    "c2a-b8-interval-tail": (8, 16, 49408, 49153),
    "c2a-b9-interval-scale": (9, 16, 65536, 65390),
    "c2a-b16-interval-ties": (16, 8, 65536, 65400),
    "c2a-b32-interval-last": (32, 4, 65536, 65533),
    "c2a-b9-mixed-scale-tail": (9, 16, 65536, 49177),
    "c2a-b32-alternating-scales": (32, 4, 65536, 65529),
}
WIDE_SCALE_SLOTS = {
    "c2a-b9-mixed-scale-tail": (8,),
    "c2a-b32-alternating-scales": tuple(range(0, 32, 2)),
}
for case_name, (batch, rows_per_request, table_width, visible) in C2A_INTERVAL_CASES.items():
    runs = [(slot, min(65536, visible + (slot % 3) + row))
            for slot in range(batch) for row in range(rows_per_request)]
    PACKED_LONG_CASES[case_name] = (table_width, runs)
# A wide table whose active IDs have a nonzero origin. Compare physical indices
# and C1A candidate rows even when interior pages are missing or scores tie.
for mode in ("c1a", "c2a"):
    # A later DP slot owns every live row. Earlier slots may have no pages or
    # still contain pages from completed requests.
    for suffix in ("late-slot", "late-slot-hole"):
        PACKED_LONG_CASES[f"{mode}-workload-{suffix}"] = (32768, [(7, 32768 - 127 + i) for i in range(128)])
    # A request can reappear after another full tile; the fallback must also
    # detect a single different owner between otherwise identical endpoints.
    tiled = [(owner, (33, 512, 513, 1025)[row % 4]) for owner in (3, 1, 3) for row in range(256)]
    mixed = list(tiled)
    mixed[127] = (2, 1023)
    for name, runs in (("tile-runs", tiled), ("tile-mixed", mixed)):
        PACKED_LONG_CASES[f"{mode}-workload-{name}"] = (2048, runs)
    for name, peak in (("bands", 16401), ("mixed-ties", 17025), ("dense", 1153), ("long-hole", 16513),
                       ("permuted-hole", 16513)):
        runs = [(slot, peak + row + slot) for slot in (64, 61, 63, 62) for row in range(32)]
        PACKED_LONG_CASES[f"{mode}-workload-{name}"] = (32768, runs)
    # The direct path also handles unaligned, interleaved rows and missing physical pages.
    PACKED_LONG_CASES[f"{mode}-workload-direct-hole"] = (
        2048, [((1, 66, 34)[row % 3], (0, 1, 127, 128, 129, 511, 512)[row % 7]) for row in range(137)],
    )
    # A span wider than the resident limit uses the general request schedule.
    PACKED_LONG_CASES[f"{mode}-workload-interleaved"] = (
        2048, [(lane, 1025 + row) for row in range(64) for lane in (0, 32, 1, 33)],
    )
    # Nonuniform run sizes and a candidate count starting in the middle of a cache line.
    PACKED_LONG_CASES[f"{mode}-workload-offset"] = (
        4096, [(0, 129 + row) for row in range(4)]
        + [(slot, 2053 + row) for slot in (39, 35, 37, 33) for row in range(32)],
    )
    # Exercise smaller resident score bands, ties at band boundaries and dirty inactive rows.
    for name, active_slots, rows_per_slot, visible in (
        ("wide-bands", 64, 8, 17101), ("wide-ties", 128, 4, 16513),
        ("wide-dense", 64, 8, 2191), ("wide-hole", 64, 8, 16441),
        ("wide-dense-hole", 64, 8, 2191), ("wide-late-hole", 64, 16, 17101),
        ("wide-all-hole", 64, 8, 16441), ("wide-most-hole", 64, 8, 16441),
    ):
        runs = [(slot + 2, visible + slot % 5 + row) for slot in range(active_slots) for row in range(rows_per_slot)]
        PACKED_LONG_CASES[f"{mode}-workload-{name}"] = (32768, runs)
    for name, visible in (("short-tail-slots", 1031), ("long-tail-slots", 16401)):
        runs = [(slot, visible + slot + row) for slot in range(8) for row in range(32)]
        PACKED_LONG_CASES[f"{mode}-workload-{name}"] = (32768, runs)
    # Last 32 query positions of four 32K prompts, with the driver's other eight slots empty.
    ratio = 2 if mode == "c2a" else 1
    runs = [(slot, pos // ratio) for slot in range(4) for pos in range(32768 - 31, 32769)]
    PACKED_LONG_CASES[f"{mode}-workload-b4-32k"] = (32768 // ratio, runs)
    # A single query chunk crosses three K bands. Band 3 reuses band 1's key bank
    # while its Top-K state must already include the first two bands.
    runs = [(slot, 32769 + slot * 23 + row) for slot in (2, 0, 3, 1) for row in range(32)]
    PACKED_LONG_CASES[f"{mode}-workload-three-bands"] = (65536, runs)
    # Three query chunks (384 + 384 + 16 rows) cross three K bands. The partial chunk
    # must keep its own ranking state when scores and decoded keys wrap separately.
    runs = [(slot, 32769 + slot * 23 + row) for slot in (2, 0, 3, 1) for row in range(196)]
    PACKED_LONG_CASES[f"{mode}-workload-score-ring"] = (65536, runs)
    # Equal-sized runs in shuffled owner order. The maxima sit at the start of each
    # run, and the live page counts span zero, an odd page, and multiple score bands.
    peaks = (0, 513, 32769, 129)
    runs = [(slot, max(0, peaks[slot] - row)) for slot in (2, 0, 3, 1) for row in range(32)]
    for kind in ("tail", "ties", "hole"):
        PACKED_LONG_CASES[f"{mode}-workload-ragged-{kind}"] = (33024, runs)
    for batch in (16, 32):
        # Different rows of the same request can finish on either side of a band boundary.
        peaks = (0, 513, 16386, 32770, 65538, 131072, 1025, 2049)
        runs = [(slot, max(0, peaks[slot % len(peaks)] - row)) for slot in reversed(range(batch))
                for row in range(128 // batch)]
        PACKED_LONG_CASES[f"{mode}-workload-ragged-b{batch}"] = (131200, runs)
CASES.update(PACKED_LONG_CASES)
for name in ("tile-runs", "tile-mixed"):
    CASES[f"pool-{name}"] = PACKED_LONG_CASES[f"c1a-workload-{name}"]
FULL_BATCH_CASES = {
    f"{mode}-b{batch}-{history}": (batch, history == "mixed", 2 if mode == "c2a" else 1)
    for mode in ("c1a", "c2a")
    for batch in (1, 4, 8, 16, 32)
    for history in (("cold", "mixed") if batch >= 16 else ("cold",))
}
HEAD_CASES = {f"heads-{rows}": rows for rows in (127, 128, 129, 256, 8192)}
_POOL = False
_C2A = False
_ATTEND = False
_PUBLISHED = False


@pl.jit(auto_scope=False)
def check_indexer(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    latent: pl.Tensor[[T_DYN, Q_LORA], pl.BF16],
    requests: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, IDX_PACKED], pl.UINT8],
    scales: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, IDX_SCALES], pl.UINT8],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    wq: pl.Tensor[[Q_LORA, INDEX_QUERY_WIDTH], pl.INT8],
    wscale: pl.Tensor[[1, INDEX_QUERY_WIDTH], pl.FP32],
    wp: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    ids: pl.InOut[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    counts: pl.InOut[pl.Tensor[[T_DYN], pl.INT32]],
    indices: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    attn_q: pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16],
    wi: pl.Tensor[[T_DYN, 128], pl.INT32],
    window: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM], pl.UINT8],
    ws: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM // 32], pl.BF16],
    compressed: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // 2], pl.UINT8],
    cs: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // 16], pl.BF16],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    attended: pl.InOut[pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16]],
    active: pl.Scalar[pl.INT32],
):
    x.bind_dynamic(0, T_DYN)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    compressed.bind_dynamic(0, CMP_BLOCKS_DYN)
    window.bind_dynamic(0, ORI_BLOCKS_DYN)
    payload, scales_q = quantize_projection_activation_1280(latent, active, True, True)
    initial = pl.system.task_dummy(deps=[])
    if _PUBLISHED:
        first_output = pl.create_tensor([pl.tensor.dim(x, 0), INDEX_TOPK], dtype=pl.INT32)
        initial = prefill_indexer(
            x, payload, scales_q, requests, lengths, cache, scales, table, sin, cos, wq, wscale, wp,
            ids, counts, first_output, active, initial, pool=False, c2a=False,
        )
    selected = pl.array.create(1, pl.TASK_ID)
    if _PUBLISHED and published_pool_covers_history(lengths, active, pl.tensor.dim(table, 1), pl.tensor.dim(ids, 1)):
        selected[0] = prefill_indexer(
            x, payload, scales_q, requests, lengths, cache, scales, table, cos, sin, wq, wscale, wp,
            ids, counts, indices, active, initial, pool=False, c2a=False,
        )
    else:
        selected[0] = prefill_indexer(
            x, payload, scales_q, requests, lengths, cache, scales, table, cos, sin, wq, wscale, wp,
            ids, counts, indices, active, initial, pool=_POOL, c2a=_C2A,
        )
    if _ATTEND:
        if active > 0:
            live = pl.cast(pl.min(active, pl.tensor.dim(x, 0)), pl.INT32)
            indices_ready = selected[0]
            storage = prefill_directory_storage(live, pl.tensor.dim(window, 0), pl.tensor.dim(compressed, 0))
            attend_packed(
                attn_q, wi, window, ws, indices, compressed, cs, sink, attended,
                live, indices_ready, KEY_TILE, TOKEN_TILE, storage, 2, 0,
            )
    return ids, counts, indices, attended


def _full_batch_fixture(batch, mixed, ratio, generator):
    """Pack 8192 fresh rows and give every request distinct shuffled physical pages."""
    chunk = 8192 // batch
    # Keep the reserved logical width identical for cold and continuation workloads.
    width = (65536 + chunk) // ratio
    prefixes = [({0: 65536, 1: 32768}.get(slot % 16, 0) if mixed else 0) for slot in range(batch)]
    runs = [(slot, (prefix + step) // ratio) for slot, prefix in enumerate(prefixes)
            for step in range(1, chunk + 1)]
    page_counts = [((prefix + chunk) // ratio + 127) // 128 for prefix in prefixes]
    pages = sum(page_counts)
    permutation = torch.randperm(pages, generator=generator, dtype=torch.int32)
    table = torch.full((batch, width // 128), -1, dtype=torch.int32)
    start = 0
    for slot, count in enumerate(page_counts):
        table[slot, :count] = permutation[start:start + count]
        start += count
    return width, runs, pages, table


def make_specs(case):
    generator = torch.Generator().manual_seed(7991)
    if case in FULL_BATCH_CASES:
        width, runs, pages, table = _full_batch_fixture(*FULL_BATCH_CASES[case], generator)
        tail = 0
    else:
        width, runs = CASES[case]
        # A wide logical table with a bounded physical cache exercises paging without large fixtures.
        pages = 263
        permutation = torch.randperm(pages, generator=generator)
        logical = torch.arange(width // 128)
        slots = max(3, max((slot + 1 for slot, _ in runs), default=0))
        table = torch.stack([permutation[(logical + slot * 29) % pages] for slot in range(slots)]).int()
        if case.endswith("-tail-slots"):
            table = F.pad(table, (0, 0, 0, 4), value=-1)
        if case.endswith("-b4-32k"):
            table = F.pad(table, (0, 0, 0, 8), value=-1)
        if case in WIDE_SCALE_SLOTS:
            # Separate physical pages so a wide scale cannot also change a narrow request's cache.
            split = pages // 2
            for slot in range(slots):
                offset, count = (split, pages - split) if slot in WIDE_SCALE_SLOTS[case] else (0, split)
                table[slot] = permutation[offset + (logical + slot * 29) % count]
        dense = case in {"pool-sparse", "pool-two-bands-clean", "dense-page-tail", "c2a-dense-page-tail", "dense-band-ties"}
        if case.startswith("pool-quartets"):
            dense = True
        if case in PACKED_LONG_CASES:
            dense = not case.endswith("-hole")
        if case.endswith("-late-slot-hole"):
            table[:7].fill_(-1)
            table[7, 128] = -1
            table[7, -1] = pages
        if case == "pool-long-holes":
            keep = table[:, (0, 258)].clone()
            table.fill_(-1)
            table[:, (0, 258)] = keep
            table[:, 259] = pages
        if case == "pool-two-bands":
            table[0, 128] = -1
            table[0, 254] = pages
        if case == "c2a-b8-interval-tail":
            table[:, -1] = -1
        if "-workload-ragged-" in case:
            for slot in range(slots):
                peak = max(length for owner, length in runs if owner == slot)
                table[slot, (peak + 127) // 128:] = -1
            if case.endswith("-hole"):
                table[2, 128] = pages
        elif case in ("c2a-packed-unequal-hole", "c2a-packed-fragmented-hole"):
            for slot in (0, 2, 3):
                table[slot, slot::13] = -1
                table[slot, 129 - slot] = pages
        elif case.endswith("-permuted-hole"):
            table[61, 18] = -1
            table[64, 128] = pages
        elif case.endswith("-wide-late-hole"):
            # A later request is missing its final partial page and a page in the second band.
            table[50, 133] = -1
            table[51, 85] = pages
        elif case.endswith("-wide-most-hole"):
            # Fewer than 512 live keys, all in the second band.
            live_pages = table[:, 80:82].clone()
            table.fill_(-1)
            table[:, 80:82] = live_pages
        elif case.endswith("-wide-all-hole"):
            table.fill_(-1)
        elif not dense:
            table[:, 1] = -1
            table[:, 4] = pages
        tail = 2
    n = len(runs)
    rows = n + tail

    def random(*shape):
        return torch.randn(shape, generator=generator).bfloat16()

    if case == "stream-ties":
        table.fill_(-1)
        for page in (0, 253, 255, 256, 257, 259):
            table[1, page] = permutation[page]
    cache, scales = quantize_mxfp4_cache(random(pages, 128, 1, INDEX_DIM), 32, "e8m0", round_to_even=True)
    if case in C2A_INTERVAL_CASES:
        # Vary key magnitudes across MXFP4 groups and requests before comparing exact physical Top-K.
        spread = 7 if case == "c2a-b9-interval-scale" else 4
        exponents = torch.arange(scales.numel(), dtype=torch.int32) % spread + 125
        scales = exponents.to(torch.uint8).reshape_as(scales)
        if case in WIDE_SCALE_SLOTS:
            physical = table[list(WIDE_SCALE_SLOTS[case])].unique().long()
            wide = (124 + torch.arange(128 * IDX_SCALES) % 7).to(torch.uint8).reshape(1, 128, 1, IDX_SCALES)
            scales[physical] = wide
    latent = random(rows, Q_LORA)
    if case.startswith(("pool-two-bands", "pool-long-", "pool-quartets")):
        latent[0].zero_()
    if case in {"stream-ties", "band-ties", "dense-band-ties"} or (case in PACKED_LONG_CASES and case.endswith("-ties")):
        latent.zero_()
    req = torch.tensor([slot for slot, _ in runs] + [-1] * tail, dtype=torch.int32)
    lengths = torch.tensor([length for _, length in runs] + [width] * tail, dtype=torch.int32)
    capacity = index_pool_block_capacity(width)
    ids = torch.full((rows, capacity), -17, dtype=torch.int32)
    counts = torch.full((rows,), -17, dtype=torch.int32)
    if _POOL and not _PUBLISHED:
        for token, (_, length) in enumerate(runs):
            blocks = (length + 7) // 8
            stride = 1 if case == "pool-dense" else max(2, blocks // 93)
            selected = sorted(set(range(0, blocks, stride)) | {blocks - 1}) if blocks else []
            if case.startswith("pool-two-bands"):
                # Include the partial last block and sample both sides of the split.
                selected = torch.linspace(0, blocks - 1, min(blocks, capacity), dtype=torch.float64).long().tolist()
            if case.startswith("pool-long-"):
                limit = 320 if case == "pool-long-sparse" and length < 65536 else capacity
                selected = torch.linspace(0, blocks - 1, min(blocks, limit), dtype=torch.float64).long().tolist()
                if token % 5 == 1:
                    # Reuse the same scratch with a much shorter row and a partial last block.
                    selected = selected[-37:]
                if token % 7 == 2:
                    selected = []
            if case == "pool-holes" and blocks > 4:
                selected = sorted(set(selected) | {0, 16, 64}) if blocks > 64 else selected
                selected = [block for block in selected if block < blocks - 1]
            if case.startswith("pool-quartets"):
                complete = runs[token // 4 * 4][1] // 8
                selected = (torch.arange(capacity) * complete // capacity).tolist()
                if case == "pool-quartets":
                    selected[-1] = (runs[token // 4 * 4][1] - 1) // 8
                if case == "pool-quartets-delta" and token == 27:
                    # Only one late ID in a later quartet differs from its three peers.
                    selected[-9] += 1
                if case == "pool-quartets-tail" and token == len(runs) - 1:
                    selected[-1] = blocks - 1
            if case in {"pool-bank-tail", "pool-bank-extension"}:
                selected = torch.linspace(0, blocks - 1, capacity, dtype=torch.float64).long().tolist()
            if case in {"pool-row-skew", "pool-row-skew-far", "pool-short-only"}:
                size = (0, 1, 37, 63, 64, 16, 17, 8)[token % 8]
                if case.startswith("pool-row-skew") and token < 19:
                    size = {0: capacity, 4: 65, 8: 127, 11: 129}.get(token, size)
                selected = torch.linspace(0, blocks - 1, size, dtype=torch.float64).long().tolist() if size else []
                if 4 <= size <= 64:
                    # Unsorted IDs, a negative ID, a missing page and a block past the causal tail.
                    selected[0:3] = [-1, 16, blocks]
                    selected.reverse()
                elif size > 64:
                    selected[0] = 16
            if case.startswith("pool-row-skew") and token == 0:
                latent[token].zero_()
            ids[token, :len(selected)] = torch.tensor(selected)
            counts[token] = len(selected)
    angle = torch.randn((rows, ROPE_DIM // 2), generator=generator)
    window, ws = quantize_mxfp8_cache(random(1, 128, 1, HEAD_DIM))
    compressed_pages = pages if _ATTEND else 1
    compressed, cs = quantize_mxfp4_cache(random(compressed_pages, 128, 1, HEAD_DIM), 16, "bf16")
    values = dict(
        x=random(rows, D), latent=latent, requests=req, lengths=lengths, cache=cache, scales=scales, table=table,
        cos=angle.cos(), sin=angle.sin(), wq=torch.randint(-8, 9, (Q_LORA, INDEX_QUERY_WIDTH),
                                                           dtype=torch.int8, generator=generator),
        wscale=torch.full((1, INDEX_QUERY_WIDTH), 0.002), wp=random(D, INDEX_H).mul_(0.125),
        ids=ids, counts=counts, indices=torch.full((rows, INDEX_TOPK), -17, dtype=torch.int32),
        attn_q=random(rows, LOCAL_H * HEAD_DIM), wi=torch.arange(128, dtype=torch.int32).repeat(rows, 1),
        window=window.view(torch.uint8), ws=ws, compressed=compressed, cs=cs, sink=torch.zeros(LOCAL_H),
        attended=torch.full((rows, LOCAL_H * HEAD_DIM), -17, dtype=torch.bfloat16),
    )
    return [TensorSpec(k, list(v.shape), v.dtype, init_value=v) for k, v in values.items()] + [
        ScalarSpec("active", torch.int32, n),
    ]


def golden(t):
    n = int(t["active"])
    if _PUBLISHED or (not _C2A and not _POOL):
        t["ids"].fill_(-1)
        t["counts"].zero_()
    keys = dequantize_mxfp4_cache(t["cache"], t["scales"], 32, "e8m0").bfloat16()
    for slot in t["requests"][:n].unique().tolist():
        rows = torch.where(t["requests"][:n] == slot)[0]
        lengths = t["lengths"][rows]
        if _PUBLISHED:
            initial_scores, _ = golden_prefill_indexer(
                t["x"][rows], t["latent"][rows], torch.zeros_like(lengths), keys, t["table"][slot:slot + 1],
                lengths, t["wq"], t["wscale"], t["wp"], t["sin"][rows], t["cos"][rows],
            )
            ids, counts = golden_select_candidate_block_pool(initial_scores, lengths)
            t["ids"][rows] = F.pad(ids, (0, t["ids"].shape[1] - ids.shape[1]), value=-1)
            t["counts"][rows] = counts
        scores, chosen = golden_prefill_indexer(
            t["x"][rows], t["latent"][rows], torch.zeros_like(lengths), keys, t["table"][slot:slot + 1],
            lengths, t["wq"], t["wscale"], t["wp"], t["cos"][rows], t["sin"][rows], c2a=_C2A,
            pool_block_ids=t["ids"][rows] if _POOL else None, pool_block_counts=t["counts"][rows] if _POOL else None,
        )
        t["indices"][rows] = chosen
        if not _C2A and not _POOL:
            ids, counts = golden_select_candidate_block_pool(scores, lengths)
            t["ids"][rows] = F.pad(ids, (0, t["ids"].shape[1] - ids.shape[1]), value=-1)
            t["counts"][rows] = counts
    if _ATTEND and n:
        window = dequantize_mxfp8_cache(t["window"].view(torch.float8_e4m3fn), t["ws"]).bfloat16()
        compressed = dequantize_mxfp4_cache(t["compressed"], t["cs"], 16, "bf16").bfloat16()
        q = t["attn_q"][:n].reshape(n, LOCAL_H, HEAD_DIM)
        expected = golden_paged_sparse_attention(q, window, t["wi"][:n], compressed, t["indices"][:n], t["sink"])
        t["attended"][:n] = expected.flatten(1)


@pl.jit(auto_scope=False)
def check_index_weights(
    x: pl.Tensor[[T_DYN, D], pl.BF16], wp: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    projected: pl.Out[pl.Tensor[[T_DYN, INDEX_H], pl.BF16]], active: pl.Scalar[pl.INT32],
):
    x.bind_dynamic(0, T_DYN)
    project_index_weights(x, wp, projected, active)
    return projected


def _head_weight_specs(rows):
    gen = torch.Generator().manual_seed(91738)
    return [
        TensorSpec("x", [rows, D], torch.bfloat16, init_value=lambda: torch.randn(rows, D, generator=gen).bfloat16()),
        TensorSpec("wp", [D, INDEX_H], torch.bfloat16, init_value=lambda: torch.randn(D, INDEX_H, generator=gen).bfloat16()),
        TensorSpec("projected", [rows, INDEX_H], torch.bfloat16, init_value=0),
        ScalarSpec("active", torch.int32, rows),
    ]


def _golden_head_weights(t):
    t["projected"][:] = (t["x"].float() @ t["wp"].float()).bfloat16()


def _same_bf16_bits(actual, expected, **_):
    differences = (actual.view(torch.int16) != expected.view(torch.int16)).sum().item()
    return differences == 0, f"{differences}/{actual.numel()} differing BF16 head weights"


TRACE_ROUTES = {
    "c2a-packed-unequal-hole": ("prefill_index_mask_missing_pages", "prefill_index_stream_topk"),
    "c2a-dense-chunk-peaks-tail": ("prefill_index_chunk_peaks",),
    "c2a-chunk-peaks-tail": ("prefill_index_chunk_peaks",),
    "c1a-chunk-peaks-tail": ("prefill_index_chunk_peaks",),
    "pool-bank-tail": ("prefill_pool_pair_scores", "prefill_index_paged_topk"),
    "pool-bank-extension": ("prefill_pool_pair_scores", "prefill_pool_candidate_scores"),
    "pool-quartets": ("prefill_pool_check_quartets", "prefill_index_cube_scores"),
    "pool-quartets-delta": ("prefill_pool_check_quartets", "prefill_pool_candidate_scores"),
    "pool-quartets-tail": ("prefill_pool_candidate_scores",),
    "pool-long-holes": ("prefill_pool_pair_scores", "prefill_pool_candidate_scores"),
    "pool-long-sparse": ("prefill_pool_candidate_scores",),
    "pool-row-skew": ("prefill_pool_candidate_scores", "prefill_pool_direct_rows"),
    "pool-row-skew-far": ("prefill_pool_gather", "prefill_index_paged_topk"),
    "pool-short-only": ("prefill_pool_direct_rows",),
}


def _check_indexer_trace(root, expected):
    root = Path(root)
    kernels = runpy.run_path(str(root / "kernel_config.py"))["KERNELS"]
    names = {kernel["func_id"]: kernel["name"] for kernel in kernels}
    tasks = json.loads((root / "dfx_outputs" / "deps.json").read_text())["tasks"]
    executed = {names[kernel] for task in tasks for kernel in task["kernel_ids"] if kernel >= 0}
    missing = [prefix for prefix in expected if not any(name.startswith(prefix) for name in executed)]
    forbidden = []
    if expected == TRACE_ROUTES["pool-quartets"]:
        forbidden.extend(name for name in executed if name.startswith(("prefill_pool_candidate_scores", "prefill_pool_pair_scores")))
    if "prefill_pool_gather" not in expected:
        forbidden.extend(name for name in executed if name.startswith("prefill_pool_gather")
                         and not name.startswith("prefill_pool_gather_scores"))
    if expected == ("prefill_pool_direct_rows",):
        forbidden.extend(name for name in executed if name.startswith(
            ("prefill_index_query", "c1a_mx_projection", "prefill_index_mx_scores", "prefill_pool_candidate_scores",
             "prefill_index_cube_scores", "prefill_index_paged_topk")))
    if missing or forbidden:
        raise AssertionError(f"Indexer routing regression: missing={missing}, unexpected={forbidden}")


def validate_packed_indexer():
    global _POOL, _C2A, _ATTEND, _PUBLISHED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, *FULL_BATCH_CASES, *HEAD_CASES), default="interleaved")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--sim", action="store_true", help="Use the A3 simulator")
    parser.add_argument("--output")
    parser.add_argument("--runtime-dir", help="replay a compatible precompiled validation graph")
    parser.add_argument("--golden-data")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()
    torch.set_num_threads(4)
    _PUBLISHED = args.case.startswith("published-")
    _POOL = args.case.startswith("pool-") or _PUBLISHED
    _C2A, _ATTEND = args.case.startswith("c2a-"), args.attention
    exact = ratio_allclose(atol=0, rtol=0, max_error_ratio=0)
    cfg = dict(backend_type="a2a3", execution_mode=args.sim, device_id=args.device, ring_heap=1024 * 1024**2,
               enable_chip_swimlane=args.enable_chip_swimlane)
    verify_route = args.case in TRACE_ROUTES and not (args.compile_only or args.sim)
    if verify_route:
        cfg["enable_dep_gen"] = True
    if args.output:
        cfg.update(save_kernels=True, save_kernels_dir=args.output)
    if args.case in HEAD_CASES:
        if args.attention:
            parser.error("--attention requires a full Indexer case")
        program, specs, reference = check_index_weights, _head_weight_specs(HEAD_CASES[args.case]), _golden_head_weights
        comparisons = dict(projected=_same_bf16_bits)
    else:
        program, specs, reference = check_indexer, make_specs(args.case), golden
        comparisons = dict(ids=exact, counts=exact, indices=exact,
                           attended=ratio_allclose(atol=0.003, rtol=0.015, max_error_ratio=0.001))
    result = run(
        program,
        specs,
        golden_fn=reference,
        config=cfg,
        compare_fn=comparisons,
        golden_data=args.golden_data,
        save_data=args.save_data,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if verify_route:
        _check_indexer_trace(result.work_dir, TRACE_ROUTES[args.case])


if __name__ == "__main__" and any(arg == "--case" or arg.startswith("--case=") for arg in sys.argv[1:]):
    validate_packed_indexer()
elif __name__ == "__main__":
    import argparse
    from pathlib import Path

    from lightning_indexer import compare_index_scores, compare_pool_scores, make_index_case

    from golden import ScalarSpec, TensorSpec, ratio_allclose, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--history", type=int, default=640)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.history < 16:
        parser.error("--history must be at least 16")
    torch.set_num_threads(8)
    records = []
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    signed = torch.cat((midpoints, -midpoints)).repeat(INDEX_DIM // 16)
    source = (signed[None, :] * torch.exp2(torch.arange(16) - 8)[:, None]).bfloat16()
    source[0].zero_()
    source[1] = (signed * 2.0**-120).bfloat16()
    slots = torch.tensor([0, 1, 127, 128, 129, 255, -1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int64)
    cache_specs = [TensorSpec("source", [16, INDEX_DIM], torch.bfloat16, init_value=source),
                   TensorSpec("slots", [16], torch.int64, init_value=slots),
                   TensorSpec("cache", [2, 128, 1, IDX_PACKED], torch.uint8,
                              init_value=torch.full((2, 128, 1, IDX_PACKED), 199, dtype=torch.uint8)),
                   TensorSpec("scales", [2, 128, 1, IDX_SCALES], torch.uint8,
                              init_value=torch.full((2, 128, 1, IDX_SCALES), 17, dtype=torch.uint8)),
                   ScalarSpec("num_tokens", torch.int32, 13)]
    exact = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0)
    cache_result = run(
        l2_index_cache_validation, cache_specs, golden_fn=golden_index_cache_validation,
        config=dict(backend_type=args.platform, execution_mode=args.sim, device_id=args.device),
        compare_fn={"cache": exact, "scales": exact}, compile_only=args.compile_only,
    )
    records.append(dict(stage="cache_publication", passed=cache_result.passed, work_dir=str(cache_result.work_dir)))
    if not cache_result.passed:
        raise RuntimeError(cache_result.error)
    for ties in (False, True):
        values = make_index_case(args.history, ties=ties)
        width = values["table"].shape[1] * 128
        capacity = index_pool_block_capacity(width)
        values.update(query=torch.full((16, INDEX_QUERY_WIDTH), 99, dtype=torch.bfloat16),
                      weights=torch.full((16, INDEX_H), 7.25, dtype=torch.bfloat16),
                      scores=torch.full((16, width), 23.5),
                      c1a=torch.full((16, INDEX_TOPK), -1, dtype=torch.int32),
                      c2a=torch.full((16, INDEX_TOPK), -1, dtype=torch.int32),
                      pool_ids=torch.full((16, capacity), -1, dtype=torch.int32),
                      pool_counts=torch.zeros(16, dtype=torch.int32),
                      pool_scores=torch.full((16, capacity * 8), 23.5),
                      pool_topk=torch.full((16, INDEX_TOPK), -1, dtype=torch.int32),
                      stream_c1a=torch.full((16, INDEX_TOPK), -1, dtype=torch.int32))
        specs = [ScalarSpec(name, torch.int32, value) if name == "num_tokens"
                 else TensorSpec(name, list(value.shape), value.dtype, init_value=value)
                 for name, value in values.items()]
        exact = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0)
        comparisons = {name: exact for name in ("query", "c1a", "c2a", "pool_ids", "pool_counts", "pool_topk", "stream_c1a")}
        comparisons.update(weights=ratio_allclose(atol=0.003, rtol=1.0 / 128.0, max_error_ratio=0.0),
                           scores=compare_index_scores, pool_scores=compare_pool_scores)
        result = run(
            l2_prefill_indexer_validation,
            specs,
            golden_fn=golden_prefill_indexer_validation,
            config=dict(backend_type=args.platform, execution_mode=args.sim, device_id=args.device),
            compare_fn=comparisons,
            compile_only=args.compile_only,
        )
        records.append(dict(ties=ties, history=args.history, passed=result.passed, work_dir=str(result.work_dir)))
        if not result.passed:
            raise RuntimeError(result.error)
    if args.report:
        args.report.write_text(json.dumps(dict(cases=records), indent=2) + "\n")
