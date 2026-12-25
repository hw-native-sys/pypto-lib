# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 decode indexer projections, Top-K selection, and cache quantization."""


from math import gcd

import pypto.language as pl

from config import (
    FLASH as M,
    DECODE_BATCH,
    TP,
    DECODE_SEQ,
    BLOCK_SIZE,
    C4A_COMPRESSOR_BLOCK_SIZE,
    HBG_PROGRAM_CONTEXT_LIMIT,
    FP32_NEG_INF,
    INT8_SCALE_MAX,
    INT8_AMAX_EPS,
)
from decode_indexer_compressor import indexer_compressor

# Dynamic shape variables.
B_DYN = pl.dynamic("B_DYN")
T_DYN = pl.dynamic("T_DYN")  # T = B * S

# model config
B = DECODE_BATCH // TP
S = DECODE_SEQ
T = B * S
D = M.hidden_size
Q_LORA = M.q_lora_rank
ROPE_HEAD_DIM = M.qk_rope_head_dim
IDX_N_HEADS = M.index_n_heads
IDX_HEAD_DIM = M.index_head_dim
IDX_NOPE_HEAD_DIM = M.index_nope_head_dim
WEIGHTS_SCALE = M.index_weights_scale
MAX_SEQ_LEN = M.max_position_embeddings

# kernel constants
COMPRESS_RATIO = 4   # the indexer only runs on ratio-4 layers
IDX_TOPK = M.index_topk
INNER_OVERLAP = COMPRESS_RATIO == 4
INNER_COFF = 1 + int(INNER_OVERLAP)
INNER_HEAD_DIM = IDX_HEAD_DIM
INNER_OUT_DIM = INNER_COFF * INNER_HEAD_DIM
INNER_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
INNER_STATE_LEN = INNER_COFF * COMPRESS_RATIO
INNER_STATE_STORAGE_LEN = INNER_STATE_LEN + S
INNER_STATE_MAX_BLOCKS = (
    INNER_STATE_STORAGE_LEN + INNER_STATE_BLOCK_SIZE - 1
) // INNER_STATE_BLOCK_SIZE
INNER_STATE_BLOCK_NUM_DYN = pl.dynamic("INNER_STATE_BLOCK_NUM_DYN")
INNER_STATE_DIM = 2 * INNER_OUT_DIM

IDX_MAX_ROWS = MAX_SEQ_LEN // COMPRESS_RATIO
IDX_MAX_BLOCKS = (IDX_MAX_ROWS + BLOCK_SIZE - 1) // BLOCK_SIZE
IDX_CACHE_BLOCK_NUM_DYN = pl.dynamic("IDX_CACHE_BLOCK_NUM_DYN")

# tiling
CACHE_TILE = min(64, BLOCK_SIZE)
T_PAD = ((T + 16 - 1) // 16) * 16
MM_ROW_TILE = 16
QR_MM_ROW_TILE = 128
QR_MM_N_TILE = 256
QR_MM_T_PAD = ((T + QR_MM_ROW_TILE - 1) // QR_MM_ROW_TILE) * QR_MM_ROW_TILE
DEQUANT_T_TILE = 8
HEAD_DIM_TILE = 32
WEIGHTS_OK = 4  # Weights-projection K tile count
WEIGHTS_K_TILE = D // WEIGHTS_OK
D_TILE = gcd(512, WEIGHTS_K_TILE)
QH_QUANT_TILE = 96
QH_QUANT_WORKERS = 48  # Query Hadamard quantization workers
QR_PROJ_WORKERS = 24  # Query projection workers
QH_MM_TILE = 64  # Query Hadamard cube tile
QH_WORKERS = 24  # Query Hadamard matmul workers
WEIGHTS_WORKERS = 24  # Weights-projection workers
TP1_WEIGHTS_WORKERS = 8  # TP1 weights-projection workers
DQ_ROPE_H_TILE = 4  # heads per fused query dequant + RoPE unit
DQ_ROPE_WORKERS = 48  # fused query dequant + RoPE workers
TOPK_PAIR_WIDTH = 2 * IDX_TOPK

# Top-K geometry.
TOPK_CANDIDATES_PER_LEAF = 8192
TOPK_MAX_CANDIDATES = IDX_MAX_ROWS
TOPK_MAX_LEAVES = (
    TOPK_MAX_CANDIDATES + TOPK_CANDIDATES_PER_LEAF - 1
) // TOPK_CANDIDATES_PER_LEAF
TOPK_ROWS_PER_QUERY = TOPK_MAX_LEAVES * 2
TOPK_QUERY_WORKERS = 48  # Top-K query-merge workers
TOPK_ARENA_ROWS = T_PAD * TOPK_ROWS_PER_QUERY
TOPK_SCORE_WORKERS = 24  # Top-K score workers
SCORE_TILE = 256
STREAM_TILE = 1024  # Contiguous candidates per two-slot transfer.
STREAM_PANEL_TILE = 64  # M384 QK and the preceding reduction fit L0C together.
BUFFERED_SCORE_TILE = 768
BUFFERED_SCORE_LANE_TILE = BUFFERED_SCORE_TILE // 2
BUFFERED_SCORE_SCALE = 1024.0
BUFFERED_QUERY_TILE = min(2, S)
BUFFERED_HEAD_TILE = BUFFERED_QUERY_TILE * IDX_N_HEADS
SCORE_READY_EVENT = 0
SCORE_CONSUMED_EVENT = 1
SCORE_LANE_ROWS = SCORE_TILE // 2
# Query tokens scored against one Key tile. Adjacent query-head rows are split
# into two QK panels, with matching block-diagonal coefficient panels accumulated
# into one score tile. T is B * S, so an even S pairs for every batch size; an odd
# S scores one token at a time with a single active coefficient row.
SCORE_QUERY_TILE = 2 if S % 2 == 0 else 1
SCORE_HEAD_TILE = SCORE_QUERY_TILE * IDX_N_HEADS // 2
STREAM_QUERY_TILE = 6 if S == 6 else 2
STREAM_SPLIT_ROWS = STREAM_QUERY_TILE * IDX_N_HEADS // 2
STREAM_ENABLED = int(TP == 1 and S == 6)
STREAM_COEF_ROWS = (T_PAD + STREAM_QUERY_TILE - 1) // STREAM_QUERY_TILE * MM_ROW_TILE
SCORE_ARENA_ROWS = max(T_PAD, TOPK_SCORE_WORKERS * SCORE_QUERY_TILE * 2)
# Cube score reduction. FIXPIPE drains the INT32 QK accumulator into an FP16 Mat
# tile, applying ReLU on the accumulator and this dequantization scale on the way
# out; 1/1024 keeps the widest INT8x128 dot product inside the FP16 range. The
# head coefficient carries the reciprocal so no post-scale is needed, and the
# 1024x lift keeps small coefficients clear of FP16 subnormals.
SCORE_FIXPIPE_SCALE = 1.0 / 1024
SCORE_COEF_SCALE = 1024.0


@pl.jit.inline
def merge2_top512_pairs(
    pair_arena: pl.Tensor,
    left_slot: pl.Scalar[pl.INDEX],
    right_slot: pl.Scalar[pl.INDEX],
    output_slot: pl.Scalar[pl.INDEX],
) -> None:
    """Merge two arena rows and store their exact Top-512 pair row."""
    left = pl.load(
        pair_arena, [left_slot, 0], [1, TOPK_PAIR_WIDTH]
    )
    right = pl.load(
        pair_arena, [right_slot, 0], [1, TOPK_PAIR_WIDTH]
    )
    merge_tmp = pl.tile.create([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
    merged_all = pl.tile.mrgsort(left, right, tmp=merge_tmp)
    merged = pl.tile.slice(
        merged_all, [1, TOPK_PAIR_WIDTH], [0, 0]
    )
    pl.store(merged, [output_slot, 0], pair_arena)


@pl.jit.inline
def indexer_topk_half_leaf(
    score_arena: pl.Tensor[[SCORE_ARENA_ROWS, TOPK_CANDIDATES_PER_LEAF], pl.FP32],
    pair_arena: pl.Tensor[[TOPK_ARENA_ROWS, TOPK_PAIR_WIDTH], pl.FP32],
    score_row: pl.Scalar[pl.INDEX],
    logical_begin: pl.Scalar[pl.INDEX],
    valid_count: pl.Scalar[pl.INDEX],
    output_slot: pl.Scalar[pl.INDEX],
) -> None:
    """Sort a contiguous half-leaf and store its Top-K pairs."""
    logical_begin_i32 = pl.cast(logical_begin, pl.INT32)
    if valid_count <= 512 and IDX_TOPK == 512:
        short_indices = pl.add(pl.tile.arange(0, [1, 512], dtype=pl.INT32), logical_begin_i32)
        short_raw = pl.load(score_arena, [score_row, 0], [1, 512], valid_shape=[1, valid_count])
        short_scores = pl.tile.fillpad(short_raw, pad_value=pl.PadValue.min)
        short_scores = pl.maximum(short_scores, FP32_NEG_INF)
        short_pairs = pl.sort32(short_scores, pl.reinterpret_view(short_indices, pl.UINT32))
        short_pairs = pl.mrgsort(short_pairs, block_len=64)
        short_pairs = pl.mrgsort(short_pairs, block_len=256)
        pl.store(short_pairs, [output_slot, 0], pair_arena)
    elif valid_count <= 1024:
        small_indices = pl.add(pl.tile.arange(0, [1, 1024], dtype=pl.INT32), logical_begin_i32)
        small_raw = pl.load(score_arena, [score_row, 0], [1, 1024], valid_shape=[1, valid_count])
        small_scores = pl.tile.fillpad(small_raw, pad_value=pl.PadValue.min)
        small_scores = pl.maximum(small_scores, FP32_NEG_INF)
        small_pairs = pl.sort32(small_scores, pl.reinterpret_view(small_indices, pl.UINT32))
        small_pairs = pl.mrgsort(small_pairs, block_len=64)
        small_pairs = pl.mrgsort(small_pairs, block_len=256)
        small_left = pl.tile.slice(small_pairs, [1, 1024], [0, 0])
        small_right = pl.tile.slice(small_pairs, [1, 1024], [0, 1024])
        small_tmp = pl.tile.create([1, 2048], dtype=pl.FP32)
        small_merged = pl.tile.mrgsort(small_left, small_right, tmp=small_tmp)
        small_top = pl.tile.slice(small_merged, [1, TOPK_PAIR_WIDTH], [0, 0])
        pl.store(small_top, [output_slot, 0], pair_arena)
    elif valid_count <= 2048:
        leaf_indices = pl.add(pl.tile.arange(0, [1, 2048], dtype=pl.INT32), logical_begin_i32)
        leaf_scores_raw = pl.load(score_arena, [score_row, 0], [1, 2048], valid_shape=[1, valid_count])
        leaf_scores = pl.tile.fillpad(leaf_scores_raw, pad_value=pl.PadValue.min)
        leaf_scores = pl.maximum(leaf_scores, FP32_NEG_INF)
        pairs = pl.sort32(leaf_scores, pl.reinterpret_view(leaf_indices, pl.UINT32))
        pairs = pl.mrgsort(pairs, block_len=64)
        pairs = pl.mrgsort(pairs, block_len=256)
        pairs = pl.mrgsort(pairs, block_len=1024)
        pl.store(pl.tile.slice(pairs, [1, TOPK_PAIR_WIDTH], [0, 0]), [output_slot, 0], pair_arena)
    elif valid_count <= 4096:
        medium_indices = pl.add(pl.tile.arange(0, [1, 4096], dtype=pl.INT32), logical_begin_i32)
        medium_scores_raw = pl.load(score_arena, [score_row, 0], [1, 4096], valid_shape=[1, valid_count])
        medium_scores = pl.tile.fillpad(medium_scores_raw, pad_value=pl.PadValue.min)
        medium_scores = pl.maximum(medium_scores, FP32_NEG_INF)
        medium_pairs = pl.sort32(medium_scores, pl.reinterpret_view(medium_indices, pl.UINT32))
        medium_pairs = pl.mrgsort(medium_pairs, block_len=64)
        medium_pairs = pl.mrgsort(medium_pairs, block_len=256)
        medium_pairs = pl.mrgsort(medium_pairs, block_len=1024)
        medium_left = pl.tile.slice(medium_pairs, [1, TOPK_PAIR_WIDTH], [0, 0])
        medium_right = pl.tile.slice(medium_pairs, [1, TOPK_PAIR_WIDTH], [0, 4096])
        medium_tmp = pl.tile.create([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
        medium_merged = pl.tile.mrgsort(medium_left, medium_right, tmp=medium_tmp)
        pl.store(pl.tile.slice(medium_merged, [1, TOPK_PAIR_WIDTH], [0, 0]), [output_slot, 0], pair_arena)


@pl.jit.inline
def stream_leaf_plan(history: pl.Scalar[pl.INDEX], groups: pl.Scalar[pl.INDEX]):
    """Balance candidate tiles across complete score-worker waves."""
    tiles = (history + STREAM_TILE - 1) // STREAM_TILE
    leaves = pl.max((history + TOPK_CANDIDATES_PER_LEAF - 1) // TOPK_CANDIDATES_PER_LEAF, 1)
    multiple = pl.max((TOPK_SCORE_WORKERS + groups - 1) // groups, 1)
    balanced = (leaves + multiple - 1) // multiple * multiple
    if balanced <= TOPK_MAX_LEAVES and balanced <= tiles:
        leaves = balanced
    per_leaf = TOPK_CANDIDATES_PER_LEAF // STREAM_TILE
    extra = 0
    if multiple > 1:
        per_leaf = tiles // leaves
        extra = tiles % leaves
    if groups == 24 and history <= 65536:
        leaves = 1
        per_leaf = tiles
        extra = 0
    return leaves, per_leaf, extra


@pl.jit.inline
def indexer_topk_query_merge_one(
    query: pl.Scalar[pl.INDEX],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_seq_lens: pl.Tensor[[B_DYN], pl.INT32],
    pair_arena: pl.Tensor[[TOPK_ARENA_ROWS, TOPK_PAIR_WIDTH], pl.FP32],
    topk_scores: pl.Tensor[[T_DYN, IDX_TOPK], pl.FP32],
    topk_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    roots_per_leaf: pl.constexpr,
):
    """Merge half-leaf roots and materialize one query's Top-512."""
    batch_idx = query // S
    position = pl.read(position_ids, [query])
    cache_len = pl.read(kv_seq_lens, [batch_idx]) // COMPRESS_RATIO
    cache_bound = pl.min(cache_len, (position + 1) // COMPRESS_RATIO)
    visible_count = pl.min(cache_bound, TOPK_MAX_CANDIDATES)
    if visible_count > 0:
        leaf_count = (visible_count + TOPK_CANDIDATES_PER_LEAF - 1) // TOPK_CANDIDATES_PER_LEAF
        if roots_per_leaf == 1:
            groups = pl.tensor.dim(position_ids, 0) // STREAM_QUERY_TILE
            last_query = query // STREAM_QUERY_TILE * STREAM_QUERY_TILE + STREAM_QUERY_TILE - 1
            last_position = pl.read(position_ids, [last_query])
            group_visible = pl.max(pl.min(pl.min(cache_len, (last_position + 1) // COMPRESS_RATIO), TOPK_MAX_CANDIDATES), 0)
            leaf_count, _leaf_tiles, _extra = stream_leaf_plan(group_visible, groups)
        half_count = leaf_count * roots_per_leaf
        arena_base = query * TOPK_ROWS_PER_QUERY
        for child in pl.range(1, half_count):
            merge2_top512_pairs(pair_arena, arena_base, arena_base + child, arena_base)

        root_slot = arena_base
        root_pairs = pl.load(pair_arena, [root_slot, 0], [1, TOPK_PAIR_WIDTH])
        root_scores = pl.tile.gather_mask(root_pairs, mask_pattern=pl.tile.MaskPattern.P0101, output_dtype=pl.FP32)
        pl.store(root_scores, [query, 0], topk_scores)
        root_indices = pl.tile.gather_mask(root_pairs, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        if visible_count >= IDX_TOPK:
            pl.store(root_indices, [query, 0], topk_indices)
        else:
            output_indices = pl.tile.full([1, IDX_TOPK], dtype=pl.INT32, value=-1)
            for lane in pl.range(visible_count):
                pl.tile.write(output_indices, [0, lane], pl.tile.read(root_indices, [0, lane]))
            pl.store(output_indices, [query, 0], topk_indices)
    else:
        pl.store(pl.tile.full([1, IDX_TOPK], dtype=pl.FP32, value=FP32_NEG_INF), [query, 0], topk_scores)
        pl.store(pl.tile.full([1, IDX_TOPK], dtype=pl.INT32, value=-1), [query, 0], topk_indices)


@pl.jit.incore
def indexer_topk_query_merge(
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_seq_lens: pl.Tensor[[B_DYN], pl.INT32],
    pair_arena: pl.Tensor[[TOPK_ARENA_ROWS, TOPK_PAIR_WIDTH], pl.FP32],
    topk_scores: pl.Tensor[[T_DYN, IDX_TOPK], pl.FP32],
    topk_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
    roots_per_leaf: pl.constexpr,
):
    """Merge query roots on one persistent worker per physical AIV."""
    worker = pl.tile.get_block_idx()
    query_count = pl.tensor.dim(position_ids, 0)
    for query in pl.range(worker, query_count, TOPK_QUERY_WORKERS):
        indexer_topk_query_merge_one(
            query,
            position_ids,
            kv_seq_lens,
            pair_arena,
            topk_scores,
            topk_indices,
            roots_per_leaf,
        )


@pl.jit.inline
def indexer_topk_leaf_publish(
    score_arena: pl.Tensor[[SCORE_ARENA_ROWS, TOPK_CANDIDATES_PER_LEAF], pl.FP32],
    query: pl.Scalar[pl.INDEX],
    valid_count: pl.Scalar[pl.INDEX],
    topk_scores: pl.Tensor[[T_DYN, IDX_TOPK], pl.FP32],
    topk_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
) -> None:
    """Sort one populated leaf and directly publish its Top-K pairs."""
    if valid_count <= 2048:
        short_indices = pl.tile.arange(0, [1, 2048], dtype=pl.INT32)
        short_raw = pl.load(score_arena, [query, 0], [1, 2048], valid_shape=[1, valid_count])
        short_scores = pl.tile.fillpad(short_raw, pad_value=pl.PadValue.min)
        short_scores = pl.maximum(short_scores, FP32_NEG_INF)
        short_pairs = pl.sort32(short_scores, pl.reinterpret_view(short_indices, pl.UINT32))
        short_pairs = pl.mrgsort(short_pairs, block_len=64)
        short_pairs = pl.mrgsort(short_pairs, block_len=256)
        short_pairs = pl.mrgsort(short_pairs, block_len=1024)
        short_top = pl.tile.slice(short_pairs, [1, TOPK_PAIR_WIDTH], [0, 0])
        short_values = pl.tile.gather_mask(short_top, mask_pattern=pl.tile.MaskPattern.P0101, output_dtype=pl.FP32)
        short_selected = pl.tile.gather_mask(short_top, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        pl.store(short_values, [query, 0], topk_scores)
        if valid_count >= IDX_TOPK:
            pl.store(short_selected, [query, 0], topk_indices)
        else:
            short_output = pl.tile.full([1, IDX_TOPK], dtype=pl.INT32, value=-1)
            for lane in pl.range(valid_count):
                pl.tile.write(short_output, [0, lane], pl.tile.read(short_selected, [0, lane]))
            pl.store(short_output, [query, 0], topk_indices)
    elif valid_count <= 4096:
        prefix_raw = pl.load(score_arena, [query, 0], [1, 2048])
        prefix_scores = pl.maximum(prefix_raw, FP32_NEG_INF)
        prefix_begin = pl.cast(0, pl.INT32)
        prefix_top = indexer_stream_sort_top512(prefix_scores, prefix_begin)
        tail_count = valid_count - 2048
        tail_raw = pl.load(score_arena, [query, 2048], [1, 2048], valid_shape=[1, tail_count])
        tail_scores = pl.maximum(pl.tile.fillpad(tail_raw, pad_value=pl.PadValue.min), FP32_NEG_INF)
        tail_begin = pl.cast(2048, pl.INT32)
        tail_valid = pl.cast(tail_count, pl.INT32)
        tail_top = indexer_stream_partial_sort_top512(tail_scores, tail_begin, tail_valid)
        merge_tmp = pl.tile.create([1, 2 * TOPK_PAIR_WIDTH], dtype=pl.FP32)
        merged = pl.tile.mrgsort(prefix_top, tail_top, tmp=merge_tmp)
        medium_top = pl.tile.slice(merged, [1, TOPK_PAIR_WIDTH], [0, 0])
        medium_values = pl.tile.gather_mask(medium_top, mask_pattern=pl.tile.MaskPattern.P0101, output_dtype=pl.FP32)
        medium_selected = pl.tile.gather_mask(medium_top, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        pl.store(medium_values, [query, 0], topk_scores)
        pl.store(medium_selected, [query, 0], topk_indices)
    else:
        full_indices = pl.tile.arange(0, [1, TOPK_CANDIDATES_PER_LEAF], dtype=pl.INT32)
        full_raw = pl.load(score_arena, [query, 0], [1, TOPK_CANDIDATES_PER_LEAF], valid_shape=[1, valid_count])
        full_scores = pl.tile.fillpad(full_raw, pad_value=pl.PadValue.min)
        full_min = pl.tile.full([1, TOPK_CANDIDATES_PER_LEAF], dtype=pl.FP32, value=FP32_NEG_INF)
        full_scores = pl.maximum(full_scores, full_min)
        full_pairs = pl.sort32(full_scores, pl.reinterpret_view(full_indices, pl.UINT32))
        full_pairs = pl.mrgsort(full_pairs, block_len=64)
        full_pairs = pl.mrgsort(full_pairs, block_len=256)
        full_pairs = pl.mrgsort(full_pairs, block_len=1024)
        full_pairs = pl.mrgsort(full_pairs, block_len=4096)
        full_top = pl.tile.slice(full_pairs, [1, TOPK_PAIR_WIDTH], [0, 0])
        full_values = pl.tile.gather_mask(full_top, mask_pattern=pl.tile.MaskPattern.P0101, output_dtype=pl.FP32)
        full_selected = pl.tile.gather_mask(full_top, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        pl.store(full_values, [query, 0], topk_scores)
        pl.store(full_selected, [query, 0], topk_indices)


@pl.jit.incore
def indexer_topk_single_leaf_publish(
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_seq_lens: pl.Tensor[[B_DYN], pl.INT32],
    score_arena: pl.Tensor[[SCORE_ARENA_ROWS, TOPK_CANDIDATES_PER_LEAF], pl.FP32],
    topk_scores: pl.Tensor[[T_DYN, IDX_TOPK], pl.FP32],
    topk_indices: pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32],
):
    """Sort a single leaf and publish each query's Top-512 directly."""
    worker = pl.tile.get_block_idx()
    query_count = pl.tensor.dim(position_ids, 0)
    for query in pl.range(worker, query_count, TOPK_QUERY_WORKERS):
        position = pl.read(position_ids, [query])
        cache_len = pl.read(kv_seq_lens, [query // S]) // COMPRESS_RATIO
        visible_count = pl.max(pl.min(cache_len, (position + 1) // COMPRESS_RATIO), 0)
        if visible_count > 0:
            indexer_topk_leaf_publish(score_arena, query, visible_count, topk_scores, topk_indices)
        else:
            pl.store(pl.tile.full([1, IDX_TOPK], dtype=pl.FP32, value=FP32_NEG_INF), [query, 0], topk_scores)
            pl.store(pl.tile.full([1, IDX_TOPK], dtype=pl.INT32, value=-1), [query, 0], topk_indices)


@pl.jit.inline(auto_scope=False)
def stream_scale_layout(
    block_table: pl.Tensor[[B_DYN, IDX_MAX_BLOCKS], pl.INT32],
    batch: pl.Scalar[pl.INDEX],
    page_begin: pl.Scalar[pl.INDEX],
    pages: pl.Scalar[pl.INDEX],
    physical_pages: pl.Scalar[pl.INDEX],
    batch_stride: pl.Scalar[pl.INDEX],
):
    """Prove stride-one or batch-strided physical pages for this leaf."""
    first_page = pl.cast(0, pl.INDEX)
    proven_stride = pl.cast(0, pl.INT32)
    if physical_pages <= 16777216:
        first = pl.cast(pl.read(block_table, [batch, page_begin]), pl.INDEX)
        last = pl.cast(pl.read(block_table, [batch, page_begin + pages - 1]), pl.INDEX)
        trial_stride = pl.cast(1, pl.INDEX)
        if pages > 1:
            second = pl.cast(pl.read(block_table, [batch, page_begin + 1]), pl.INDEX)
            trial_stride = second - first
        final_page = first + (pages - 1) * trial_stride
        stride_supported = trial_stride == 1 or trial_stride == batch_stride
        if stride_supported and trial_stride > 0 and first >= 0 and final_page < physical_pages and last == final_page:
            first_page = first
            proven_stride = pl.cast(trial_stride, pl.INT32)
            for proof_start in pl.range(0, pages, 256):
                proof_count = pl.min(256, pages - proof_start)
                page_ids = pl.load(block_table, [batch, page_begin + proof_start], [1, 256], valid_shape=[1, proof_count])
                page_offsets = pl.cast(pl.tile.arange(0, [1, 256], dtype=pl.INT32), pl.FP32)
                first_i32 = pl.cast(first + proof_start * trial_stride, pl.INT32)
                trial_stride_i32 = pl.cast(trial_stride, pl.INT32)
                page_steps = pl.mul(page_offsets, pl.cast(trial_stride_i32, pl.FP32))
                expected_full = pl.add(page_steps, pl.cast(first_i32, pl.FP32))
                expected = pl.set_validshape(expected_full, 1, proof_count)
                difference = pl.abs(pl.sub(pl.cast(page_ids, pl.FP32), expected))
                proof_ones = pl.tile.full([8, 256], dtype=pl.FP32, value=1.0)
                proof_ones = pl.set_validshape(proof_ones, 1, proof_count)
                proof_rows = pl.col_expand_mul(proof_ones, difference)
                proof_rows = pl.set_validshape(proof_rows, 1, proof_count)
                proof_tmp = pl.create_tile([8, 256], dtype=pl.FP32)
                max_difference = pl.row_max(proof_rows, proof_tmp)
                if pl.tile.read(max_difference, [0, 0]) != 0.0:
                    proven_stride = pl.cast(0, pl.INT32)
    return first_page, proven_stride


@pl.jit.inline(auto_scope=False)
def indexer_stream_sort_top512(values: pl.Tile[[1, 2048], pl.FP32], begin: pl.Scalar[pl.INT32]):
    indices = pl.tile.add(pl.tile.arange(0, [1, 2048], dtype=pl.INT32), begin)
    pairs = pl.tile.sort32(values, pl.tile.reinterpret_view(indices, pl.UINT32))
    pairs = pl.tile.mrgsort(pairs, block_len=64)
    pairs = pl.tile.mrgsort(pairs, block_len=256)
    pairs = pl.tile.mrgsort(pairs, block_len=1024)
    root = pl.tile.extract(pairs, 0, 0, [1, 1024], target_memory=pl.Mem.Vec)
    return root

@pl.jit.inline(auto_scope=False)
def indexer_stream_partial_sort_top512(values: pl.Tile[[1, 2048], pl.FP32], begin: pl.Scalar[pl.INT32], valid: pl.Scalar[pl.INT32]):
    if valid <= 512:
        tiny_tile = pl.tile.extract(values, 0, 0, [1, 512], target_memory=pl.Mem.Vec)
        tiny_raw = pl.tile.set_validshape(tiny_tile, 1, pl.cast(valid, pl.INDEX))
        tiny_scores = pl.maximum(pl.tile.fillpad(tiny_raw, pad_value=pl.PadValue.min), FP32_NEG_INF)
        tiny_indices = pl.tile.add(pl.tile.arange(0, [1, 512], dtype=pl.INT32), begin)
        tiny_pairs = pl.tile.sort32(tiny_scores, pl.tile.reinterpret_view(tiny_indices, pl.UINT32))
        tiny_pairs = pl.tile.mrgsort(tiny_pairs, block_len=64)
        tiny_pairs = pl.tile.mrgsort(tiny_pairs, block_len=256)
        root = pl.tile.extract(tiny_pairs, 0, 0, [1, 1024], target_memory=pl.Mem.Vec)
    elif valid <= 1024:
        small_tile = pl.tile.extract(values, 0, 0, [1, 1024], target_memory=pl.Mem.Vec)
        small_raw = pl.tile.set_validshape(small_tile, 1, pl.cast(valid, pl.INDEX))
        small_scores = pl.maximum(pl.tile.fillpad(small_raw, pad_value=pl.PadValue.min), FP32_NEG_INF)
        small_indices = pl.tile.add(pl.tile.arange(0, [1, 1024], dtype=pl.INT32), begin)
        small_pairs = pl.tile.sort32(small_scores, pl.tile.reinterpret_view(small_indices, pl.UINT32))
        small_pairs = pl.tile.mrgsort(small_pairs, block_len=64)
        small_pairs = pl.tile.mrgsort(small_pairs, block_len=256)
        small_left = pl.tile.extract(small_pairs, 0, 0, [1, 1024], target_memory=pl.Mem.Vec)
        small_right = pl.tile.extract(small_pairs, 0, 1024, [1, 1024], target_memory=pl.Mem.Vec)
        small_tmp = pl.tile.create([1, 2048], dtype=pl.FP32)
        small_merged = pl.tile.mrgsort(small_left, small_right, tmp=small_tmp)
        root = pl.tile.extract(small_merged, 0, 0, [1, 1024], target_memory=pl.Mem.Vec)
    else:
        root = indexer_stream_sort_top512(values, begin)
    return root


@pl.jit.inline(auto_scope=False)
def indexer_score_topk_stream(
    qr_hadamard_i8: pl.Tensor[[T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], pl.INT8],
    score_coefficient: pl.Tensor[[STREAM_COEF_ROWS, IDX_N_HEADS * STREAM_QUERY_TILE], pl.FP16],
    idx_kv_cache: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8],
    idx_kv_scale: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[B_DYN, IDX_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_seq_lens: pl.Tensor[[B_DYN], pl.INT32],
    pair_arena: pl.Tensor[[TOPK_ARENA_ROWS, TOPK_PAIR_WIDTH], pl.FP32],
    qh_quant_tid: pl.Scalar[pl.TASK_ID],
    weights_tid: pl.Scalar[pl.TASK_ID],
    cache_write_tid: pl.Scalar[pl.TASK_ID],
    max_leaves: pl.Scalar[pl.INDEX],
):
    """Stream contiguous score panels into one UB Top-K root per query/leaf."""
    b_dim = pl.tensor.dim(idx_block_table, 0)
    cache_rows = pl.tensor.dim(idx_kv_cache, 0) * BLOCK_SIZE
    table_len = b_dim * IDX_MAX_BLOCKS
    kv_cache_i8_flat = pl.reshape(idx_kv_cache, [cache_rows, IDX_HEAD_DIM])
    kv_scale_row = pl.reshape(idx_kv_scale, [1, cache_rows])
    scale_batch_layout = pl.cast(cache_rows % (b_dim * BLOCK_SIZE) == 0, pl.INT32)
    scale_page_cols = BLOCK_SIZE
    if scale_batch_layout != 0:
        scale_page_cols = b_dim * BLOCK_SIZE
    kv_scale_pages = pl.reshape(idx_kv_scale, [cache_rows // scale_page_cols, scale_page_cols])
    idx_block_table_flat = pl.reshape(idx_block_table, [table_len])
    transfer = pl.create_tensor(
        [TOPK_SCORE_WORKERS * 2 * STREAM_QUERY_TILE, STREAM_TILE], dtype=pl.FP32
    )
    ffts = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(
        TOPK_SCORE_WORKERS, name_hint="indexer_score_topk_stream",
        deps=[qh_quant_tid, weights_tid, cache_write_tid], allow_early_resolve=True,
    ) as stream_tid:
        worker = pl.tile.get_block_idx()
        query_count = pl.tensor.dim(position_ids, 0)
        pl.system.set_ffts(ffts)
        for item in pl.range(worker, query_count // STREAM_QUERY_TILE * max_leaves, TOPK_SCORE_WORKERS):
            # Visit all query groups for each leaf before moving to the next
            # leaf so short causal tails do not skew the persistent workers.
            query_groups = query_count // STREAM_QUERY_TILE
            query = item % query_groups * STREAM_QUERY_TILE
            leaf = item // query_groups
            batch = query // S
            cache_len = pl.read(kv_seq_lens, [batch]) // COMPRESS_RATIO
            position = pl.read(position_ids, [query + STREAM_QUERY_TILE - 1])
            visible = pl.max(pl.min(pl.min(cache_len, (position + 1) // COMPRESS_RATIO), TOPK_MAX_CANDIDATES), 0)
            leaf_count, leaf_tiles, extra_tiles = stream_leaf_plan(visible, query_groups)
            begin = (leaf * leaf_tiles + pl.min(leaf, extra_tiles)) * STREAM_TILE
            if leaf < leaf_count and begin < visible:
                valid = pl.min(visible - begin, (leaf_tiles + pl.cast(leaf < extra_tiles, pl.INDEX)) * STREAM_TILE)
                steps = (valid + STREAM_TILE - 1) // STREAM_TILE
                query_l1 = pl.tile.load(qr_hadamard_i8, [query * IDX_N_HEADS, 0], [STREAM_QUERY_TILE * IDX_N_HEADS, IDX_HEAD_DIM], target_memory=pl.Mem.Mat)
                coef_l1 = pl.tile.load(score_coefficient, [query // STREAM_QUERY_TILE * MM_ROW_TILE, 0], [MM_ROW_TILE, STREAM_QUERY_TILE * IDX_N_HEADS], target_memory=pl.Mem.Mat)
                query_left0 = pl.tile.extract(query_l1, 0, 0, [STREAM_SPLIT_ROWS, IDX_HEAD_DIM], target_memory=pl.Mem.Left)
                query_left1 = pl.tile.extract(query_l1, STREAM_SPLIT_ROWS, 0, [STREAM_SPLIT_ROWS, IDX_HEAD_DIM], target_memory=pl.Mem.Left)
                coef_left0 = pl.tile.extract(coef_l1, 0, 0, [MM_ROW_TILE, STREAM_SPLIT_ROWS], target_memory=pl.Mem.Left)
                coef_left1 = pl.tile.extract(coef_l1, 0, STREAM_SPLIT_ROWS, [MM_ROW_TILE, STREAM_SPLIT_ROWS], target_memory=pl.Mem.Left)
                qk_acc0 = pl.tile.create([STREAM_SPLIT_ROWS, STREAM_PANEL_TILE], pl.INT32, target_memory=pl.Mem.Acc)
                qk_acc1 = pl.tile.create([STREAM_SPLIT_ROWS, STREAM_PANEL_TILE], pl.INT32, target_memory=pl.Mem.Acc)
                reduced_acc = pl.tile.create([MM_ROW_TILE, STREAM_PANEL_TILE], pl.FP32, target_memory=pl.Mem.Acc)
                for step in pl.range(steps):
                    if step >= 2:
                        pl.system.sync_wait(SCORE_CONSUMED_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                    transfer_row = (worker * 2 + step % 2) * STREAM_QUERY_TILE
                    # Keep the two Key slots live independently of Score L1.
                    # Stage QK(i) before reducing Score(i-1).
                    key_pool = pl.tile.create([2 * STREAM_PANEL_TILE, IDX_HEAD_DIM], pl.INT8, target_memory=pl.Mem.Mat)
                    previous_score0 = pl.tile.create([STREAM_SPLIT_ROWS, STREAM_PANEL_TILE], pl.FP16, target_memory=pl.Mem.Mat)
                    previous_score1 = pl.tile.create([STREAM_SPLIT_ROWS, STREAM_PANEL_TILE], pl.FP16, target_memory=pl.Mem.Mat)
                    for page in pl.unroll(STREAM_PANEL_TILE // BLOCK_SIZE):
                        logical = pl.min(begin + step * STREAM_TILE + page * BLOCK_SIZE, (visible - 1) // BLOCK_SIZE * BLOCK_SIZE)
                        block = pl.cast(pl.read(idx_block_table_flat, [batch * IDX_MAX_BLOCKS + logical // BLOCK_SIZE]), pl.INDEX)
                        key_pool = pl.tile.gather_row(key_pool, kv_cache_i8_flat, [page * BLOCK_SIZE, 0], [block * BLOCK_SIZE, 0], [BLOCK_SIZE, IDX_HEAD_DIM])
                    for panel in pl.unroll(STREAM_TILE // STREAM_PANEL_TILE):
                        key = pl.tile.extract(pl.tile.transpose_view(key_pool), 0, panel % 2 * STREAM_PANEL_TILE, [IDX_HEAD_DIM, STREAM_PANEL_TILE], target_memory=pl.Mem.Right)
                        if panel + 1 < STREAM_TILE // STREAM_PANEL_TILE:
                            for page in pl.unroll(STREAM_PANEL_TILE // BLOCK_SIZE):
                                logical = pl.min(begin + step * STREAM_TILE + (panel + 1) * STREAM_PANEL_TILE + page * BLOCK_SIZE, (visible - 1) // BLOCK_SIZE * BLOCK_SIZE)
                                block = pl.cast(pl.read(idx_block_table_flat, [batch * IDX_MAX_BLOCKS + logical // BLOCK_SIZE]), pl.INDEX)
                                key_pool = pl.tile.gather_row(key_pool, kv_cache_i8_flat, [(panel + 1) % 2 * STREAM_PANEL_TILE + page * BLOCK_SIZE, 0], [block * BLOCK_SIZE, 0], [BLOCK_SIZE, IDX_HEAD_DIM])
                        current_score0 = pl.tile.create([STREAM_SPLIT_ROWS, STREAM_PANEL_TILE], pl.FP16, target_memory=pl.Mem.Mat)
                        current_score1 = pl.tile.create([STREAM_SPLIT_ROWS, STREAM_PANEL_TILE], pl.FP16, target_memory=pl.Mem.Mat)
                        if panel > 0:
                            previous_right0 = pl.tile.move(previous_score0, target_memory=pl.Mem.Right)
                            previous_right1 = pl.tile.move(previous_score1, target_memory=pl.Mem.Right)
                            qk0 = pl.tile.matmul_acc(qk_acc0, query_left0, key, init_cond=True)
                            current_score0 = pl.tile.assemble(current_score0, qk0, [0, 0], pre_quant=SCORE_FIXPIPE_SCALE, pre_relu=True)
                            qk1 = pl.tile.matmul_acc(qk_acc1, query_left1, key, init_cond=True)
                            current_score1 = pl.tile.assemble(current_score1, qk1, [0, 0], pre_quant=SCORE_FIXPIPE_SCALE, pre_relu=True)
                            reduced_first = pl.tile.matmul_acc(reduced_acc, coef_left0, previous_right0, init_cond=True)
                            reduced = pl.tile.matmul_acc(reduced_first, coef_left1, previous_right1)
                            pl.tile.store(pl.tile.set_validshape(reduced, STREAM_QUERY_TILE, STREAM_PANEL_TILE), [transfer_row, (panel - 1) * STREAM_PANEL_TILE], transfer)
                        else:
                            qk0 = pl.tile.matmul_acc(qk_acc0, query_left0, key, init_cond=True)
                            current_score0 = pl.tile.assemble(current_score0, qk0, [0, 0], pre_quant=SCORE_FIXPIPE_SCALE, pre_relu=True)
                            qk1 = pl.tile.matmul_acc(qk_acc1, query_left1, key, init_cond=True)
                            current_score1 = pl.tile.assemble(current_score1, qk1, [0, 0], pre_quant=SCORE_FIXPIPE_SCALE, pre_relu=True)
                        previous_score0 = current_score0
                        previous_score1 = current_score1
                    last_right0 = pl.tile.move(previous_score0, target_memory=pl.Mem.Right)
                    last_right1 = pl.tile.move(previous_score1, target_memory=pl.Mem.Right)
                    last_first = pl.tile.matmul_acc(reduced_acc, coef_left0, last_right0, init_cond=True)
                    last_reduced = pl.tile.matmul_acc(last_first, coef_left1, last_right1)
                    pl.tile.store(pl.tile.set_validshape(last_reduced, STREAM_QUERY_TILE, STREAM_PANEL_TILE), [transfer_row, STREAM_TILE - STREAM_PANEL_TILE], transfer)
                    pl.system.sync_set(SCORE_READY_EVENT, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                for drain in pl.range(pl.min(steps, 2)):
                    pl.system.sync_wait(SCORE_CONSUMED_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)

        for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            pl.system.set_ffts(ffts)
            for item in pl.range(worker, query_count // STREAM_QUERY_TILE * max_leaves, TOPK_SCORE_WORKERS):
                query_groups = query_count // STREAM_QUERY_TILE
                query = item % query_groups * STREAM_QUERY_TILE
                leaf = item // query_groups
                batch = query // S
                cache_len = pl.read(kv_seq_lens, [batch]) // COMPRESS_RATIO
                last_position = pl.read(position_ids, [query + STREAM_QUERY_TILE - 1])
                visible = pl.max(pl.min(pl.min(cache_len, (last_position + 1) // COMPRESS_RATIO), TOPK_MAX_CANDIDATES), 0)
                leaf_count, leaf_tiles, extra_tiles = stream_leaf_plan(visible, query_groups)
                begin = (leaf * leaf_tiles + pl.min(leaf, extra_tiles)) * STREAM_TILE
                if leaf < leaf_count and begin < visible:
                    valid = pl.min(visible - begin, (leaf_tiles + pl.cast(leaf < extra_tiles, pl.INDEX)) * STREAM_TILE)
                    steps = (valid + STREAM_TILE - 1) // STREAM_TILE
                    scale_pages = (valid + BLOCK_SIZE - 1) // BLOCK_SIZE
                    scale_first, scale_page_stride = stream_scale_layout(idx_block_table, batch, begin // BLOCK_SIZE, scale_pages, cache_rows // BLOCK_SIZE, b_dim)
                    root = pl.tile.full([STREAM_QUERY_TILE // 2, TOPK_PAIR_WIDTH], pl.FP32, value=FP32_NEG_INF)
                    segments = pl.tile.full([STREAM_QUERY_TILE, STREAM_TILE], pl.FP32, value=FP32_NEG_INF)
                    for step in pl.range(steps):
                        if scale_page_stride == 1:
                            scale_valid = pl.min(valid - step * STREAM_TILE, STREAM_TILE)
                            scale_start = scale_first * BLOCK_SIZE + step * STREAM_TILE
                            scale_loaded = pl.load(kv_scale_row, [0, scale_start], [1, STREAM_TILE], valid_shape=[1, scale_valid])
                            scale_full = pl.tile.fillpad(scale_loaded, pad_value=pl.PadValue.zero)
                            scale = pl.yield_(pl.set_validshape(scale_full, 1, STREAM_TILE))
                        else:
                            if scale_page_stride == b_dim and scale_batch_layout != 0:
                                scale_valid = pl.min(valid - step * STREAM_TILE, STREAM_TILE)
                                scale_valid_pages = (scale_valid + BLOCK_SIZE - 1) // BLOCK_SIZE
                                scale_page_row = scale_first // b_dim + step * (STREAM_TILE // BLOCK_SIZE)
                                scale_page_col = (scale_first % b_dim) * BLOCK_SIZE
                                scale_matrix = pl.load(kv_scale_pages, [scale_page_row, scale_page_col], [STREAM_TILE // BLOCK_SIZE, BLOCK_SIZE], valid_shape=[scale_valid_pages, BLOCK_SIZE])
                                scale_matrix_full = pl.tile.set_validshape(scale_matrix, STREAM_TILE // BLOCK_SIZE, BLOCK_SIZE)
                                scale_flat = pl.tile.reshape(scale_matrix_full, [1, STREAM_TILE])
                                scale_tail = pl.tile.set_validshape(scale_flat, 1, scale_valid)
                                scale_full = pl.tile.fillpad(scale_tail, pad_value=pl.PadValue.zero)
                                scale_noncontiguous = pl.yield_(pl.tile.set_validshape(scale_full, 1, STREAM_TILE))
                            else:
                                scale_scattered = pl.tile.create([1, STREAM_TILE], pl.FP32, target_memory=pl.Mem.Vec)
                                for page in pl.unroll(STREAM_TILE // BLOCK_SIZE):
                                    logical = pl.min(begin + step * STREAM_TILE + page * BLOCK_SIZE, (visible - 1) // BLOCK_SIZE * BLOCK_SIZE)
                                    block = pl.cast(pl.read(idx_block_table_flat, [batch * IDX_MAX_BLOCKS + logical // BLOCK_SIZE]), pl.INDEX)
                                    scale_scattered = pl.tile.gather_row(scale_scattered, kv_scale_row, [0, page * BLOCK_SIZE], [0, block * BLOCK_SIZE], [1, BLOCK_SIZE])
                                scale_noncontiguous = pl.yield_(scale_scattered)
                            scale = pl.yield_(scale_noncontiguous)
                        transfer_row = (worker * 2 + step % 2) * STREAM_QUERY_TILE + lane * (STREAM_QUERY_TILE // 2)
                        pl.system.sync_wait(SCORE_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                        raw = pl.tile.load(transfer, [transfer_row, 0], [STREAM_QUERY_TILE // 2, STREAM_TILE])
                        pl.system.sync_set(SCORE_CONSUMED_EVENT, pipe=pl.PipeType.MTE2, ffts_mode=2, core_type=pl.KernelType.AIV)
                        for local in pl.unroll(STREAM_QUERY_TILE // 2):
                            raw_row = pl.tile.extract(raw, local, 0, [1, STREAM_TILE], target_memory=pl.Mem.Vec)
                            scaled = pl.tile.mul(raw_row, scale)
                            segments = pl.tile.assemble(segments, scaled, [local * 2 + step % 2, 0])
                        # Drain an odd final macro-step and mask each query's
                        # causal tail before sorting the contiguous UB segment.
                        if step % 2 == 1 or step + 1 == steps:
                            segment_begin = begin + step // 2 * (2 * STREAM_TILE)
                            for local in pl.unroll(STREAM_QUERY_TILE // 2):
                                position = pl.read(position_ids, [query + lane * (STREAM_QUERY_TILE // 2) + local])
                                query_visible = pl.max(pl.min(pl.min(cache_len, (position + 1) // COMPRESS_RATIO), TOPK_MAX_CANDIDATES), 0)
                                segment_valid = pl.max(pl.min(query_visible - segment_begin, (step % 2 + 1) * STREAM_TILE), 0)
                                if segment_valid > 0:
                                    segment_rows = pl.tile.reshape(segments, [STREAM_QUERY_TILE // 2, 2 * STREAM_TILE])
                                    data = pl.tile.extract(segment_rows, local, 0, [1, 2 * STREAM_TILE], target_memory=pl.Mem.Vec)
                                    data = pl.tile.set_validshape(data, 1, segment_valid)
                                    data = pl.tile.fillpad(data, pad_value=pl.PadValue.min)
                                    data = pl.maximum(data, FP32_NEG_INF)
                                    logical_begin_i32 = pl.cast(segment_begin, pl.INT32)
                                    segment_valid_i32 = pl.cast(segment_valid, pl.INT32)
                                    new_root = indexer_stream_partial_sort_top512(data, logical_begin_i32, segment_valid_i32)
                                    if step < 2:
                                        root = pl.tile.assemble(root, new_root, [local, 0])
                                    else:
                                        tmp = pl.tile.create([1, 2 * TOPK_PAIR_WIDTH], pl.FP32)
                                        old_root = pl.tile.extract(root, local, 0, [1, TOPK_PAIR_WIDTH], target_memory=pl.Mem.Vec)
                                        merged = pl.tile.mrgsort(new_root, old_root, tmp=tmp)
                                        next_root = pl.tile.extract(merged, 0, 0, [1, TOPK_PAIR_WIDTH], target_memory=pl.Mem.Vec)
                                        root = pl.tile.assemble(root, next_root, [local, 0])
                    for local in pl.unroll(STREAM_QUERY_TILE // 2):
                        final_root = pl.tile.extract(root, local, 0, [1, TOPK_PAIR_WIDTH], target_memory=pl.Mem.Vec)
                        pl.tile.store(final_root, [(query + lane * (STREAM_QUERY_TILE // 2) + local) * TOPK_ROWS_PER_QUERY + leaf, 0], pair_arena)
    return stream_tid


@pl.jit.inline(auto_scope=False)
def indexer_score_topk_forest(
    qr_hadamard_i8: pl.Tensor[[T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], pl.INT8],
    qr_hadamard_scale_dq: pl.Tensor[[T_PAD * IDX_N_HEADS, 1], pl.FP32],
    weights: pl.Tensor[[T_PAD, IDX_N_HEADS], pl.FP32],
    score_coefficient: pl.Tensor[
        [T_PAD // SCORE_QUERY_TILE * MM_ROW_TILE, IDX_N_HEADS * SCORE_QUERY_TILE], pl.FP16
    ],
    stream_coefficient: pl.Tensor[[STREAM_COEF_ROWS, IDX_N_HEADS * STREAM_QUERY_TILE], pl.FP16],
    idx_kv_cache: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8],
    idx_kv_scale: pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[B_DYN, IDX_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_seq_lens: pl.Tensor[[B_DYN], pl.INT32],
    topk_scores: pl.Out[pl.Tensor[[T_DYN, IDX_TOPK], pl.FP32]],
    topk_idxs: pl.Out[pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32]],
    qh_quant_tid: pl.Scalar[pl.TASK_ID],
    weights_tid: pl.Scalar[pl.TASK_ID],
    cache_write_tid: pl.Scalar[pl.TASK_ID],
    max_topk_cache_len: pl.Scalar[pl.INDEX],
    stream_score: pl.Scalar[pl.INDEX],
    DEFER_8K: pl.constexpr,
):
    """Score with streamed roots at TP1/S6 long history, otherwise half-leaves."""
    b_dim = pl.tensor.dim(idx_block_table, 0)
    idx_block_num = pl.tensor.dim(idx_kv_cache, 0)
    idx_table_len = b_dim * IDX_MAX_BLOCKS
    kv_cache_i8_flat = pl.reshape(
        idx_kv_cache,
        [idx_block_num * BLOCK_SIZE, IDX_HEAD_DIM],
    )
    idx_cache_rows = idx_block_num * BLOCK_SIZE
    kv_scale_row = pl.reshape(idx_kv_scale, [1, idx_cache_rows])
    idx_block_table_flat = pl.reshape(
        idx_block_table,
        [idx_table_len],
    )
    pair_arena = pl.create_tensor(
        [TOPK_ARENA_ROWS, TOPK_PAIR_WIDTH], dtype=pl.FP32
    )
    # The whole batch uses query rows for one leaf, or private lane rows for multiple leaves.
    score_arena = pl.create_tensor(
        [SCORE_ARENA_ROWS, TOPK_CANDIDATES_PER_LEAF], dtype=pl.FP32
    )
    # The score writers and the publish/merge stage must agree on the arena
    # layout even for a short request in a graph built for multiple leaves.
    single_leaf = pl.cast(max_topk_cache_len <= TOPK_CANDIDATES_PER_LEAF, pl.INDEX)
    large_batch = pl.cast(b_dim >= 64, pl.INDEX)
    long_history = pl.cast(max_topk_cache_len >= 32768, pl.INDEX)
    buffered_score = large_batch * long_history
    if buffered_score > 0:
        buf_workers = pl.min(TOPK_SCORE_WORKERS, pl.system.available_cluster_count())
        buf_score_transfer = pl.create_tensor([TOPK_SCORE_WORKERS * 2 * BUFFERED_HEAD_TILE, BUFFERED_SCORE_TILE], dtype=pl.FP16)
        buf_score_ffts = pl.create_tensor([256], dtype=pl.INT64)
        buf_query_scale_rows = pl.reshape(qr_hadamard_scale_dq, [T_PAD, IDX_N_HEADS])
        with pl.spmd(
            buf_workers,
            name_hint="indexer_score_topk_buffered",
            sync_start=True,
            deps=[qh_quant_tid, weights_tid, cache_write_tid],
            allow_early_resolve=True,
        ) as buffered_leaf_tid:
            buf_worker = pl.tile.get_block_idx()
            buf_query_count = pl.tensor.dim(position_ids, 0)
            buf_max_cache_len = 0
            for buf_batch in pl.range(buf_query_count // S):
                buf_batch_cache_len = pl.read(kv_seq_lens, [buf_batch]) // COMPRESS_RATIO
                buf_max_cache_len = pl.max(buf_max_cache_len, buf_batch_cache_len)
            buf_capped_history = pl.min(buf_max_cache_len, TOPK_MAX_CANDIDATES)
            buf_leaf_count = (buf_capped_history + TOPK_CANDIDATES_PER_LEAF - 1) // TOPK_CANDIDATES_PER_LEAF
            buf_max_leaves = pl.max(buf_leaf_count, 1)
            # Query groups stay within a request, including an odd-S tail.
            buf_groups_per_request = (S + BUFFERED_QUERY_TILE - 1) // BUFFERED_QUERY_TILE
            buf_query_groups = buf_query_count // S * buf_groups_per_request
            pl.system.set_ffts(buf_score_ffts)
            for buf_item in pl.range(buf_worker, buf_query_groups * buf_max_leaves, buf_workers):
                buf_group = buf_item // buf_max_leaves
                buf_leaf = buf_item % buf_max_leaves
                buf_batch_idx = buf_group // buf_groups_per_request
                buf_local_query = (buf_group % buf_groups_per_request) * BUFFERED_QUERY_TILE
                buf_query = buf_batch_idx * S + buf_local_query
                buf_query_rows = pl.min(BUFFERED_QUERY_TILE, S - buf_local_query)
                buf_position = pl.read(position_ids, [buf_query + buf_query_rows - 1])
                buf_cache_len = pl.read(kv_seq_lens, [buf_batch_idx]) // COMPRESS_RATIO
                buf_cache_bound = pl.min(buf_cache_len, (buf_position + 1) // COMPRESS_RATIO)
                buf_visible_count = pl.max(pl.min(buf_cache_bound, TOPK_MAX_CANDIDATES), 0)
                buf_logical_begin = buf_leaf * TOPK_CANDIDATES_PER_LEAF
                if buf_logical_begin < buf_visible_count:
                    buf_valid_count = pl.min(TOPK_CANDIDATES_PER_LEAF, buf_visible_count - buf_logical_begin)
                    buf_tile_count = (buf_valid_count + BUFFERED_SCORE_TILE - 1) // BUFFERED_SCORE_TILE
                    buf_lane_span = pl.min(buf_tile_count * BUFFERED_SCORE_LANE_TILE, TOPK_CANDIDATES_PER_LEAF // 2)
                    buf_lane_stride = single_leaf * BUFFERED_SCORE_LANE_TILE + (1 - single_leaf) * buf_lane_span
                    buf_score_iters = (buf_lane_span + BUFFERED_SCORE_LANE_TILE - 1) // BUFFERED_SCORE_LANE_TILE
                    buf_query_begin = buf_query * IDX_N_HEADS
                    buf_query_vector = pl.load(qr_hadamard_i8, [buf_query_begin, 0], [BUFFERED_HEAD_TILE, IDX_HEAD_DIM], valid_shape=[buf_query_rows * IDX_N_HEADS, IDX_HEAD_DIM], target_memory=pl.MemorySpace.Mat)
                    # Two GM slots; each reuse waits for both AIV loads.
                    # Keep explicit FFTS operations in a plain loop.
                    for buf_score_step in pl.range(buf_score_iters):
                        if buf_score_step >= 2:
                            pl.system.sync_wait(SCORE_CONSUMED_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        buf_score_begin = buf_score_step * BUFFERED_SCORE_LANE_TILE
                        buf_read_begin = buf_score_begin * (1 + single_leaf)
                        buf_kv_i8 = pl.tile.create([BUFFERED_SCORE_TILE, IDX_HEAD_DIM], dtype=pl.INT8, target_memory=pl.MemorySpace.Mat)
                        for buf_page in pl.unroll(BUFFERED_SCORE_TILE // BLOCK_SIZE):
                            buf_page_begin = buf_page * BLOCK_SIZE
                            buf_lane_page = (buf_page_begin // BUFFERED_SCORE_LANE_TILE) * buf_lane_stride + buf_page_begin % BUFFERED_SCORE_LANE_TILE
                            buf_safe_page_begin = pl.min(buf_read_begin + buf_lane_page, ((buf_valid_count - 1) // BLOCK_SIZE) * BLOCK_SIZE)
                            buf_logical_page = (buf_logical_begin + buf_safe_page_begin) // BLOCK_SIZE
                            buf_table_offset = buf_batch_idx * IDX_MAX_BLOCKS + buf_logical_page
                            buf_physical_block = pl.cast(pl.read(idx_block_table_flat, [buf_table_offset]), pl.INDEX)
                            buf_kv_i8 = pl.gather_row(buf_kv_i8, kv_cache_i8_flat, [buf_page_begin, 0], [buf_physical_block * BLOCK_SIZE, 0], [BLOCK_SIZE, IDX_HEAD_DIM])
                        buf_scores = pl.matmul(buf_query_vector, pl.tile.transpose_view(buf_kv_i8), out_dtype=pl.INT32)
                        buf_transfer_row = (buf_worker * 2 + buf_score_step % 2) * BUFFERED_HEAD_TILE
                        # Nonnegative scores cross GM as scaled FP16; the head reduction remains FP32.
                        pl.store(buf_scores, [buf_transfer_row, 0], buf_score_transfer, pre_quant=1.0 / BUFFERED_SCORE_SCALE, pre_relu=True)
                        pl.system.sync_set(SCORE_READY_EVENT, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                    for buf_score_drain in pl.range(pl.min(buf_score_iters, 2)):
                        pl.system.sync_wait(SCORE_CONSUMED_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)

            for buf_score_lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                pl.system.set_ffts(buf_score_ffts)
                for buf_item in pl.range(buf_worker, buf_query_groups * buf_max_leaves, buf_workers):
                    buf_group = buf_item // buf_max_leaves
                    buf_leaf = buf_item % buf_max_leaves
                    buf_batch_idx = buf_group // buf_groups_per_request
                    buf_local_query = (buf_group % buf_groups_per_request) * BUFFERED_QUERY_TILE
                    buf_query = buf_batch_idx * S + buf_local_query
                    buf_query_rows = pl.min(BUFFERED_QUERY_TILE, S - buf_local_query)
                    buf_position = pl.read(position_ids, [buf_query + buf_query_rows - 1])
                    buf_cache_len = pl.read(kv_seq_lens, [buf_batch_idx]) // COMPRESS_RATIO
                    buf_cache_bound = pl.min(buf_cache_len, (buf_position + 1) // COMPRESS_RATIO)
                    buf_visible_count = pl.max(pl.min(buf_cache_bound, TOPK_MAX_CANDIDATES), 0)
                    buf_logical_begin = buf_leaf * TOPK_CANDIDATES_PER_LEAF
                    if buf_logical_begin < buf_visible_count:
                        buf_valid_count = pl.min(TOPK_CANDIDATES_PER_LEAF, buf_visible_count - buf_logical_begin)
                        buf_tile_count = (buf_valid_count + BUFFERED_SCORE_TILE - 1) // BUFFERED_SCORE_TILE
                        buf_lane_span = pl.min(buf_tile_count * BUFFERED_SCORE_LANE_TILE, TOPK_CANDIDATES_PER_LEAF // 2)
                        buf_lane_stride = single_leaf * BUFFERED_SCORE_LANE_TILE + (1 - single_leaf) * buf_lane_span
                        buf_score_iters = (buf_lane_span + BUFFERED_SCORE_LANE_TILE - 1) // BUFFERED_SCORE_LANE_TILE
                        buf_query_scale = pl.load(buf_query_scale_rows, [buf_query, 0], [BUFFERED_QUERY_TILE, IDX_N_HEADS], valid_shape=[buf_query_rows, IDX_N_HEADS])
                        buf_query_weight = pl.load(weights, [buf_query, 0], [BUFFERED_QUERY_TILE, IDX_N_HEADS], valid_shape=[buf_query_rows, IDX_N_HEADS])
                        buf_weighted_scale = pl.mul(buf_query_scale, buf_query_weight)
                        buf_scaled_coefficient = pl.mul(buf_weighted_scale, BUFFERED_SCORE_SCALE)
                        buf_output_stage = pl.tile.create([BUFFERED_QUERY_TILE, BUFFERED_SCORE_LANE_TILE], dtype=pl.FP32)
                        for buf_score_step in pl.range(buf_score_iters):
                            buf_score_begin = buf_score_step * BUFFERED_SCORE_LANE_TILE
                            buf_read_begin = buf_score_begin * (1 + single_leaf)
                            buf_lane_begin = buf_score_lane * buf_lane_stride
                            buf_transfer_row = (buf_worker * 2 + buf_score_step % 2) * BUFFERED_HEAD_TILE
                            pl.system.sync_wait(SCORE_READY_EVENT, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                            buf_kv_scale = pl.tile.create([1, BUFFERED_SCORE_LANE_TILE], dtype=pl.FP32)
                            for buf_member in pl.range(buf_query_rows):
                                buf_member_query = buf_query + buf_member
                                buf_member_position = pl.read(position_ids, [buf_member_query])
                                buf_member_bound = pl.min(buf_cache_len, (buf_member_position + 1) // COMPRESS_RATIO)
                                buf_member_visible = pl.max(pl.min(buf_member_bound, TOPK_MAX_CANDIDATES), 0)
                                buf_member_valid = pl.max(pl.min(buf_member_visible - buf_logical_begin - buf_read_begin - buf_lane_begin, BUFFERED_SCORE_LANE_TILE), 0)
                                buf_member_transfer_row = buf_transfer_row + buf_member * IDX_N_HEADS
                                buf_transfer_col = buf_score_lane * BUFFERED_SCORE_LANE_TILE
                                buf_score_f16 = pl.load(buf_score_transfer, [buf_member_transfer_row, buf_transfer_col], [IDX_N_HEADS, BUFFERED_SCORE_LANE_TILE])
                                if buf_member == 0:
                                    for buf_scale_page in pl.unroll(BUFFERED_SCORE_TILE // (2 * BLOCK_SIZE)):
                                        buf_scale_page_begin = buf_scale_page * BLOCK_SIZE
                                        buf_safe_scale_begin = pl.min(buf_read_begin + buf_lane_begin + buf_scale_page_begin, ((buf_valid_count - 1) // BLOCK_SIZE) * BLOCK_SIZE)
                                        buf_scale_logical_page = (buf_logical_begin + buf_safe_scale_begin) // BLOCK_SIZE
                                        buf_scale_offset = buf_batch_idx * IDX_MAX_BLOCKS + buf_scale_logical_page
                                        buf_scale_block = pl.cast(pl.read(idx_block_table_flat, [buf_scale_offset]), pl.INDEX)
                                        buf_kv_scale = pl.gather_row(buf_kv_scale, kv_scale_row, [0, buf_scale_page_begin], [0, buf_scale_block * BLOCK_SIZE], [1, BLOCK_SIZE])
                                # A GM slot is reusable only after the last member load on both AIVs.
                                if buf_member + 1 == buf_query_rows:
                                    pl.system.sync_set(SCORE_CONSUMED_EVENT, pipe=pl.PipeType.MTE2, ffts_mode=2, core_type=pl.KernelType.AIV)
                                buf_coefficient_row = pl.tile.slice(buf_scaled_coefficient, [1, IDX_N_HEADS], [buf_member, 0], valid_shape=[1, IDX_N_HEADS])
                                buf_coefficient_copy = pl.tile.create([1, IDX_N_HEADS], dtype=pl.FP32)
                                buf_coefficient_copy = pl.tile.assemble(buf_coefficient_copy, buf_coefficient_row, [0, 0])
                                buf_head_coefficient = pl.reshape(buf_coefficient_copy, [IDX_N_HEADS, 1])
                                buf_score_fp32 = pl.cast(buf_score_f16, target_type=pl.FP32, mode="none")
                                buf_score_fp32 = pl.row_expand_mul(buf_score_fp32, buf_head_coefficient)
                                buf_reduce_32_left = pl.tile.slice(buf_score_fp32, [32, BUFFERED_SCORE_LANE_TILE], [0, 0])
                                buf_reduce_32_right = pl.tile.slice(buf_score_fp32, [32, BUFFERED_SCORE_LANE_TILE], [32, 0])
                                buf_reduce_32 = pl.tile.add(buf_reduce_32_left, buf_reduce_32_right)
                                buf_reduce_16_left = pl.tile.slice(buf_reduce_32, [16, BUFFERED_SCORE_LANE_TILE], [0, 0])
                                buf_reduce_16_right = pl.tile.slice(buf_reduce_32, [16, BUFFERED_SCORE_LANE_TILE], [16, 0])
                                buf_reduce_16 = pl.tile.add(buf_reduce_16_left, buf_reduce_16_right)
                                buf_reduce_8_left = pl.tile.slice(buf_reduce_16, [8, BUFFERED_SCORE_LANE_TILE], [0, 0])
                                buf_reduce_8_right = pl.tile.slice(buf_reduce_16, [8, BUFFERED_SCORE_LANE_TILE], [8, 0])
                                buf_reduce_8 = pl.tile.add(buf_reduce_8_left, buf_reduce_8_right)
                                buf_reduce_4_left = pl.tile.slice(buf_reduce_8, [4, BUFFERED_SCORE_LANE_TILE], [0, 0])
                                buf_reduce_4_right = pl.tile.slice(buf_reduce_8, [4, BUFFERED_SCORE_LANE_TILE], [4, 0])
                                buf_reduce_4 = pl.tile.add(buf_reduce_4_left, buf_reduce_4_right)
                                buf_reduce_2_left = pl.tile.slice(buf_reduce_4, [2, BUFFERED_SCORE_LANE_TILE], [0, 0])
                                buf_reduce_2_right = pl.tile.slice(buf_reduce_4, [2, BUFFERED_SCORE_LANE_TILE], [2, 0])
                                buf_reduce_2 = pl.tile.add(buf_reduce_2_left, buf_reduce_2_right)
                                buf_reduce_1_left = pl.tile.slice(buf_reduce_2, [1, BUFFERED_SCORE_LANE_TILE], [0, 0])
                                buf_reduce_1_right = pl.tile.slice(buf_reduce_2, [1, BUFFERED_SCORE_LANE_TILE], [1, 0])
                                buf_score_sum = pl.tile.add(buf_reduce_1_left, buf_reduce_1_right)
                                buf_score_row = pl.mul(pl.reshape(buf_score_sum, [1, BUFFERED_SCORE_LANE_TILE]), buf_kv_scale)
                                buf_output_stage = pl.tile.assemble(buf_output_stage, buf_score_row, [buf_member, 0])
                                buf_private_row = (buf_worker * BUFFERED_QUERY_TILE + buf_member) * 2 + buf_score_lane
                                buf_score_row_id = single_leaf * buf_member_query + (1 - single_leaf) * buf_private_row
                                buf_score_col = single_leaf * (buf_read_begin + buf_lane_begin) + (1 - single_leaf) * buf_score_begin
                                if buf_member_valid > 0:
                                    buf_score_valid = pl.tile.slice(buf_output_stage, [1, BUFFERED_SCORE_LANE_TILE], [buf_member, 0], valid_shape=[1, buf_member_valid])
                                    pl.store(buf_score_valid, [buf_score_row_id, buf_score_col], score_arena)
                        if single_leaf == 0:
                            for buf_member in pl.range(buf_query_rows):
                                buf_member_query = buf_query + buf_member
                                buf_member_position = pl.read(position_ids, [buf_member_query])
                                buf_member_bound = pl.min(buf_cache_len, (buf_member_position + 1) // COMPRESS_RATIO)
                                buf_member_visible = pl.max(pl.min(buf_member_bound, TOPK_MAX_CANDIDATES), 0)
                                buf_half_begin = buf_logical_begin + buf_score_lane * buf_lane_span
                                buf_half_valid = pl.max(pl.min(buf_member_visible - buf_half_begin, buf_lane_span), 0)
                                buf_half_slot = buf_member_query * TOPK_ROWS_PER_QUERY + buf_leaf * 2 + buf_score_lane
                                buf_private_row = (buf_worker * BUFFERED_QUERY_TILE + buf_member) * 2 + buf_score_lane
                                if buf_half_valid > 0:
                                    indexer_topk_half_leaf(score_arena, pair_arena, buf_private_row, buf_half_begin, buf_half_valid, buf_half_slot)
                                else:
                                    buf_empty_pairs = pl.tile.full([1, TOPK_PAIR_WIDTH], dtype=pl.FP32, value=FP32_NEG_INF)
                                    pl.store(buf_empty_pairs, [buf_half_slot, 0], pair_arena)
        score_tid = buffered_leaf_tid
    elif stream_score > 0:
        stream_history = pl.min(max_topk_cache_len, TOPK_MAX_CANDIDATES)
        stream_groups = pl.tensor.dim(position_ids, 0) // STREAM_QUERY_TILE
        stream_leaves, _stream_tiles, _stream_extra = stream_leaf_plan(stream_history, stream_groups)
        score_tid = indexer_score_topk_stream(
            qr_hadamard_i8, stream_coefficient, idx_kv_cache, idx_kv_scale,
            idx_block_table, position_ids, kv_seq_lens, pair_arena,
            qh_quant_tid, weights_tid, cache_write_tid, stream_leaves,
        )
    else:
        score_leaves = pl.max((pl.min(max_topk_cache_len, TOPK_MAX_CANDIDATES) + TOPK_CANDIDATES_PER_LEAF - 1) // TOPK_CANDIDATES_PER_LEAF, 1)
        score_items = pl.tensor.dim(position_ids, 0) // SCORE_QUERY_TILE * score_leaves
        score_workers = pl.min(pl.min(TOPK_SCORE_WORKERS, pl.system.available_cluster_count()), score_items)
        with pl.spmd(
            score_workers,
            name_hint="indexer_score_topk_leaf",
            deps=[qh_quant_tid, weights_tid, cache_write_tid],
            allow_early_resolve=True,
            optimizations=[pl.cross_core_slot(slot_num=4)],
        ) as direct_leaf_tid:
            worker = pl.tile.get_block_idx()
            query_count = pl.tensor.dim(position_ids, 0)
            max_cache_len = 0
            for batch in pl.range(query_count // S):
                batch_cache_len = pl.read(kv_seq_lens, [batch]) // COMPRESS_RATIO
                max_cache_len = pl.max(max_cache_len, batch_cache_len)
            max_leaves = pl.max((pl.min(max_cache_len, TOPK_MAX_CANDIDATES) + TOPK_CANDIDATES_PER_LEAF - 1) // TOPK_CANDIDATES_PER_LEAF, 1)
            for item in pl.range(worker, query_count // SCORE_QUERY_TILE * max_leaves, score_workers):
                query = (item // max_leaves) * SCORE_QUERY_TILE
                leaf = item % max_leaves
                batch_idx = query // S
                # The pair's last token sees the most candidates; each token
                # masks its own tail when it stores.
                position = pl.read(position_ids, [query + SCORE_QUERY_TILE - 1])
                cache_len = pl.read(kv_seq_lens, [batch_idx]) // COMPRESS_RATIO
                cache_bound = pl.min(cache_len, (position + 1) // COMPRESS_RATIO)
                visible_count = pl.max(pl.min(cache_bound, TOPK_MAX_CANDIDATES), 0)
                logical_begin = leaf * TOPK_CANDIDATES_PER_LEAF
                if logical_begin < visible_count:
                    valid_count = pl.min(TOPK_CANDIDATES_PER_LEAF, visible_count - logical_begin)
                    # Each half-leaf must fit the 4096-candidate sort path.
                    lane_span = pl.min(
                        ((valid_count + SCORE_TILE - 1) // SCORE_TILE) * SCORE_LANE_ROWS,
                        TOPK_CANDIDATES_PER_LEAF // 2,
                    )
                    lane_stride = single_leaf * SCORE_LANE_ROWS + (1 - single_leaf) * lane_span
                    query_head_begin = query * IDX_N_HEADS
                    # Load each complete panel once, then extract resident L0A halves.
                    query_mat = pl.tile.load(qr_hadamard_i8, [query_head_begin, 0], [2 * SCORE_HEAD_TILE, IDX_HEAD_DIM], target_memory=pl.Mem.Mat)
                    coefficient_begin = query // SCORE_QUERY_TILE * MM_ROW_TILE
                    coefficient_mat = pl.tile.load(score_coefficient, [coefficient_begin, 0], [MM_ROW_TILE, 2 * SCORE_HEAD_TILE], target_memory=pl.Mem.Mat)
                    query_left_0 = pl.tile.extract(query_mat, 0, 0, [SCORE_HEAD_TILE, IDX_HEAD_DIM], target_memory=pl.Mem.Left)
                    query_left_1 = pl.tile.extract(query_mat, SCORE_HEAD_TILE, 0, [SCORE_HEAD_TILE, IDX_HEAD_DIM], target_memory=pl.Mem.Left)
                    coefficient_left_0 = pl.tile.extract(coefficient_mat, 0, 0, [MM_ROW_TILE, SCORE_HEAD_TILE], target_memory=pl.Mem.Left)
                    coefficient_left_1 = pl.tile.extract(coefficient_mat, 0, SCORE_HEAD_TILE, [MM_ROW_TILE, SCORE_HEAD_TILE], target_memory=pl.Mem.Left)
                    for score_begin in pl.pipeline(0, lane_span, SCORE_LANE_ROWS, stage=2):
                        read_begin = score_begin * (1 + single_leaf)
                        kv_i8 = pl.tile.create(
                            [SCORE_TILE, IDX_HEAD_DIM], pl.INT8, target_memory=pl.Mem.Mat
                        )
                        for page in pl.unroll(SCORE_TILE // BLOCK_SIZE):
                            page_begin = page * BLOCK_SIZE
                            lane_page = (page_begin // SCORE_LANE_ROWS) * lane_stride + page_begin % SCORE_LANE_ROWS
                            safe_page_begin = pl.min(read_begin + lane_page, ((valid_count - 1) // BLOCK_SIZE) * BLOCK_SIZE)
                            logical_page = (logical_begin + safe_page_begin) // BLOCK_SIZE
                            physical_block = pl.cast(pl.read(idx_block_table_flat, [batch_idx * IDX_MAX_BLOCKS + logical_page]), pl.INDEX)
                            physical_row = physical_block * BLOCK_SIZE
                            kv_i8 = pl.tile.gather_row(
                                kv_i8, kv_cache_i8_flat, [page_begin, 0], [physical_row, 0],
                                [BLOCK_SIZE, IDX_HEAD_DIM],
                            )
                        # Independent QK panels share one resident Key tile.
                        kv_transposed = pl.tile.transpose_view(kv_i8)
                        kv_right = pl.tile.move(kv_transposed, target_memory=pl.Mem.Right)
                        score_i32_0 = pl.tile.matmul(query_left_0, kv_right)
                        score_i32_1 = pl.tile.matmul(query_left_1, kv_right)
                        score_relu_0 = pl.tile.create([SCORE_HEAD_TILE, SCORE_TILE], pl.FP16, target_memory=pl.Mem.Mat)
                        score_relu_0 = pl.tile.assemble(score_relu_0, score_i32_0, [0, 0], pre_quant=SCORE_FIXPIPE_SCALE, pre_relu=True)
                        score_relu_1 = pl.tile.create([SCORE_HEAD_TILE, SCORE_TILE], pl.FP16, target_memory=pl.Mem.Mat)
                        score_relu_1 = pl.tile.assemble(score_relu_1, score_i32_1, [0, 0], pre_quant=SCORE_FIXPIPE_SCALE, pre_relu=True)
                        # Accumulate the two disjoint head-panel contributions.
                        score_right_0 = pl.tile.move(score_relu_0, target_memory=pl.Mem.Right)
                        score_right_1 = pl.tile.move(score_relu_1, target_memory=pl.Mem.Right)
                        score_acc = pl.tile.matmul(coefficient_left_0, score_right_0)
                        score_acc = pl.tile.matmul_acc(score_acc, coefficient_left_1, score_right_1)
                        # Each lane owns a contiguous candidate-column range of
                        # the reduced score row.
                        for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                            lane_begin = aiv_id * lane_stride
                            kv_scale = pl.tile.create(
                                [1, SCORE_LANE_ROWS], pl.FP32, target_memory=pl.Mem.Vec
                            )
                            for scale_page in pl.unroll(SCORE_TILE // (2 * BLOCK_SIZE)):
                                scale_page_begin = scale_page * BLOCK_SIZE
                                safe_scale_begin = pl.min(
                                    read_begin + lane_begin + scale_page_begin,
                                    ((valid_count - 1) // BLOCK_SIZE) * BLOCK_SIZE,
                                )
                                scale_logical_page = (logical_begin + safe_scale_begin) // BLOCK_SIZE
                                scale_block = pl.cast(pl.read(
                                    idx_block_table_flat, [batch_idx * IDX_MAX_BLOCKS + scale_logical_page]
                                ), pl.INDEX)
                                scale_physical_row = scale_block * BLOCK_SIZE
                                kv_scale = pl.tile.gather_row(
                                    kv_scale, kv_scale_row, [0, scale_page_begin],
                                    [0, scale_physical_row], [1, BLOCK_SIZE],
                                )
                            score_shard = pl.aiv_shard(score_acc)
                            # Row t of the reduction carries token t of the pair.
                            for pair_token in pl.unroll(SCORE_QUERY_TILE):
                                pair_position = pl.read(position_ids, [query + pair_token])
                                pair_bound = pl.min(cache_len, (pair_position + 1) // COMPRESS_RATIO)
                                pair_visible = pl.max(pl.min(pair_bound, TOPK_MAX_CANDIDATES), 0)
                                pair_valid_rows = pl.max(
                                    pl.min(
                                        pair_visible - logical_begin - read_begin - lane_begin,
                                        SCORE_LANE_ROWS,
                                    ),
                                    0,
                                )
                                score_row = pl.tile.mul(
                                    pl.tile.slice(
                                        score_shard, [1, SCORE_LANE_ROWS], [pair_token, 0]
                                    ),
                                    kv_scale,
                                )
                                score_row_id = (
                                    single_leaf * (query + pair_token)
                                    + (1 - single_leaf)
                                    * (worker * SCORE_QUERY_TILE * 2 + pair_token * 2 + aiv_id)
                                )
                                score_col = single_leaf * (read_begin + lane_begin) + (1 - single_leaf) * score_begin
                                # Store only valid scores; the Top-K load pads its own tail.
                                if pair_valid_rows > 0:
                                    score_valid = pl.tile.set_validshape(
                                        score_row, 1, pair_valid_rows
                                    )
                                    pl.tile.store(
                                        score_valid, [score_row_id, score_col], score_arena
                                    )

                    if single_leaf == 0:
                        for sort_lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                            for sort_token in pl.unroll(SCORE_QUERY_TILE):
                                sort_position = pl.read(position_ids, [query + sort_token])
                                sort_bound = pl.min(cache_len, (sort_position + 1) // COMPRESS_RATIO)
                                sort_visible = pl.max(pl.min(sort_bound, TOPK_MAX_CANDIDATES), 0)
                                half_begin = logical_begin + sort_lane * lane_span
                                half_valid = pl.max(pl.min(sort_visible - half_begin, lane_span), 0)
                                half_slot = (query + sort_token) * TOPK_ROWS_PER_QUERY + leaf * 2 + sort_lane
                                sort_row = worker * SCORE_QUERY_TILE * 2 + sort_token * 2 + sort_lane
                                if half_valid > 0:
                                    indexer_topk_half_leaf(score_arena, pair_arena, sort_row, half_begin, half_valid, half_slot)
                                else:
                                    empty_pairs = pl.tile.full([1, TOPK_PAIR_WIDTH], dtype=pl.FP32, value=FP32_NEG_INF)
                                    pl.store(empty_pairs, [half_slot, 0], pair_arena)
        score_tid = direct_leaf_tid

    with pl.scope():
        if max_topk_cache_len <= TOPK_CANDIDATES_PER_LEAF:
            if (max_topk_cache_len > 4096) or (not DEFER_8K):
                single_leaf_query_workers = pl.min(TOPK_QUERY_WORKERS, pl.tensor.dim(position_ids, 0))
                with pl.spmd(single_leaf_query_workers, name_hint="indexer_topk_single_leaf_publish", deps=[score_tid], allow_early_resolve=True):
                    indexer_topk_single_leaf_publish(position_ids, kv_seq_lens, score_arena, topk_scores, topk_idxs)
        elif stream_score > 0:
            with pl.spmd(TOPK_QUERY_WORKERS, name_hint="indexer_topk_query_merge", deps=[score_tid], allow_early_resolve=True):
                indexer_topk_query_merge(position_ids, kv_seq_lens, pair_arena, topk_scores, topk_idxs, 1)
        else:
            with pl.spmd(TOPK_QUERY_WORKERS, name_hint="indexer_topk_query_merge", deps=[score_tid], allow_early_resolve=True):
                indexer_topk_query_merge(position_ids, kv_seq_lens, pair_arena, topk_scores, topk_idxs, 2)

    return topk_scores, topk_idxs, score_tid, score_arena


@pl.jit.inline(auto_scope=False)
def indexer_qr_rope(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    qr: pl.Tensor[[T_DYN, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T_DYN, 1], pl.FP32],
    # NOT pl.NZ: the fused row-block/output-tile spmd index makes o_base's
    # trailing-dim offset a subtraction, which NZ addressability cannot prove
    # non-negative (mtp's analogue keeps ot as the bare spmd index instead).
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    cos: pl.Tensor[[T_DYN, ROPE_HEAD_DIM], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_HEAD_DIM], pl.FP32],
    qr_bf16: pl.Out[pl.Tensor[[T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], pl.BF16]],
) -> pl.Scalar[pl.TASK_ID]:
    """Indexer query projection, dequant and RoPE -- everything before the hadamard."""

    bs = pl.tensor.dim(x, 0)
    row_blocks = (bs + QR_MM_ROW_TILE - 1) // QR_MM_ROW_TILE
    qr_acc_pad = pl.create_tensor([QR_MM_T_PAD, IDX_N_HEADS * IDX_HEAD_DIM], dtype=pl.INT32)
    with pl.spmd(
        QR_PROJ_WORKERS, name_hint="idx_qr_proj_matmul", allow_early_resolve=True,
    ) as idx_qr_mm_tid:
        # Weight reads bypass L2.
        pl.set_cache_policy(wq_b, pl.CachePolicy.BYPASS)
        qr_proj_worker = pl.tile.get_block_idx()
        for qr_col in pl.range(qr_proj_worker, IDX_N_HEADS * IDX_HEAD_DIM // QR_MM_N_TILE, QR_PROJ_WORKERS):
            o_base = qr_col * QR_MM_N_TILE
            wq_tile = wq_b[0:Q_LORA, o_base : o_base + QR_MM_N_TILE]
            for qr_rb in pl.range(row_blocks):
                qr_r0 = qr_rb * QR_MM_ROW_TILE
                qr_rows = pl.min(QR_MM_ROW_TILE, bs - qr_r0)
                qr_tile = pl.slice(qr, [QR_MM_ROW_TILE, Q_LORA], [qr_r0, 0], valid_shape=[qr_rows, Q_LORA])
                qr_acc = pl.matmul(qr_tile, wq_tile, out_dtype=pl.INT32)
                qr_acc_pad[qr_r0 : qr_r0 + QR_MM_ROW_TILE, o_base : o_base + QR_MM_N_TILE] = qr_acc
    # Fused dequant + RoPE: one unit is DEQUANT_T_TILE tokens x DQ_ROPE_H_TILE heads.
    qr_bf16_2d = pl.reshape(qr_bf16, [T_PAD, IDX_N_HEADS * IDX_HEAD_DIM])
    dq_rope_units = ((bs + DEQUANT_T_TILE - 1) // DEQUANT_T_TILE) * (IDX_N_HEADS // DQ_ROPE_H_TILE)
    dq_rope_workers = pl.min(dq_rope_units, DQ_ROPE_WORKERS)
    for dq_rope_worker in pl.spmd(dq_rope_workers, name_hint="idx_qr_dequant_rope", allow_early_resolve=True):
        # Only lane parity is needed to swap adjacent RoPE components.
        swap_i = pl.tile.arange(0, [1, ROPE_HEAD_DIM], dtype=pl.INT32)
        swap_pair = pl.tile.shrs(swap_i, 1)
        swap_lane = pl.tile.sub(swap_i, pl.tile.muls(swap_pair, 2))
        swap_row = pl.tile.adds(pl.tile.sub(swap_i, pl.tile.muls(swap_lane, 2)), IDX_NOPE_HEAD_DIM + 1)
        swap_base = pl.create_tile([DEQUANT_T_TILE, ROPE_HEAD_DIM], dtype=pl.INT32)
        swap_source = pl.col_expand(swap_base, swap_row)
        row_ids = pl.tile.arange(0, [1, DEQUANT_T_TILE], dtype=pl.INT32)
        row_offsets = pl.tile.muls(row_ids, IDX_HEAD_DIM)
        row_offsets_col = pl.reshape(row_offsets, [DEQUANT_T_TILE, 1])
        flat_swap = pl.reshape(pl.row_expand_add(swap_source, row_offsets_col), [1, DEQUANT_T_TILE * ROPE_HEAD_DIM])
        gather_tmp = pl.create_tile([1, DEQUANT_T_TILE * ROPE_HEAD_DIM], dtype=pl.INT32)
        for dq_unit in pl.range(dq_rope_worker, dq_rope_units, dq_rope_workers):
            hg = (dq_unit % (IDX_N_HEADS // DQ_ROPE_H_TILE)) * DQ_ROPE_H_TILE
            dq_t0 = (dq_unit // (IDX_N_HEADS // DQ_ROPE_H_TILE)) * DEQUANT_T_TILE
            dq_valid_rows = pl.min(DEQUANT_T_TILE, bs - dq_t0)
            qr_scale_tail = pl.load(qr_scale, [dq_t0, 0], [DEQUANT_T_TILE, 1], valid_shape=[dq_valid_rows, 1])
            qr_scale_tile = pl.set_validshape(qr_scale_tail, DEQUANT_T_TILE, 1)
            cos_tail = pl.load(cos, [dq_t0, 0], [DEQUANT_T_TILE, ROPE_HEAD_DIM], valid_shape=[dq_valid_rows, ROPE_HEAD_DIM])
            cos_tile = pl.set_validshape(cos_tail, DEQUANT_T_TILE, ROPE_HEAD_DIM)
            sin_tail = pl.load(sin, [dq_t0, 0], [DEQUANT_T_TILE, ROPE_HEAD_DIM], valid_shape=[dq_valid_rows, ROPE_HEAD_DIM])
            sin_tile = pl.set_validshape(sin_tail, DEQUANT_T_TILE, ROPE_HEAD_DIM)
            for h_inner in pl.pipeline(DQ_ROPE_H_TILE, stage=2):
                h0 = (hg + h_inner) * IDX_HEAD_DIM
                wq_scale = pl.reshape(pl.load(wq_b_scale, [h0], [IDX_HEAD_DIM]), [1, IDX_HEAD_DIM])
                acc_fp32 = pl.cast(
                    pl.load(qr_acc_pad, [dq_t0, h0], [DEQUANT_T_TILE, IDX_HEAD_DIM]),
                    target_type=pl.FP32, mode="none")
                qr_dequant = pl.col_expand_mul(pl.row_expand_mul(acc_fp32, qr_scale_tile), wq_scale)
                qr_nope_bf16 = pl.cast(qr_dequant[:, 0 : IDX_NOPE_HEAD_DIM], target_type=pl.BF16, mode="rint")
                qr_rope_slice = qr_dequant[:, IDX_NOPE_HEAD_DIM : IDX_HEAD_DIM]
                qr_dequant_flat = pl.reshape(qr_dequant, [1, DEQUANT_T_TILE * IDX_HEAD_DIM])
                qr_swapped_flat = pl.tile.gather(qr_dequant_flat, flat_swap, gather_tmp)
                qr_swapped = pl.reshape(qr_swapped_flat, [DEQUANT_T_TILE, ROPE_HEAD_DIM])
                rope_rot = pl.add(pl.mul(qr_rope_slice, cos_tile), pl.mul(qr_swapped, sin_tile))
                rope_bf16 = pl.cast(rope_rot, target_type=pl.BF16, mode="rint")
                pl.store(qr_nope_bf16, [dq_t0, h0], qr_bf16_2d)
                pl.store(rope_bf16, [dq_t0, h0 + IDX_NOPE_HEAD_DIM], qr_bf16_2d)


    return idx_qr_mm_tid


@pl.jit.inline(auto_scope=False)
def indexer_qr_hadamard_accumulate(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    qr_bf16: pl.Tensor[[T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], pl.BF16],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    qh_mm_dep: pl.Scalar[pl.TASK_ID],
):
    """q @ hadamard and its INT8 quant, fenced behind the caller's cube ordering."""
    bs = pl.tensor.dim(x, 0)
    bs_heads = bs * IDX_N_HEADS

    # Query Hadamard FP32 intermediate.
    qh_acc_gm = pl.create_tensor([bs_heads, IDX_HEAD_DIM], dtype=pl.FP32)
    qh_active_workers = pl.min(QH_WORKERS, bs_heads // QH_MM_TILE)
    with pl.spmd(
        qh_active_workers, name_hint="qr_hadamard_matmul", deps=[qh_mm_dep],
        allow_early_resolve=True,
    ) as qh_mm_tid:
        qh_worker = pl.tile.get_block_idx()
        # Shared Hadamard matrix.
        qh_hadamard = hadamard[0:IDX_HEAD_DIM, 0:IDX_HEAD_DIM]
        for idx in pl.range(qh_worker, bs_heads // QH_MM_TILE, QH_WORKERS):
            o0 = idx * QH_MM_TILE
            qh_acc = pl.matmul(qr_bf16[o0 : o0 + QH_MM_TILE, :], qh_hadamard, out_dtype=pl.FP32)
            qh_acc_gm[o0 : o0 + QH_MM_TILE, :] = qh_acc

    return qh_acc_gm, qh_mm_tid


@pl.jit.inline(auto_scope=False)
def indexer_qr_hadamard_mm(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    qr_bf16: pl.Tensor[[T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], pl.BF16],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    qr_hadamard_i8: pl.Out[pl.Tensor[[T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], pl.INT8]],
    qr_hadamard_scale_dq: pl.Out[pl.Tensor[[T_PAD * IDX_N_HEADS, 1], pl.FP32]],
    qh_mm_dep: pl.Scalar[pl.TASK_ID],
) -> tuple[pl.Scalar[pl.TASK_ID], pl.Scalar[pl.TASK_ID]]:
    """q @ hadamard and its INT8 quant, fenced behind the caller's cube ordering."""
    bs = pl.tensor.dim(x, 0)
    bs_heads = bs * IDX_N_HEADS

    qh_acc_gm, qh_mm_tid = indexer_qr_hadamard_accumulate(x, qr_bf16, hadamard, qh_mm_dep)

    qh_quant_units = (bs_heads + QH_QUANT_TILE - 1) // QH_QUANT_TILE
    qh_quant_active_workers = pl.min(QH_QUANT_WORKERS, qh_quant_units)
    with pl.spmd(
        qh_quant_active_workers,
        name_hint="qr_hadamard_quant",
        allow_early_resolve=True,
    ) as qh_quant_tid:
        qh_quant_worker = pl.tile.get_block_idx()
        for idx in pl.range(qh_quant_worker, qh_quant_units, QH_QUANT_WORKERS):
            o0 = idx * QH_QUANT_TILE
            qh_rows = pl.min(QH_QUANT_TILE, bs_heads - o0)
            qh_full_f32 = pl.slice(qh_acc_gm, [QH_QUANT_TILE, IDX_HEAD_DIM], [o0, 0], valid_shape=[qh_rows, IDX_HEAD_DIM])
            qh_a_abs = pl.abs(qh_full_f32)
            qh_a_max_col = pl.row_max(qh_a_abs)
            qh_a_max = pl.reshape(qh_a_max_col, [1, QH_QUANT_TILE])
            qh_a_max_valid = pl.set_validshape(qh_a_max, 1, qh_rows)
            qh_amax = pl.maximum(qh_a_max_valid, INT8_AMAX_EPS)
            qh_scale_numerator = pl.full([1, QH_QUANT_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
            qh_scale_numerator_valid = pl.set_validshape(qh_scale_numerator, 1, qh_rows)
            qh_scale_quant_row = pl.div(qh_scale_numerator_valid, qh_amax)
            qh_scale_recip = pl.recip(qh_scale_quant_row)
            qh_scale_dq = pl.reshape(qh_scale_recip, [QH_QUANT_TILE, 1])
            qh_scale_valid = pl.set_validshape(qh_scale_dq, qh_rows, 1)
            qr_hadamard_scale_dq[o0 : o0 + QH_QUANT_TILE, :] = qh_scale_valid
            qh_scale_quant = pl.reshape(qh_scale_quant_row, [QH_QUANT_TILE, 1])
            qh_q_scaled = pl.row_expand_mul(qh_full_f32, qh_scale_quant)
            qh_q_i32 = pl.cast(qh_q_scaled, target_type=pl.INT32, mode="rint")
            qh_q_half = pl.cast(qh_q_i32, target_type=pl.FP16, mode="round")
            qh_i8 = pl.cast(qh_q_half, target_type=pl.INT8, mode="trunc")
            qh_i8_valid = pl.set_validshape(qh_i8, qh_rows, IDX_HEAD_DIM)
            qr_hadamard_i8[o0 : o0 + QH_QUANT_TILE, 0:IDX_HEAD_DIM] = qh_i8_valid


    return qh_mm_tid, qh_quant_tid


@pl.jit.inline(auto_scope=False)
def indexer_weights_partials(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    weights_gate_dep: pl.Scalar[pl.TASK_ID],
    weights_workers: pl.Scalar[pl.INDEX],
):
    bs = pl.tensor.dim(x, 0)
    row_blocks = (bs + MM_ROW_TILE - 1) // MM_ROW_TILE

    x_flat = x
    weights_partial = pl.create_tensor([WEIGHTS_OK * T_PAD, IDX_N_HEADS], dtype=pl.FP32)
    # Caller-ordered weights projection.
    active_weights_workers = pl.min(weights_workers, WEIGHTS_OK * row_blocks)
    with pl.spmd(
        active_weights_workers, name_hint="weights_proj", deps=[weights_gate_dep], allow_early_resolve=True
    ) as _weights_tid:
        # Weight reads bypass L2.
        pl.set_cache_policy(weights_proj, pl.CachePolicy.BYPASS)
        w_worker = pl.tile.get_block_idx()
        for w_unit in pl.range(w_worker, WEIGHTS_OK * row_blocks, weights_workers):
            w_rb = w_unit // WEIGHTS_OK  # row block outermost
            kb = w_unit - w_rb * WEIGHTS_OK
            w_r0 = w_rb * MM_ROW_TILE
            w_rows = pl.min(MM_ROW_TILE, bs - w_r0)
            k_base = kb * WEIGHTS_K_TILE
            x_first = pl.slice(x_flat, [MM_ROW_TILE, D_TILE], [w_r0, k_base], valid_shape=[w_rows, D_TILE])
            weights_proj_first = weights_proj[k_base : k_base + D_TILE, :]
            weights_acc = pl.matmul(x_first, weights_proj_first, out_dtype=pl.FP32)
            for db in pl.range(1, WEIGHTS_K_TILE // D_TILE):
                d0 = k_base + db * D_TILE
                x_tile = pl.slice(x_flat, [MM_ROW_TILE, D_TILE], [w_r0, d0], valid_shape=[w_rows, D_TILE])
                weights_proj_tile = weights_proj[d0 : d0 + D_TILE, :]
                weights_acc = pl.matmul_acc(weights_acc, x_tile, weights_proj_tile)
            weights_partial[kb * T_PAD + w_r0 : kb * T_PAD + w_r0 + MM_ROW_TILE, :] = weights_acc

    return weights_partial


@pl.jit.inline(auto_scope=False)
def indexer_weights_score(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    # NOT pl.NZ: the fused row-block/K-split spmd index makes k_base's
    # leading-dim offset a subtraction, which NZ addressability cannot prove
    # non-negative.
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    qr_hadamard_i8: pl.Tensor[[T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], pl.INT8],
    qr_hadamard_scale_dq: pl.Tensor[[T_PAD * IDX_N_HEADS, 1], pl.FP32],
    idx_kv_cache: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[B_DYN, IDX_MAX_BLOCKS], pl.INT32],
    topk_scores: pl.Out[pl.Tensor[[T_DYN, IDX_TOPK], pl.FP32]],
    topk_idxs: pl.Out[pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32]],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_seq_lens: pl.Tensor[[B_DYN], pl.INT32],
    max_topk_cache_len: pl.Scalar[pl.INDEX],
    cache_write_dep: pl.Scalar[pl.TASK_ID],
    weights_gate_dep: pl.Scalar[pl.TASK_ID],
    qh_quant_tid: pl.Scalar[pl.TASK_ID],
    weights_workers: pl.Scalar[pl.INDEX],
    DEFER_8K: pl.constexpr,
):
    """Weights projection and the score/top-k forest over an already-quantized query."""
    bs = pl.tensor.dim(x, 0)
    row_blocks = (bs + MM_ROW_TILE - 1) // MM_ROW_TILE

    weights = pl.create_tensor([T_PAD, IDX_N_HEADS], dtype=pl.FP32)
    weights_partial = indexer_weights_partials(x, weights_proj, weights_gate_dep, weights_workers)

    # Left operand of the Cube head reduction, one MM_ROW_TILE fractal per query
    # pair. Row t holds token t's head weight times its query dequantization
    # scale, in token t's head block; every other entry is zero. This task
    # already holds the weight, so the coefficient costs no task of its own.
    score_coefficient = pl.create_tensor(
        [T_PAD // SCORE_QUERY_TILE * MM_ROW_TILE, IDX_N_HEADS * SCORE_QUERY_TILE],
        dtype=pl.FP16,
    )
    stream_coefficient = pl.create_tensor([STREAM_COEF_ROWS, IDX_N_HEADS * STREAM_QUERY_TILE], dtype=pl.FP16)
    topk_batch_count = pl.tensor.dim(idx_block_table, 0)
    stream_score = pl.cast(max_topk_cache_len >= 32768, pl.INDEX) * STREAM_ENABLED
    stream_score = stream_score * pl.cast(topk_batch_count < 64, pl.INDEX)
    with pl.spmd(
        row_blocks,
        name_hint="weights_proj_reduce",
        deps=[qh_quant_tid],
        allow_early_resolve=True,
    ) as weights_tid:
        w_rb = pl.tile.get_block_idx()
        w_r0 = w_rb * MM_ROW_TILE
        w_sum = pl.tile.load(
            weights_partial, [w_r0, 0], [MM_ROW_TILE, IDX_N_HEADS],
            target_memory=pl.Mem.Vec,
        )
        for kb in pl.unroll(1, WEIGHTS_OK):
            partial_r0 = kb * T_PAD + w_r0
            w_sum = pl.tile.add(
                w_sum,
                pl.tile.load(
                    weights_partial, [partial_r0, 0], [MM_ROW_TILE, IDX_N_HEADS],
                    target_memory=pl.Mem.Vec,
                ),
            )
        w_scaled = pl.tile.muls(w_sum, WEIGHTS_SCALE)
        if stream_score == 0:
            pl.tile.store(w_scaled, [w_r0, 0], weights)
        # One block-diagonal weight matrix per query pair: token t occupies row t
        # and the head block [t*IDX_N_HEADS, (t+1)*IDX_N_HEADS), everything else
        # zero, so a single matmul reduces both tokens of the pair.
        w_active_rows = pl.min(MM_ROW_TILE, bs - w_r0)
        w_active_pairs = (w_active_rows + SCORE_QUERY_TILE - 1) // SCORE_QUERY_TILE
        for w_pair in pl.range(w_active_pairs):
            w_pair_row = (w_r0 // SCORE_QUERY_TILE + w_pair) * MM_ROW_TILE
            if stream_score == 0:
                pl.tile.store(
                    pl.tile.full(
                        [MM_ROW_TILE, IDX_N_HEADS * SCORE_QUERY_TILE],
                        dtype=pl.FP16, value=0.0,
                    ),
                    [w_pair_row, 0],
                    score_coefficient,
                )
            for w_token in pl.unroll(SCORE_QUERY_TILE):
                w_member = w_pair * SCORE_QUERY_TILE + w_token
                w_query = w_r0 + w_member
                coefficient_scale = pl.tile.reshape(
                    pl.tile.load(
                        qr_hadamard_scale_dq, [w_query * IDX_N_HEADS, 0], [IDX_N_HEADS, 1],
                        target_memory=pl.Mem.Vec,
                    ),
                    [1, IDX_N_HEADS],
                )
                coefficient_row = pl.tile.cast(
                    pl.tile.muls(
                        pl.tile.mul(
                            coefficient_scale,
                            pl.tile.slice(w_scaled, [1, IDX_N_HEADS], [w_member, 0]),
                        ),
                        SCORE_COEF_SCALE,
                    ),
                    target_type=pl.FP16,
                    mode="rint",
                )
                if stream_score == 0:
                    pl.tile.store(
                        coefficient_row,
                        [w_pair_row + w_token, w_token * IDX_N_HEADS],
                        score_coefficient,
                    )
                if stream_score > 0:
                    if w_query < pl.tensor.dim(x, 0):
                        stream_row = pl.tile.full([1, IDX_N_HEADS * STREAM_QUERY_TILE], dtype=pl.FP16, value=0.0)
                        pl.tile.store(stream_row, [w_query // STREAM_QUERY_TILE * MM_ROW_TILE + w_query % STREAM_QUERY_TILE, 0], stream_coefficient)
                        pl.tile.store(coefficient_row, [w_query // STREAM_QUERY_TILE * MM_ROW_TILE + w_query % STREAM_QUERY_TILE, (w_query % STREAM_QUERY_TILE) * IDX_N_HEADS], stream_coefficient)
                        if w_query % STREAM_QUERY_TILE == 0:
                            stream_padding = pl.tile.full([MM_ROW_TILE - STREAM_QUERY_TILE, IDX_N_HEADS * STREAM_QUERY_TILE], dtype=pl.FP16, value=0.0)
                            pl.tile.store(stream_padding, [w_query // STREAM_QUERY_TILE * MM_ROW_TILE + STREAM_QUERY_TILE, 0], stream_coefficient)

    topk_scores, topk_idxs, leaf_tid, arena = indexer_score_topk_forest(
        qr_hadamard_i8, qr_hadamard_scale_dq, weights, score_coefficient, stream_coefficient,
        idx_kv_cache, idx_kv_scale, idx_block_table,
        position_ids, kv_seq_lens,
        topk_scores, topk_idxs,
        qh_quant_tid, weights_tid, cache_write_dep,
        max_topk_cache_len, stream_score, DEFER_8K,
    )
    return topk_scores, topk_idxs, leaf_tid, arena, max_topk_cache_len


@pl.jit.inline(auto_scope=False)
def quant_reduce_pairs(
    qh_acc_gm: pl.Tensor[[T_DYN * IDX_N_HEADS, IDX_HEAD_DIM], pl.FP32],
    weights_partial: pl.Tensor[[WEIGHTS_OK * T_PAD, IDX_N_HEADS], pl.FP32],
    qr_hadamard_i8: pl.Out[pl.Tensor[[T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], pl.INT8]],
    qr_hadamard_scale_dq: pl.Out[pl.Tensor[[T_PAD * IDX_N_HEADS, 1], pl.FP32]],
    weights: pl.Out[pl.Tensor[[T_PAD, IDX_N_HEADS], pl.FP32]],
    score_coefficient: pl.Out[pl.Tensor[[T_PAD // SCORE_QUERY_TILE * MM_ROW_TILE, IDX_N_HEADS * SCORE_QUERY_TILE], pl.FP16]],
    stream_coefficient: pl.Out[pl.Tensor[[STREAM_COEF_ROWS, IDX_N_HEADS * STREAM_QUERY_TILE], pl.FP16]],
    bs: pl.Scalar[pl.INDEX],
    stream_score: pl.Scalar[pl.INDEX],
    qh_mm_tid: pl.Scalar[pl.TASK_ID],
):
    pairs = (bs + SCORE_QUERY_TILE - 1) // SCORE_QUERY_TILE
    workers = pl.min(QH_QUANT_WORKERS, pairs)
    with pl.spmd(workers, name_hint="qr_quant_weights_reduce", deps=[qh_mm_tid], allow_early_resolve=True) as fused_tid:
        for pair in pl.range(pl.tile.get_block_idx(), pairs, workers):
            first = pair * SCORE_QUERY_TILE
            if stream_score == 0:
                zeros = pl.tile.full([MM_ROW_TILE, IDX_N_HEADS * SCORE_QUERY_TILE], dtype=pl.FP16, value=0.0)
                pl.tile.store(zeros, [pair * MM_ROW_TILE, 0], score_coefficient)
            for lane in pl.unroll(SCORE_QUERY_TILE):
                query = first + lane
                head = query * IDX_N_HEADS
                vals = pl.load(qh_acc_gm, [head, 0], [IDX_N_HEADS, IDX_HEAD_DIM])
                max_col = pl.row_max(pl.abs(vals), pl.create_tile([IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.FP32))
                max_row = pl.reshape(max_col, [1, IDX_N_HEADS])
                denom = pl.maximum(max_row, INT8_AMAX_EPS)
                numerator = pl.tile.full([1, IDX_N_HEADS], dtype=pl.FP32, value=INT8_SCALE_MAX)
                mult = pl.div(numerator, denom)
                dq = pl.recip(mult)
                pl.store(pl.reshape(dq, [IDX_N_HEADS, 1]), [head, 0], qr_hadamard_scale_dq)
                scaled = pl.row_expand_mul(vals, pl.reshape(mult, [IDX_N_HEADS, 1]))
                rounded = pl.cast(scaled, target_type=pl.INT32, mode="rint")
                half = pl.cast(rounded, target_type=pl.FP16, mode="round")
                pl.store(pl.cast(half, target_type=pl.INT8, mode="trunc"), [head, 0], qr_hadamard_i8)
                w_sum = pl.tile.load(weights_partial, [query, 0], [1, IDX_N_HEADS], target_memory=pl.Mem.Vec)
                for kb in pl.unroll(1, WEIGHTS_OK):
                    part = pl.tile.load(weights_partial, [kb * T_PAD + query, 0], [1, IDX_N_HEADS], target_memory=pl.Mem.Vec)
                    w_sum = pl.tile.add(w_sum, part)
                w_scaled = pl.tile.muls(w_sum, WEIGHTS_SCALE)
                coef = pl.tile.cast(pl.tile.muls(pl.tile.mul(dq, w_scaled), SCORE_COEF_SCALE), target_type=pl.FP16, mode="rint")
                if stream_score == 0:
                    pl.tile.store(w_scaled, [query, 0], weights)
                    pl.tile.store(coef, [pair * MM_ROW_TILE + lane, lane * IDX_N_HEADS], score_coefficient)
                else:
                    stream_base = query // STREAM_QUERY_TILE * MM_ROW_TILE
                    stream_lane = query % STREAM_QUERY_TILE
                    empty = pl.tile.full([1, IDX_N_HEADS * STREAM_QUERY_TILE], dtype=pl.FP16, value=0.0)
                    pl.tile.store(empty, [stream_base + stream_lane, 0], stream_coefficient)
                    pl.tile.store(coef, [stream_base + stream_lane, stream_lane * IDX_N_HEADS], stream_coefficient)
                    if stream_lane == 0:
                        pad = pl.tile.full([MM_ROW_TILE - STREAM_QUERY_TILE, IDX_N_HEADS * STREAM_QUERY_TILE], dtype=pl.FP16, value=0.0)
                        pl.tile.store(pad, [stream_base + STREAM_QUERY_TILE, 0], stream_coefficient)
    return fused_tid


@pl.jit.inline
def indexer(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    qr: pl.Tensor[[T_DYN, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T_DYN, 1], pl.FP32],
    # NOT pl.NZ: the fused row-block/output-tile spmd index makes o_base's
    # trailing-dim offset a subtraction, which NZ addressability cannot prove
    # non-negative (mtp's analogue keeps ot as the bare spmd index instead).
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    # NOT pl.NZ: the fused row-block/K-split spmd index makes k_base's
    # leading-dim offset a subtraction, which NZ addressability cannot prove
    # non-negative.
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    cos: pl.Tensor[[T_DYN, ROPE_HEAD_DIM], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_HEAD_DIM], pl.FP32],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    idx_kv_cache: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[B_DYN, IDX_MAX_BLOCKS], pl.INT32],
    topk_scores: pl.Out[pl.Tensor[[T_DYN, IDX_TOPK], pl.FP32]],
    topk_idxs: pl.Out[pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32]],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    kv_seq_lens: pl.Tensor[[B_DYN], pl.INT32],
    late_dep: pl.Scalar[pl.TASK_ID],
    cache_write_dep: pl.Scalar[pl.TASK_ID],
    DEFER_8K: pl.constexpr,
):
    topk_batch_count = pl.tensor.dim(idx_block_table, 0)
    if HBG_PROGRAM_CONTEXT_LIMIT > 0:
        # Device-side scores still use each query's actual causal length.
        max_topk_cache_len = HBG_PROGRAM_CONTEXT_LIMIT // COMPRESS_RATIO
        query_requests = topk_batch_count
    else:
        max_topk_cache_len = 0
        query_requests = 1
        for topk_batch in pl.range(topk_batch_count):
            topk_cache_len = pl.read(kv_seq_lens, [topk_batch]) // COMPRESS_RATIO
            max_topk_cache_len = pl.max(max_topk_cache_len, topk_cache_len)
            if topk_cache_len > 0:
                query_requests = topk_batch + 1
    # Score loads query panels only if the request has compressed history.
    # Keep complete requests and every preceding slot so cache/arena indexing
    # is unchanged even with holes. One request keeps empty-batch SPMDs valid.
    query_rows = pl.min(query_requests * S, pl.tensor.dim(x, 0))
    query_x = pl.slice(x, [query_rows, D], [0, 0])
    qr_hadamard_i8 = pl.create_tensor([T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.INT8)
    qr_hadamard_scale_dq = pl.create_tensor([T_PAD * IDX_N_HEADS, 1], dtype=pl.FP32)
    qr_bf16 = pl.create_tensor([T_PAD * IDX_N_HEADS, IDX_HEAD_DIM], dtype=pl.BF16)
    idx_qr_mm_tid = indexer_qr_rope(query_x, qr, qr_scale, wq_b, wq_b_scale, cos, sin, qr_bf16)
    qh_acc_gm, qh_mm_tid = indexer_qr_hadamard_accumulate(query_x, qr_bf16, hadamard, idx_qr_mm_tid)
    weights_gate_dep = pl.system.task_dummy(deps=[])
    weights_partial = indexer_weights_partials(query_x, weights_proj, weights_gate_dep, TP1_WEIGHTS_WORKERS)
    weights = pl.create_tensor([T_PAD, IDX_N_HEADS], dtype=pl.FP32)
    score_coefficient = pl.create_tensor(
        [T_PAD // SCORE_QUERY_TILE * MM_ROW_TILE, IDX_N_HEADS * SCORE_QUERY_TILE],
        dtype=pl.FP16,
    )
    stream_coefficient = pl.create_tensor([STREAM_COEF_ROWS, IDX_N_HEADS * STREAM_QUERY_TILE], dtype=pl.FP16)
    stream_score = pl.cast(max_topk_cache_len >= 32768, pl.INDEX) * STREAM_ENABLED
    stream_score = stream_score * pl.cast(topk_batch_count < 64, pl.INDEX)
    fused_tid = quant_reduce_pairs(qh_acc_gm, weights_partial, qr_hadamard_i8, qr_hadamard_scale_dq,
                                  weights, score_coefficient, stream_coefficient, query_rows,
                                  stream_score, qh_mm_tid)
    topk_scores, topk_idxs, leaf_tid, arena = indexer_score_topk_forest(
        qr_hadamard_i8, qr_hadamard_scale_dq, weights, score_coefficient, stream_coefficient,
        idx_kv_cache, idx_kv_scale, idx_block_table, position_ids, kv_seq_lens,
        topk_scores, topk_idxs, fused_tid, fused_tid, cache_write_dep, max_topk_cache_len, stream_score, DEFER_8K,
    )
    return topk_scores, topk_idxs, leaf_tid, arena, max_topk_cache_len


@pl.jit
def indexer_test(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    qr: pl.Tensor[[T_DYN, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T_DYN, 1], pl.FP32],
    # NOT pl.NZ: the fused row-block/output-tile spmd index makes o_base's
    # trailing-dim offset a subtraction, which NZ addressability cannot prove
    # non-negative (mtp's analogue keeps ot as the bare spmd index instead).
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    # NOT pl.NZ: the fused row-block/K-split spmd index makes k_base's
    # leading-dim offset a subtraction, which NZ addressability cannot prove
    # non-negative.
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    cos: pl.Tensor[[T_DYN, ROPE_HEAD_DIM], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_HEAD_DIM], pl.FP32],
    cmp_cos: pl.Tensor[[T_DYN, ROPE_HEAD_DIM], pl.FP32],
    cmp_sin: pl.Tensor[[T_DYN, ROPE_HEAD_DIM], pl.FP32],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_kv: pl.Tensor[[T_DYN, INNER_HEAD_DIM], pl.FP32],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM_DYN, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[B_DYN, INNER_STATE_MAX_BLOCKS], pl.INT32],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[INNER_HEAD_DIM], pl.BF16],
    idx_block_table: pl.Tensor[[B_DYN, IDX_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    idx_slot_mapping: pl.Tensor[[T_DYN], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T_DYN], pl.INT64],
    kv_seq_lens: pl.Tensor[[B_DYN], pl.INT32],
    idx_kv_cache: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM_DYN, BLOCK_SIZE, 1, 1], pl.FP32]],
    topk_scores: pl.Out[pl.Tensor[[T_DYN, IDX_TOPK], pl.FP32]],
    topk_idxs: pl.Out[pl.Tensor[[T_DYN, IDX_TOPK], pl.INT32]],
) -> None:
    x.bind_dynamic(0, T_DYN)
    qr.bind_dynamic(0, T_DYN)
    qr_scale.bind_dynamic(0, T_DYN)
    cos.bind_dynamic(0, T_DYN)
    sin.bind_dynamic(0, T_DYN)
    cmp_cos.bind_dynamic(0, T_DYN)
    cmp_sin.bind_dynamic(0, T_DYN)
    inner_kv.bind_dynamic(0, T_DYN)
    inner_compress_state_block_table.bind_dynamic(0, B_DYN)
    idx_block_table.bind_dynamic(0, B_DYN)
    topk_scores.bind_dynamic(0, T_DYN)
    topk_idxs.bind_dynamic(0, T_DYN)
    position_ids.bind_dynamic(0, T_DYN)
    idx_slot_mapping.bind_dynamic(0, T_DYN)
    inner_state_slot_mapping.bind_dynamic(0, T_DYN)
    kv_seq_lens.bind_dynamic(0, B_DYN)

    # Standalone dependency marker.
    late_dep = pl.system.task_dummy(deps=[])
    cache_write_dep = indexer_compressor(
        x, inner_kv,
        inner_compress_state, inner_compress_state_block_table,
        inner_wkv, inner_wgate, inner_ape, inner_norm_w,
        cmp_cos, cmp_sin, hadamard, idx_kv_cache, idx_kv_scale,
        position_ids, idx_slot_mapping, inner_state_slot_mapping,
        late_dep, late_dep,
    )
    topk_scores, topk_idxs, _leaf, _arena, _cap = indexer(
        x, qr, qr_scale, wq_b, wq_b_scale, weights_proj,
        cos, sin, hadamard,
        idx_kv_cache, idx_kv_scale, idx_block_table,
        topk_scores, topk_idxs,
        position_ids, kv_seq_lens,
        late_dep, cache_write_dep,
        False,
    )


def gen_shared_weight(shape, dequant_std, chan_cv):
    """Synthesize a per-output-channel-symmetric INT8 weight + FP32 scale by simulating the
    real DeepSeek-V4-Flash MXFP8 quant grid (e4m3, 128x128-block E8M0 scale), then re-quantizing
    per-output-channel. Used for the indexer ``idx wq_b`` (and shared by decode_csa),
    which follows the same FP8 grid as the shared experts: ~200 discrete levels, ~1.1% zero
    spike, per-channel scale CV ~0.61. A plain randn INT8 misses that level/scale structure.
    ``chan_cv`` (log-space source-gain std) injects the per-output-channel magnitude spread the
    coarse 128-block scale leaves behind; per-channel INT8 is scale-invariant, so the grid sets
    the level shape and ``dequant_std`` only sets the absolute scale magnitude.

    ``shape`` last dim = reduction (in) dim; leading dims map to the per-output-channel scale
    shape ([out, in] -> scale [out]).
    """
    import torch

    FP8_MAX, TINY = 448.0, 1e-20

    def sim_fp8(W, block=128):   # e4m3 + 128x128-block E8M0 (round-up) scale on (out, in)
        out, inn = W.shape
        Wb = W.reshape(out // block, block, inn // block, block)
        scale = torch.exp2(torch.ceil(torch.log2((Wb.abs().amax(dim=(1, 3), keepdim=True) / FP8_MAX).clamp_min(TINY))))
        q = (Wb / scale).to(torch.float8_e4m3fn).float() * scale
        return q.reshape(out, inn)

    W = torch.randn(*shape) * torch.exp(chan_cv * torch.randn(*shape[:-1], 1))  # per-channel gain
    Wq = sim_fp8(W)
    amax = Wq.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale = amax / INT8_SCALE_MAX
    w_i8 = torch.round(Wq / scale).clamp_(-INT8_SCALE_MAX, INT8_SCALE_MAX).to(torch.int8)
    scale = (scale * (dequant_std / (w_i8.float() * scale).std())).squeeze(-1).float()
    return w_i8, scale


def golden_indexer(tensors, inner_full=None):
    """Torch reference for Indexer.forward decode branch; prefill `start_pos == 0` path is omitted.

    ``inner_full`` supplies the cache half's stream-side inputs, which under CP is
    the whole TP group's token stream rather than the rank's rows.
    """
    import torch
    from decode_indexer_compressor import golden_compressor
    from utils import int8_quant_per_row

    x = tensors["x"].float()
    qr = tensors["qr"]
    qr_scale = tensors["qr_scale"].float()
    wq_b = tensors["wq_b"]
    wq_b_scale = tensors["wq_b_scale"].float()
    weights_proj = tensors["weights_proj"].float()
    cos = tensors["cos"]
    sin = tensors["sin"]
    hadamard = tensors["hadamard"].float()

    kv_seq_lens = tensors["kv_seq_lens"].to(torch.int64)

    tokens = x.shape[0]
    bsz, seqlen = tokens // S, S
    x = x.view(tokens, D)
    ratio, rd = COMPRESS_RATIO, ROPE_HEAD_DIM

    q_i32 = qr.to(torch.int32) @ wq_b.to(torch.int32)
    q = (q_i32.float() * qr_scale * wq_b_scale.view(1, -1)).view(
        tokens, IDX_N_HEADS, IDX_HEAD_DIM
    )
    q_rope = q[..., -rd:]
    q_rope_swapped = q_rope.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
    q_rope = q_rope * cos[:, None, :] + q_rope_swapped * sin[:, None, :]
    q = torch.cat([q[..., :-rd], q_rope], dim=-1)

    q = q.to(torch.bfloat16).float() @ hadamard
    # W8A8C16: q and Indexer Cache are quantized per row to INT8 for score matmul,
    # then dequantized with q_scale * kv_scale.
    # flash: fp4_act_quant on q (FP4 simulation).

    inner_src = tensors if inner_full is None else inner_full
    inner_tensors = {
        "x": inner_src["x"],
        "kv": inner_src["inner_kv"],
        "wkv": tensors["inner_wkv"],
        "wgate": tensors["inner_wgate"],
        "ape": tensors["inner_ape"],
        "norm_w": tensors["inner_norm_w"],
        "cos": inner_src["cmp_cos"],
        "sin": inner_src["cmp_sin"],
        "hadamard": tensors["hadamard"],
        "compress_state": tensors["inner_compress_state"],
        "compress_state_block_table": inner_src["inner_compress_state_block_table"],
        "idx_kv_cache": tensors["idx_kv_cache"],
        "idx_kv_scale": tensors["idx_kv_scale"],
        "position_ids": inner_src["position_ids"],
        "idx_slot_mapping": inner_src["idx_slot_mapping"],
        "inner_state_slot_mapping": inner_src["inner_state_slot_mapping"],
    }
    golden_compressor(inner_tensors)

    weights = (x @ weights_proj) * WEIGHTS_SCALE

    # C8 cache: pre-quantized INT8 KV + per-position dequant scale (no score-time re-quant)
    idx_kv_cache_i8 = tensors["idx_kv_cache"]
    idx_kv_scale = tensors["idx_kv_scale"].float()
    idx_block_table = tensors["idx_block_table"]
    topk_scores = torch.full(
        (tokens, IDX_TOPK), FP32_NEG_INF, dtype=torch.float32
    )
    topk_idxs = torch.full((tokens, IDX_TOPK), -1, dtype=torch.int32)
    q_i8, q_scale = int8_quant_per_row(
        q.reshape(tokens * IDX_N_HEADS, IDX_HEAD_DIM)
    )
    q_i8 = q_i8.view(tokens, IDX_N_HEADS, IDX_HEAD_DIM)
    q_scale = q_scale.view(tokens, IDX_N_HEADS, 1)
    # Match the score dispatch: buffered large batches reduce in FP32; the
    # ordinary and streamed Cube paths also round the head coefficient to FP16.
    # HBG selects the reduction when building the graph, even for shorter requests.
    score_context = HBG_PROGRAM_CONTEXT_LIMIT or int(kv_seq_lens.max())
    buffered_score = bsz >= 64 and score_context // ratio >= 32768
    coefficient_scale = BUFFERED_SCORE_SCALE if buffered_score else SCORE_COEF_SCALE
    fixpipe_scale = 1.0 / BUFFERED_SCORE_SCALE if buffered_score else SCORE_FIXPIPE_SCALE
    coefficient = q_scale * weights.unsqueeze(-1) * coefficient_scale
    if not buffered_score:
        coefficient = coefficient.to(torch.float16).float()
    flat_cache = idx_kv_cache_i8.reshape(-1, IDX_HEAD_DIM)
    flat_scale = idx_kv_scale.reshape(-1, 1)

    for b in range(bsz):
        cache_len = min(
            int(kv_seq_lens[b].item()) // ratio,
            TOPK_MAX_CANDIDATES,
        )
        if cache_len <= 0:
            continue
        logical_rows = torch.arange(cache_len, dtype=torch.int64)
        physical_pages = idx_block_table[
            b, logical_rows // BLOCK_SIZE
        ].to(torch.int64)
        valid_pages = (physical_pages >= 0) & (
            physical_pages < idx_kv_cache_i8.shape[0]
        )
        physical_rows = physical_pages.clamp(min=0) * BLOCK_SIZE + logical_rows % BLOCK_SIZE
        kv_i8 = flat_cache[physical_rows]
        kv_scale = flat_scale[physical_rows]
        for s in range(seqlen):
            token = b * S + s
            visible_len = min(
                cache_len,
                int(tensors["position_ids"][token].item() + 1) // ratio,
                TOPK_MAX_CANDIDATES,
            )
            if visible_len <= 0:
                continue
            running_scores = torch.empty(0, dtype=torch.float32)
            running_indices = torch.empty(0, dtype=torch.int64)
            for begin in range(0, visible_len, TOPK_CANDIDATES_PER_LEAF):
                end = min(begin + TOPK_CANDIDATES_PER_LEAF, visible_len)
                score_i32 = torch.einsum(
                    "hd,td->ht",
                    q_i8[token].to(torch.int32),
                    kv_i8[begin:end].to(torch.int32),
                )
                # FIXPIPE applies ReLU and scaling before the FP16 transfer in
                # every score path. Keep that rounding boundary in the golden.
                score = (torch.relu(score_i32.float()) * fixpipe_scale).to(torch.float16).float()
                score = (score * coefficient[token]).sum(dim=0)
                score = score * kv_scale[begin:end, 0]
                score = torch.where(
                    valid_pages[begin:end],
                    score,
                    torch.full_like(score, FP32_NEG_INF),
                )
                indices = torch.arange(begin, end, dtype=torch.int64)
                merged_scores = torch.cat([running_scores, score])
                merged_indices = torch.cat([running_indices, indices])
                keep = min(IDX_TOPK, merged_scores.numel())
                running_scores, selected = torch.topk(
                    merged_scores, keep
                )
                running_indices = merged_indices[selected]
            topk_scores[token, : running_scores.numel()] = running_scores
            topk_idxs[token, : running_indices.numel()] = running_indices.to(
                torch.int32
            )

    tensors["topk_scores"][:] = topk_scores
    tensors["topk_idxs"][:] = topk_idxs


def build_tensor_specs(start_pos=None, batch=B):
    tokens = batch * S
    import torch
    from utils import (
        block_table,
        compressed_slot_mapping,
        csa_decode_start_set,
        int8_quant_per_row,
        kv_seq_lens_from_starts,
        position_ids_from_starts,
        resolve_start_positions,
        token_local_rope,
    )
    from golden import TensorSpec

    starts = resolve_start_positions(
        start_pos,
        batch=batch,
        seq=S,
        max_seq_len=MAX_SEQ_LEN,
        default_fn=lambda: csa_decode_start_set(
            batch=batch,
            seq=S,
            compress_ratio=COMPRESS_RATIO,
            state_block_size=INNER_STATE_BLOCK_SIZE,
            cache_tile=CACHE_TILE,
        ),
    )
    positions = position_ids_from_starts(starts, seq=S)
    kv_seq_lens = kv_seq_lens_from_starts(starts, seq=S)

    state_block_num = batch * INNER_STATE_MAX_BLOCKS
    state_block_table = torch.arange(
        state_block_num - 1, -1, -1, dtype=torch.int32
    ).reshape(batch, INNER_STATE_MAX_BLOCKS)
    ring_rows = positions.to(torch.int64) % INNER_STATE_STORAGE_LEN
    state_pages = torch.gather(
        state_block_table.to(torch.int64),
        1,
        ring_rows // INNER_STATE_BLOCK_SIZE,
    )
    state_slots = state_pages * INNER_STATE_BLOCK_SIZE + ring_rows % INNER_STATE_BLOCK_SIZE

    max_candidate_rows = min(
        int((kv_seq_lens.to(torch.int64) // COMPRESS_RATIO).max()),
        TOPK_MAX_CANDIDATES,
    )
    max_request_pages = max(
        1, (max_candidate_rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    )
    idx_physical_blocks = batch * max_request_pages
    idx_block_table = block_table(
        batch=batch,
        table_blocks=IDX_MAX_BLOCKS,
        physical_blocks=idx_physical_blocks,
    )
    idx_slots = compressed_slot_mapping(
        positions,
        idx_block_table,
        compress_ratio=COMPRESS_RATIO,
        block_size=BLOCK_SIZE,
    )

    def interleave_rope(rope_cos, rope_sin):
        rope_cos = rope_cos[:, : ROPE_HEAD_DIM // 2].repeat_interleave(
            2, dim=-1
        )
        rope_sin = rope_sin[:, : ROPE_HEAD_DIM // 2].repeat_interleave(
            2, dim=-1
        )
        rope_sign = torch.ones(ROPE_HEAD_DIM, dtype=torch.float32)
        rope_sign[0::2] = -1.0
        return rope_cos, rope_sin * rope_sign

    rope_cos, rope_sin = token_local_rope(
        M,
        COMPRESS_RATIO,
        positions.reshape(-1),
        max_seq_len=MAX_SEQ_LEN,
        dtype=torch.float32,
    )
    rope_cos, rope_sin = interleave_rope(rope_cos, rope_sin)
    cmp_rope_positions = torch.where(
        (positions.to(torch.int64) + 1) % COMPRESS_RATIO == 0,
        positions.to(torch.int64) - (COMPRESS_RATIO - 1),
        torch.zeros_like(positions, dtype=torch.int64),
    )
    cmp_rope_cos, cmp_rope_sin = token_local_rope(
        M,
        COMPRESS_RATIO,
        cmp_rope_positions.reshape(-1),
        max_seq_len=MAX_SEQ_LEN,
        dtype=torch.float32,
    )
    cmp_rope_cos, cmp_rope_sin = interleave_rope(
        cmp_rope_cos, cmp_rope_sin
    )

    def init_x():
        return torch.rand(batch * S, D)
    def init_qr():
        return torch.rand(tokens, Q_LORA)
    # weights_proj / inner-compressor BF16 weight std and RMSNorm gamma mean/std, averaged
    # over DeepSeek-V4-Flash-0731 layers 8/32. idx wq_b uses the MXFP8 grid below.
    def init_weights_proj():
        return torch.randn(D, IDX_N_HEADS) * 0.2218
    def init_cos():
        return rope_cos.clone()
    def init_sin():
        return rope_sin.clone()
    def init_cmp_cos():
        return cmp_rope_cos.clone()
    def init_cmp_sin():
        return cmp_rope_sin.clone()
    def init_hadamard():
        return torch.rand(IDX_HEAD_DIM, IDX_HEAD_DIM) * (IDX_HEAD_DIM ** -0.5)
    def init_inner_compress_state():
        return torch.randn(
            state_block_num,
            INNER_STATE_BLOCK_SIZE,
            INNER_STATE_DIM,
        ) * 0.05
    def init_inner_compress_state_block_table():
        return state_block_table.clone()
    def init_inner_wkv():
        return torch.randn(INNER_OUT_DIM, D) * 0.0270
    def init_inner_wgate():
        return torch.randn(INNER_OUT_DIM, D) * 0.0513
    def init_inner_ape():
        return torch.randn(COMPRESS_RATIO, INNER_OUT_DIM) * 0.1524
    def init_inner_norm_w():
        return 0.6903 + 0.2663 * torch.randn(INNER_HEAD_DIM)
    def init_idx_block_table():
        return idx_block_table.clone()
    def init_position_ids():
        return positions.clone()
    def init_kv_seq_lens():
        return kv_seq_lens.clone()
    def init_inner_state_slot_mapping():
        return state_slots.clone()
    def init_idx_slot_mapping():
        return idx_slots.clone()

    # Quantized indexer query projection weights.
    wq_b_i8_T, wq_b_scale = gen_shared_weight(
        (IDX_N_HEADS * IDX_HEAD_DIM, Q_LORA), dequant_std=0.108, chan_cv=0.56)
    wq_b_i8 = wq_b_i8_T.t().contiguous()
    qr_i8, qr_scale = int8_quant_per_row(init_qr())

    # C8 indexer cache fixture: INT8 + scale from one bf16-rounded random draw
    idx_kv_cache_bf16 = torch.rand(
        idx_physical_blocks, BLOCK_SIZE, 1, IDX_HEAD_DIM
    ).to(torch.bfloat16)
    idx_kv_i8, idx_kv_sc = int8_quant_per_row(
        idx_kv_cache_bf16.float().reshape(
            idx_physical_blocks * BLOCK_SIZE, IDX_HEAD_DIM
        )
    )
    idx_kv_i8 = idx_kv_i8.view(
        idx_physical_blocks, BLOCK_SIZE, 1, IDX_HEAD_DIM
    )
    idx_kv_sc = idx_kv_sc.view(
        idx_physical_blocks, BLOCK_SIZE, 1, 1
    )

    return [
        TensorSpec("x", [batch * S, D], torch.bfloat16, init_value=init_x),
        TensorSpec("qr", [tokens, Q_LORA], torch.int8, init_value=lambda: qr_i8),
        TensorSpec("qr_scale", [tokens, 1], torch.float32, init_value=lambda: qr_scale),
        TensorSpec("wq_b", [Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], torch.int8, init_value=lambda: wq_b_i8),
        TensorSpec("wq_b_scale", [IDX_N_HEADS * IDX_HEAD_DIM], torch.float32, init_value=lambda: wq_b_scale),
        TensorSpec("weights_proj", [D, IDX_N_HEADS], torch.bfloat16, init_value=init_weights_proj),
        TensorSpec("cos", [tokens, ROPE_HEAD_DIM], torch.float32, init_value=init_cos),
        TensorSpec("sin", [tokens, ROPE_HEAD_DIM], torch.float32, init_value=init_sin),
        TensorSpec("cmp_cos", [tokens, ROPE_HEAD_DIM], torch.float32, init_value=init_cmp_cos),
        TensorSpec("cmp_sin", [tokens, ROPE_HEAD_DIM], torch.float32, init_value=init_cmp_sin),
        TensorSpec("hadamard", [IDX_HEAD_DIM, IDX_HEAD_DIM], torch.bfloat16, init_value=init_hadamard),
        TensorSpec("inner_kv", [batch * S, INNER_HEAD_DIM], torch.float32),
        TensorSpec("inner_compress_state", [state_block_num, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], torch.float32, init_value=init_inner_compress_state),
        TensorSpec("inner_compress_state_block_table", [batch, INNER_STATE_MAX_BLOCKS], torch.int32, init_value=init_inner_compress_state_block_table),
        TensorSpec("inner_wkv", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wkv),
        TensorSpec("inner_wgate", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wgate),
        TensorSpec("inner_ape", [COMPRESS_RATIO, INNER_OUT_DIM], torch.float32, init_value=init_inner_ape),
        TensorSpec("inner_norm_w", [INNER_HEAD_DIM], torch.bfloat16, init_value=init_inner_norm_w),
        TensorSpec("idx_block_table", [batch, IDX_MAX_BLOCKS], torch.int32, init_value=init_idx_block_table),
        TensorSpec("position_ids", [batch * S], torch.int32, init_value=lambda: init_position_ids().reshape(-1)),
        TensorSpec("idx_slot_mapping", [batch * S], torch.int64, init_value=lambda: init_idx_slot_mapping().reshape(-1)),
        TensorSpec("inner_state_slot_mapping", [batch * S], torch.int64, init_value=lambda: init_inner_state_slot_mapping().reshape(-1)),
        TensorSpec("kv_seq_lens", [batch], torch.int32, init_value=init_kv_seq_lens),
        TensorSpec("idx_kv_cache", [idx_physical_blocks, BLOCK_SIZE, 1, IDX_HEAD_DIM], torch.int8, init_value=lambda: idx_kv_i8),
        TensorSpec("idx_kv_scale", [idx_physical_blocks, BLOCK_SIZE, 1, 1], torch.float32, init_value=lambda: idx_kv_sc),
        TensorSpec("topk_scores", [tokens, IDX_TOPK], torch.float32),
        TensorSpec("topk_idxs", [tokens, IDX_TOPK], torch.int32),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run, topk_pair_compare

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("-b", "--batch", type=int, default=B,
                        help=f"runtime request count up to {B} (the compile-time upper bound). "
                             "The batch axes are pl.dynamic, so one compiled program "
                             "serves every value.")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--start-pos", type=str, default=None,
                        help="Fixture-only start position: one value for a uniform batch or "
                             "a comma-separated value per request.")
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()
    if args.batch < 1 or args.batch > B:
        parser.error(f"--batch must be in [1, {B}], got {args.batch}")
    start_pos = None
    if args.start_pos is not None:
        try:
            start_values = [int(value) for value in args.start_pos.split(",")]
        except ValueError:
            parser.error(
                f"--start-pos must contain integers, got {args.start_pos!r}"
            )
        start_pos = start_values[0] if len(start_values) == 1 else start_values

    result = run(
        fn=indexer_test,
        specs=build_tensor_specs(start_pos, batch=args.batch),
        golden_fn=golden_indexer,
        runtime_dir=args.runtime_dir,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "topk_scores": ratio_allclose(
                # Scores are diagnostic; sparse attention consumes the selected
                # indices checked below. A3 reduction order may perturb one
                # root score per query without changing the selected set.
                # The golden mirrors the FP16 score/operand boundaries.
                # topk_idxs admits a swap only between tied scores.
                atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.005
            ),
            "topk_idxs": topk_pair_compare("topk_scores"),
            # C8 cache: history is exact; only the <=B boundary rows the compressor rewrote may
            # differ by +/-1 LSB from the bf16 round of a fresh position.
            "idx_kv_cache": ratio_allclose(atol=1, rtol=0, max_error_ratio=0.01),
            "idx_kv_scale": ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.01),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
